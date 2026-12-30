"""
Checkpoint Manager V2 - Structured Checkpoint Management


This module implements checkpoint management with separated component directories:

Directory Structure:
    root_log_dir/
        data/ # Data-related files (global)
        logs/ # Training logs (global)
        checkpoints/
            manifest.yaml # Tracks all hashes with timestamps
            models/
                {hash}/ # 24-byte hash: HP_MODEL_DATA
                    {hash}_step_000100.pt
                    {hash}_architecture.pkl
            HP/
                {hash}/
                    {hash}_config.yaml
            data/
                {hash}/
                    {hash}_data_state.yaml

Hash format: HP(8) + MODEL(8) + DATA(8) = 24 bytes

Manifest tracks hash chronology for loading most recent experiments.
"""

import os
import json
import traceback
import yaml
import logging
import time
import re
import pandas as pd
import torch as th
import dill
import pickle
import zstandard as zstd


from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from datetime import datetime

from weightslab.components.global_monitoring import guard_training_context, guard_testing_context
from weightslab.components.experiment_hash import (
    ExperimentHashGenerator, UNWRAPPED_HASH, config_is_unwrapped, segment_is_unwrapped)
from weightslab.data.h5_recovery import read_snapshot_table
from weightslab.components.experiment_naming import generate_experiment_name
from weightslab.components.checkpoint_retention import KeepBestPolicy, steps_to_prune
from weightslab.backend.ledgers import (
    get_model,
    get_optimizer,
    get_dataloader,
    get_dataloaders,
)
from weightslab.backend import ledgers
from weightslab.backend.logger import LoggerQueue
from weightslab.data.sample_stats import SampleStatsEx
from weightslab.utils.tools import capture_rng_state, restore_rng_state, recursive_update, normalize_config, safe_reset_index
from weightslab.components.global_monitoring import pause_controller as pause_ctrl

# Init logger
logger = logging.getLogger(__name__)


# Callables run after an experiment's state has been loaded into this process
# (see CheckpointManager.load_state and weightslab.on_experiment_load). Each is
# called as fn(exp_hash, root_dir) where root_dir is the experiment root that
# owns the hash. They let a script attach what WeightsLab itself did not persist
# for that run (e.g. predictions kept in the script's own files).
_EXPERIMENT_LOAD_HOOKS: List[Any] = []

# (describe, build) of the integration whose models are rebuilt from a small
# description rather than from a pickled architecture (register_model_spec).
_MODEL_SPEC: Optional[tuple] = None


def register_model_spec(describe, build) -> None:
    """Let checkpoints carry how to rebuild their model.

    ``describe(model)`` returns a picklable dict, stored in every weights
    checkpoint, or None when it does not know the model. When a run is loaded,
    ``build(description)`` returns the model to register (already wrapped)
    before its weights are put in, or None when the live model already is that
    one. For live models that cannot be pickled whole (Ultralytics)."""
    global _MODEL_SPEC
    _MODEL_SPEC = (describe, build)


def _describe_model(model) -> Optional[Dict[str, Any]]:
    if _MODEL_SPEC is None or model is None:
        return None
    try:
        return _MODEL_SPEC[0](model)
    except Exception as e:
        logger.warning(f"Could not describe the model for its checkpoints: {e}")
        return None


def _unwrap_ledger_model():
    """The registered model object (not its Proxy), or None."""
    try:
        model = get_model()
        target = object.__getattribute__(model, '_obj') if hasattr(type(model), '__getattr__') else model
    except Exception:
        return None
    return target


def register_experiment_load_hook(fn):
    """Run ``fn(exp_hash, root_dir)`` after every experiment load (returns ``fn``)."""
    if fn not in _EXPERIMENT_LOAD_HOOKS:
        _EXPERIMENT_LOAD_HOOKS.append(fn)
    return fn


def _writes(default=None):
    """Mark a CheckpointManager method that writes into the experiment root.

    In read-only mode (a viewer over existing experiments, see
    ``CheckpointManager(read_only=True)``) the method returns ``default`` and
    writes nothing, so browsing runs never changes them."""
    def decorate(method):
        def wrapper(self, *args, **kwargs):
            if getattr(self, "read_only", False):
                logger.debug(f"read-only checkpoint manager: skipped {method.__name__}")
                return default() if callable(default) else default
            return method(self, *args, **kwargs)
        wrapper.__name__ = method.__name__
        wrapper.__doc__ = method.__doc__
        wrapper.__wrapped__ = method
        return wrapper
    return decorate


class CheckpointManager:
    """Structured checkpoint manager with experiment hash-based organization.

    This manager creates a well-organized checkpoint structure where each
    unique experiment configuration gets its own directory identified by
    a deterministic hash.

    Attributes:
        root_log_dir (Path): Root directory for all experiment outputs
        checkpoints_dir (Path): Base checkpoints directory
        hash_generator (ExperimentHashGenerator): Hash generation utility
        current_exp_hash (str): Current experiment hash
        _step_counter (int): Global step counter for model checkpoints
    """

    LOGGER_SNAPSHOT_MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024
    LOGGER_SNAPSHOT_CHUNK_PREFIX = "loggers.part"
    LOGGER_SNAPSHOT_CHUNK_SUFFIX = ".json.zst"
    LOGGER_SNAPSHOT_MANIFEST_FILE = "loggers.manifest.json"

    # How many levels of subdirectories below a given root_log_dir to scan
    # when looking for nested experiment roots (see _discover_nested_root_dirs).
    NESTED_ROOT_DISCOVERY_MAX_DEPTH = 3

    VIEWER_WORKSPACE_DIRNAME = ".weightslab_viewer"

    def __init__(self, root_log_dir: str = 'root_experiment', load_model: bool = True, load_config: bool = False, load_data: bool = True,
                 read_only: bool = False, workspace: Optional[str] = None):
        """Initialize the checkpoint manager.

        Args:
            root_log_dir: Root directory for experiment outputs. This may
                either be a single experiment's own root (containing
                ``checkpoints/manifest.yaml`` directly) or a parent directory
                that fans out into several such experiment roots nested a few
                levels down (e.g. ``root/lr_tests/v1``, ``root/lr_tests/v2``).
                In the latter case the manager auto-discovers every nested
                root (see :meth:`_discover_nested_root_dirs`), adopts the one
                with the most recently updated manifest as its effective
                root (so model/config/data loading and future writes behave
                exactly as the single-root case), and merges signal-history
                curves from the other discovered roots so logger curves read
                as one continuous history across all of them.
            read_only: Viewer over existing experiments. The current
                experiment is the most recent one found (no new experiment
                hash is ever generated or recorded), every discovered root's
                curves are merged into an in-memory logger, every run of every
                root is listed and can be loaded (its last per-sample state:
                signals, tags, predictions), and nothing is written into any
                experiment root: no manifest, HP, data snapshot, weights or
                logger database. The per-sample state is loaded once data is
                registered: ``weightslab.load_experiment()`` (``serve()`` does
                it when nothing was loaded yet).
            workspace: Read-only mode: the folder the session writes its own
                files to (data view, logs, audit log, notebook). Default
                ``<root_log_dir>/.weightslab_viewer`` (dot folders are never
                taken for experiment roots).
        """
        self.read_only = bool(read_only)
        self._view_loaded = False
        # root_log_dir may arrive as a ledger Proxy / ValueProxy — e.g. when a caller
        # passes ``config.get('root_log_dir')`` straight from the watched hyperparameters.
        # Resolve it to a concrete value before building a Path. We detect the proxy with
        # type() (the proxy overrides __class__/isinstance to masquerade as its wrapped
        # value, so isinstance checks are unreliable), and fall back to the default when
        # the proxy is unset / resolves to None or empty.
        given_root_log_dir = Path(str(root_log_dir)).absolute()
        given_root_log_dir.mkdir(parents=True, exist_ok=True)

        # The directory actually passed in, kept around for reference even
        # when we adopt a nested directory below as the effective root.
        self.given_root_log_dir = given_root_log_dir
        self.root_log_dir, self.discovered_root_dirs = self._resolve_effective_root_dir(given_root_log_dir)
        self.is_multi_root = len(self.discovered_root_dirs) > 1

        self.config = ledgers.get_hyperparams() or {}

        # Main subdirectories
        self.checkpoints_dir = self.root_log_dir / "checkpoints"

        # Checkpoint subdirectories for different components
        self.models_dir = self.checkpoints_dir / "models"
        self.hp_dir = self.checkpoints_dir / "HP"
        self.data_checkpoint_dir = self.checkpoints_dir / "data"
        self.loggers_dir = self.checkpoints_dir / "loggers"

        # A viewer only reads the roots it found: it creates nothing in them, and
        # writes its own files to its workspace.
        if self.read_only:
            self.workspace_dir = Path(workspace or (given_root_log_dir / self.VIEWER_WORKSPACE_DIRNAME)).absolute()
            self.workspace_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.workspace_dir = self.root_log_dir
            self.root_log_dir.mkdir(parents=True, exist_ok=True)
            for d in (self.checkpoints_dir, self.models_dir, self.hp_dir, self.data_checkpoint_dir, self.loggers_dir):
                d.mkdir(exist_ok=True)

        # Persist the signal-history logger to an on-disk DuckDB file under
        # loggers/. Handles the ordering where the logger was created before
        # this checkpoint manager (the reverse is handled in LoggerQueue.__init__).
        self._bind_logger_to_disk()

        # Manifest file for tracking hash chronology
        self.manifest_file = self.checkpoints_dir / "manifest.yaml"

        # Hash management
        self.hash_generator = ExperimentHashGenerator()
        self.current_exp_hash: Optional[str] = None
        self.previous_exp_hash: Optional[str] = None
        self.hash_by_module: list = [None, None, None] # HP, MODEL, DATA

        # Step tracking
        self._step_counter = None
        self._model_init_step = 0
        # (run hash, live model hash) after a restore at that run's last step:
        # while the live model still hashes the same, it is that run's own
        # model, so resuming continues the run (see _continues_run).
        self._continued_run: Optional[tuple] = None
        self._last_time_loaded: Optional[float] = time.time() # Track last load time for model hash uniqueness

        # First time only
        self.first_time = True
        self.error_loading_checkpoint = []
        # What the last load_state did, per component ('hyperparameters',
        # 'model', 'weights', 'data'): see describe_last_load.
        self.last_load_report: Dict[str, Any] = {'loaded': set(), 'skipped': {}, 'failed': {}, 'refused': False}
        self.load_failure = ""

        # Pending changes tracking
        self._pending_model = None
        self._pending_config = None
        self._pending_data_state = None
        self._has_pending_changes = False
        self._pending_components = set()
        # Set by structural edits (Modeling tab prune/add): the next model
        # change dumps the architecture even though dump_model_architecture is
        # off, so checkpoints on both sides of the edit stay restorable.
        # Nothing is written at edit time: the architecture being edited away
        # waits in memory (model hash, serialized model) and reaches the disk
        # with the edited one, when the changes are persisted -- on resume.
        self._architecture_dump_requested = False
        self._pending_previous_architecture = None
        # The run a structural edit was made in. Its final weights are saved
        # BEFORE the edit (note_structural_edit); after it the live model is
        # no longer that run's, so _save_run_end must not save it under that
        # run (it wrote edited weights that fit no architecture of the run).
        self._edited_away_run = None
        # What was edited since the run changed last ("froze 3 neuron(s) of
        # fc1", ...): the next run's note, and a note on the left run's last
        # point of every curve, so the graph says why a new run starts there.
        self._pending_edit_notes: List[str] = []
        self._edit_revision = 0
        self._new_run_note: Optional[tuple] = None   # (run hash, note) for its manifest entry

        # Load existing state if available
        self._load_manager_state()

        # Load any existing logger snapshots for visibility when starting
        self._load_all_logger_snapshots()

        # If root_log_dir fanned out into several nested experiment roots,
        # stitch signal-history curves from the other ones into this logger
        # too (model/config/data only ever come from the chosen effective root).
        # A viewer merges every root, its effective one included (its logger
        # stays in memory, see _bind_logger_to_disk).
        if self.is_multi_root or self.read_only:
            self._merge_sibling_logger_histories()
        self._sync_merged_history()

        if self.read_only:
            # Nothing is registered yet (no data, no model): the experiment's
            # per-sample state is loaded later, by load_experiment().
            logger.info(
                f"CheckpointManager (read-only) over {self.given_root_log_dir}: "
                f"{len(self.discovered_root_dirs)} experiment root(s); current experiment "
                f"{self.current_exp_hash} from {self.root_log_dir}")
            return

        self._record_unlisted_runs()

        # Automatically resume latest state when an existing root_log_dir is provided
        self._bootstrap_latest_state(load_model=load_model, load_config=load_config, load_data=load_data, force=self.first_time)
        logger.info(f"CheckpointManager initialized at {self.root_log_dir}")

    def __repr__(self) -> str:
        multi_root_info = (
            f" discovered_root_dirs={len(self.discovered_root_dirs)} (given_root_log_dir={self.given_root_log_dir})\n"
            if self.is_multi_root else ""
        )
        return (
            f"CheckpointManager(\n"
            f" root_log_dir={self.root_log_dir}\n"
            f"{multi_root_info}"
            f" current_exp_hash={self.current_exp_hash}\n"
            f" step_counter={self._step_counter}\n"
            f")"
        )

    # =========================
    # PARTLY WRAPPED EXPERIMENTS
    # =========================
    # A script may wrap only some of its hyperparameters, model and data. The
    # segment of what it left out is UNWRAPPED_HASH ("00000000") in the
    # experiment hash; nothing is saved for it, and loading such a run leaves
    # the live one alone.
    def _session_wraps(self, component: str) -> bool:
        """Whether this process wrapped its 'hp', 'model' or 'data'."""
        if component == 'hp':
            return not config_is_unwrapped(self.get_HP_snapshot())
        if component == 'model':
            return self._has_registered_model()
        try:
            return ledgers.get_dataframe() != None  # noqa: E711 -- an empty ledger Proxy equals None
        except Exception:
            return False

    def _live_model_is_not_of(self, exp_hash: Optional[str]) -> bool:
        """Whether run *exp_hash* wrapped no model while this session does: its
        weights must not be saved as that run's. (A live model that can't be
        hashed may well be that run's own: its segment is zeros too.)"""
        return segment_is_unwrapped('model', str(exp_hash or '')[8:16]) and self._live_model_hash() is not None

    def _dump_enabled(self, option: str) -> bool:
        """The live ``checkpoint_manager.<option>`` setting (default True)."""
        manager_hp = self.get_HP_snapshot().get('checkpoint_manager') or {}
        return bool(manager_hp.get(option, True)) if hasattr(manager_hp, 'get') else True

    def describe_last_load(self) -> str:
        """What the last load_state could not or need not restore, for the user ('' if nothing)."""
        report = self.last_load_report
        failed = [f"{name}: {why}" for name, why in report['failed'].items()]
        if report['refused']:
            return "; ".join(failed) + ". Nothing was changed"
        if self.load_failure:
            return self.load_failure
        if self.error_loading_checkpoint:
            return f"could not apply its {', '.join(self.error_loading_checkpoint)} (see the log)"
        became = [f"loaded run {report['became']}, which it belongs to"] if report.get('became') else []
        return "; ".join(became + failed + [f"{name} left as is ({why})" for name, why in report['skipped'].items()])

    def _run_an_early_hash_became(self, exp_hash: str) -> Optional[str]:
        """The recorded run that *exp_hash* turned into, or None.

        A point logged before everything was wrapped (serving starts first, then
        the trainer builds the model and the data) went under a hash with
        UNWRAPPED_HASH segments that no run was ever saved under. New sessions
        move those points to the first run (see _adopt_early_history), but
        experiments written before that still show such a hash in their plots.
        It is the first run whose other segments are the same.
        """
        exp_hash = str(exp_hash or '')
        segments = [exp_hash[i:i + 8] for i in (0, 8, 16)]
        if len(exp_hash) != 24 or UNWRAPPED_HASH not in segments or segments == [UNWRAPPED_HASH] * 3:
            return None
        matches = [
            run for run in self.list_runs()
            if all(seg in (UNWRAPPED_HASH, run['hash'][i:i + 8]) for seg, i in zip(segments, (0, 8, 16)))
        ]
        return min(matches, key=lambda run: run.get('created') or '')['hash'] if matches else None

    def _adopt_early_history(self, early_hash: str, exp_hash: str) -> None:
        """Move what was logged before everything was wrapped to the run it was
        logged for. *early_hash* was never saved, so its curves would stay in
        the plots as a run that is not in the list and can't be loaded."""
        if self._locate_experiment(early_hash) is not None:
            return   # a real run, of this root or of a sibling one
        completed = any(early_hash[i:i + 8] == UNWRAPPED_HASH != exp_hash[i:i + 8] for i in (0, 8, 16))
        signal_logger = self._history_logger() if completed else None
        if signal_logger is None:
            return
        try:
            moved = signal_logger.merge_run_histories(exp_hash, [early_hash], keep_origin=False)
            if moved.get('rows'):
                logger.info(f"Moved {moved['rows']} value(s) logged under {early_hash}, before everything "
                            f"was wrapped, to run {exp_hash}")
        except Exception as e:
            logger.warning(f"Could not move what was logged under {early_hash} to run {exp_hash}: {e}")

    # =========================
    # MULTI-ROOT DISCOVERY
    # =========================
    def _discover_nested_root_dirs(self, base_dir: Path, max_depth: Optional[int] = None) -> List[Path]:
        """Find directories under ``base_dir`` that look like a checkpoint
        manager root, i.e. contain ``checkpoints/manifest.yaml``.

        ``base_dir`` itself is checked at depth 0, so a plain single-experiment
        root_log_dir (the existing, common case) is always returned as its own
        sole candidate. Nested roots are searched up to ``max_depth`` levels of
        subdirectories below ``base_dir`` (e.g. ``base_dir/lr_tests/v1`` is 2
        levels down), which lets one parent directory fan out into several
        independent experiment roots (different HP sweeps, restarts, etc.).
        """
        if max_depth is None:
            max_depth = self.NESTED_ROOT_DISCOVERY_MAX_DEPTH

        found: List[Path] = []

        def _is_candidate(d: Path) -> bool:
            return (d / "checkpoints" / "manifest.yaml").is_file()

        def _walk(d: Path, depth: int) -> None:
            if not d.is_dir():
                return
            if _is_candidate(d):
                found.append(d)
            if depth >= max_depth:
                return
            try:
                children = sorted(p for p in d.iterdir() if p.is_dir())
            except OSError:
                return
            for child in children:
                # Don't descend into a root's own checkpoints/ internals —
                # they hold model/HP/data/logger files, never further roots.
                if child.name == "checkpoints" or child.name.startswith('.'):
                    continue
                _walk(child, depth + 1)

        _walk(base_dir, 0)
        return found

    def _read_root_manifest_timestamp(self, candidate_dir: Path) -> str:
        """Best-effort recency timestamp for a discovered root, used to rank
        candidates. ISO-8601 strings (as produced everywhere in this module)
        sort correctly with plain string comparison."""
        manifest_file = candidate_dir / "checkpoints" / "manifest.yaml"
        try:
            with open(manifest_file, 'r') as f:
                manifest = yaml.safe_load(f) or {}
        except Exception:
            return ""

        timestamp = manifest.get('last_updated')
        if timestamp:
            return str(timestamp)

        # Fall back to the latest experiment's own timestamps if the manifest
        # predates the top-level 'last_updated' field.
        latest_hash = manifest.get('latest_hash')
        experiments = manifest.get('experiments', {}) or {}
        exp_info = experiments.get(latest_hash, {}) if latest_hash else {}
        return str(exp_info.get('last_used') or exp_info.get('created') or "")

    def _resolve_effective_root_dir(self, given_root_log_dir: Path) -> tuple[Path, List[Path]]:
        """Resolve the directory the manager should actually operate on.

        Returns ``(effective_root, discovered_root_dirs)``:
        - No nested roots found at all (brand-new/empty directory):
          ``(given_root_log_dir, [])`` — identical to prior behavior.
        - Exactly one root found (possibly ``given_root_log_dir`` itself):
          that one is adopted as-is, ``discovered_root_dirs`` has length 1.
        - Multiple roots found: the one with the most recently updated
          manifest is adopted as the effective root (so model/config/data
          loading, and future checkpoint writes, behave exactly like the
          single-root case); all discovered roots are kept so their logger
          curves can be merged (see :meth:`_merge_sibling_logger_histories`).
        """
        candidates = self._discover_nested_root_dirs(given_root_log_dir)
        if not candidates:
            return given_root_log_dir, []
        if len(candidates) == 1:
            return candidates[0], candidates

        ranked = sorted(candidates, key=lambda d: (self._read_root_manifest_timestamp(d), str(d)))
        winner = ranked[-1]
        logger.info(
            f"Discovered {len(candidates)} nested checkpoint roots under {given_root_log_dir}; "
            f"using most recently updated as effective root: {winner}"
        )
        return winner, candidates

    def _merge_sibling_logger_histories(self) -> None:
        """Pull signal-history curves from the other discovered nested roots
        into the active logger(s), so training curves read as one continuous
        history across independent experiment roots that share a parent
        directory. Model/config/data are never merged this way — they only
        ever come from the chosen effective root (see _resolve_effective_root_dir).

        Prefers merging directly from each sibling's on-disk DuckDB file
        (additive at the SQL level: rows are namespaced by experiment_hash,
        so independent hash chains never collide). Falls back to the legacy
        JSON snapshot format for siblings that predate DuckDB persistence.

        Requires an already-registered logger to merge into. If none exists
        yet (e.g. this manager was constructed before any LoggerQueue),
        every merge below is a no-op (the ``hasattr`` guards fail against an
        unset ledger placeholder) rather than spinning up a throwaway
        in-memory logger — doing so would occupy the default registry slot
        with an object that never gets disk-bound, silently orphaning it
        once the "real" logger is created afterwards. Safe to skip: this
        method is also called from _bind_logger_to_disk and
        LoggerQueue.__init__, both of which fire once a logger genuinely
        exists (merge_from_disk is idempotent, so running this more than
        once is harmless).
        """
        lg = ledgers.get_logger()

        for candidate in self.discovered_root_dirs:
            # A viewer's logger is in memory, so its effective root's curves
            # are merged like any other root's.
            if candidate == self.root_log_dir and not self.read_only:
                continue

            sibling_loggers_dir = candidate / "checkpoints" / "loggers"
            sibling_db_path = sibling_loggers_dir / "loggers.duckdb"
            merged = False

            if sibling_db_path.exists() and hasattr(lg, 'merge_from_disk'):
                try:
                    merged = lg.merge_from_disk(str(sibling_db_path))
                except Exception as e:
                    logger.warning(f"Failed to merge on-disk logger history from sibling root {candidate}: {e}")

            if not merged and hasattr(lg, 'load_snapshot'):
                try:
                    payload = self._load_logger_snapshot_payload(loggers_dir=sibling_loggers_dir)
                    for lname, lpayload in payload.get('loggers', {}).items() if payload else ():
                        # Merge into the already-registered logger for that name
                        # when there is one, otherwise the current default logger.
                        target_lg = ledgers.get_logger(lname) if lname in ledgers.list_loggers() else lg
                        if hasattr(target_lg, 'load_snapshot'):
                            target_lg.load_snapshot(lpayload)
                except Exception as e:
                    logger.warning(f"Failed to merge legacy logger snapshot from sibling root {candidate}: {e}")

    def _get_data_state_snapshot(self, dfm):
        """Return a combined data state from registered dataloaders, if present."""
        try:
            if isinstance(dfm, dict):
                return dfm

            collected_discarded = {}
            collected_tags = {}

            # Collect discarded series
            df_view = dfm.get_df_view().xs(0, level='annotation_id')
            collected_discarded.update(
                df_view[SampleStatsEx.DISCARDED.value].to_dict()
            )

            # Collect tag series (main tag column + prefixed columns)
            df_columns = dfm.get_df_view().columns
            tag_cols_to_capture = [col for col in df_columns if col == SampleStatsEx.TAG.value or col.startswith(f"{SampleStatsEx.TAG.value}:")]

            for col in tag_cols_to_capture:
                 col_data = df_view[col]
                 if isinstance(col_data, pd.Series):
                     collected_tags[col] = col_data.to_dict()
                 elif isinstance(col_data, pd.DataFrame) and col in col_data.columns:
                     collected_tags[col] = col_data[col].to_dict()

            # if nothing found
            if not collected_tags and not collected_discarded:
                return None

            return {
                SampleStatsEx.DISCARDED.value: collected_discarded,
                SampleStatsEx.TAG.value: collected_tags,
            }
        except Exception:
            return None

    def get_logger_db_path(self) -> Path:
        """Path of the on-disk DuckDB file backing the signal-history logger."""
        return self.loggers_dir / "loggers.duckdb"

    def _bind_logger_to_disk(self) -> None:
        """Point the registered logger at an on-disk DuckDB file, if possible.

        Safe no-op when no logger is registered yet or it predates on-disk
        persistence support."""
        try:
            lg = ledgers.get_logger()
            if getattr(self, "read_only", False):
                # Viewer: never open a run's database for writing. Curves are
                # copied into the in-memory logger instead.
                if lg is not None and hasattr(lg, "merge_from_disk"):
                    self._merge_sibling_logger_histories()
                return
            if lg is not None and hasattr(lg, "set_db_path"):
                lg.set_db_path(str(self.get_logger_db_path()))
                # Logger already existed (created before this manager) — merge
                # sibling curves now rather than waiting for the later call in
                # __init__ (see _merge_sibling_logger_histories; idempotent).
                if getattr(self, "is_multi_root", False):
                    self._merge_sibling_logger_histories()
        except Exception as e:
            logger.warning(f"Could not bind logger to on-disk DuckDB: {e}")

    @_writes()
    def flush_logger_to_disk(self) -> None:
        """Force the logger to checkpoint its DuckDB history to disk (if any)."""
        try:
            lg = ledgers.get_logger()
            if lg is not None and hasattr(lg, "flush_to_disk"):
                lg.flush_to_disk()
        except Exception as e:
            logger.warning(f"Could not flush logger to disk: {e}")

    def _get_logger_snapshot_dir(self, loggers_dir: Optional[Path] = None) -> Path:
        return loggers_dir if loggers_dir is not None else self.loggers_dir

    def _get_logger_snapshot_path(self, loggers_dir: Optional[Path] = None) -> Path:
        return self._get_logger_snapshot_dir(loggers_dir) / "loggers.json"

    def _get_logger_snapshot_manifest_path(self, loggers_dir: Optional[Path] = None) -> Path:
        return self._get_logger_snapshot_dir(loggers_dir) / self.LOGGER_SNAPSHOT_MANIFEST_FILE

    def _get_logger_snapshot_chunk_path(self, chunk_index: int) -> Path:
        fname = f"{self.LOGGER_SNAPSHOT_CHUNK_PREFIX}{chunk_index:04d}{self.LOGGER_SNAPSHOT_CHUNK_SUFFIX}"
        return self._get_logger_snapshot_dir() / fname

    def _list_logger_snapshot_chunks(self, loggers_dir: Optional[Path] = None) -> List[Path]:
        snapshot_dir = self._get_logger_snapshot_dir(loggers_dir)
        if not snapshot_dir.exists():
            return []
        return sorted(snapshot_dir.glob(f"{self.LOGGER_SNAPSHOT_CHUNK_PREFIX}*{self.LOGGER_SNAPSHOT_CHUNK_SUFFIX}"))

    def _load_logger_snapshot_payload(self, loggers_dir: Optional[Path] = None) -> Dict[str, Any]:
        """Load the (chunked, zstd-compressed) logger snapshot payload from
        ``loggers_dir`` (defaults to this manager's own loggers_dir), falling
        back to the legacy uncompressed JSON layout. Used both for this
        manager's own startup load and to read a sibling root's snapshot when
        merging multi-root logger curves (see _merge_sibling_logger_histories).
        """
        snapshot_dir = self._get_logger_snapshot_dir(loggers_dir)
        manifest_path = self._get_logger_snapshot_manifest_path(loggers_dir)

        chunk_paths: List[Path] = []
        if manifest_path.exists():
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f) or {}
                chunk_names = manifest.get("chunks", [])
                chunk_paths = [snapshot_dir / name for name in chunk_names if name]
            except Exception as e:
                logger.warning(f"Failed to read logger snapshot manifest for {manifest_path}: {e}")

        if not chunk_paths:
            chunk_paths = self._list_logger_snapshot_chunks(loggers_dir)

        if chunk_paths:
            snapshot = {"timestamp": datetime.now().isoformat(), "loggers": {}}
            dctx = zstd.ZstdDecompressor()
            for path in chunk_paths:
                if not path.exists():
                    continue
                try:
                    with open(path, "rb") as f:
                        raw_payload = dctx.decompress(f.read())
                    lines = raw_payload.decode("utf-8").splitlines()
                    for line in lines:
                        if not line:
                            continue
                        record = json.loads(line)
                        lname = record.get("logger_name")
                        payload = record.get("payload")
                        if lname:
                            existing_payload = snapshot["loggers"].get(lname, {})
                            snapshot["loggers"][lname] = recursive_update(existing_payload, payload or {})
                except Exception as e:
                    logger.warning(f"Failed to load logger snapshot chunk {path}: {e}")
            if snapshot["loggers"]:
                return snapshot

        # Legacy layout fallback (new per-exp first, then old global file)
        legacy_candidates = [
            self._get_logger_snapshot_path(loggers_dir),
            snapshot_dir / "loggers.json",
        ]
        for legacy_path in legacy_candidates:
            if not legacy_path.exists():
                continue
            try:
                with open(legacy_path, "r", encoding="utf-8") as f:
                    payload = json.load(f) or {}
                if payload.get("loggers"):
                    return payload
            except Exception as e:
                logger.warning(f"Failed to read legacy logger snapshot at {legacy_path}: {e}")

        return {}

    @_writes()
    def _create_exp_hash_directories(
            self,
            exp_hash: str,
            create_model_dir: bool = True,
            create_hp_dir: bool = True,
            create_data_dir: bool = True
    ):
        """Create directory structure for an experiment hash in separate component folders.

        Args:
            exp_hash: 24-byte experiment hash (HP_MODEL_DATA)
        """
        hp_hash_dir = self.hp_dir / exp_hash[:8]
        model_hash_dir = self.models_dir / exp_hash[8:-8]
        data_hash_dir = self.data_checkpoint_dir / exp_hash[-8:]

        # No folder for a component the run did not wrap: nothing is saved in it.
        if create_model_dir and exp_hash[8:-8] != UNWRAPPED_HASH:
            model_hash_dir.mkdir(exist_ok=True)
        if create_hp_dir and exp_hash[:8] != UNWRAPPED_HASH:
            hp_hash_dir.mkdir(exist_ok=True)
        if create_data_dir and exp_hash[-8:] != UNWRAPPED_HASH:
            data_hash_dir.mkdir(exist_ok=True)

        logger.debug(f"Created checkpoint directories for {exp_hash}: hp_dir={hp_hash_dir}, model_dir={model_hash_dir}, data_dir={data_hash_dir}")
        self._update_manifest(exp_hash)

    @_writes()
    def _write_manifest(self, manifest: Dict[str, Any], root: Optional[Path] = None) -> None:
        """Persist a manifest dict to disk (shared by the run-metadata setters
        below): this root's, or the one of another discovered *root*."""
        path = self.manifest_file if root in (None, self.root_log_dir) else root / "checkpoints" / "manifest.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            yaml.dump(manifest, f, default_flow_style=False, sort_keys=False)

    def _load_manifests(self) -> Dict[Path, Dict[str, Any]]:
        """The manifest of every discovered root: the effective one first, then
        the most recently updated. A run several roots list belongs to the first
        (as in :meth:`_locate_experiment`)."""
        manifests = {self.root_log_dir: self._load_manifest()}
        siblings = [d for d in self.discovered_root_dirs if d != self.root_log_dir]
        for root in sorted(siblings, key=lambda d: (self._read_root_manifest_timestamp(d), str(d)), reverse=True):
            try:
                with open(root / "checkpoints" / "manifest.yaml", 'r') as f:
                    manifests[root] = yaml.safe_load(f) or {}
            except Exception as e:
                logger.debug(f"Skipping unreadable manifest under sibling root {root}: {e}")
        return manifests

    @staticmethod
    def _run_owners(manifests: Dict[Path, Dict[str, Any]]) -> Dict[str, Path]:
        """``{run hash: the root it belongs to}``."""
        owners: Dict[str, Path] = {}
        for root, manifest in manifests.items():
            for h in manifest.get('experiments') or {}:
                owners.setdefault(h, root)
        return owners

    # What a manifest entry says about the run itself, not about its files here.
    _RUN_DESCRIPTION = ('experiment_name', 'notes', 'merged_into', 'merged_from', 'merge_own_first_step', 'merged_at')

    def _describe_in_every_root(self, manifests: Dict[Path, Dict[str, Any]], *hashes: str) -> set:
        """Make every root listing one of the runs *hashes* say the same about it
        as the root it belongs to: a run loaded from another root and trained on
        is listed in both. Returns the roots whose manifest has to be written."""
        owners = self._run_owners(manifests)
        changed = set()
        for h in hashes:
            source = manifests[owners[h]]['experiments'][h]
            for root, manifest in manifests.items():
                here = manifest.get('experiments') or {}
                if h not in here:
                    continue
                changed.add(root)
                entry = here[h]
                for key in self._RUN_DESCRIPTION:
                    if key in source:
                        entry[key] = source[key]
                    else:
                        entry.pop(key, None)
                if entry.get('merged_from'):
                    entry['merged_from'] = self._members_seen_from(here, entry['merged_from'], owners)
        return changed

    @staticmethod
    def _members_seen_from(here: Dict[str, Any], members: List[Dict[str, Any]],
                           owners: Dict[str, Path]) -> List[Dict[str, Any]]:
        """The members of a merged run for the manifest listing the runs *here*:
        one that is not among them names the root it is in (``root``)."""
        out = []
        for member in members:
            member, h = dict(member), member.get('hash')
            if h in here:
                member.pop('root', None)
            elif h in owners:
                member['root'] = owners[h].name
            out.append(member)
        return out

    def _write_manifests(self, manifests: Dict[Path, Dict[str, Any]]) -> None:
        """Write several roots' manifests, or none of them."""
        paths = [root / "checkpoints" / "manifest.yaml" for root in manifests]
        before = {p: p.read_bytes() if p.exists() else None for p in paths}
        try:
            for root, manifest in manifests.items():
                self._write_manifest(manifest, root)
        except Exception:
            for path, content in before.items():
                if content is not None:
                    path.write_bytes(content)
            raise

    @_writes()
    def _update_manifest(self, exp_hash: str):
        """Update manifest file with new or updated hash."""
        try:
            manifest = self._load_manifest()
            component_hashes = self.hash_generator.get_component_hashes()

            if exp_hash not in manifest['experiments']:
                existing_names = {
                    info.get('experiment_name')
                    for info in manifest['experiments'].values()
                    if info.get('experiment_name')
                }
                # A run loaded from another root and trained on here is no new
                # run: it stays what its own root says it is.
                manifests = self._load_manifests()
                owners = self._run_owners(manifests)
                known = (manifests[owners[exp_hash]]['experiments'][exp_hash] or {}) if exp_hash in owners else {}
                configured_name = (self.get_HP_snapshot() or {}).get('experiment_name')
                experiment_name = known.get('experiment_name') or configured_name or generate_experiment_name(
                    is_taken=lambda n: n in existing_names
                )
                manifest['experiments'][exp_hash] = {
                    'hp_hash': component_hashes.get('hp', exp_hash[0:8]),
                    'model_hash': component_hashes.get('model', exp_hash[8:16]),
                    'data_hash': component_hashes.get('data', exp_hash[16:24]),
                    'created': known.get('created') or datetime.now().isoformat(),
                    'last_used': datetime.now().isoformat(),
                    'latest_weight_checkpoint': None,
                    'latest_weight_step': None,
                    **{key: known[key] for key in self._RUN_DESCRIPTION if key in known},
                    'experiment_name': experiment_name,
                    'notes': known.get('notes') or '',
                }
                if known.get('merged_from'):
                    manifest['experiments'][exp_hash]['merged_from'] = self._members_seen_from(
                        manifest['experiments'], known['merged_from'], owners)
            else:
                manifest['experiments'][exp_hash]['last_used'] = datetime.now().isoformat()
            note = self._take_new_run_note(exp_hash)
            if note:
                old = manifest['experiments'][exp_hash].get('notes') or ''
                manifest['experiments'][exp_hash]['notes'] = f"{old}\n{note}" if old else note

            manifest['latest_hash'] = exp_hash
            manifest['last_updated'] = datetime.now().isoformat()

            # Ensure parent directory exists
            self.manifest_file.parent.mkdir(parents=True, exist_ok=True)

            # Write manifest file (overwrites if exists)
            with open(self.manifest_file, 'w') as f:
                yaml.dump(manifest, f, default_flow_style=False, sort_keys=False)
        except Exception as e:
            logger.warning(f"Failed to update manifest: {e}")

    @_writes()
    def _update_manifest_weight_checkpoint(self, exp_hash: str, checkpoint_filename: str, step: int,
                                           rotate: bool = False):
        """Update manifest with latest weight checkpoint for given experiment hash."""
        try:
            manifest = self._load_manifest()
            if exp_hash in manifest['experiments']:
                manifest['experiments'][exp_hash]['latest_weight_checkpoint'] = checkpoint_filename
                manifest['experiments'][exp_hash]['latest_weight_step'] = step
                manifest['experiments'][exp_hash]['last_used'] = datetime.now().isoformat()
                self._record_rotating_checkpoint(manifest['experiments'][exp_hash], checkpoint_filename, rotate)

                # Write updated manifest
                with open(self.manifest_file, 'w') as f:
                    yaml.dump(manifest, f, default_flow_style=False, sort_keys=False)
                logger.debug(f"Updated manifest with weight checkpoint: {checkpoint_filename} (step {step})")
        except Exception as e:
            logger.warning(f"Failed to update manifest weight checkpoint: {e}")

    @staticmethod
    def _record_rotating_checkpoint(entry: Dict[str, Any], checkpoint_filename: str, rotate: bool) -> None:
        """Note in a manifest entry whether keep_best may delete this file.

        A save on purpose landing on the file of an earlier automatic dump (same
        step) takes it off the list: what was saved on purpose is never rotated.
        """
        names = [n for n in entry.get('rotating_weight_checkpoints') or [] if n != checkpoint_filename]
        if rotate:
            names.append(checkpoint_filename)
        if names or 'rotating_weight_checkpoints' in entry:
            entry['rotating_weight_checkpoints'] = names

    @_writes(list)
    def _apply_keep_best(self, exp_hash: str) -> List[Path]:
        """Delete the automatic dumps of *exp_hash* that fall out of the
        ``checkpoint_manager.keep_best`` ranking (see checkpoint_retention).
        Returns the deleted checkpoint files. A read-only viewer deletes nothing."""
        warned = self.__dict__.setdefault('_keep_best_warned', set())
        try:
            manager_config = self.config.get('checkpoint_manager', {}) if self.config is not None else {}
            # The ledger's hyperparameters Proxy hands back a live key proxy.
            if hasattr(manager_config, '_resolve'):
                manager_config = manager_config._resolve()
        except Exception:
            manager_config = {}
        try:
            policy = KeepBestPolicy.from_config(manager_config)
        except ValueError as exc:
            if str(exc) not in warned:
                warned.add(str(exc))
                logger.warning(f"checkpoint_manager.keep_best ignored, every checkpoint is kept: {exc}")
            return []
        if policy is None:
            return []

        manifest = self._load_manifest()
        entry = manifest.get('experiments', {}).get(exp_hash)
        if not entry or not entry.get('rotating_weight_checkpoints'):
            return []

        model_dir = self.models_dir / exp_hash[8:-8]
        on_disk = {}
        for path in model_dir.glob(f"{exp_hash}_step_*.pt"):
            step = self._extract_step_from_checkpoint_name(path.name)
            if step is not None:
                on_disk[step] = path
        rotating = {step: path for step, path in on_disk.items()
                    if path.name in entry['rotating_weight_checkpoints']}
        if len(rotating) <= policy.k:
            return []

        history = self._keep_best_history(policy.signal, exp_hash)
        if not history:
            key = (policy.signal, exp_hash)
            if key not in warned:
                warned.add(key)
                logger.warning(
                    f"checkpoint_manager.keep_best: no value of signal '{policy.signal}' logged for "
                    f"{exp_hash} yet, so no checkpoint is rotated. Check the name against the Studio plots.")
            return []

        from weightslab.projection import snapshots as projection_snapshots
        removed = []
        for step in steps_to_prune(policy, rotating, max(on_disk), history):
            path = rotating[step]
            try:
                path.unlink()
            except OSError as exc:
                logger.warning(f"keep_best could not delete {path.name}: {exc}")
                continue
            for sidecar in (self.projection_sidecar_path(path), projection_snapshots.sidecar_path(path)):
                try:
                    sidecar.unlink(missing_ok=True)
                except OSError:
                    pass
            removed.append(path)
            logger.info(f"keep_best: removed {path.name}, not in the {policy.k} best on '{policy.signal}' ({policy.mode})")

        if removed:
            gone = {p.name for p in removed}
            entry['rotating_weight_checkpoints'] = [n for n in entry['rotating_weight_checkpoints'] if n not in gone]
            self._write_manifest(manifest)
        return removed

    def _keep_best_history(self, signal: str, exp_hash: str) -> List[tuple]:
        """``[(step, value)]`` of *signal* for *exp_hash*, one value per step."""
        try:
            history = ledgers.get_logger().get_signal_history(
                max_points=None, metric_names=[signal], exp_hashes=[exp_hash])
        except Exception as exc:
            logger.debug(f"keep_best could not read the history of '{signal}': {exc}")
            return []
        values = []
        for step, entries in ((history or {}).get(signal, {}).get(exp_hash, {}) or {}).items():
            logged = [float(e['metric_value']) for e in entries
                      if e.get('metric_value') is not None and not e.get('is_evaluation_marker')]
            if logged:
                values.append((int(step), sum(logged) / len(logged)))
        return values

    def _bootstrap_latest_state(self, load_model: bool = True, load_config: bool = False, load_data: bool = True, force: bool = False):
        """If a current hash is known (or manifest has one), load and apply it.

        This enables auto-resume when instantiating the manager on an existing
        root_log_dir without requiring an explicit load_state call by the user.
        """
        target = self.current_exp_hash or self.get_latest_hash()
        if not target:
            return
        try:
            self.load_state(target, load_model=load_model, load_config=load_config, load_data=load_data, force=force,
                            partial_ok=True)
        except Exception as e:
            logger.warning(f"Auto-resume failed for {target}: {e}")

    def _extract_step_from_checkpoint_name(self, filename: str) -> Optional[int]:
        match = re.search(r"_step_(\d+)\.pt$", filename)
        if not match:
            return None
        try:
            return int(match.group(1))
        except Exception:
            return None

    def _select_weight_checkpoint_file(self, exp_hash: str, target_step: Optional[int] = None,
                                       models_dir: Optional[Path] = None) -> Optional[Path]:
        """Select weight checkpoint file for an experiment hash.

        - If target_step is None: returns latest checkpoint.
        - If target_step is provided: returns closest step; tie breaks toward higher step.
        - models_dir: where to look (default: this root's; a sibling root's in multi-root mode).
        """
        model_dir = (models_dir or self.models_dir) / exp_hash[8:-8]
        if not model_dir.exists():
            return None

        weight_files = sorted(model_dir.glob(f"{exp_hash}_step_*.pt"))
        if not weight_files:
            weight_files = sorted(model_dir.glob(f"{exp_hash[8:-8]}_step_*.pt"))
        if not weight_files:
            return None

        if target_step is None:
            return weight_files[-1]

        target = int(target_step)
        parsed: List[tuple[Path, int]] = []
        for path in weight_files:
            step = self._extract_step_from_checkpoint_name(path.name)
            if step is not None:
                parsed.append((path, step))

        if not parsed:
            return weight_files[-1]

        parsed.sort(key=lambda item: item[1])
        best_path, _ = min(parsed, key=lambda item: (abs(item[1] - target), -item[1]))
        return best_path

    def get_current_experiment_hash(self) -> Optional[str]:
        """Get the current experiment hash. Computes it on-demand if not yet set."""
        if self.read_only:
            # Never a hash of the viewer's own state: the loaded experiment, or
            # the most recent one found.
            return self.current_exp_hash or self.get_latest_hash()
        if self.current_exp_hash is None:
            # Compute hash on first access to ensure logger has valid hash from step 0
            model_snapshot = self.get_model_snapshot()
            hp_snapshot = self.get_HP_snapshot()
            data_snapshot = self.get_dataframe_snapshot()

            if model_snapshot is not None or hp_snapshot or data_snapshot:
                self.current_exp_hash = self.hash_generator.generate_hash(
                    model=model_snapshot,
                    config=hp_snapshot,
                    data_state=data_snapshot,
                    model_init_step=self._model_init_step,
                )
                logger.info(f"Initial experiment hash computed on-demand: {self.current_exp_hash}")

        return self.current_exp_hash

    def get_HP_snapshot(self) -> Dict[str, Any]:
        """Get current hyperparameters snapshot from ledger."""
        try:
            hp_name = ledgers.resolve_hp_name()
            hp = ledgers.get_hyperparams(hp_name)
            if hp is None:
                return {}
            if isinstance(hp, ledgers.Proxy) and hasattr(hp, 'get') and callable(hp.get):
                hp = hp.get()
            if isinstance(hp, dict):
                return hp
            elif hasattr(hp, '__dict__'):
                return vars(hp)
            else:
                return {}
        except Exception:
            return {}

    def get_model_snapshot(self) -> Optional[th.nn.Module]:
        """Get current model snapshot from ledger."""
        try:
            model = ledgers.get_model()
            if model == None:
                # Try to resolve if exactly one model exists
                try:
                    model = ledgers.get_model(None)
                except Exception:
                    # If multiple or none, fallback to searching for a valid one
                    models = ledgers.list_models()
                    if models:
                        model = ledgers.get_model(models[0])

            if model is None:
                return None
            if isinstance(model, ledgers.Proxy) and hasattr(model, 'get') and callable(model.get):
                model = model.get()
            if isinstance(model, th.nn.Module):
                return model
            else:
                return None
        except Exception:
            return None

    def get_dataframe_snapshot(self) -> Optional[Dict[str, Any]]:
        """Get current dataframe snapshot from registered dataloaders."""
        try:
            dfm = ledgers.get_dataframe()
            if dfm == None:
                try:
                    dfm = ledgers.get_dataframe(None)
                except Exception:
                    dfms = ledgers.list_dataframes()
                    if dfms:
                        dfm = ledgers.get_dataframe(dfms[0])

            if isinstance(dfm, ledgers.Proxy) and hasattr(dfm, 'get') and callable(dfm.get):
                dfm = dfm.get()
            if dfm is None:
                return None
            return self._get_data_state_snapshot(dfm)
        except Exception:
            return None

    def get_hp_hash(self) -> Optional[str]:
        """Get hash of hyperparameters snapshot."""
        return self.hash_generator.get_component_hashes().get('hp')

    def get_model_hash(self) -> Optional[str]:
        """Get hash of model snapshot."""
        return self.hash_generator.get_component_hashes().get('model')

    def get_data_hash(self) -> Optional[str]:
        """Get hash of dataframe snapshot."""
        return self.hash_generator.get_component_hashes().get('data')

    def get_latest_hash(self) -> Optional[str]:
        """Get the most recent experiment hash."""
        manifest = self._load_manifest()
        return manifest.get('latest_hash')

    def get_all_hashes(self, sort_by: str = 'created') -> List[Dict[str, Any]]:
        """Get all hashes sorted by timestamp."""
        manifest = self._load_manifest()
        experiments = manifest.get('experiments', {})
        hash_list = [{'hash': h, **info} for h, info in experiments.items()]
        if sort_by in ['created', 'last_used']:
            hash_list.sort(key=lambda x: x.get(sort_by, ''), reverse=True)
        return hash_list

    def list_runs(self) -> List[Dict[str, Any]]:
        """List every run recorded in this root_log_dir's manifest, and in
        multi-root mode in every discovered root's manifest.

        Each entry carries a stable ``experiment_name`` and ``notes``,
        backfilling (and persisting, except in read-only mode or for another
        root's runs) both for legacy manifest entries that predate these
        fields, ``root`` (the experiment root owning the run), plus
        ``is_current`` for the run this manager currently has loaded. This
        backs the UI's runs popup.
        """
        manifest = self._load_manifest()
        experiments = manifest.get('experiments', {})
        existing_names = {
            info.get('experiment_name') for info in experiments.values()
            if info.get('experiment_name')
        }

        dirty = False
        for info in experiments.values():
            if not info.get('experiment_name'):
                # A viewer names an unnamed run after its folder (and persists nothing).
                name = (self.root_log_dir.name if self.read_only
                        else generate_experiment_name(is_taken=lambda n: n in existing_names))
                info['experiment_name'] = name
                existing_names.add(name)
                dirty = True
            if 'notes' not in info:
                info['notes'] = ''
                dirty = True

        if dirty:
            self._write_manifest(manifest)

        # A run merged into another is listed as part of that run (its
        # ``merged_from``), not on its own -- unless it is loaded again, in
        # which case it is logging as itself and must stay reachable, or that
        # run is in another folder, which is not open here.
        owners = self._run_owners(self._load_manifests())
        runs = [
            {'hash': h, **info, 'root': str(self.root_log_dir), 'is_current': h == self.current_exp_hash}
            for h, info in experiments.items()
            if info.get('merged_into') not in owners or h == self.current_exp_hash
        ]

        # Multi-root: the other discovered roots' runs can be restored too
        # (see _locate_experiment), so list them. Nothing is backfilled in their
        # manifests: a run without a name is shown under its root's folder name.
        listed = set(experiments)
        for root in self.discovered_root_dirs:
            if root == self.root_log_dir:
                continue
            try:
                with open(root / "checkpoints" / "manifest.yaml", 'r') as f:
                    sibling = yaml.safe_load(f) or {}
            except Exception as e:
                logger.debug(f"Skipping unreadable manifest under sibling root {root}: {e}")
                continue
            for h, info in (sibling.get('experiments') or {}).items():
                if h in listed or (info.get('merged_into') in owners and h != self.current_exp_hash):
                    continue
                listed.add(h)
                runs.append({'hash': h, **info, 'experiment_name': info.get('experiment_name') or root.name,
                             'notes': info.get('notes') or '', 'root': str(root),
                             'is_current': h == self.current_exp_hash})

        runs.sort(key=lambda x: x.get('last_used') or x.get('created') or '', reverse=True)
        return runs

    @_writes()
    def _record_unlisted_runs(self) -> None:
        """Add to the manifest the runs that only left weight files.

        Until v3.0.3 a run that changed while training (its model or data
        registered after ``wl.start_training()``, a tag set without pausing)
        saved its weights but was not recorded, so it could not be loaded."""
        manifest = self._load_manifest()
        experiments = manifest.setdefault('experiments', {})
        latest: Dict[str, tuple] = {}
        for path in self.models_dir.glob("*/*_step_*.pt"):
            exp_hash = path.name.split("_step_", 1)[0]
            step = self._extract_step_from_checkpoint_name(path.name)
            if step is None or len(exp_hash) != 24 or exp_hash in experiments \
                    or exp_hash[8:-8] != path.parent.name:
                continue
            if exp_hash not in latest or step > latest[exp_hash][0]:
                latest[exp_hash] = (step, path)
        for exp_hash, (step, path) in latest.items():
            saved = datetime.fromtimestamp(path.stat().st_mtime).isoformat()
            experiments[exp_hash] = {
                'hp_hash': exp_hash[:8], 'model_hash': exp_hash[8:16], 'data_hash': exp_hash[16:],
                'created': saved, 'last_used': saved,
                'latest_weight_checkpoint': path.name, 'latest_weight_step': step,
            }
            logger.info(f"Run {exp_hash} had weights (step {step}) but was not listed: recorded")
        if latest:
            self._write_manifest(manifest)

    @_writes()
    def forget_unstarted_run(self, exp_hash: Optional[str]) -> None:
        """Drop *exp_hash* from the manifest if it is a run opened before its
        model existed (model hash ``00000000``) that trained nothing: no
        weights, no signal. Anything else is left alone."""
        if not exp_hash or exp_hash[8:-8] != "00000000":
            return
        manifest = self._load_manifest()
        info = (manifest.get('experiments') or {}).get(exp_hash)
        if info is None or info.get('latest_weight_checkpoint'):
            return
        signal_logger = self._history_logger()
        if signal_logger is not None and hasattr(signal_logger, 'run_signal_segments') and any(
                not str(s).startswith(self.SYSTEM_SIGNAL_PREFIXES)
                for s, _lo, _hi in signal_logger.run_signal_segments(exp_hash)):
            return
        del manifest['experiments'][exp_hash]
        if manifest.get('latest_hash') == exp_hash:
            manifest['latest_hash'] = None
        self._write_manifest(manifest)

    def rename_run(self, exp_hash: str, new_name: str) -> bool:
        """Rename a run's ``experiment_name`` in the manifest.

        Safe for any run recorded in the manifest, current or historical:
        ``experiment_name`` is excluded from the experiment hash (see
        ``ExperimentHashGenerator._hash_config``), so renaming never changes
        which hash a run resolves to.

        For the *current* run, also pushes the new name into the live
        hyperparameters ledger and immediately re-dumps the HP config to
        disk, so the change is reflected there without waiting for the next
        periodic checkpoint dump. A historical (non-current) run's on-disk HP
        config file is intentionally left untouched -- it is keyed by the
        8-byte hp_hash alone and may be shared by several full run hashes
        (different model/data, same hyperparameters), so patching it here
        would silently rename every run sharing that HP bucket.
        """
        new_name = (new_name or '').strip()
        if not new_name:
            return False

        if not self._edit_run(exp_hash, experiment_name=new_name):
            return False

        if exp_hash == self.current_exp_hash:
            try:
                hp_name = ledgers.resolve_hp_name()
                ledgers.set_hyperparam('experiment_name', new_name, name=hp_name)
                updated_hp = self.get_HP_snapshot()
                # A loaded run of another root keeps its config there.
                if updated_hp and not self.is_of_another_root(exp_hash):
                    self.save_config(updated_hp)
            except Exception as e:
                logger.warning(
                    f"Renamed run {exp_hash} in manifest, but failed to update live config: {e}"
                )

        return True

    def set_run_notes(self, exp_hash: str, notes: str) -> bool:
        """Attach/replace a free-text note for a run.

        Manifest-only (not part of the experiment hash or the HP config
        snapshot); works identically for the current or a historical run.
        """
        return self._edit_run(exp_hash, notes=notes or '')

    def _edit_run(self, exp_hash: str, **fields) -> bool:
        """Set *fields* of a run's manifest entry, in the root it belongs to and
        in any other listing it. False when no discovered root has it, or for a
        viewer over that root (which writes to its own root only)."""
        manifests = self._load_manifests()
        root = self._run_owners(manifests).get(exp_hash)
        if root is None or (self.read_only and root != self.root_log_dir):
            return False
        manifests[root]['experiments'][exp_hash].update(fields)
        changed = {root} if self.read_only else self._describe_in_every_root(manifests, exp_hash)
        self._write_manifests({r: manifests[r] for r in changed})
        return True

    # ------------------------------------------------------------------
    # Run merge / split
    # ------------------------------------------------------------------
    # Two runs that never trained the same step can be merged into one run:
    # one curve per signal instead of two. The run that reaches the later
    # steps keeps its hash (it is the one training would continue); the other
    # disappears from the runs list. Nothing is deleted: the absorbed run's
    # manifest entry stays (``merged_into``), its checkpoints stay on disk, and
    # every history row it logged remembers its own hash, so split_run puts
    # both runs back exactly as they were. The kept run records its members in
    # ``merged_from``: ``[{hash, experiment_name, first_step, last_step,
    # merge_note, merged_at}]`` plus ``merge_own_first_step``, which is what
    # the UI draws the dashed bridge over a gap from.
    #
    # With several folders open, a run of any of them can be merged. Each run
    # stays described by its own folder's manifest (a member of another folder
    # than the kept run's names it: ``root``), while the rows are moved in this
    # session's history only: the other folders' databases may be in use by a
    # training. _sync_merged_history redoes, in whichever database is opened
    # next, what the manifests say.

    # Signals of the machine, not of the training (the resource monitor's
    # resource/cpu/*, resource/memory/*, ...). They are sampled on a timer at
    # the current step and hash, so a run paused at its last step can get a
    # sample under both hashes at that step; that is no shared training.
    SYSTEM_SIGNAL_PREFIXES = ("resource/",)

    @classmethod
    def _first_overlap(cls, a_signal_segments, b_signal_segments) -> Optional[tuple]:
        """First ``(signal, lo, hi)`` where both runs logged a signal at the same steps.

        Compared signal by signal, not over each run's overall step span: at a
        run boundary the two runs routinely share a step through different
        signals (the evaluation of the last step is logged after the pause,
        under the next run's hash), which is no overlap of any curve.

        Two curves may also *touch*: one ending on the very step the other
        starts on. The step training paused on can be evaluated on both sides
        of the switch, so a plain continuation does that; it is a shared
        junction, not retrained steps. Anything more is an overlap -- a run
        branched from an earlier checkpoint retrains several steps and is
        caught here.
        """
        by_signal: Dict[str, List[tuple]] = {}
        for signal, lo, hi in b_signal_segments:
            if not str(signal).startswith(cls.SYSTEM_SIGNAL_PREFIXES):
                by_signal.setdefault(signal, []).append((lo, hi))
        for signal, a0, a1 in sorted(a_signal_segments):
            for b0, b1 in by_signal.get(signal, ()):
                lo, hi = max(a0, b0), min(a1, b1)
                if lo > hi:
                    continue
                touching = lo == hi and ((lo == a1 and lo == b0) or (lo == b1 and lo == a0))
                if not touching:
                    return signal, lo, hi
        return None

    @staticmethod
    def merge_gaps(segments) -> List[tuple]:
        """Steps no run trained between consecutive segments.

        ``segments`` is ``[(hash, first_step, last_step)]``; returns
        ``[(last_step_before, first_step_after)]`` for every pair that does not
        follow on directly (``after > before + 1``). An open-ended last segment
        (``last_step`` None or negative) is fine: only its start matters.
        """
        ordered = sorted(segments, key=lambda s: s[1])
        gaps = []
        for prev, nxt in zip(ordered, ordered[1:]):
            prev_last = prev[2]
            if prev_last is None or prev_last < 0:
                continue
            if nxt[1] > prev_last + 1:
                gaps.append((int(prev_last), int(nxt[1])))
        return gaps

    def is_of_another_root(self, exp_hash: Optional[str]) -> bool:
        """Whether run *exp_hash* belongs to another discovered root than the
        one this session works in."""
        located = self._locate_experiment(exp_hash) if exp_hash else None
        return located is not None and located[0] != self.checkpoints_dir

    def _run_info(self, exp_hash: str) -> Dict[str, Any]:
        """The manifest entry of a run, whichever discovered root it is in."""
        located = self._locate_experiment(exp_hash)
        return ((located[1].get('experiments') or {}).get(exp_hash) or {}) if located else {}

    def run_merge_segments(self, exp_hash: str, info: Optional[Dict[str, Any]] = None) -> List[tuple]:
        """``[(hash, first_step, last_step)]`` of a merged run from its manifest
        entry, oldest first; the run's own, still-growing segment comes last
        with ``last_step`` -1. Empty for a run that was never merged."""
        if info is None:
            info = self._run_info(exp_hash)
        members = info.get('merged_from') or []
        if not members:
            return []
        segments = [(m.get('hash', ''), int(m.get('first_step', 0)), int(m.get('last_step', 0)))
                    for m in members]
        own_first = info.get('merge_own_first_step')
        if own_first is not None:
            segments.append((exp_hash, int(own_first), -1))
        return sorted(segments, key=lambda s: s[1])

    def resolve_run_for_step(self, exp_hash: str, step: Optional[int]) -> str:
        """The run whose own checkpoints hold *step* of run *exp_hash*.

        *exp_hash* itself unless it is a merged run and *step* belongs to one of
        the runs merged into it (whose weight files keep their own hash). A step
        in a gap goes to the nearest segment.
        """
        if step is None or not exp_hash:
            return exp_hash
        segments = self.run_merge_segments(exp_hash)
        if not segments:
            return exp_hash
        step = int(step)
        best, best_distance = exp_hash, None
        for h, lo, hi in segments:
            hi = float('inf') if hi < 0 else hi
            if lo <= step <= hi:
                return h
            distance = lo - step if step < lo else step - hi
            if best_distance is None or distance < best_distance:
                best, best_distance = h, distance
        return best

    def _save_run_end(self, run_hash: Optional[str]) -> None:
        """Save run *run_hash*'s weights where it stops, as the experiment leaves it.

        Pausing saves nothing, so a run left between two periodic dumps had no
        weights at its last step: loading it again could only restart from an
        earlier step, i.e. as a new run. Called when the experiment moves to
        another run -- a changed setting on resume, or loading another run --
        while the live model still holds this run's final weights. Nothing is
        saved when the run's latest checkpoint is already at that step.
        """
        if self.read_only or not run_hash:
            return
        if run_hash == self._edited_away_run:
            return   # saved before the edit; the live model is the edited one
        if self._live_model_is_not_of(run_hash):
            return
        info = (self._load_manifest().get('experiments') or {}).get(run_hash)
        if not info or info.get('merged_into'):
            return
        try:
            model = get_model()
            age = int(model.get_age()) if model is not None and hasattr(model, 'get_age') else None
        except Exception:
            age = None
        if age is None:
            return
        last_saved = info.get('latest_weight_step')
        if last_saved is not None and int(last_saved) >= age:
            return
        previous = self.current_exp_hash
        self.current_exp_hash = run_hash
        try:
            saved = self.save_model_checkpoint(model=model, save_optimizer=True, step=age)
            if saved is not None:
                logger.info(f"Saved run {run_hash[:16]} at its last step {age} before leaving it")
        except Exception as e:
            logger.warning(f"Could not save run {run_hash[:16]} at its last step: {e}")
        finally:
            self.current_exp_hash = previous

    def _apply_fitting_older_weights(self, exp_hash: str, cause: Exception) -> Optional[int]:
        """Load run *exp_hash*'s newest weight checkpoint that fits the live
        model, when the requested one does not (*cause*). Returns its step, or
        None (logged) when none fits."""
        model = get_model()
        skip = getattr(self, '_last_loaded_checkpoint_file', None)
        model_dir = self.models_dir / exp_hash[8:-8]
        files = sorted(model_dir.glob(f"{exp_hash}_step_*.pt"), reverse=True) if model_dir.exists() else []
        for path in files:
            if skip is not None and Path(path) == Path(skip):
                continue
            try:
                weights = th.load(path, weights_only=False, map_location=self._resolve_device(model))
                model.load_state_dict(weights['model_state_dict'])
            except Exception:
                continue
            step = int(weights.get('step', 0))
            try:
                setattr(model, 'current_step', step)
            except Exception:
                pass
            self._model_init_step = step
            if 'optimizer_state_dict' in weights:
                try:
                    optimizer = get_optimizer()
                    if hasattr(optimizer, 'get') and callable(optimizer.get):
                        optimizer = optimizer.get()
                    if optimizer is not None:
                        optimizer.load_state_dict(weights['optimizer_state_dict'])
                except Exception as e:
                    logger.warning(f"Could not load optimizer state: {e}")
            self._last_loaded_checkpoint_file = path
            logger.warning(
                f"[WARNING] {Path(skip).name if skip else 'The latest checkpoint'} of {exp_hash[:16]} does not fit "
                f"its architecture ({str(cause).splitlines()[0][:200]}); restored step {step} instead ({path.name})")
            return step
        self.load_failure = "none of its weight checkpoints fits its model"
        logger.error(
            f"[ERROR] Cannot restore the weights of {exp_hash[:16]}: none of its checkpoints fits its "
            f"architecture ({str(cause).splitlines()[0][:200]}). The architecture was restored, its weights were not.")
        return None

    def _restored_at_run_end(self, exp_hash: str, step: int) -> bool:
        """Whether *step* is at or past the last step run *exp_hash* trained.

        Read from the signal history (training points, ``resource/*`` aside).
        False when nothing is logged for the run, or no history is loaded.
        """
        signal_logger = self._history_logger()
        if signal_logger is None or not hasattr(signal_logger, 'run_signal_segments'):
            return False
        try:
            last = max((hi for signal, _lo, hi in signal_logger.run_signal_segments(exp_hash)
                        if not str(signal).startswith(self.SYSTEM_SIGNAL_PREFIXES)), default=None)
        except Exception as e:
            logger.debug(f"Could not read the last step of {exp_hash}: {e}")
            return False
        return last is not None and int(step) >= int(last)

    def _live_model_hash(self, model=None) -> Optional[str]:
        """The live model's hash, as update_experiment_hash computes it."""
        try:
            model = self.get_model_snapshot() if model is None else model
            if model is None:
                return None
            return self.hash_generator._hash_model(
                model, model_init_step=self._model_init_step,
                _last_time_loaded=self._last_time_loaded)
        except Exception as e:
            logger.debug(f"Could not hash the live model: {e}")
            return None

    def _continue_run_from_here(self, exp_hash: str) -> None:
        """Mark the restored model as run *exp_hash*'s own (see _continues_run).

        Its hash now includes the restored step as the step training started
        from, so it no longer matches the run's recorded one: without this,
        the next resume would file the run's continuation as a new run.
        """
        live = self._live_model_hash()
        if live is None:
            return
        self._continued_run = (exp_hash, live)
        logger.info(f"Restored at the last step of run {exp_hash[:16]}: resuming continues it")

    def _continues_run(self, model) -> bool:
        """Whether the live model is still the restored run's own (see _continue_run_from_here)."""
        if not self._continued_run:
            return False
        run, model_hash = self._continued_run
        if run != self.current_exp_hash:
            self._continued_run = None   # another run since: no longer applies
            return False
        return self._live_model_hash(model) == model_hash

    def _history_logger(self):
        try:
            signal_logger = ledgers.get_logger()
        except Exception:
            signal_logger = None
        if signal_logger is None or not hasattr(signal_logger, 'merge_run_histories'):
            return None
        return signal_logger

    def _sync_merged_history(self) -> None:
        """Make the curves follow the merges the manifests record.

        A merge or a split moves rows in the database open at that moment. The
        same runs' rows are also in the database of each run's own folder, and
        in that of any folder that was opened together with it: brought up to
        date here, when one of them is opened."""
        signal_logger = self._history_logger()
        if signal_logger is None or not hasattr(signal_logger, 'merged_histories'):
            return
        try:
            manifests = self._load_manifests()
            runs = {h: manifests[root]['experiments'][h] or {} for h, root in self._run_owners(manifests).items()}
            for keeper, members in signal_logger.merged_histories().items():
                # Also when the kept run's folder is not open: without it, its
                # members are runs of their own here (see list_runs).
                split = [h for h in members if h in runs
                         and (runs[h].get('merged_into') != keeper or keeper not in runs)]
                if split:
                    signal_logger.split_run_histories(keeper, split)
                    for h in split:
                        signal_logger.remove_merge_notes(h)
            for keeper, info in runs.items():
                if info.get('merged_into'):
                    continue    # its own members were handed over to that run
                missing = []
                for member in info.get('merged_from') or []:
                    h = member.get('hash')
                    steps = [hi for _, _, hi in signal_logger.run_segments(h)]
                    # Trained on since, as a run of its own: left alone.
                    if steps and h != self.current_exp_hash and max(steps) <= int(member.get('last_step', -1)):
                        missing.append(member)
                for member in missing:
                    signal_logger.add_run_end_note(member['hash'], member.get('merge_note'),
                                                   skip_prefixes=self.SYSTEM_SIGNAL_PREFIXES)
                if missing:
                    signal_logger.merge_run_histories(keeper, [m['hash'] for m in missing])
        except Exception as e:
            logger.warning(f"Could not bring the merged runs' curves up to date: {e}")

    def merge_runs(self, *hashes) -> Dict[str, Any]:
        """Merge two or more runs, no two of which trained the same steps.

        ``merge_runs(a, b)``, ``merge_runs(a, b, c)`` or ``merge_runs([a, b, c])``.
        Every pair must pass the overlap check (see _first_overlap), or nothing
        is merged. The run reaching the latest step keeps its hash; the others
        are absorbed: their curves, per-sample/per-instance history and
        evaluation markers move under the kept hash, and they leave the runs
        list. Each absorbed run's last point on every training curve gets a note
        naming the run that continues it (and over how big a gap). Also refused
        when a run has no logged step, was already merged away, is the one
        currently loaded while it would be absorbed (it would keep logging under
        its own hash), or in a read-only viewer. With several folders open, the
        runs can be in any of them.

        Returns ``{"success", "message"}`` plus, on success, ``merged_hash``,
        ``absorbed_hashes``, ``gaps``, ``notes`` ({absorbed: note}) and ``note``
        (the earliest absorbed run's).
        """
        def refuse(message: str) -> Dict[str, Any]:
            logger.warning(f"Run merge refused: {message}")
            return {'success': False, 'message': message}

        if len(hashes) == 1 and isinstance(hashes[0], (list, tuple, set)):
            hashes = tuple(hashes[0])
        wanted = [str(h or '').strip() for h in hashes]

        if self.read_only:
            return refuse("This is a read-only viewer: runs can't be merged here.")
        if len(wanted) < 2 or any(not h for h in wanted):
            return refuse("Pick at least two runs to merge.")
        if len(set(wanted)) != len(wanted):
            return refuse("A run can't be merged with itself.")

        manifests = self._load_manifests()
        owners = self._run_owners(manifests)
        experiments = {h: manifests[root]['experiments'][h] for h, root in owners.items()}

        def label(h: str) -> str:
            name = (experiments.get(h) or {}).get('experiment_name') or ''
            # The full hash: its first 8 characters are only the HP segment,
            # which runs differing in model or data share.
            return f"'{name}' ({h})" if name else h

        for h in wanted:
            if h not in experiments:
                return refuse(f"Run {h} is not recorded under {self.given_root_log_dir}.")
            if experiments[h].get('merged_into'):
                return refuse(f"Run {label(h)} was already merged into {label(experiments[h]['merged_into'])}.")

        signal_logger = self._history_logger()
        if signal_logger is None:
            return refuse("No signal history is loaded, so there is nothing to merge.")

        segments = {h: signal_logger.run_segments(h) for h in wanted}
        for h in wanted:
            if not segments[h]:
                return refuse(f"Run {label(h)} has no logged step to place on a curve.")
        signal_segments = {h: signal_logger.run_signal_segments(h) for h in wanted}
        for i, a in enumerate(wanted):
            for b in wanted[i + 1:]:
                overlap = self._first_overlap(signal_segments[a], signal_segments[b])
                if overlap:
                    signal, lo, hi = overlap
                    where = f"step {lo}" if lo == hi else f"steps {lo} to {hi}"
                    return refuse(f"Runs {label(a)} and {label(b)} overlap (both logged '{signal}' "
                                  f"at {where}); only runs that share no training step can be merged.")

        def last_step(h: str) -> int:
            return max(hi for _, _, hi in segments[h])

        keeper = max(wanted, key=last_step)
        absorbed = sorted((h for h in wanted if h != keeper), key=last_step)
        if self.current_exp_hash in absorbed:
            return refuse(f"Run {label(self.current_exp_hash)} is the loaded run and would keep logging under "
                          f"its own hash. Load {label(keeper)} first, then merge.")

        notes = {}
        for a in absorbed:
            end = last_step(a)
            # The run picking up where this one stops: the earliest piece of any
            # other merged run that goes on past its end. At a boundary the two
            # can share a step through different signals (see _first_overlap),
            # so it may start ON `end`, not after it.
            nxt, start = min(((h, lo) for h in wanted if h != a for _, lo, hi in segments[h] if hi > end),
                             key=lambda item: item[1])
            gap = max(0, start - end - 1)
            notes[a] = (f"Merged: run {label(a)} continues as {label(nxt)} at step {start}"
                        + (f", after a gap of {gap} step{'' if gap == 1 else 's'}" if gap > 0 else "") + ".")

        def own_range(h: str) -> tuple:
            own = [(lo, hi) for seg, lo, hi in segments[h] if seg == h]
            pool = own or [(lo, hi) for _, lo, hi in segments[h]]
            return min(lo for lo, _ in pool), max(hi for _, hi in pool)

        def take_notes_off():
            for a, note in notes.items():
                signal_logger.remove_point_note_text(a, note)

        # On every training curve; the machine's resource plots are left alone.
        for a in absorbed:
            signal_logger.add_run_end_note(a, notes[a], skip_prefixes=self.SYSTEM_SIGNAL_PREFIXES)
        try:
            moved = signal_logger.merge_run_histories(keeper, absorbed)
        except Exception as e:
            take_notes_off()
            logger.error(f"Run merge failed while moving history: {e}")
            return {'success': False, 'message': f"Merge failed: {e}"}

        now = datetime.now().isoformat()
        keeper_info = experiments[keeper]
        members = list(keeper_info.get('merged_from') or [])
        for a in absorbed:
            absorbed_info = experiments[a]
            # An absorbed run that was itself a merge hands its members over, so
            # a split always gives back the original runs.
            members += list(absorbed_info.pop('merged_from', None) or [])
            absorbed_info.pop('merge_own_first_step', None)
            first, last = own_range(a)
            members.append({
                'hash': a,
                'experiment_name': absorbed_info.get('experiment_name') or '',
                'first_step': int(first),
                'last_step': int(last),
                'merge_note': notes[a],
                'merged_at': now,
            })
        members.sort(key=lambda m: m.get('first_step', 0))
        keeper_info['merged_from'] = members
        keeper_info.setdefault('merge_own_first_step', int(own_range(keeper)[0]))
        keeper_info['merged_at'] = now
        for m in members:
            if m['hash'] in experiments:
                experiments[m['hash']]['merged_into'] = keeper
        changed = self._describe_in_every_root(
            manifests, keeper, *(m['hash'] for m in members if m['hash'] in owners))
        # In another folder, a member stays the latest run of its own.
        for root in changed:
            if (keeper in manifests[root]['experiments']
                    and manifests[root].get('latest_hash') in {m['hash'] for m in members}):
                manifests[root]['latest_hash'] = keeper

        try:
            self._write_manifests({root: manifests[root] for root in changed})
        except Exception as e:
            # Put the history back so the manifest and the curves agree.
            signal_logger.split_run_histories(keeper, absorbed)
            take_notes_off()
            logger.error(f"Run merge failed while saving the manifest: {e}")
            return {'success': False, 'message': f"Merge failed: {e}"}

        gaps = self.merge_gaps(self.run_merge_segments(keeper, keeper_info))
        logger.info(f"Merged runs {absorbed} into {keeper} ({moved.get('rows', 0)} history rows)")
        return {
            'success': True,
            'message': f"Merged {', '.join(label(a) for a in absorbed)} into {label(keeper)}.",
            'merged_hash': keeper,
            'absorbed_hashes': absorbed,
            'gaps': gaps,
            'notes': notes,
            'note': notes[absorbed[0]],
        }

    def split_run(self, exp_hash: str) -> Dict[str, Any]:
        """Undo every merge into run *exp_hash*: its members become runs again.

        Each member's history rows return to its own hash, the merge notes come
        off their curves, and the members reappear in the runs list. Returns
        ``{"success", "message"}`` plus ``restored_hashes`` on success.
        """
        def refuse(message: str) -> Dict[str, Any]:
            logger.warning(f"Run split refused: {message}")
            return {'success': False, 'message': message}

        if self.read_only:
            return refuse("This is a read-only viewer: runs can't be split here.")
        exp_hash = str(exp_hash or '').strip()
        manifests = self._load_manifests()
        owners = self._run_owners(manifests)
        info = manifests[owners[exp_hash]]['experiments'][exp_hash] if exp_hash in owners else None
        if not info:
            return refuse(f"Run {exp_hash} is not recorded under {self.given_root_log_dir}.")
        if info.get('merged_into'):
            return refuse(f"Run {exp_hash} is part of merged run {info['merged_into']}; split that one.")
        members = info.get('merged_from') or []
        if not members:
            return refuse(f"Run {exp_hash} is not a merged run.")
        elsewhere = sorted({m['root'] for m in members if m.get('root') and m.get('hash') not in owners})
        if elsewhere:
            return refuse(f"Run {exp_hash} is merged with runs of {', '.join(elsewhere)}, which is not open here: "
                          "open the folder holding both to split it.")

        signal_logger = self._history_logger()
        if signal_logger is None:
            return refuse("No signal history is loaded, so the merged curves can't be split.")

        member_hashes = [m['hash'] for m in members if m.get('hash')]
        try:
            moved = signal_logger.split_run_histories(exp_hash, member_hashes)
        except Exception as e:
            logger.error(f"Run split failed while moving history: {e}")
            return {'success': False, 'message': f"Split failed: {e}"}
        for m in members:
            signal_logger.remove_point_note_text(m.get('hash'), m.get('merge_note'))

        for m in members:
            root = owners.setdefault(m['hash'], owners[exp_hash])
            experiments = manifests[root]['experiments']
            entry = experiments.get(m['hash'])
            if entry is None:  # manifest entry lost since the merge: rebuild a minimal one
                entry = experiments[m['hash']] = {
                    'experiment_name': m.get('experiment_name') or '',
                    'notes': '',
                    'created': m.get('merged_at') or datetime.now().isoformat(),
                    'last_used': m.get('merged_at') or datetime.now().isoformat(),
                    'latest_weight_checkpoint': None,
                    'latest_weight_step': None,
                }
            entry.pop('merged_into', None)
        for key in ('merged_from', 'merge_own_first_step', 'merged_at'):
            info.pop(key, None)
        changed = self._describe_in_every_root(manifests, exp_hash, *member_hashes)
        self._write_manifests({root: manifests[root] for root in changed})

        logger.info(f"Split run {exp_hash} back into {member_hashes} ({moved.get('rows', 0)} history rows)")
        return {
            'success': True,
            'message': f"Split {info.get('experiment_name') or exp_hash} back into {len(member_hashes) + 1} runs.",
            'restored_hashes': member_hashes,
        }

    def get_hashes_by_component(self, hp_hash: Optional[str] = None,
                                model_hash: Optional[str] = None,
                                data_hash: Optional[str] = None) -> List[str]:
        """Find hashes matching component hash(es)."""
        manifest = self._load_manifest()
        experiments = manifest.get('experiments', {})
        matching = []
        for exp_hash, info in experiments.items():
            if hp_hash and info.get('hp_hash') != hp_hash:
                continue
            if model_hash and info.get('model_hash') != model_hash:
                continue
            if data_hash and info.get('data_hash') != data_hash:
                continue
            matching.append(exp_hash)
        return matching

    def get_checkpoint_info(self, exp_hash: Optional[str] = None) -> Dict[str, Any]:
        """Get information about checkpoints for an experiment.

        Args:
            exp_hash: Specific experiment hash (uses current if None)

        Returns:
            dict: Information about checkpoints, configs, data backups
        """
        target_hash = exp_hash or self.current_exp_hash

        if target_hash is None:
            return {}

        exp_dir = self.checkpoints_dir / target_hash

        if not exp_dir.exists():
            return {}

        info = {
            'exp_hash': target_hash,
            'model_checkpoints': [],
            'architecture_saved': False,
            'configs': [],
            'data_backups': []
        }

        model_dir = exp_dir / "model"
        if model_dir.exists():
            info['model_checkpoints'] = [
                f.name for f in sorted(model_dir.glob(f"{target_hash}_step_*.pt"))
            ]

        # Configs
        hp_dir = exp_dir / "hp"
        if hp_dir.exists():
            info['configs'] = [f.name for f in hp_dir.glob("*.yaml")]

        # Data backups
        data_dir = exp_dir / "data"
        if data_dir.exists():
            info['data_backups'] = [f.name for f in data_dir.glob("*.h5")]

        return info

    def update_experiment_hash(
        self,
        model_snapshot: Optional[th.nn.Module] = None,
        hp_snapshot: Optional[Dict[str, Any]] = None,
        dfm_snapshot: Optional[Dict[str, Any]] = None,
        force: bool = False,
        first_time: bool = False,
        dump_immediately: bool = False
    ) -> tuple[str, bool, Set[str]]:
        """Update experiment hash and track changes (pending or immediate).

        Changes can be:
        1. Pending: Tracked but not dumped until training resumes or manual dump
        2. Immediate: Dumped right away if dump_immediately=True

        Args:
            model_snapshot: PyTorch model
            hp_snapshot: Dictionary of hyperparameters
            dfm_snapshot: Dictionary with 'uids', 'discarded', 'tags'
            force: Force hash regeneration even if nothing changed
            dump_immediately: If True, dump changes immediately. If False, mark as pending.

        Returns:
            tuple: (exp_hash: str, is_new: bool, changed_components: Set[str])
        """
        # A viewer shows existing experiments: what it registers (its own
        # hyperparameters, its data view) is never a new experiment.
        if self.read_only:
            return self.current_exp_hash, False, set()

        # Init first time saving the init state when first resumes
        if first_time and self.first_time and not force:
            logger.info("First time initialization; skipping hash update.")
            self.first_time = False
            force = True
            dump_immediately = True

        # Get ledgered components
        hp_snapshot = self.get_HP_snapshot() if hp_snapshot is None else hp_snapshot
        data_snapshot = self.get_dataframe_snapshot() if dfm_snapshot is None else dfm_snapshot
        model_snapshot = self.get_model_snapshot() if model_snapshot is None else model_snapshot

        # Restored at the current run's last step: the model is still that
        # run's own as long as it hashes as it did then, so it keeps the run's
        # model hash (-1: "keep the previous one") and resuming continues it.
        continuing = self._continues_run(model_snapshot)

        # Check what changed
        has_changed, changed_components = self.hash_generator.has_changed(
            model=None if continuing else model_snapshot,
            config=hp_snapshot,
            data_state=data_snapshot,
            model_init_step=self._model_init_step,
            force=force,
            _last_time_loaded=self._last_time_loaded
        )

        # The current run (a restored one) has a model or data this session does
        # not wrap: what is trained from here on is not that run.
        for component, snapshot in (('model', model_snapshot), ('data', data_snapshot)):
            if (snapshot is None and not self._session_wraps(component)
                    and not segment_is_unwrapped(component, self.hash_generator.get_hash(component))):
                has_changed = True
                changed_components.add(component)

        if not has_changed and not force:
            return self.current_exp_hash, False, set()

        # Generate new hash with all components
        new_hash = self.hash_generator.generate_hash(
            model=-1 if continuing else model_snapshot,
            config=hp_snapshot,
            data_state=data_snapshot,
            model_init_step=self._model_init_step,
            _last_time_loaded=self._last_time_loaded
        )

        is_new = (new_hash != self.current_exp_hash) or (force or dump_immediately)

        if is_new:
            if self.current_exp_hash is not None:
                logger.info(f"New experiment hash: {new_hash[:8]}-{new_hash[8:-8]}-{new_hash[-8:]} (previous: {self.current_exp_hash[:8]}-{self.current_exp_hash[8:-8]}-{self.current_exp_hash[-8:]})")
            else:
                logger.info(f"Initial experiment hash set: {new_hash[:8]}-{new_hash[8:-8]}-{new_hash[-8:]}")
            logger.info(f"Changed components: {changed_components}")

            # Update hash
            old_hash = self.current_exp_hash
            # Leaving that run: keep its final weights (see _save_run_end).
            if old_hash and old_hash != new_hash:
                self._save_run_end(old_hash)
                self._edited_away_run = None
                self._write_edit_notes(old_hash, new_hash)
            self.current_exp_hash = new_hash
            self.previous_exp_hash = old_hash
            if old_hash and old_hash != new_hash:
                # Once new points go to the new hash (the resource monitor logs on a timer)
                self._adopt_early_history(old_hash, new_hash)
            # A setting changed while continuing a restored run: the new run
            # carries on the same model, under the model hash it just took.
            if continuing and self._continued_run:
                self._continued_run = (new_hash, self._continued_run[1])
            self.hash_by_module[0] = self.hash_generator.get_component_hashes().get('hp', None)
            self.hash_by_module[1] = self.hash_generator.get_component_hashes().get('model', None)
            self.hash_by_module[2] = self.hash_generator.get_component_hashes().get('data', None)

            if dump_immediately:
                # Dump changes immediately
                self._save_changes(
                    model=model_snapshot,
                    config=hp_snapshot,
                    changed_components=changed_components
                )
                self._has_pending_changes = False
                self._pending_components = set()

                # Sync RNG and data state from just-dumped checkpoint
                try:
                    # Restore RNG state
                    rng_state = capture_rng_state()
                    restore_rng_state(rng_state)

                    # Reset dataloader iterators to sync with new state
                    for loader_name in get_dataloaders():
                        loader = get_dataloader(loader_name)
                        if hasattr(loader, 'reset_iterator') and callable(loader.reset_iterator):
                            loader.reset_iterator()
                            logger.debug(f"Reset iterator for dataloader: {loader_name}")
                except Exception as e:
                    logger.warning(f"Failed to sync RNG/data state after dump: {e}")
            else:
                # Mark as pending
                self._pending_model = model_snapshot
                self._pending_config = hp_snapshot
                self._pending_data_state = data_snapshot
                self._has_pending_changes = True
                # Added to what is already pending: a discard waiting to be saved
                # must not be dropped because a setting changes after it.
                self._pending_components = self._pending_components | changed_components
                logger.info(f"Changes pending (not dumped yet): {changed_components}")

            # Save manager state
            self._save_manager_state()

        return new_hash, is_new, changed_components

    def list_experiment_hashes(self) -> List[str]:
        """List all experiment hashes with checkpoints.

        Returns:
            list: List of experiment hash strings
        """
        if not self.checkpoints_dir.exists():
            return []

        hashes = [d.name for d in self.checkpoints_dir.iterdir() if d.is_dir()]
        return sorted(hashes)

    def has_pending_changes(self) -> tuple[bool, Set[str]]:
        """Check if there are pending changes.

        Returns:
            tuple: (has_pending: bool, pending_components: Set[str])
        """
        return self._has_pending_changes, self._pending_components.copy()

    def get_logger_length(self) -> int:
        """Get the number of log records in the logger."""
        logger = ledgers.get_logger()
        return len(logger)

    # ================
    # SAVING FUNCTIONS
    # ================
    @_writes()
    def _save_architecture_reference_if_needed(self):
        """Save architecture reference file if architecture doesn't exist in current hash.

        This handles the case where weights are saved to a new hash (due to HP or data changes)
        but the model architecture hasn't changed. Instead of duplicating the architecture file,
        we save a JSON reference pointing to the hash that contains the actual architecture.
        """
        if self.current_exp_hash is None:
            return

        model_dir = self.models_dir / self.current_exp_hash[8:-8]
        arch_file = model_dir / f"{self.current_exp_hash[8:-8]}_architecture.pkl"
        arch_ref_file = model_dir / f"{self.current_exp_hash[8:-8]}_architecture_ref.json"

        # If architecture file already exists here, no need for reference
        if arch_file.exists():
            return

        # If reference file already exists, no need to create it again
        if arch_ref_file.exists():
            return

        # Find the most recent hash with the same model hash that has the architecture
        try:
            component_hashes = self.hash_generator.get_component_hashes()
            current_model_hash = component_hashes.get('model')

            if not current_model_hash:
                return

            # Get all hashes with the same model hash
            matching_hashes = self.get_hashes_by_component(model_hash=current_model_hash)

            # Find the most recent one that has the architecture file
            for hash_candidate in sorted(matching_hashes, reverse=True):
                arch_candidate = self.models_dir / hash_candidate / f"{hash_candidate}_architecture.pkl"
                if arch_candidate.exists():
                    # Save reference to this hash
                    ref_data = {
                        'architecture_hash': hash_candidate,
                        'current_hash': self.current_exp_hash,
                        'model_hash': current_model_hash,
                        'reason': 'Model architecture unchanged, reference points to hash where it is stored',
                        'created': datetime.now().isoformat()
                    }

                    os.makedirs(model_dir, exist_ok=True)
                    with open(arch_ref_file, 'w') as f:
                        json.dump(ref_data, f, indent=2)

                    logger.info(f"Saved architecture reference: {self.current_exp_hash[:16]} → {hash_candidate[:16]}")
                    return
        except Exception as e:
            logger.debug(f"Could not save architecture reference: {e}")

    @_writes()
    def _save_manager_state(self):
        """Save manager state (current hash, step counter, etc.)"""
        state_file = self.root_log_dir / ".checkpoint_manager_state.json"

        state = {
            'current_exp_hash': self.current_exp_hash,
            'previous_exp_hash': self.previous_exp_hash,
            'step_counter': self._step_counter,
            'model_init_step': self._model_init_step,
            'continued_run': list(self._continued_run) if self._continued_run else None,
            'last_updated': datetime.now().isoformat(),
            'component_hashes': self.hash_generator.get_component_hashes(),
        }

        try:
            with open(state_file, 'w') as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save manager state: {e}")

    @_writes()
    def _save_changes(
        self,
        model: Optional[th.nn.Module],
        config: Optional[Dict[str, Any]],
        changed_components: Set[str]
    ):
        """Internal method to dump changes to disk.

        Args:
            model: PyTorch model
            config: Hyperparameters config
            data_state: Data state dict
            changed_components: Set of changed components ('model', 'config', 'data')
        """

        # Get checkpoint manager hp
        manager_hp = config.get('checkpoint_manager', {}) if config else {}
        enable_checkpoints = manager_hp.get('enable_checkpoints', True)
        dump_model_architecture = manager_hp.get('dump_model_architecture', False) # Set to false by default
        dump_model_state = manager_hp.get('dump_model_state', True)
        dump_optimizer_state = manager_hp.get('dump_optimizer_state', True)
        dump_data_state = manager_hp.get('dump_data_state', True)
        dump_config_state = manager_hp.get('dump_config_state', True)

        # Do not save checkpoints if disabled
        if not enable_checkpoints:
            logger.info("Checkpoint dumping is disabled in config; skipping dump.")
            return

        # Create checkpoint subdirectories for this hash
        self._create_exp_hash_directories(
            self.current_exp_hash,
            create_data_dir='data' in changed_components and dump_data_state,
            create_hp_dir='config' in changed_components and dump_config_state,
            create_model_dir='model' in changed_components and (
                dump_model_architecture or
                dump_model_state or
                dump_optimizer_state
            )
        )

        # Track if we need to save weights
        should_save_weights = False
        weights_model = None

        if 'model' in changed_components and model is not None and dump_model_architecture:
            # logger.info("Dumping model architecture...")
            # self.save_model_architecture(model)
            should_save_weights = True
            weights_model = model

        if 'model' in changed_components and self._architecture_dump_requested:
            # A structural edit happened: this model hash is a new architecture.
            # Both sides of the edit are saved now, not at edit time.
            self._write_pending_previous_architecture()
            arch_model = model if model is not None else _unwrap_ledger_model()
            if arch_model is not None:
                try:
                    self.save_model_architecture(arch_model)
                    self._architecture_dump_requested = False
                except Exception as e:
                    logger.warning(f"Could not save the edited model architecture: {e}")

        if ('hp' in changed_components or 'config' in changed_components) and config is not None and dump_config_state:
            logger.info("Dumping hyperparameters config...")
            self.save_config(config)
            should_save_weights = True

        if 'data' in changed_components and dump_data_state:
            if self._session_wraps('data'):
                logger.info("Dumping data snapshot...")
                self.save_data_snapshot()
            should_save_weights = True

        # Save weights whenever any component changes to preserve complete state
        if should_save_weights and not self._session_wraps('model'):
            logger.info("No model wrapped: this run is saved without weights")
        elif should_save_weights and (dump_model_state or dump_optimizer_state):
            try:
                # Get model from ledger if not provided
                if weights_model is None:
                    try:
                        weights_model = get_model()
                        if hasattr(weights_model, 'get') and callable(weights_model.get):
                            weights_model = weights_model.get()
                    except Exception:
                        pass

                if weights_model is not None:
                    logger.info("Saving model weights checkpoint with component changes...")
                    self.save_model_checkpoint(
                        save_optimizer=dump_optimizer_state,
                        save_model_checkpoint=dump_model_state,
                        rotate=True,
                    )
                else:
                    logger.warning("Could not save weights: no model available")
            except Exception as e:
                logger.warning(f"Failed to save weights with component changes: {e}")

        # Durably checkpoint the on-disk signal-history DuckDB alongside the
        # rest of the state (cheap CHECKPOINT; replaces the old JSON snapshot).
        self.flush_logger_to_disk()

    @staticmethod
    def projection_sidecar_path(checkpoint_file) -> "Path":
        """Where a checkpoint's projection encoder lives.

        In a ``projection/`` SUBDIRECTORY, not beside the checkpoint. The
        weight-checkpoint scanner globs ``<hash>_step_*.pt`` over the model
        directory, and a sibling named ``<ckpt>.projection.pt`` matches that
        glob -- it was picked up as a weight checkpoint, its step failed to
        parse, and checkpoint selection returned None. A subdirectory cannot
        collide with that glob however the sidecar is named.
        """
        from pathlib import Path as _Path
        path = _Path(checkpoint_file)
        return path.parent / "projection" / (path.stem + ".pt")

    @_writes()
    def _save_projection_sidecar(self, checkpoint_file) -> None:
        """Write the live projection encoder next to *checkpoint_file*.

        Best-effort and silent on failure: a checkpoint that saved the model is
        a successful checkpoint whether or not a projection happened to exist.
        """
        try:
            from weightslab.projection import encoder_state, get_tracker, save_projection
            tracker = get_tracker()
            state = encoder_state(tracker)
            if state is None:
                return
            import torch as _th
            target = self.projection_sidecar_path(checkpoint_file)
            target.parent.mkdir(parents=True, exist_ok=True)
            _th.save(state, target)
            # Also refresh the run-level copy, which is what a plain restart
            # (no explicit checkpoint restore) picks up.
            save_projection(tracker)
        except Exception as exc:
            logger.debug(f"Could not save projection sidecar: {exc}")

    def _load_projection_sidecar(self, checkpoint_file) -> bool:
        """Bring the projection encoder to the moment *checkpoint_file* was taken.

        Delegates to :func:`weightslab.projection.restore_from_checkpoint`,
        which also covers the start-up order (weights restored before the
        projection is attached) and resets the layout when the checkpoint
        predates the first fit. True when an encoder was, or will be, restored.
        """
        try:
            from weightslab.projection import restore_from_checkpoint
            return restore_from_checkpoint(self.projection_sidecar_path(checkpoint_file))
        except Exception as exc:
            logger.debug(f"Could not load projection sidecar: {exc}")
            return False

    @_writes()
    def _save_custom_projections_sidecar(self, checkpoint_file) -> None:
        """Write the user's own projections (t-SNE, PCA, ...) beside the weights.

        They are plain per-sample columns, not part of the model, so without
        this a restore would leave them describing a model state that no longer
        exists. Best-effort and silent on failure, like the encoder sidecar.
        """
        try:
            from weightslab.projection import snapshots
            dfm = ledgers.get_dataframe()
            snapshots.save_sidecar(checkpoint_file, dfm.get_df_view())
        except Exception as exc:
            logger.debug(f"Could not save custom projection sidecar: {exc}")

    def _restore_custom_projections(self, checkpoint_file) -> None:
        """Make the run's custom projections the ones saved with *checkpoint_file*.

        Those computed later are cleared and leave the picker. A checkpoint with
        no sidecar (written before this existed) changes nothing.
        """
        if checkpoint_file is None:
            return
        try:
            from weightslab.projection import snapshots
            saved = snapshots.load_sidecar(checkpoint_file)
            if saved is None:
                return
            dfm = ledgers.get_dataframe()
            snapshots.apply(saved, dfm.get_df_view())
        except Exception as exc:
            logger.debug(f"Could not restore custom projections: {exc}")

    @staticmethod
    def _reattach_projection(model) -> None:
        """Re-hook the live projection on a model object that replaced the old one."""
        try:
            from weightslab.projection import reattach_projection
            reattach_projection(model)
        except Exception as exc:
            logger.debug(f"Could not re-attach projection: {exc}")

    @staticmethod
    def _rebind_optimizer(model) -> None:
        """Point the registered optimizer(s) at a model object that replaced the old one."""
        update = getattr(model, 'update_optimizer', None)
        if not callable(update):
            return
        try:
            update()
        except Exception as exc:
            logger.warning(f"Could not rebind the optimizer to the restored model: {exc}")

    @_writes()
    def save_model_checkpoint(
        self,
        model: Optional[th.nn.Module] = None,
        save_optimizer: bool = True,
        save_model_checkpoint: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
        force_dump_pending: bool = False,
        update_manifest: bool = True,
        step: Optional[int] = None,
        rotate: bool = False,
    ) -> Optional[Path]:
        """Save model weights checkpoint.

        This saves only the model weights (state_dict) for fast checkpointing
        during training. The architecture is saved separately when the hash changes.

        Args:
            model: PyTorch model (or get from ledger if None)
            save_optimizer: Whether to also save optimizer state
            metadata: Additional metadata to save
            force_dump_pending: If True, dump any pending changes before saving checkpoint
            rotate: True for the trainer's own periodic dumps, which the
                ``checkpoint_manager.keep_best`` policy may delete later. A save
                on purpose (the default) is never rotated.

        Returns:
            Path: Path to saved checkpoint file, or None if failed
        """
        if self.current_exp_hash is None:
            logger.warning("No experiment hash set. Call update_experiment_hash first.")
            return None

        # Dump pending changes if requested
        if force_dump_pending and self._has_pending_changes:
            logger.info("Force dumping pending changes before checkpoint...")
            self.save_pending_changes(force=True)

        # Get model from ledger if not provided
        if model is None:
            model = get_model()

        if model == None:  # noqa: E711 -- also an empty ledger Proxy: no model was wrapped
            logger.error("No model available to checkpoint")
            return None

        # The current run has no model but this session does (a run restored from
        # a script that wrapped none, or a hash taken before the model was
        # wrapped): these weights are not that run's, they start their own.
        if self._live_model_is_not_of(self.current_exp_hash):
            self.update_experiment_hash()
            if not self._live_model_is_not_of(self.current_exp_hash):
                self.save_pending_changes()

        # Determine step
        self._step_counter = model.get_age() if step is None else step

        # Prepare checkpoint data
        checkpoint = {
            'step': self._step_counter,
            'model_state_dict': model.state_dict(),
            'timestamp': datetime.now().isoformat(),
            'exp_hash': self.current_exp_hash,
            'rng_state': capture_rng_state(), # Capture RNG state for reproducible training
        }
        model_spec = _describe_model(model)
        if model_spec is not None:
            checkpoint['model_spec'] = model_spec

        # Capture dataloader iteration state(s) for reproducible resume (support multiple loaders)
        try:
            loader_states = {}
            for loader_name in get_dataloaders():
                dataloader = get_dataloader(loader_name)
                if dataloader is not None and hasattr(dataloader, 'capture_iteration_state'):
                    loader_states[loader_name] = dataloader.capture_iteration_state()
            if loader_states:
                checkpoint['dataloader_iteration_state'] = loader_states
                logger.debug(f"Captured dataloader iteration states: {loader_states}")
        except Exception as e:
            logger.debug(f"Could not capture dataloader iteration state: {e}")

        # Add optimizer state if requested
        if save_optimizer:
            try:
                optimizer = get_optimizer()
                if hasattr(optimizer, 'get') and callable(optimizer.get):
                    optimizer = optimizer.get()
                if optimizer is not None:
                    checkpoint['optimizer_state_dict'] = optimizer.state_dict()
            except Exception as e:
                logger.warning(f"Could not save optimizer state: {e}")

        # Save checkpoint only if enabled in config to avoid unnecessary disk usage when only architecture/config changes
        if not save_model_checkpoint:
            return None

        # Add metadata
        if metadata:
            checkpoint['metadata'] = metadata

        # Save checkpoint
        model_dir = self.models_dir / self.current_exp_hash[8:-8]
        os.makedirs(model_dir, exist_ok=True)
        # Use full exp_hash in filename for clarity and uniqueness
        checkpoint_file = model_dir / f"{self.current_exp_hash}_step_{self._step_counter:06d}.pt"

        try:
            th.save(checkpoint, checkpoint_file)
            logger.info(f"Saved model checkpoint: {checkpoint_file.name}")

            # The projection encoder rides ALONGSIDE the checkpoint, in a
            # sibling file -- never inside it, so a weights file stays a
            # weights file. Pairing them per checkpoint is what makes a restore
            # coherent: rolling the model back to step 1000 while the encoder
            # is still the step-5000 one would place old features through a
            # newer map and silently draw a layout that never existed.
            self._save_projection_sidecar(checkpoint_file)
            self._save_custom_projections_sidecar(checkpoint_file)

            # Update manifest with latest weight checkpoint for this experiment
            if update_manifest:
                self._update_manifest_weight_checkpoint(self.current_exp_hash, checkpoint_file.name,
                                                        self._step_counter, rotate=rotate)

            # If model architecture doesn't exist in this hash directory, save a reference to where it is
            if self.config.get('checkpoint_manager', {}).get('dump_model_architecture', False):
                self._save_architecture_reference_if_needed() # TODO (GP): Disable for now because it adds complexity for big models, and we want to ensure architecture is always saved with weights for simplicity

            # Every save is a moment to re-rank: scores for earlier dumps arrive
            # after them (an evaluation lands after the dump of its step).
            try:
                self._apply_keep_best(self.current_exp_hash)
            except Exception as e:
                logger.warning(f"keep_best rotation failed, nothing deleted this time: {e}")
            return checkpoint_file
        except Exception as e:
            logger.error(f"Failed to save model checkpoint: {e}")
            return None

    @_writes()
    def request_architecture_dump(self) -> None:
        """Dump the architecture at the next model change (see _save_changes)."""
        self._architecture_dump_requested = True

    def note_weight_edit(self, model) -> None:
        """Call BEFORE an edit that keeps the architecture but changes the
        model (freeze / unfreeze, perturb, reset): the run being left is saved
        where it stops, as for a structural edit, and record_model_edit makes
        the run after the edit a new one."""
        self.note_structural_edit(model)

    def record_model_edit(self, description: str, structural: bool = False) -> None:
        """Call AFTER a model edit succeeded, with what it did.

        It is listed in the note of the run the edits start (and on the last
        point of the run they leave). An edit that keeps the architecture also
        bumps the model revision: the model hash changes, so resuming starts a
        new run, as add / prune already do through the architecture.
        """
        description = str(description or "").strip()
        if description:
            self._pending_edit_notes.append(description)
        if not structural:
            self._edit_revision += 1
            self.hash_generator.model_revision = f"edit{self._edit_revision}"
        self._architecture_dump_requested = True

    def _edit_note(self) -> str:
        if not self._pending_edit_notes:
            return ""
        step = None
        try:
            model = get_model()
            step = int(model.get_age()) if model is not None and hasattr(model, 'get_age') else None
        except Exception:
            pass
        where = f" at step {step}" if step is not None else ""
        return f"Model edits{where}: " + "; ".join(self._pending_edit_notes)

    def _write_edit_notes(self, old_hash: str, new_hash: str) -> None:
        """The run *new_hash* starts after model edits: note them on it, and
        on the last training point of every curve of *old_hash*."""
        note = self._edit_note()
        self._pending_edit_notes = []
        if not note:
            return
        self._new_run_note = (new_hash, note)
        signal_logger = self._history_logger()
        if signal_logger is not None and hasattr(signal_logger, 'add_run_end_note'):
            try:
                signal_logger.add_run_end_note(
                    old_hash, f"{note} (new run {new_hash[:8]}-{new_hash[8:-8]}-{new_hash[-8:]})",
                    skip_prefixes=self.SYSTEM_SIGNAL_PREFIXES)
            except Exception as e:
                logger.debug(f"Could not note the edits on {old_hash}: {e}")
        # The run may already be in the manifest (a run edited back to an
        # earlier state): note it now rather than at its creation.
        try:
            manifest = self._load_manifest()
            if new_hash in (manifest.get('experiments') or {}):
                info = manifest['experiments'][new_hash]
                old = info.get('notes') or ''
                info['notes'] = f"{old}\n{note}" if old else note
                self._new_run_note = None
                self._write_manifest(manifest)
        except Exception as e:
            logger.debug(f"Could not note the edits on {new_hash}: {e}")

    def _take_new_run_note(self, exp_hash: str) -> str:
        pending = self._new_run_note
        if pending and pending[0] == exp_hash:
            self._new_run_note = None
            return pending[1]
        return ''

    def note_structural_edit(self, model) -> None:
        """Call BEFORE a structural edit (add / prune neurons).

        Saves the current run's weights where it stops (the first edit only),
        while the model still is that run's. Both architectures -- the one
        being edited away and the edited one -- are saved when the changes are
        persisted, i.e. when training resumes (see _save_changes): edits tried
        without training on never reach the disk. Until then the pre-edit architecture is kept
        in memory, so its checkpoints can still be restored (load_checkpoint
        falls back to it). Only the first edit since the last save matters:
        later ones edit a model no checkpoint has.
        """
        self._architecture_dump_requested = True
        if self.current_exp_hash is None:
            return
        if self._edited_away_run is None:
            # The run's weights where it stops, while the model still is that
            # run's: after the edit they no longer exist anywhere. Pausing
            # saves nothing, so without this the run would end at its last
            # periodic dump -- or, worse, at the edited weights (see
            # _save_run_end), which fit none of its architectures.
            self._save_run_end(self.current_exp_hash)
            self._edited_away_run = self.current_exp_hash
        if self._pending_previous_architecture is not None:
            return
        model_hash = self.current_exp_hash[8:-8]
        if self._architecture_file(model_hash).exists() or _describe_model(model) is not None:
            return
        try:
            self._pending_previous_architecture = (model_hash, self._serialize_architecture(model))
        except Exception as e:
            logger.warning(f"Could not keep the architecture before the edit: {e}")

    def _architecture_file(self, model_hash: str) -> Path:
        return self.models_dir / model_hash / f"{model_hash}_architecture.pkl"

    @staticmethod
    def _serialize_architecture(model) -> bytes:
        """The model as an architecture file holds it (dill, lock links removed)."""
        if isinstance(model, ledgers.Proxy):   # the ledger handle, not the model
            model = object.__getattribute__(model, '_obj')
        guards = {}
        for name in ('guard_training_context', 'guard_testing_context'):
            if name in getattr(model, '__dict__', {}):
                guards[name] = model.__dict__.pop(name)
        try:
            return dill.dumps(model) if dill is not None else pickle.dumps(model)
        finally:
            model.__dict__.update(guards)

    @_writes()
    def _write_pending_previous_architecture(self) -> None:
        """Persist the pre-edit architecture kept by note_structural_edit."""
        pending = self._pending_previous_architecture
        self._pending_previous_architecture = None
        if pending is None:
            return
        model_hash, blob = pending
        arch_file = self._architecture_file(model_hash)
        if arch_file.exists():
            return
        try:
            os.makedirs(arch_file.parent, exist_ok=True)
            tmp = arch_file.with_name(arch_file.name + '.tmp')
            with open(tmp, 'wb') as f:
                f.write(blob)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, arch_file)
            logger.info(f"Saved model architecture (before the edit): {arch_file.name}")
        except Exception as e:
            logger.warning(f"Could not save the architecture before the edit: {e}")

    @_writes()
    def save_model_architecture(
        self,
        model: th.nn.Module,
    ) -> Optional[Path]:
        """Save full model architecture (structure + code).

        This is saved once per experiment hash when the architecture changes.
        Uses dill for serialization to handle custom modules.

        Args:
            model: PyTorch model

        Returns:
            Path: Path to saved architecture file, or None if failed
        """
        if self.current_exp_hash is None:
            logger.warning("No experiment hash set. Call update_experiment_hash first.")
            return None

        model_dir = self.models_dir / self.current_exp_hash[8:-8]
        os.makedirs(model_dir, exist_ok=True)
        arch_file = model_dir / f"{self.current_exp_hash[8:-8]}_architecture.pkl"

        # Don't overwrite if already exists
        if arch_file.exists():
            logger.debug(f"Architecture already saved for {self.current_exp_hash[8:-8]}")
            return arch_file

        # Its weights checkpoints already say how to rebuild it.
        if _describe_model(model) is not None:
            return None

        # Remove links to lock objects in the model
        if hasattr(model, 'guard_training_context'):
            del model.guard_training_context
        if hasattr(model, 'guard_testing_context'):
            del model.guard_testing_context

        # Save
        tmp_arch_file = arch_file.with_name(arch_file.name + '.tmp')
        try:

            # Try dill first (better for custom classes)
            if dill is not None:
                with open(tmp_arch_file, 'wb') as f:
                    dill.dump(model, f)
                    f.flush()
                    os.fsync(f.fileno())
            else:
                with open(tmp_arch_file, 'wb') as f:
                    pickle.dump(model, f)
                    f.flush()
                    os.fsync(f.fileno())

            os.replace(tmp_arch_file, arch_file)
            logger.info(f"Saved model architecture: {arch_file.name}")

            # Also save a text representation
            arch_txt = model_dir / f"{self.current_exp_hash[8:-8]}_architecture.txt"
            with open(arch_txt, 'w') as f:
                f.write(str(model))

            return arch_file
        except Exception as e:
            import traceback
            # Not left half-written: it would be taken for this model's architecture.
            tmp_arch_file.unlink(missing_ok=True)
            logger.error(f"Failed to save model architecture: {e}")
            logger.debug(f"Full traceback:\n{traceback.format_exc()}")
            return None

    @_writes()
    def save_config(
        self,
        config: Dict[str, Any],
        config_name: str = "config"
    ) -> Optional[Path]:
        """Save hyperparameter configuration."""
        if self.current_exp_hash is None:
            logger.warning("No experiment hash set. Call update_experiment_hash first.")
            return None

        hp_hash_dir = self.hp_dir / self.current_exp_hash[:8]
        os.makedirs(hp_hash_dir, exist_ok=True)
        config_file = hp_hash_dir / f"{self.current_exp_hash[:8]}_{config_name}.yaml"

        try:
            config_with_meta = {
                'hyperparameters': config,
                'exp_hash': self.current_exp_hash[:8],
                'last_updated': datetime.now().isoformat()
            }

            with open(config_file, 'w') as f:
                yaml.dump(normalize_config(config_with_meta), f, default_flow_style=False)

            logger.info(f"Saved config: {config_file.name if hasattr(config_file, 'name') else config_file} with exp_hash prefix: {self.current_exp_hash[:8]}")
            return config_file
        except Exception as e:
            logger.error(f"Failed to save config: {e}")
            return None

    @_writes()
    def _write_snapshot_table(self, snapshot_df, data_hash_dir: Path, active_data_hash: str):
        """Write the snapshot sample table to a **Parquet sidecar** next to the
        metadata JSON — fast, compact and dtype-preserving, so 300k+ row states
        no longer pay the old ``to_dict(orient="records")`` + pretty-printed
        ``json.dump`` cost.

        Falls back to a streamed JSON sidecar when no parquet engine is
        installed (or a column can't be encoded), so a checkpoint never fails
        to save. Returns ``(sidecar_filename, format)``.
        """
        parquet_name = f"{active_data_hash}_data_snapshot.parquet"
        try:
            snapshot_df.to_parquet(data_hash_dir / parquet_name, index=False)
            return parquet_name, "parquet"
        except Exception as e:
            json_name = f"{active_data_hash}_data_snapshot.data.json"
            reason = (
                "no parquet engine installed — run `pip install pyarrow` for the fast path"
                if isinstance(e, ImportError)
                else f"parquet write failed ({type(e).__name__}: {e})"
            )
            logger.warning(
                f"save_data_snapshot: {reason}. Falling back to JSON sidecar {json_name}."
            )
            # orient="columns" ({column: {row_index: value}}) — same compact
            # layout as write_dataframe/write_history, smaller than "records".
            snapshot_df.to_json(data_hash_dir / json_name, orient="columns", default_handler=str)
            return json_name, "json"

    def _read_snapshot_table(self, snapshot_data: Dict[str, Any], data_dir: Path):
        """Reconstruct the snapshot sample DataFrame from a data snapshot.

        Handles both the current sidecar format (``data_file`` + ``data_format``)
        and the legacy inline format (a ``data`` list embedded in the JSON), so
        checkpoints written before the parquet change still load.
        """
        # Shared with data.h5 recovery (weightslab.data.h5_recovery), which
        # rebuilds tags/discards from the newest snapshot.
        return read_snapshot_table(snapshot_data, data_dir)

    @_writes()
    def save_data_snapshot(self, force_new_state: bool = False) -> Optional[Path]:
        """Save a snapshot of data state (sample_id, tags, discarded) + RNG state.

        H5 files (data.h5 and arrays.h5) are saved in parent directory (shared).
        Only checkpoint-specific metadata is saved here: a small JSON file
        (exp_hash, timestamp, RNG + dataloader state) plus a **Parquet sidecar**
        holding the per-sample table, so large (300k+ row) states save/load
        fast. Legacy snapshots with the table inlined in the JSON still load.

        Args:
            force_new_state: When True, always creates a new data state even if the data
                content hasn't changed. This prevents overwriting an existing snapshot on
                manual/forced saves.
        """
        if self.current_exp_hash is None:
            logger.warning("No experiment hash set. Call update_experiment_hash first.")
            return None

        try:
            # Get dataframe manager
            dfm = ledgers.get_dataframe()
            if dfm == None:  # noqa: E711 -- also an empty ledger Proxy: no data was wrapped
                logger.info("No data wrapped: no data snapshot to save")
                return None

            # Trigger H5 flush to parent directory (shared)
            dfm.flush_if_needed_nonblocking(force=True)

            # Extract only sample_id, tags, discarded for this checkpoint
            df = dfm.get_df_view()
            if df.empty:
                return None

            if 'sample_id' not in df.columns:
                df = safe_reset_index(df)

            # Keep only checkpoint-specific columns
            available_cols = [
                col for col in df.columns if col in [
                    SampleStatsEx.SAMPLE_ID.value,
                    SampleStatsEx.INSTANCE_ID.value,
                    SampleStatsEx.DISCARDED.value
                ] or col.startswith(SampleStatsEx.TAG.value)
            ]

            # Get dataframe snapshot with only relevant columns for checkpoint metadata (sample_id, tags cols, discarded)
            snapshot_df = df[available_cols]

            # Capture current RNG states for reproducibility using tool function
            rng_state = capture_rng_state()

            # Determine the data hash to use for the directory / filename.
            # When force_new_state=True we derive a unique hash from the current hash
            # plus a high-resolution timestamp so successive force-dumps never collide.
            if force_new_state:
                data_snapshot = self.get_dataframe_snapshot()
                current_data_hash = self.hash_generator.get_component_hashes().get('data')
                self.hash_generator.generate_hash(
                    model=None,
                    config=None,
                    data_state=data_snapshot
                )
                forced_data_hash = self.hash_generator.get_hash(component='data')

                hp_hash = self.current_exp_hash[0:8]
                model_hash = self.current_exp_hash[8:16]
                new_combined_hash = f"{hp_hash}{model_hash}{forced_data_hash}"

                # Update manager's hash tracking
                self.previous_exp_hash = self.current_exp_hash
                self.current_exp_hash = new_combined_hash
                self.hash_by_module[2] = forced_data_hash
                self.hash_generator.restore_hashes(
                    component_hashes={
                        'hp': hp_hash,
                        'model': model_hash,
                        'data': forced_data_hash,
                        'combined': new_combined_hash,
                    }
                )

                active_data_hash = forced_data_hash
                active_exp_hash = new_combined_hash
                logger.info(
                    f"Force new data state: {current_data_hash} → {forced_data_hash} "
                    f"(combined hash: {new_combined_hash})"
                )
            else:
                active_data_hash = self.current_exp_hash[-8:]
                active_exp_hash = self.current_exp_hash

            # Save to hash-specific directory
            data_hash_dir = self.data_checkpoint_dir / active_data_hash
            os.makedirs(data_hash_dir, exist_ok=True)
            json_file = data_hash_dir / f"{active_data_hash}_data_snapshot.json"

            # Write the (potentially 300k+ row) sample table to a binary Parquet
            # sidecar instead of inlining it as pretty-printed JSON — the old
            # to_dict(orient="records") + json.dump(indent=2) was the slow part.
            # The metadata JSON below just references it.
            snapshot_df = safe_reset_index(snapshot_df)
            data_file, data_format = self._write_snapshot_table(
                snapshot_df, data_hash_dir, active_data_hash)

            # Metadata only — the big table lives in the sidecar (data_file).
            snapshot_data = {
                'exp_hash': active_exp_hash,
                'timestamp': datetime.now().isoformat(),
                'data_format': data_format,
                'data_file': data_file,
                'data_rows': int(len(snapshot_df)),
                'rng_state': rng_state
            }

            # Capture dataloader iteration state(s) for reproducible resume (support multiple loaders)
            try:
                loader_states = {}
                for loader_name in get_dataloaders():
                    dataloader = get_dataloader(loader_name)
                    if dataloader is not None and hasattr(dataloader, 'capture_iteration_state'):
                        loader_states[loader_name] = dataloader.capture_iteration_state()
                if loader_states:
                    snapshot_data['dataloader_iteration_state'] = loader_states
                    logger.debug(f"Captured dataloader iteration states: {loader_states}")
            except Exception as e:
                logger.debug(f"Could not capture dataloader iteration state: {e}")

            with open(json_file, 'w') as f:
                json.dump(snapshot_data, f, indent=2, default=str)

            logger.info(f"Saved data snapshot: {json_file.name} (+{data_file}, {len(snapshot_df)} rows) with RNG state")

            if force_new_state:
                self._update_manifest(active_exp_hash)
                self._save_manager_state()

            return json_file

        except Exception as e:
            if os.getenv("WEIGHTSLAB_DEBUG"):
                traceback.print_exc()
            logger.error(f"Failed to save data snapshot: {e}")
        return None

    @_writes(False)
    def save_pending_changes(self, force: bool = False) -> bool:
        """Dump any pending changes to disk.

        This is called when:
        - Training resumes after model/config/data changes
        - Manual checkpoint is requested with force=True

        Args:
            force: Force dump even if no pending changes

        Returns:
            bool: True if changes were dumped, False otherwise
        """
        if not self._has_pending_changes and not force:
            logger.debug("No pending changes to dump")
            return False

        if self.current_exp_hash is None:
            logger.warning("No experiment hash set. Cannot dump pending changes.")
            return False

        logger.info(f"Dumping pending changes: {self._pending_components}")

        self._save_changes(
            model=self._pending_model,
            config=self._pending_config,
            changed_components=self._pending_components
        )

        # Clear pending state
        self._pending_model = None
        self._pending_config = None
        self._pending_data_state = None
        self._has_pending_changes = False
        self._pending_components = set()

        self._save_manager_state()
        return True

    # =================
    # LOADING FUNCTIONS
    # =================
    def _load_architecture_with_retry(self, arch_file: Path, max_retries: int = 5, base_delay: float = 0.2):
        """Load a model architecture file with retry/backoff for transient file locks."""
        last_error: Optional[Exception] = None
        for attempt in range(1, max_retries + 1):
            try:
                if not arch_file.exists() or arch_file.stat().st_size == 0:
                    raise EOFError("Architecture file is empty or missing")

                with open(arch_file, 'rb') as f:
                    if dill is not None:
                        try:
                            return dill.load(f)
                        except Exception as e:
                            if 'cannot acquire lock' in str(e).lower():
                                pass
                            else:
                                raise

                # Retry with a fresh handle using dill ignore=True when lock was hit
                with open(arch_file, 'rb') as f:
                    if dill is not None:
                        return dill.load(f, ignore=True)
                    return pickle.load(f)
            except (PermissionError, OSError) as e:
                last_error = e
                msg = str(e).lower()
                if 'lock' not in msg and 'permission' not in msg:
                    break
                sleep_time = base_delay * (2 ** (attempt - 1))
                logger.warning(
                    f" [WARN] Architecture load locked (attempt {attempt}/{max_retries}). "
                    f"Retrying in {sleep_time:.2f}s..."
                )
                time.sleep(sleep_time)
            except Exception as e:
                last_error = e
                if isinstance(e, EOFError):
                    sleep_time = base_delay * (2 ** (attempt - 1))
                    logger.warning(
                        f" [WARN] Architecture load incomplete (attempt {attempt}/{max_retries}). "
                        f"Retrying in {sleep_time:.2f}s..."
                    )
                    time.sleep(sleep_time)
                    continue
                break
        if last_error:
            raise last_error

    def _load_all_logger_snapshots(self):
        """Load all logger snapshots found under loggers/ for visibility when starting."""
        if not self.loggers_dir.exists():
            return
        has_snapshot = (
            (self.loggers_dir / self.LOGGER_SNAPSHOT_MANIFEST_FILE).exists()
            or (self.loggers_dir / "loggers.json").exists()
            or any(self.loggers_dir.glob(f"{self.LOGGER_SNAPSHOT_CHUNK_PREFIX}*{self.LOGGER_SNAPSHOT_CHUNK_SUFFIX}"))
        )
        if has_snapshot:
            self.load_logger_snapshot()

    def _load_manifest(self) -> Dict[str, Any]:
        """Load manifest file."""
        if self.manifest_file.exists():
            try:
                with open(self.manifest_file, 'r') as f:
                    return yaml.safe_load(f) or {'experiments': {}, 'latest_hash': None}
            except Exception as e:
                logger.warning(f"Failed to load manifest: {e}")
        return {'experiments': {}, 'latest_hash': None}

    def _locate_experiment(self, exp_hash: str) -> Optional[tuple]:
        """Find the checkpoint root that owns *exp_hash*.

        Returns ``(checkpoints_dir, manifest)``: the effective root's when its
        manifest lists the hash (the usual, single-root case). In multi-root mode
        the other discovered roots only contribute curves to the logger, while
        their checkpoints stay in their own directories; when the hash belongs to
        one of them, return that root's checkpoints directory and manifest so the
        hash can still be restored. If several siblings list the same hash (e.g.
        copies of one run), the most recently updated one wins, consistent with
        :meth:`_resolve_effective_root_dir`. ``None`` if no discovered root has it.
        """
        manifest = self._load_manifest()
        if exp_hash in (manifest.get('experiments') or {}):
            return self.checkpoints_dir, manifest

        siblings = [d for d in self.discovered_root_dirs if d != self.root_log_dir]
        ranked = sorted(siblings, key=lambda d: (self._read_root_manifest_timestamp(d), str(d)), reverse=True)
        for root in ranked:
            try:
                with open(root / "checkpoints" / "manifest.yaml", 'r') as f:
                    sibling_manifest = yaml.safe_load(f) or {}
            except Exception as e:
                logger.debug(f"Skipping unreadable manifest under sibling root {root}: {e}")
                continue
            if exp_hash in (sibling_manifest.get('experiments') or {}):
                return root / "checkpoints", sibling_manifest
        return None

    @staticmethod
    def _find_data_store(root: Path) -> Optional[Path]:
        """The last per-sample state an experiment root holds: its live data store
        (``checkpoints/data/data.h5``), else the newest dataframe export written
        by ``weightslab.write_dataframe`` (``<root>/*_dataframe.parquet``) -- e.g.
        a run copied back from a training machine without its data store."""
        live = root / "checkpoints" / "data" / "data.h5"
        if live.is_file():
            return live
        exports = sorted(root.glob("*_dataframe.parquet"), key=lambda p: (p.stat().st_mtime, p.name))
        return exports[-1] if exports else None

    def _load_manager_state(self):
        """Load manager state if available"""
        state_file = self.root_log_dir / ".checkpoint_manager_state.json"

        # A viewer's current experiment is the most recent one recorded in the
        # most recently updated root's manifest.
        if not state_file.exists() or self.read_only:
            # handled above
            # No explicit state file; try to derive from manifest
            manifest = self._load_manifest()
            latest = manifest.get('latest_hash')
            if latest:
                self.current_exp_hash = latest
                exp_info = manifest.get('experiments', {}).get(latest, {})
                component_hashes = {
                    'hp': exp_info.get('hp_hash'),
                    'model': exp_info.get('model_hash'),
                    'data': exp_info.get('data_hash'),
                    'combined': latest,
                }
                self.hash_generator.restore_hashes(component_hashes, combined_hash=latest)
                logger.info(f"Derived manager state from manifest: hash={latest}")
            return

        try:
            with open(state_file, 'r') as f:
                state = json.load(f)

            self.current_exp_hash = state.get('current_exp_hash')
            self.previous_exp_hash = state.get('previous_exp_hash')
            self._step_counter = state.get('step_counter', 0)
            self._model_init_step = state.get('model_init_step', 0)
            continued = state.get('continued_run')
            self._continued_run = (tuple(continued) if isinstance(continued, (list, tuple))
                                   and len(continued) == 2 else None)

            component_hashes = state.get('component_hashes')

            # Fallback: derive component hashes from manifest when missing
            if not component_hashes and self.current_exp_hash:
                manifest = self._load_manifest()
                exp_info = manifest.get('experiments', {}).get(self.current_exp_hash, {})
                if exp_info:
                    component_hashes = {
                        'hp': exp_info.get('hp_hash'),
                        'model': exp_info.get('model_hash'),
                        'data': exp_info.get('data_hash'),
                        'combined': self.current_exp_hash
                    }

            self.hash_generator.restore_hashes(
                component_hashes,
                combined_hash=self.current_exp_hash
            )

            logger.info(f"Loaded manager state: hash={self.current_exp_hash}, step={self._step_counter}")
        except Exception as e:
            logger.warning(f"Failed to load manager state: {e}")

    def _resolve_device(self, model: Optional[th.nn.Module] = None) -> th.device:
        """Resolve the torch device to deserialize a checkpoint onto.

        Priority: the device of an already-loaded model, then the device
        configured in the ledger's hyperparameters, then CPU. This avoids
        ``torch.load`` defaulting to the checkpoint's original (possibly
        CUDA) device on a machine where that device isn't available.
        """
        if model is None:
            try:
                model = ledgers.get_model()
                if model is not None and hasattr(model, 'get') and callable(model.get):
                    model = model.get()
            except Exception:
                model = None
        if model is not None and hasattr(model, 'device'):
            return model.device

        try:
            configured_device = (ledgers.get_hyperparams() or {}).get('device')
        except Exception:
            configured_device = None
        if configured_device:
            try:
                return th.device(configured_device)
            except Exception:
                logger.warning(f"Could not parse configured device {configured_device!r}; defaulting to CPU")

        return th.device('cpu')

    def load_latest_checkpoint(
        self,
        model: Optional[th.nn.Module] = None,
        model_name: Optional[str] = None,
        load_optimizer: bool = True,
        optimizer_name: Optional[str] = None,
        exp_hash: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Load the latest model checkpoint.

        Args:
            model: PyTorch model to load weights into
            model_name: Name to get model from ledger
            load_optimizer: Whether to load optimizer state
            optimizer_name: Name to get optimizer from ledger
            exp_hash: Specific experiment hash (uses current if None)

        Returns:
            dict: Checkpoint data including step, metadata, etc., or None if failed
        """
        target_hash = exp_hash or self.current_exp_hash

        if target_hash is None:
            logger.warning("No experiment hash specified")
            return None

        # Find latest checkpoint. Weight files live under the model-hash-segment
        # directory (models_dir/<model_hash>/), not one named after the full
        # 24-byte combined hash — see save_model_checkpoint / _select_weight_checkpoint_file.
        model_dir = self.models_dir / target_hash[8:-8]

        if not model_dir.exists():
            logger.warning(f"No checkpoints found for hash {target_hash}")
            return None

        checkpoint_files = sorted(model_dir.glob(f"{target_hash}_step_*.pt"))

        if not checkpoint_files:
            logger.warning(f"No checkpoint files found in {model_dir}")
            return None

        latest_checkpoint = checkpoint_files[-1]
        logger.info(f"Loading checkpoint: {latest_checkpoint.name}")

        try:
            device = self._resolve_device(model)
            checkpoint = th.load(latest_checkpoint, weights_only=False, map_location=device)

            # Load model state
            if model is None:
                try:
                    model = get_model(model_name)
                    if hasattr(model, 'get') and callable(model.get):
                        model = model.get()
                except Exception as e:
                    logger.error(f"Could not get model from ledger: {e}")
                    return checkpoint

            if model is not None and 'model_state_dict' in checkpoint:
                try:
                    model.load_state_dict(checkpoint['model_state_dict'])
                    logger.info("Loaded model state")
                except Exception as e:
                    logger.error(f"Failed to load model state: {e}")

            # Load optimizer state
            if load_optimizer and 'optimizer_state_dict' in checkpoint:
                try:
                    optimizer = get_optimizer(optimizer_name)
                    if hasattr(optimizer, 'get') and callable(optimizer.get):
                        optimizer = optimizer.get()
                    if optimizer is not None:
                        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                        logger.info("Loaded optimizer state")
                except Exception as e:
                    logger.warning(f"Could not load optimizer state: {e}")

            return checkpoint

        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            return None

    def _apply_logger_snapshot_payload(self, snapshot: Dict[str, Any]) -> bool:
        """Restore (or merge into) registered logger queues from an already
        loaded ``{"loggers": {name: payload}}`` snapshot dict. Additive:
        existing history in each named logger is kept, the snapshot's rows
        are staged on top of it. Shared by this manager's own startup load
        and by the multi-root sibling merge path."""
        loggers_payload = snapshot.get("loggers", {}) if snapshot else {}
        for lname, payload in loggers_payload.items():
            try:
                lg = ledgers.get_logger(lname) if lname in ledgers.list_loggers() else None
                if lg is None or not hasattr(lg, "load_snapshot"):
                    lg = LoggerQueue(register=False)
                    ledgers.register_logger(lg, name=lname)
                lg.load_snapshot(payload)
            except Exception as inner_e:
                logger.warning(f"Failed to restore logger '{lname}': {inner_e}")
        return True

    def load_logger_snapshot(self, loggers_dir: Optional[Path] = None) -> bool:
        """Load logger queues from snapshot for the current experiment hash.

        ``loggers_dir`` defaults to this manager's own loggers_dir; pass a
        sibling root's loggers dir to merge its curves in instead (see
        _merge_sibling_logger_histories).
        """
        try:
            snapshot = self._load_logger_snapshot_payload(loggers_dir)
            if not snapshot:
                return False
            return self._apply_logger_snapshot_payload(snapshot)
        except Exception as e:
            logger.warning(f"Failed to load logger snapshot: {e}")
            return False

    def load_checkpoint(self,
                        exp_hash: str,
                        load_model: bool = True,
                        load_weights: bool = True,
                        load_config: bool = False,
                        load_data: bool = True,
                        target_step: Optional[int] = None,
                        force: bool = False
    ) -> Dict[str, Any]:
        """Load a complete checkpoint state by experiment hash.

        This method intelligently loads only the components that differ from
        the current state by comparing component hashes.

        Args:
            exp_hash: The 24-byte experiment hash to load (HP_MODEL_DATA)
            load_model: Whether to load model architecture if different
            load_weights: Whether to load model weights
            : Whether to load optimizer state
            load_config: Whether to load hyperparameters if different
            load_data: Whether to load data state if different
            force: If True, force reload of all components regardless of hash comparison

        Returns:
            dict: Dictionary with keys:
                - 'model': Loaded model (if changed and load_model=True)
                - 'weights': Checkpoint dict with weights and metadata
                - 'config': Loaded config (if changed and load_config=True)
                - 'data_state': Loaded data state (if changed and load_data=True)
                - 'data_store': Per-sample store of the root owning the hash, when
                  it is not this root's live one (a sibling root in multi-root
                  mode, or any root in read-only mode): its data.h5, else its
                  newest ``*_dataframe.parquet`` export (if load_data=True)
                - 'data_arrays': That root's arrays.h5 (predictions), if any
                - 'loaded_components': Set of components that were loaded
                - 'skipped': {component: reason}, what this run did not wrap or
                  never saved: there is nothing to load, which is no error
                - 'failed': {component: reason}, what this run saved but could
                  not be read back (a file is missing or damaged)
                - 'found': Whether the hash is recorded at all
                - 'exp_hash': The experiment hash that was loaded
        """
        result = {
            'model': None,
            'weights': None,
            'config': None,
            'data_state': None,
            'data_store': None,
            'data_arrays': None,
            'rng_state': None,
            'loaded_components': set(),
            'skipped': {},
            'failed': {},
            'found': False,
            'exp_hash': exp_hash
        }

        # Find the root that owns this hash: this root, or in multi-root mode the
        # sibling root it came from. Everything below is read from that root.
        located = self._locate_experiment(exp_hash)
        if located is None:
            if exp_hash == getattr(self, 'current_exp_hash', None):
                # A new run's start-up auto-load asks for its own hash before
                # anything was saved under it: nothing to resume, not an error.
                logger.debug(f"No checkpoint saved yet for experiment {exp_hash}; nothing to load")
            else:
                logger.error(f"Experiment hash {exp_hash} not found in manifest")
            return result
        checkpoints_dir, manifest = located
        models_base = checkpoints_dir / "models"
        hp_base = checkpoints_dir / "HP"
        data_base = checkpoints_dir / "data"
        if checkpoints_dir != self.checkpoints_dir:
            logger.info(f"Hash {exp_hash[:16]} belongs to sibling root {checkpoints_dir.parent}; loading it from there")
        result['found'] = True
        exp_info = manifest['experiments'][exp_hash]
        target_hp_hash = exp_info.get('hp_hash') or exp_hash[:8]
        target_model_hash = exp_info.get('model_hash') or exp_hash[8:-8]
        target_data_hash = exp_info.get('data_hash') or exp_hash[-8:]

        # Get current component hashes
        current_hashes = self.hash_generator.get_component_hashes()
        current_hp_hash = current_hashes.get('hp', '')
        current_model_hash = current_hashes.get('model', '')
        current_data_hash = current_hashes.get('data', '')

        # Logger
        logger.info(f"Loading checkpoint {exp_hash[:16]}...")
        logger.info(f" Target: HP={target_hp_hash} MODEL={target_model_hash} DATA={target_data_hash}")
        logger.info(f" Current: HP={current_hp_hash} MODEL={current_model_hash} DATA={current_data_hash}")

        # What this run did not wrap was never saved: skip it, whatever this
        # session has wrapped stays as it is.
        # (Unless it did save some under zeros: a model or a config that could not
        # be hashed got that segment as well, and is still to be loaded.)
        config_file = hp_base / exp_hash[:8] / f"{exp_hash[:8]}_config.yaml"
        if (load_model or load_weights) and segment_is_unwrapped('model', target_model_hash):
            load_model = False
            if not (exp_info.get('latest_weight_checkpoint')
                    or self._select_weight_checkpoint_file(exp_hash, models_dir=models_base)):
                load_weights = False
                result['skipped']['model'] = "this run wrapped none"
        if (load_config and segment_is_unwrapped('hp', target_hp_hash)
                and not (target_hp_hash == UNWRAPPED_HASH and config_file.exists())):
            load_config = False
            result['skipped']['hyperparameters'] = "this run wrapped none"
        for name, why in result['skipped'].items():
            logger.info(f" [-] No {name} to load: {why}")

        # Load model architecture if different, or load only RNG state for reproducibility if model hash is unchanged
        model_rng_loaded = False
        # After a structural edit not yet persisted, the live model no longer
        # matches the hash recorded for it: its architecture must be reloaded.
        structure_edited = bool(self._architecture_dump_requested)
        if load_model and (target_model_hash != current_model_hash or force or structure_edited):
            model_dir = models_base / exp_hash[8:-8]
            arch_ref_file = model_dir / f"{exp_hash[8:-8]}_architecture_ref.json"

            # First check if this is a reference to architecture
            actual_arch_hash = exp_hash[8:-8]
            if arch_ref_file.exists():
                try:
                    with open(arch_ref_file, 'r') as f:
                        ref_data = json.load(f)
                    actual_arch_hash = ref_data.get('architecture_hash', exp_hash[8:-8])
                    logger.debug(f" Architecture reference found: pointing to hash {actual_arch_hash}")
                except Exception as e:
                    logger.warning(f"Failed to load architecture reference: {e}")

            # Now load from actual location
            actual_arch_file = models_base / actual_arch_hash / f"{actual_arch_hash}_architecture.pkl"

            if actual_arch_file.exists():
                try:
                    result['model'] = self._load_architecture_with_retry(actual_arch_file)

                    # Remove links to lock objects in the model
                    if not hasattr(result['model'], 'guard_training_context'):
                        result['model'].guard_training_context = guard_training_context
                    if not hasattr(result['model'], 'guard_testing_context'):
                        result['model'].guard_testing_context = guard_testing_context

                    result['loaded_components'].add('model')
                    logger.info(f" [OK] Loaded model architecture from hash {actual_arch_hash[:16]}")
                    self._last_time_loaded = time.time() # Update last loaded time after successful load
                except Exception as e:
                    logger.error(f" [ERROR] Failed to load model architecture: {e}")
            elif (self._pending_previous_architecture is not None
                    and self._pending_previous_architecture[0] == actual_arch_hash):
                # Edited, not resumed yet: the pre-edit architecture is in memory.
                try:
                    result['model'] = dill.loads(self._pending_previous_architecture[1])
                    if not hasattr(result['model'], 'guard_training_context'):
                        result['model'].guard_training_context = guard_training_context
                    if not hasattr(result['model'], 'guard_testing_context'):
                        result['model'].guard_testing_context = guard_testing_context
                    result['loaded_components'].add('model')
                    logger.info(f" [OK] Loaded model architecture {actual_arch_hash[:16]} from before the edit (in memory)")
                    self._last_time_loaded = time.time()
                except Exception as e:
                    logger.error(f" [ERROR] Failed to load the pre-edit model architecture: {e}")
            else:
                logger.warning(f" [WARNING] Model architecture file not found: {actual_arch_file}")

        elif load_model and (target_model_hash == current_model_hash and not force):
            # Try to load only the RNG state from the latest model checkpoint for reproducibility
            model_dir = models_base / exp_hash[8:-8]
            checkpoint_files = sorted(model_dir.glob(f"{exp_hash}_step_*.pt"))
            if not checkpoint_files:
                checkpoint_files = sorted(model_dir.glob(f"{exp_hash[8:-8]}_step_*.pt"))
            if checkpoint_files:
                latest_checkpoint = checkpoint_files[-1]
                try:
                    checkpoint = th.load(latest_checkpoint, weights_only=False, map_location=self._resolve_device())
                    rng_state = checkpoint.get('rng_state')
                    if rng_state:
                        result['rng_state'] = rng_state
                        model_rng_loaded = True
                        logger.info(f" [OK] Loaded model RNG state for reproducibility (model unchanged)")
                    self._last_time_loaded = time.time() # Update last loaded time after successful load
                except Exception as e:
                    logger.debug(f" [WARNING] Could not load model RNG state: {e}")
            if not model_rng_loaded:
                logger.info(f" [-] Model architecture unchanged, using current model")
        else:
            logger.info(f" [-] Model architecture unchanged, using current model")

        # Load model weights (always if requested)
        if load_weights:
            model_dir = models_base / exp_hash[8:-8]

            # First, try to get the weight checkpoint from manifest for this specific experiment
            checkpoint_file_to_load = None
            exp_info = manifest['experiments'][exp_hash]
            manifest_weight_checkpoint = exp_info.get('latest_weight_checkpoint')

            if manifest_weight_checkpoint and target_step is None:
                checkpoint_path = model_dir / manifest_weight_checkpoint
                if checkpoint_path.exists():
                    checkpoint_file_to_load = checkpoint_path
                    logger.debug(f" Using weight checkpoint from manifest: {manifest_weight_checkpoint}")
                else:
                    logger.warning(f" [WARNING] {manifest_weight_checkpoint} is missing; looking for an older one of this run")

            # Fallback: scan for weight files (old behavior for backward compatibility)
            if checkpoint_file_to_load is None:
                checkpoint_file_to_load = self._select_weight_checkpoint_file(exp_hash, target_step=target_step, models_dir=models_base)
                if checkpoint_file_to_load is not None:
                    if target_step is None:
                        logger.debug(f" Using latest weight checkpoint from directory scan: {checkpoint_file_to_load.name}")
                    else:
                        logger.debug(f" Using closest weight checkpoint for target step {target_step}: {checkpoint_file_to_load.name}")

            if checkpoint_file_to_load:
                try:
                    result['weights'] = th.load(
                        checkpoint_file_to_load, weights_only=False,
                        map_location=self._resolve_device(result.get('model')),
                    )
                    result['loaded_components'].add('weights')
                    step = result['weights'].get('step', 0)

                    self._last_loaded_checkpoint_file = checkpoint_file_to_load

                    # Extract RNG state from model checkpoint if available
                    checkpoint_rng_state = result['weights'].get('rng_state')
                    if checkpoint_rng_state:
                        result['rng_state'] = checkpoint_rng_state
                        logger.info(f" [OK] Loaded weights from step {step} with RNG state")
                    else:
                        logger.info(f" [OK] Loaded weights from step {step}")

                    # Extract dataloader iteration state if available
                    dataloader_iter_state = result['weights'].get('dataloader_iteration_state')
                    if dataloader_iter_state:
                        # Normalize to mapping of loader_name -> state for backward compatibility
                        if isinstance(dataloader_iter_state, dict) and 'samples_yielded' in dataloader_iter_state:
                            iter_state_map = {'default': dataloader_iter_state}
                        elif isinstance(dataloader_iter_state, dict):
                            iter_state_map = dataloader_iter_state
                        else:
                            iter_state_map = {'default': dataloader_iter_state}

                        result['dataloader_iteration_state'] = iter_state_map
                        logger.debug(f" [OK] Found dataloader iteration state(s): {iter_state_map}")
                except Exception as e:
                    logger.error(f" [ERROR] Failed to load weights: {e}")
                    result['failed']['weights'] = f"could not read {checkpoint_file_to_load} ({e})"
                self._last_time_loaded = time.time()
            elif manifest_weight_checkpoint:
                logger.error(f" [ERROR] Weights file not found: {model_dir / manifest_weight_checkpoint}")
                result['failed']['weights'] = f"file not found, {model_dir / manifest_weight_checkpoint}"
            else:
                logger.warning(f" [WARNING] No weight files found for {exp_hash[8:-8]}")
                result['skipped']['weights'] = "none were saved for this run"

        # Load config if different
        if load_config and (target_hp_hash != current_hp_hash or force):
            if config_file.exists():
                try:
                    with open(config_file, 'r') as f:
                        config_data = yaml.safe_load(f)
                    config = config_data.get('hyperparameters', config_data)
                    if config_is_unwrapped(config):
                        # Only what WeightsLab keeps there itself (is_training ...)
                        logger.info(" [-] No hyperparameters to load: this run wrapped none")
                        result['skipped']['hyperparameters'] = "this run wrapped none"
                    else:
                        result['config'] = config
                        result['loaded_components'].add('config')
                        logger.info(f" [OK] Loaded config (hash changed)")
                except Exception as e:
                    logger.error(f" [ERROR] Failed to load config: {e}")
                    result['failed']['hyperparameters'] = f"could not read {config_file} ({e})"
            elif not self._dump_enabled('dump_config_state'):
                logger.warning(f" [WARNING] Config file not found: {config_file}")
                result['skipped']['hyperparameters'] = "not saved, dump_config_state is off"
            else:
                logger.error(f" [ERROR] Config file not found: {config_file}")
                result['failed']['hyperparameters'] = f"file not found, {config_file}"
        elif load_config:
            logger.info(f" [-] Config unchanged, using current config")

        # Load data snapshot if different, or if only RNG state changed (for reproducibility)
        if load_data:
            data_dir = data_base / exp_hash[-8:]
            json_file = data_dir / f"{exp_hash[-8:]}_data_snapshot.json"

            # Always try to load RNG state for reproducibility, even if data hash is unchanged
            load_data_snapshot = (target_data_hash != current_data_hash or force or self.read_only)
            load_rng_only = (target_data_hash == current_data_hash and not force)

            if json_file.exists():
                try:
                    with open(json_file, 'r') as f:
                        snapshot_data = json.load(f)

                    # Extract RNG state from data snapshot if available
                    rng_state = snapshot_data.get('rng_state', {})
                    if load_data_snapshot:
                        snapshot_df = self._read_snapshot_table(snapshot_data, data_dir)
                        _idx_cols = [SampleStatsEx.SAMPLE_ID.value, SampleStatsEx.INSTANCE_ID.value]
                        if not snapshot_df.empty and all(c in snapshot_df.columns for c in _idx_cols):
                            snapshot_df = snapshot_df.set_index(_idx_cols)
                        if not snapshot_df.empty:
                            result['data_state'] = {'snapshot': snapshot_df}
                            result['loaded_components'].add('data')
                            if rng_state:
                                result['rng_state'] = rng_state
                                logger.info(f" [OK] Loaded data snapshot ({len(snapshot_df)} rows) with RNG state")
                            else:
                                logger.info(f" [OK] Loaded data snapshot ({len(snapshot_df)} rows)")
                    elif load_rng_only and rng_state:
                        # Only RNG state is needed for reproducibility
                        result['rng_state'] = rng_state
                        logger.info(f" [OK] Loaded RNG state for reproducibility (data unchanged)")
                    else:
                        logger.info(f" [-] Data state unchanged, using current data")
                except Exception as e:
                    logger.error(f" [ERROR] Failed to load data snapshot: {e}")
                    result['failed']['data'] = f"could not read {json_file} ({e})"
            elif self.read_only or checkpoints_dir != self.checkpoints_dir:
                logger.info(f" [-] No data snapshot for {exp_hash[-8:]}; the run's per-sample store is used")
            elif segment_is_unwrapped('data', target_data_hash):
                logger.info(" [-] No data state to load: this run wrapped none")
                result['skipped']['data'] = "this run wrapped none"
            elif not load_data_snapshot:
                logger.info(" [-] Data state unchanged, using current data")
            elif not self._dump_enabled('dump_data_state'):
                logger.warning(f" [WARNING] Data snapshot file not found: {json_file}")
                result['skipped']['data'] = "not saved, dump_data_state is off"
            else:
                logger.error(f" [ERROR] Data snapshot file not found: {json_file}")
                result['failed']['data'] = f"file not found, {json_file}"

            # The snapshot only holds sample ids, tags and discards. The rest of a
            # sibling root's per-sample stats (last signal values, predictions...)
            # lives in its own data store, which this root never loaded. A viewer
            # (read-only) loaded none of them, its effective root's included, and
            # a session showing another root's run has put this one's aside.
            if (self.read_only or checkpoints_dir != self.checkpoints_dir
                    or getattr(ledgers.get_dataframe(), 'store_held', False) is True):
                store = self._find_data_store(checkpoints_dir.parent)
                if store is not None:
                    result['data_store'] = store
                    arrays = data_base / "arrays.h5"
                    result['data_arrays'] = arrays if arrays.is_file() else None
                    result['loaded_components'].add('data_store')
                    logger.info(f" [OK] Per-sample state of {checkpoints_dir.parent.name}: {store.name}")

        # Bring the projection back to the same moment as these weights (see
        # _save_projection_sidecar). Without it the restored model's features
        # would be read through an encoder trained on a later one. Last, as it
        # acts on the live projection: a run that can't be loaded changes nothing.
        if 'weights' in result['loaded_components'] and not result['failed']:
            if self._load_projection_sidecar(self._last_loaded_checkpoint_file):
                result['loaded_components'].add('projection')

        logger.info(f"Loaded components: {result['loaded_components']}")
        return result

    def _rewind_sample_state(self, exp_hash: str, step: Optional[int]) -> int:
        """Bring the per-sample view back in line with a restored model age.

        Restoring weights moves the model's age backwards, but the dataframe
        still holds what the steps after it wrote — signal values, the
        ``last_seen``/``nb_seen`` counters and the stored predictions. Those
        describe a model state the restore just discarded, so the grid would
        show a sample's loss from step 900 next to a model that is back at 400.

        Rebuilds them from the signal history as it stood at *step*
        (``LoggerQueue.get_per_sample_state_at_step`` →
        ``DataFrameManager.rewind_to_step``).

        Only runs when *exp_hash* is the experiment already loaded: step numbers
        are only comparable within one experiment, so rewinding a dataframe that
        belongs to a different run would compare two unrelated step axes. A
        cross-experiment load replaces the per-sample state from that run's own
        snapshot instead.

        Returns the number of samples rewound (0 when nothing applied).
        """
        if step is None:
            return 0
        if not exp_hash or exp_hash != self.current_exp_hash:
            logger.debug(
                f"Skipping per-sample rewind: {exp_hash} is not the loaded experiment "
                f"({self.current_exp_hash}); its per-sample state comes from its own snapshot")
            return 0

        try:
            dfm = ledgers.get_dataframe()
            lg = ledgers.get_logger()
            # == None: also an empty ledger Proxy, i.e. no data was wrapped
            if dfm == None or lg is None or not hasattr(lg, 'get_per_sample_state_at_step'):  # noqa: E711
                return 0

            state = lg.get_per_sample_state_at_step(step, exp_hash=exp_hash)
            if not state:
                # No history to rebuild from (a logger that was never loaded, or
                # a run that logged no per-sample signals). Clearing the
                # dataframe off the back of that would destroy values that are
                # still on disk, so leave it and say why.
                logger.warning(
                    f"No per-sample history at or before step {step} for {exp_hash[:16]}; "
                    "leaving the sample view as it is. Signals, last_seen/nb_seen and "
                    "predictions may still show state from after the restored step.")
                return 0

            rewound = dfm.rewind_to_step(step, state)
            if rewound:
                logger.info(f"[OK] Rewound {rewound} sample(s) to step {step}")
            return rewound
        except Exception as e:
            logger.warning(f"Could not rewind per-sample state to step {step}: {e}")
            return 0

    def _rebuild_described_model(self, checkpoint_data: Dict[str, Any]) -> None:
        """Another model than the live one: rebuild it from the description its
        weights checkpoint carries (register_model_spec).

        Not part of load_checkpoint, which only reads: building it replaces
        parts of the live training (Ultralytics' EMA shadow, its hooks), and a
        load that ends up refused must leave those alone."""
        spec = (checkpoint_data.get('weights') or {}).get('model_spec')
        if not spec or checkpoint_data.get('model') is not None or _MODEL_SPEC is None:
            return
        rebuilt = _MODEL_SPEC[1](spec)
        if rebuilt is not None:
            checkpoint_data['model'] = rebuilt
            checkpoint_data['loaded_components'].add('model')
            logger.info(f" [OK] Rebuilt the model of {str(checkpoint_data.get('exp_hash'))[:16]} from its checkpoint")

    def load_state(
        self,
        exp_hash: str,
        force: bool = False,
        load_model: bool = True,
        load_weights: bool = True,
        load_config: bool = False,
        load_data: bool = True,
        load_logger: bool = True,
        target_step: Optional[int] = None,
        partial_ok: bool = False,
    ) -> bool:
        """
            Load and apply a complete checkpoint state by experiment hash.

            This method loads all components and updates the system state in-place:
            - Updates model in ledger (architecture + weights)
            - Updates config in ledger
            - Updates dataframe manager with loaded data
            - Updates current experiment hash

            Only what both the run and this session wrapped is applied: a run
            saved without hyperparameters, model or data ("00000000" in its hash)
            leaves the live ones alone, and what this session does not wrap is
            not put into it. Neither is a failure. A component the run did save,
            but whose files are missing or damaged, is one: nothing is applied
            then. ``last_load_report`` / :meth:`describe_last_load` say which.

            Args:
                exp_hash: The 24-byte experiment hash to load and apply
                force: If True, force reload of all components regardless of hash comparison
                partial_ok: Apply what can be read even if the run's other files
                    are missing or damaged (auto-resume at start-up, viewers)

            Returns:
                bool: True if state was successfully loaded and applied
        """
        report = self.last_load_report = {'loaded': set(), 'skipped': {}, 'failed': {}, 'refused': False}
        # Errors of this load only: one that failed must not make the next fail.
        self.error_loading_checkpoint = []

        logger.info(f"\n{'='*60}")
        logger.info(f"Loading and applying state: {exp_hash[:16]}...")
        logger.info(f"{'='*60}")

        self.load_failure = ""   # why it failed, for the user who asked

        # A point logged before everything was wrapped: load the run it belongs to.
        if not partial_ok and self._locate_experiment(exp_hash) is None:
            became = self._run_an_early_hash_became(exp_hash)
            if became:
                logger.info(f"{exp_hash} was used before everything was wrapped; loading run {became}, which it belongs to")
                report['became'] = exp_hash = became

        # A step on a merged run's curve may belong to a run merged into it,
        # whose weight files are still saved under that run's own hash.
        requested_hash = exp_hash
        owner = self.resolve_run_for_step(exp_hash, target_step)
        if owner != exp_hash:
            logger.info(f"Step {target_step} of merged run {exp_hash} was trained by run {owner}: loading that one")
            exp_hash = owner

        # A viewer that wraps no model has nothing to put weights into.
        if self.read_only and not self._has_registered_model():
            load_model = load_weights = False

        # Settings this script does not wrap (it reads its own) are not replaced.
        if load_config and not self._session_wraps('hp'):
            load_config = False
            report['skipped']['hyperparameters'] = "this session wraps none"
            logger.info("Hyperparameters not loaded: this session wraps none")

        # Leaving the current run for another one: keep its final weights, so
        # it can be loaded back where it stopped (see _save_run_end).
        if self.current_exp_hash and self.current_exp_hash not in (requested_hash, exp_hash):
            self._save_run_end(self.current_exp_hash)

        # Load checkpoint data
        self._last_loaded_checkpoint_file = None  # set only if weights load below
        checkpoint_data = self.load_checkpoint(
            exp_hash=exp_hash,
            load_model=load_model,
            load_weights=load_weights,
            load_config=load_config,
            load_data=load_data,
            target_step=target_step,
            force=force
        )
        report['loaded'] = checkpoint_data['loaded_components']
        report['skipped'].update(checkpoint_data.get('skipped') or {})
        report['failed'] = checkpoint_data.get('failed') or {}

        # Weights or data for a session that wraps no model or no data (or, at
        # start-up, not yet: wrapping them loads their own state).
        for name, component in (('weights', 'model'), ('data', 'data')):
            if self._session_wraps(component) or component == 'model' and 'model' in report['loaded']:
                continue
            if name in report['loaded'] or name in report['failed']:
                report['loaded'].discard(name)
                report['failed'].pop(name, None)
                report['skipped'][component] = "this session wraps none"
                logger.log(logging.DEBUG if partial_ok else logging.INFO,
                           f"The run's {name} not applied: no {component} is wrapped in this session")

        if not checkpoint_data.get('found', True):
            report['failed']['run'] = "not recorded under this experiment root"
            report['refused'] = True
            return False
        # Neither wrapped by the run nor by this session: nothing to tell.
        for name, component, segment in (('hyperparameters', 'hp', exp_hash[:8]), ('model', 'model', exp_hash[8:16]),
                                         ('data', 'data', exp_hash[16:24])):
            if segment_is_unwrapped(component, segment) and not self._session_wraps(component):
                report['skipped'].pop(name, None)
        if report['failed'] and not (partial_ok or self.read_only):
            report['refused'] = True
            logger.error(f"[ERROR] Run {exp_hash} not loaded: {self.describe_last_load()}")
            return False
        if not report['loaded'] and 'weights' in report['skipped'] and not partial_ok:
            # It had a model, and nothing of what it saved can be restored.
            logger.warning("No components were loaded")
            report['failed']['weights'] = report['skipped'].pop('weights')
            report['refused'] = True
            return False

        if load_model and 'weights' in report['loaded']:
            try:
                self._rebuild_described_model(checkpoint_data)
            except Exception as e:
                logger.error(f"[ERROR] The model of run {exp_hash} could not be rebuilt: {e}")
                report['failed']['model'] = str(e)
                if not (partial_ok or self.read_only):
                    report['refused'] = True
                    return False
                report['loaded'].discard('weights')

        # Model age the restore lands on, for the per-sample rewind below.
        applied_step = None

        # Apply model (architecture + weights)
        if 'model' in checkpoint_data['loaded_components']:
            try:
                model = checkpoint_data['model'] # Include model architecture, weights, and optimizer state at this level
                if model is None:
                    raise ValueError("the checkpoint carries no model architecture")

                # Remove existing locks
                if hasattr(model, 'guard_testing_context'):
                    del model.guard_testing_context
                if hasattr(model, 'guard_training_context'):
                    del model.guard_training_context

                # Register in ledger
                ledgers.register_model(model)
                # A NEW model object: the projection's hook is still on the
                # old one, which nothing calls any more.
                self._reattach_projection(model)
                # ...and the optimizer still holds the OLD parameters: without
                # this, training would silently stop updating the restored
                # model. (Its state, if the checkpoint has one, loads below.)
                self._rebind_optimizer(model)

                # Set Model Training Guard
                guard_training_context.model = model # Train
                guard_testing_context.model = model # Eval

                loaded_step = None
                if checkpoint_data.get('weights') is not None:
                    loaded_step = checkpoint_data['weights'].get('step', None)
                if loaded_step is not None:
                    loaded_step = int(loaded_step)
                    self._model_init_step = loaded_step
                    applied_step = loaded_step
                    try:
                        setattr(model, 'current_step', loaded_step)
                    except Exception:
                        pass
                logger.info(f"[OK] Applied model architecture and weights (step {loaded_step})")
                self.error_loading_checkpoint.remove('model') if 'model' in self.error_loading_checkpoint else None
            except Exception as e:
                logger.error(f"[ERROR] Failed to apply model: {e}")
                self.error_loading_checkpoint.append('model') if 'model' not in self.error_loading_checkpoint else None

        if 'weights' in checkpoint_data['loaded_components']:
            # Only weights changed, apply to existing model
            try:
                model = ledgers.get_model()
                weights = checkpoint_data['weights']
                if model and weights and 'model_state_dict' in weights:
                    model.load_state_dict(weights['model_state_dict'])
                    step = int(weights.get('step', 0))
                    try:
                        setattr(model, 'current_step', step)
                    except Exception:
                        pass
                    # model.update_optimizer() # Update optimizer with new model parameters if needed

                    logger.info(f"[OK] Applied weights to existing model (step {step})")
                    self._model_init_step = step
                    applied_step = step
                    if 'optimizer_state_dict' in weights:
                        try:
                            optimizer = get_optimizer()
                            if hasattr(optimizer, 'get') and callable(optimizer.get):
                                optimizer = optimizer.get()
                            if optimizer is not None:
                                optimizer.load_state_dict(weights['optimizer_state_dict'])
                                logger.info("Loaded optimizer state")
                        except Exception as e:
                            logger.warning(f"Could not load optimizer state: {e}")

                # Set Model Training Guard
                guard_training_context.model = model # Train
                guard_testing_context.model = model # Eval

            except Exception as weights_error:
                if 'model' in checkpoint_data['loaded_components']:
                    # The restored architecture and the weights file disagree
                    # (a file written by an older version after a structural
                    # edit): use the run's newest checkpoint that fits it.
                    fitted = self._apply_fitting_older_weights(exp_hash, weights_error)
                    if fitted is not None:
                        applied_step = fitted
                    elif 'weights' not in self.error_loading_checkpoint:
                        self.error_loading_checkpoint.append('weights')
                else:
                    if 'model' not in checkpoint_data['loaded_components']:
                        logger.info("Attempting to force reload full checkpoint to recover...")

                        # Load checkpoint data
                        model_data = self.load_checkpoint(
                            exp_hash=exp_hash,
                            load_model=True,
                            load_weights=True,
                            load_config=False,
                            load_data=False,
                            force=True
                        )
                        self._rebuild_described_model(model_data)

                        if not model_data['loaded_components']:
                            logger.warning("No components were loaded")
                            self.error_loading_checkpoint.append('weights')
                            return False

                        if model_data.get('model') is None:
                            # Registering None here used to "succeed" and leave the
                            # ledger without a model: the next forward of the
                            # training loop died with "Proxy target not set".
                            self.load_failure = (
                                "its weights are those of another model, and nothing was saved to rebuild "
                                f"that model ({str(weights_error).splitlines()[0][:200]})")
                            logger.error(
                                f"[ERROR] Cannot restore {exp_hash[:16]}: its weights do not fit the current "
                                "model (the architecture changed since, e.g. neurons were added or pruned) "
                                "and no architecture was saved for it. The current model is kept unchanged.")
                            if 'weights' not in self.error_loading_checkpoint:
                                self.error_loading_checkpoint.append('weights')
                            return False

                    try:
                        model = model_data['model']
                        ledgers.register_model(model)
                        self._reattach_projection(model)
                        self._rebind_optimizer(model)
                        weights = checkpoint_data['weights']
                        if model and weights and 'model_state_dict' in weights:
                            model.load_state_dict(weights['model_state_dict'])
                            step = int(weights.get('step', 0))
                            try:
                                setattr(model, 'current_step', step)
                            except Exception:
                                pass
                            # model.update_optimizer() # Update optimizer with new model parameters if needed
                            logger.info(f"[OK] Applied weights to reloaded model (step {step})")
                            self._model_init_step = step
                            applied_step = step
                            logger.info("Successfully recovered by reloading full checkpoint with architecture and weights")

                        # Set Model Training Guard
                        guard_training_context.model = model # Train
                        guard_testing_context.model = model # Eval

                        self.error_loading_checkpoint.remove('weights') if 'weights' in self.error_loading_checkpoint else None
                    except Exception as e:
                        logger.error(f"[ERROR] Failed to apply weights: {e}")
                        self.error_loading_checkpoint.append('weights') if 'weights' not in self.error_loading_checkpoint else None

        # Apply config
        if 'config' in checkpoint_data['loaded_components']:
            try:
                config = checkpoint_data['config']
                ledgers.register_hyperparams(config)
                logger.info(f"[OK] Applied hyperparameters config")
                self.error_loading_checkpoint.remove('config') if 'config' in self.error_loading_checkpoint else None
            except Exception as e:
                logger.error(f"[ERROR] Failed to apply config: {e}")
                self.error_loading_checkpoint.append('config') if 'config' not in self.error_loading_checkpoint else None # Reset first_time to allow future auto-resume attempts if config application failed

        # What is saved is this root's per-sample state: while a run of another
        # root is shown, nothing is. Resuming saves again (see PauseController):
        # what is trained then is this root's.
        dfm = ledgers.get_dataframe() if load_data and not self.read_only else None
        of_another_root = self.is_of_another_root(exp_hash)
        if of_another_root and dfm != None and hasattr(dfm, 'hold_store'):  # noqa: E711 (ledger proxy)
            dfm.hold_store()

        # Multi-root: load the sibling run's per-sample stats first, so the
        # checkpoint's own tags and discards (the snapshot below) apply on top
        if checkpoint_data.get('data_store') is not None:
            try:
                dfm = ledgers.get_dataframe()
                if dfm != None:
                    rows = dfm.import_from_store(checkpoint_data['data_store'],
                                                 arrays=checkpoint_data.get('data_arrays'),
                                                 keep_own_columns=self.read_only)
                    logger.info(f"[OK] Loaded per-sample stats from {checkpoint_data['data_store']} ({rows} rows)")
            except Exception as e:
                logger.warning(f"[WARNING] Could not load per-sample stats from {checkpoint_data['data_store']}: {e}")

        # Apply data (merge snapshot columns into current dataframe)
        if 'data' in checkpoint_data['loaded_components']:
            try:
                data_state = checkpoint_data.get('data_state', {})
                snapshot_df = data_state.get('snapshot')

                if snapshot_df is not None and not snapshot_df.empty:
                    dfm = ledgers.get_dataframe()
                    if dfm != None:
                        # Set index if needed
                        if 'sample_id' in snapshot_df.columns:
                            snapshot_df = snapshot_df.set_index([SampleStatsEx.SAMPLE_ID.value, SampleStatsEx.INSTANCE_ID.value])

                        # Merge only the checkpoint-specific columns (tags, discarded)
                        # This updates existing rows without replacing all data
                        rows = dfm.apply_snapshot(snapshot_df)
                        logger.info(f"[OK] Applied data snapshot ({rows} of {len(snapshot_df)} rows)")
                self.error_loading_checkpoint.remove('data') if 'data' in self.error_loading_checkpoint else None
            except Exception as e:
                logger.error(f"[ERROR] Failed to apply data: {e}")
                self.error_loading_checkpoint.append('data') if 'data' not in self.error_loading_checkpoint else None # Reset first_time to allow future auto-resume attempts if data application failed
        if not of_another_root and getattr(dfm, 'store_held', False) is True:
            dfm.release_store()

        # Restore RNG state if provided and not already restored
        if checkpoint_data.get('rng_state') and not self.read_only:  # a viewer's generators are its own
            try:
                restore_rng_state(checkpoint_data['rng_state'])
                logger.debug(f"Restored RNG state from checkpoint")

                # # TODO (GP): This part has been disabled because we do not manage dataloader iteration state in a consistent way yet, and it has caused some issues with loading checkpoints that have this state but the current dataloaders do not support restoring it.
                # # We should re-enable this in the future once we have a more robust solution for managing dataloader iteration state across different types of dataloaders and shuffling state or not.
                # # Reset dataloaders iterators to ensure reproducibility
                # for loader_name in ledgers.get_dataloaders():
                # loader = ledgers.get_dataloader(loader_name)

                # if loader is not None:
                # # Resume loader state
                # if hasattr(loader, 'reset_iterator') and callable(loader.reset_iterator):
                # loader.reset_iterator()
                # logger.debug(f"Reset iterator for dataloader: {loader}")

                # # Restore RNG state again after resetting dataloaders
                # restore_rng_state(checkpoint_data['rng_state'])
                # logger.debug(f"Restored RNG state from checkpoint")
                # self.error_loading_checkpoint.remove('rng') if 'rng' in self.error_loading_checkpoint else None
            except Exception as e:
                logger.error(f"[ERROR] Failed to restore RNG state: {e}")
                pause_ctrl.pause()
                self.error_loading_checkpoint.append('rng') if 'rng' not in self.error_loading_checkpoint else None

        # # TODO (GP): This part has been disabled because we do not manage dataloader iteration state in a consistent way yet, and it has caused some issues with loading checkpoints that have this state but the current dataloaders do not support restoring it.
        # # We should re-enable this in the future once we have a more robust solution for managing dataloader iteration state across different types of dataloaders and shuffling state or not.
        # # Restore dataloader iteration state if provided
        # if checkpoint_data.get('dataloader_iteration_state'):
        # try:
        # iter_state_raw = checkpoint_data['dataloader_iteration_state']

        # # Normalize to mapping loader_name -> state for backward compatibility
        # if isinstance(iter_state_raw, dict) and 'samples_yielded' in iter_state_raw:
        # state_map = {'default': iter_state_raw}
        # elif isinstance(iter_state_raw, dict):
        # state_map = iter_state_raw
        # else:
        # state_map = {'default': iter_state_raw}

        # restored_any = False
        # for loader_name in ledgers.get_dataloaders():
        # loader = ledgers.get_dataloader(loader_name)
        # if loader is None or not hasattr(loader, 'restore_iteration_state'):
        # continue

        # state_for_loader = state_map.get(loader_name) or state_map.get('default')
        # if state_for_loader:
        # try:
        # loader.restore_iteration_state(state_for_loader)
        # # Resume loader state
        # if hasattr(loader, 'reset_iterator') and callable(loader.reset_iterator):
        # loader.reset_iterator()
        # logger.debug(f"Reset iterator for dataloader: {loader}")
        # logger.info(f"[OK] Restored dataloader iteration state for {loader_name}: {state_for_loader}")
        # restored_any = True
        # except Exception as inner_e:
        # logger.warning(f"[WARNING] Failed to restore iteration state for {loader_name}: {inner_e}")

        # if not restored_any:
        # logger.warning("No dataloader iteration state could be applied to registered loaders")
        # self.error_loading_checkpoint.remove('dataloader_iteration') if 'dataloader_iteration' in self.error_loading_checkpoint else None
        # except Exception as e:
        # logger.error(f"[ERROR] Failed to restore dataloader iteration state: {e}")
        # self.error_loading_checkpoint.append('dataloader_iteration') if 'dataloader_iteration' not in self.error_loading_checkpoint else None

        # Restore logger snapshot for this experiment if available
        logger_len = self.get_logger_length()
        if load_logger and logger_len == 0: # Load logger if requested and logger is currently empty (e.g. on fresh start)
            try:
                self.load_logger_snapshot()
                self.error_loading_checkpoint.remove('logger') if 'logger' in self.error_loading_checkpoint else None
            except Exception as e:
                logger.warning(f"Failed to restore logger snapshot for {exp_hash}: {e}")
                self.error_loading_checkpoint.append('logger') if 'logger' not in self.error_loading_checkpoint else None

        # Rewind the per-sample view onto the age the model just came back to.
        # Last, so it reads a dataframe that already has the snapshot applied and
        # a logger history that is done loading.
        self._rewind_sample_state(exp_hash, applied_step)
        # And the user's own projections, after the rewind: it blanks every
        # signal column of the samples it rolls back, custom coordinates
        # included, so what the checkpoint saved is put back on top of that.
        self._restore_custom_projections(getattr(self, '_last_loaded_checkpoint_file', None))

        # Update current experiment hash after everything is loaded
        success = len(self.error_loading_checkpoint) == 0
        if success:
            old_hash = self.current_exp_hash
            self.current_exp_hash = exp_hash
            self.previous_exp_hash = old_hash
            # The live model is the restored run's now, not an edited one.
            self._edited_away_run = None
            # Edits made before this restore were to a model now replaced.
            self._pending_edit_notes = []

            # Keep hash generator in sync with loaded experiment (in multi-root
            # mode its manifest may live in a sibling root)
            located = self._locate_experiment(exp_hash)
            manifest = located[1] if located else self._load_manifest()
            exp_info = manifest.get('experiments', {}).get(exp_hash, {})
            component_hashes = {
                'hp': exp_info.get('hp_hash'),
                'model': exp_info.get('model_hash'),
                'data': exp_info.get('data_hash'),
                'combined': exp_hash
            }
            self.hash_generator.restore_hashes(component_hashes, combined_hash=exp_hash)
            # Restored where the run stopped, resuming continues that run.
            # The model hash includes the step training (re)started from, so
            # without this the run would come back as a new one the moment
            # training resumes. An earlier step stays a new run (a branch):
            # resuming retrains steps the run already logged.
            self._continued_run = None
            if (requested_hash == exp_hash and applied_step is not None
                    and self._restored_at_run_end(exp_hash, applied_step)):
                self._continue_run_from_here(exp_hash)
            self._save_manager_state()
            if self.read_only:
                self._view_loaded = True
                self._show_experiment_name(exp_info.get('experiment_name')
                                           or (located[0].parent.name if located else None))
            elif not partial_ok:
                # The saved configuration is shared by the runs with these
                # hyperparameters: its name may be another run's. Not at start-up
                # (partial_ok): the script names the runs it is about to train.
                self._show_experiment_name(exp_info.get('experiment_name'))
            self._run_experiment_load_hooks(exp_hash, located[0].parent if located else self.root_log_dir)
            logger.info(f"\n[OK] Successfully loaded and applied state: {exp_hash[:16]}")
        else:
            logger.warning(f"\n[WARNING] State loaded with errors: {self.error_loading_checkpoint}")

        logger.info(f"{'='*60}\n")
        return success

    # =========================
    # VIEWER (READ-ONLY) HELPERS
    # =========================
    def load_experiment(self, exp_hash: Optional[str] = None) -> bool:
        """Load an experiment's last state into this process: its per-sample
        state (signals, tags, discards, predictions) and, when a model is
        registered, its weights. Default: the current experiment, i.e. in
        read-only mode the most recent one found. Any run listed by
        :meth:`list_runs` can be given, from any discovered root. Returns
        True when the state was applied."""
        target = exp_hash or self.current_exp_hash or self.get_latest_hash()
        if not target:
            logger.warning(f"No experiment found under {self.given_root_log_dir} to load")
            return False
        return self.load_state(target, load_logger=False)

    @staticmethod
    def _has_registered_model() -> bool:
        try:
            model = ledgers.get_model()
        except Exception:
            return False
        if model is None:
            return False
        if type(model) is ledgers.Proxy:   # type(): a Proxy masquerades as its target for isinstance
            return model.is_set()
        return True

    @staticmethod
    def _show_experiment_name(name: Optional[str]) -> None:
        """Show the loaded run's name as the experiment name (UI header)."""
        if not name:
            return
        try:
            ledgers.set_hyperparam('experiment_name', str(name), name=ledgers.resolve_hp_name())
        except Exception as e:
            logger.debug(f"Could not show experiment name {name}: {e}")

    @staticmethod
    def _run_experiment_load_hooks(exp_hash: str, root_dir: Path) -> None:
        for fn in list(_EXPERIMENT_LOAD_HOOKS):
            try:
                fn(exp_hash, Path(root_dir))
            except Exception as e:
                logger.warning(f"Experiment-load hook {getattr(fn, '__name__', fn)} failed for {exp_hash}: {e}",
                               exc_info=True)
