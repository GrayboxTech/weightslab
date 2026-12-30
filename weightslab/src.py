"""Public WeightsLab SDK entry points.

This module provides the user-facing helpers that are re-exported at package
level (for example, ``weightslab.watch_or_edit`` and ``weightslab.signal``).
"""
import gc
import os
import sys
import math
import time
import types
import ctypes
import logging
import inspect
import tempfile
import functools
import threading
import queue as _queue
import traceback
import numpy as np
import torch as th

from tqdm import tqdm
from typing import Callable, Optional, Any

from weightslab.backend.dataloader_interface import DataLoaderInterface
from weightslab.components.checkpoint_manager import CheckpointManager
from weightslab.backend.optimizer_interface import OptimizerInterface
from weightslab.backend.ledgers import DEFAULT_NAME, get_checkpoint_manager, get_model, get_dataloader, get_dataframe, get_optimizer, register_hyperparams, watch_hyperparams_file, get_hyperparams, register_logger, get_logger, register_signal, get_signal, list_models, has_serving_config
from weightslab.backend.model_interface import ModelInterface
from weightslab.trainer.trainer_services import grpc_serve
from weightslab.data.sample_stats import SampleStatsEx
from weightslab.utils.logs import set_log_directory, experiment_log_dir
from weightslab.utils.tools import detach_to_cpu, _running_in_notebook, _running_in_colab, _embedded_kernel_disabled
from weightslab.trainer.services import notebook_service as _notebook_service
from weightslab.backend.logger import LoggerQueue
from weightslab.backend.cli import cli_serve
from weightslab.backend import ledgers
from weightslab.backend.ledgers import register_signal
from weightslab.components.global_monitoring import (
    pause_controller as pause_ctrl, get_active_origin, guard_training_context as _training_guard)
from weightslab.projection import (
    attach_projection as _attach_projection,
    detach_projection as _detach_projection,
    observe_batch as _projection_observe_batch,
    # Re-exported: `wl.project_dataset` / `wl.save_projection_coords` resolve
    # through this module (see _LAZY_EXPORTS in weightslab/__init__.py).
    project_dataset as project_dataset,
    save_projection_coords as save_projection_coords,
)


def _rebind_caller_local(original_obj: Any, new_obj: Any) -> None:
    """CPython-specific: find every local variable in the *caller's* caller frame
    that points to *original_obj* and rebind it to *new_obj* in-place.

    This lets ``wl.watch_or_edit(parameters, ...)`` (without capturing the return
    value) transparently replace ``parameters`` with the returned Proxy in the
    calling scope. Silently does nothing on non-CPython runtimes.
    """
    try:
        # frame 0 = _rebind_caller_local
        # frame 1 = watch_or_edit (or whatever internal caller)
        # frame 2 = user code
        frame = sys._getframe(2)
        changed = False
        for name, val in list(frame.f_locals.items()):
            if val is original_obj:
                frame.f_locals[name] = new_obj
                changed = True
        if changed:
            ctypes.pythonapi.PyFrame_LocalsToFast(
                ctypes.py_object(frame), ctypes.c_int(0)
            )
    except Exception:
        pass
from weightslab.backend.ledgers import list_models, get_model as _gm
from tqdm import tqdm


# Get global logger
logger = logging.getLogger(__name__)

# The docs page on reaching a remote (e.g. Colab) backend from a local Weights
# Studio over a VPN; quoted by serve() when it runs in Colab.
_VPN_GUIDE_URL = "https://grayboxtech.github.io/weightslab/latest/weights_studio_ui/more/remote_vpn.html"


def _resolve_configured_root_log_dir(configured):
    """Resolve the experiment ``root_log_dir`` for a serving config.

    Resolution order:
      1. ``configured`` — an explicit value from the wrapped hyperparameters.
      2. ``$WEIGHTSLAB_ROOT_LOG_DIR`` — set by ``weightslab start [DIR]`` so an
         otherwise-unconfigured training run lands in the directory the UI
         established (shared checkpoints/logs/notebook.ipynb). Only used if it
         actually points at an existing directory; if it's set but stale/typo'd,
         a warning is logged and resolution falls through to (3) instead of
         silently training into a directory the UI never established.
      3. The directory a RUNNING ``weightslab start`` established, read from
         the marker file (see weightslab.utils.active_experiment). Only while
         that UI is alive: a record left by one that has since exited must not
         redirect an unrelated run. The
         environment variable only reaches processes started FROM that same
         shell; a training run launched in another terminal (or by
         ``weightslab start example``) is a different process tree and used to
         fall straight through to (4), landing in %TEMP% while the UI listed an
         empty reports/ from the directory it had established.
      4. A throwaway ``tempfile.mkdtemp()`` — last resort so serving never fails
         for lack of a directory.
    """
    if configured:
        return configured
    env_dir = os.environ.get("WEIGHTSLAB_ROOT_LOG_DIR")
    if env_dir:
        if os.path.isdir(env_dir):
            return env_dir
        logger.warning(
            f"WEIGHTSLAB_ROOT_LOG_DIR is set to '{env_dir}', but that directory "
            "does not exist. Falling back to the experiment directory recorded "
            "by `weightslab start`, then to a temporary directory."
        )
    try:
        from weightslab.utils.active_experiment import live_ui_experiment_dir
        marker_dir = live_ui_experiment_dir()
    except Exception:  # noqa: BLE001 -- never block serving on the marker
        marker_dir = None
    if marker_dir:
        logger.info(
            "Using the experiment directory established by `weightslab start`: "
            "%s (no root_log_dir configured and WEIGHTSLAB_ROOT_LOG_DIR is not "
            "set in this process).", marker_dir)
        return marker_dir
    tmp_dir = tempfile.mkdtemp()
    logger.warning(
        "No root_log_dir configured, no WEIGHTSLAB_ROOT_LOG_DIR, and no "
        "experiment directory recorded by `weightslab start` — this run will "
        "write to the throwaway directory %s. Checkpoints, reports and the "
        "notebook will NOT be where the UI looks for them. Start the UI first "
        "(`weightslab start`), or set root_log_dir in your config.", tmp_dir)
    return tmp_dir


# Get global dataframe proxy (auto-updated when ledger registers real manager)
DATAFRAME_M = None
# Savers that already said no data is wrapped (see _no_data_wrapped)
_WARNED_NO_DATA = set()
# Global registry for custom signals
_REGISTERED_SIGNALS = {}
_REACTIVE_FIRED = {}   # signal_name -> step it last fired at (per-step dedup)


def _adopted_root_log_dir(configured):
    """The experiment folder a session on ``root_log_dir`` works in: when that
    is a folder holding experiment folders, the one its checkpoint manager
    adopted. The per-sample state (last signal values, predictions) is there
    too; next to the parent folder, a new and empty store was opened."""
    manager = get_checkpoint_manager()
    try:
        opened = {manager.given_root_log_dir, *manager.discovered_root_dirs}
        if os.path.abspath(str(configured)) in map(str, opened):
            return str(manager.root_log_dir)
    except Exception:   # no manager yet
        pass
    return configured


def _gather_inputs_fresh(lg, inputs, ids, step, fresh_cache=None):
    """``{name: (B,) array}`` if every input has a value at *step* for every id,
    else ``None`` (value AT step, not latest — a lagging worker still gathers it).
    Reads via ``query_per_sample_at_step`` (O(batch), cached).

    *fresh_cache*: in-memory values fired this pass — read them so the pass
    persists once at the end, not per signal."""
    cols = {}
    for inp in inputs:
        if fresh_cache is not None and inp in fresh_cache:
            cols[inp] = fresh_cache[inp]
            continue
        # A reactive-derived input lives only in fresh_cache this pass (it's not
        # in the ledger at this step until the end-of-pass persist). If it's not
        # there yet, skip — don't query the ledger (a guaranteed-miss flush).
        _m = getattr(_REGISTERED_SIGNALS.get(inp), '_wl_signal_meta', {})
        if _m.get('inputs'):
            return None
        at = {int(sid): val for sid, val in lg.query_per_sample_at_step(inp, ids, step)}
        for sid in ids:
            if sid not in at:
                return None
        cols[inp] = np.array([at[sid] for sid in ids], dtype=float)
    return cols


def _react_dependents(seed_names, batch_ids, step, origin='train'):
    """Reactive signal firing. When the signals in *seed_names* were just logged,
    fire any ``@wl.signal(inputs=[...])`` whose inputs are now ALL present at
    *step* — order-independently, regardless of which input arrived last. Each
    fired signal is itself a seed (chaining) and fires at most once per step.
    Inputs are read from the logger, so ingested signals must be logged."""
    _warn_on_signal_cycles()  # lazy, once/process — fires even with no wl.serve
    if batch_ids is None:
        return
    try:
        ids = [int(u) for u in (batch_ids.detach().cpu().numpy()
                                if hasattr(batch_ids, 'detach') else batch_ids)]
    except Exception:
        return
    lg = get_logger()
    if lg is None:
        return
    try:
        df_proxy = get_dataframe()
    except Exception:
        df_proxy = None

    def dependents_of(nm):
        for name, func in list(_REGISTERED_SIGNALS.items()):
            meta = getattr(func, '_wl_signal_meta', {})
            inputs = meta.get('inputs')
            if inputs and nm in inputs:
                yield name, func, meta, inputs

    # Fired this pass; kept in-memory so chains read without a ledger round-trip
    # and the whole pass persists in ONE save_signals (not one write per signal).
    fired = {}          # {name: (B,) array}
    fired_log = {}      # {name: log flag}
    queue = list(seed_names)
    while queue:
        logged = queue.pop()
        for name, func, meta, inputs in dependents_of(logged):
            if _REACTIVE_FIRED.get(name) == step:
                continue
            every = meta.get('compute_every_n_steps', 1) or 1
            if step % every != 0:
                continue
            cols = _gather_inputs_fresh(lg, inputs, ids, step, fresh_cache=fired)
            if cols is None:
                continue  # inputs not all fresh yet — a later log will re-trigger
            _REACTIVE_FIRED[name] = step
            try:
                if meta.get('batched'):
                    bctx = BatchSignalContext(sample_ids=ids, subscribed_values=cols[inputs[0]],
                                              logger=lg, dataframe=df_proxy, origin=origin, step=step,
                                              inputs=cols)
                    res = func(bctx)
                    vals = res.tolist() if hasattr(res, 'tolist') else list(res)
                else:
                    vals = []
                    for i, sid in enumerate(ids):
                        ctx = SignalContext(sample_id=sid, subscribed_value=float(cols[inputs[0]][i]),
                                            logger=lg, dataframe=df_proxy, origin=origin, step=step,
                                            inputs={k: float(cols[k][i]) for k in cols})
                        vals.append(func(ctx))
                vals = [float(x) for x in vals]
            except StaleSignalError:
                raise
            except Exception as e:
                logger.debug(f"reactive signal '{name}' failed: {e}")
                continue
            fired[name] = np.asarray(vals, dtype=float)
            fired_log[name] = bool(meta.get('log', True))
            queue.append(name)

    # One persist for all signals fired this pass. step=step attributes values to
    # the firing step (matters when the worker lags). _react=False: no re-dispatch.
    if fired:
        try:
            _logged = {n: v.tolist() for n, v in fired.items() if fired_log.get(n, True)}
            _unlogged = {n: v.tolist() for n, v in fired.items() if not fired_log.get(n, True)}
            if _logged:
                save_signals(signals=_logged, batch_ids=ids, step=step, log=True, _react=False)
            if _unlogged:
                save_signals(signals=_unlogged, batch_ids=ids, step=step, log=False, _react=False)
        except Exception as e:
            logger.debug(f"reactive batched persist failed: {e}")


def _detect_signal_cycles():
    """Cycles in the reactive ``inputs`` graph, each as a name list ending where
    it began. Only edges to other registered signals count (base metrics are
    leaves). A signal in a cycle never fires — surfacing it beats silent no-fire."""
    graph = {}
    for name, func in _REGISTERED_SIGNALS.items():
        meta = getattr(func, '_wl_signal_meta', {})
        inputs = meta.get('inputs') or []
        graph[name] = [dep for dep in inputs if dep in _REGISTERED_SIGNALS]  # depends-on edges
    WHITE, GREY, BLACK = 0, 1, 2
    color = {n: WHITE for n in graph}
    stack, cycles, seen = [], [], set()

    def dfs(n):
        color[n] = GREY
        stack.append(n)
        for dep in graph.get(n, ()):
            if color.get(dep) == GREY:                 # back-edge → cycle
                cyc = stack[stack.index(dep):] + [dep]
                key = frozenset(cyc)
                if key not in seen:
                    seen.add(key)
                    cycles.append(cyc)
            elif color.get(dep) == WHITE:
                dfs(dep)
        stack.pop()
        color[n] = BLACK

    for n in graph:
        if color[n] == WHITE:
            dfs(n)
    return cycles


_SIGNAL_CYCLE_CHECKED = False


def _warn_on_signal_cycles(force=False):
    """Warn once per process for each reactive cycle. Fired from start_training
    and the first dispatch (so it works headless). Warns, doesn't raise."""
    global _SIGNAL_CYCLE_CHECKED
    if _SIGNAL_CYCLE_CHECKED and not force:
        return
    _SIGNAL_CYCLE_CHECKED = True
    for cyc in _detect_signal_cycles():
        logger.warning(
            "WeightsLab reactive signals: circular dependency %s — these signals "
            "will NEVER fire (each waits on the other's value, which never becomes "
            "fresh). Break the cycle in their @wl.signal(inputs=[...]).",
            " -> ".join(cyc))


# --- optional signal-worker thread: run reactive dispatch off the train thread -
_SIGNAL_WORKER = {"q": None, "thread": None}


def _signal_worker_enabled():
    try:
        return bool(get_hyperparams().get("ledger_signal_worker", False))
    except Exception:
        return False


def _ensure_signal_worker():
    if _SIGNAL_WORKER["thread"] is not None and _SIGNAL_WORKER["thread"].is_alive():
        return _SIGNAL_WORKER["q"]
    q = _queue.Queue()

    def _worker():
        while True:
            job = q.get()
            if job is None:
                q.task_done()
                break
            seed_names, ids, step, origin = job
            try:
                _react_dependents(seed_names, ids, step, origin)
            except Exception as e:
                logger.debug(f"signal worker job failed: {e}")
            finally:
                q.task_done()

    t = threading.Thread(target=_worker, name="WL-Signal-Worker", daemon=True)
    t.start()
    _SIGNAL_WORKER["q"] = q
    _SIGNAL_WORKER["thread"] = t
    return q


def _dispatch_or_enqueue(seed_names, batch_ids, step, origin):
    """Reactive dispatch: inline on the train thread, or handed to the signal
    worker thread when ``ledger_signal_worker`` is set. The seed signals are
    already logged synchronously, so the worker only defers the derived compute
    + persistence — the inputs it reads are already in the ledger."""
    if not _signal_worker_enabled():
        _react_dependents(seed_names, batch_ids, step, origin)
        return
    try:
        ids = [int(u) for u in (batch_ids.detach().cpu().numpy()
                                if hasattr(batch_ids, 'detach') else batch_ids)]
    except Exception:
        return
    _ensure_signal_worker().put((list(seed_names), ids, step, origin))


def drain_signals():
    """Block until the signal-worker thread has processed all queued reactive
    jobs. Called automatically by :func:`write_dataframe`; call it manually
    before reading signals mid-run when ``ledger_signal_worker`` is enabled."""
    q = _SIGNAL_WORKER["q"]
    if q is not None:
        q.join()

# Evaluation function registered via the @wl.eval_fn decorator.
_REGISTERED_EVAL_FN: Optional[Any] = None
_EVAL_WORKER_LOCK = threading.Lock()
_EVAL_WORKER_THREAD: Optional[threading.Thread] = None


class StaleSignalError(RuntimeError):
    """Raised when a signal ingests another signal that is not *fresh* — i.e. the
    ingested signal has no value at the current step (it was not logged, or was
    written after the trigger this step). See ``SignalContext.latest`` /
    ``BatchSignalContext.latest`` (``require_fresh=True``) and
    ``@wl.signal(ingests=[...])``."""
    pass


class SignalContext:
    """
    Unified context object for WeightsLab signals.
    Carries all available metadata for a single sample during computation.
    """
    def __init__(self, sample_id, dataframe, data=None, subscribed_value=None, logger=None, origin=None,
                 step=None, logits=None, preds=None, targets=None, inputs=None):
        self.sample_id = sample_id
        self.dataframe = dataframe
        self.data = data
        self.subscribed_value = subscribed_value
        self.logger = logger
        self.origin = origin
        self.step = step          # step the trigger fired at (for freshness checks)
        self.logits = logits      # this sample's raw model output row (subscribe_to path)
        self.preds = preds
        self.targets = targets
        # Current-step value of each declared @wl.signal(inputs=[...]) input for
        # THIS sample, keyed by signal name: ``ctx.inputs["sig/entropy"]``. Empty
        # for signals that don't declare inputs (e.g. the subscribe_to path).
        self.inputs = inputs if inputs is not None else {}

    @property
    def image(self) -> Optional[np.ndarray]:
        """
        Standardized access to image data.
        Automatically converts 'ctx.data' (tensor, array, or path) to an HWC uint8 numpy image.

        Supports:
            - PyTorch Tensors (any device)
            - NumPy Arrays (CHW or HWC)
            - Scaling from [0, 1] to [0, 255]
        """
        if self.data is None:
            return None

        # 1. Handle Tensors & Base Conversion
        img = self.data
        if hasattr(img, "cpu") and hasattr(img, "numpy"):
            img = img.detach().cpu().numpy()

        img_np = np.asanyarray(img)

        # 2. Basic Shape Normalization
        # If it's a single-channel image (H, W) -> (H, W, 1)
        if img_np.ndim == 2:
            img_np = img_np[:, :, np.newaxis]

        # 3. Transpose check: (C, H, W) -> (H, W, C)
        # We assume if the first dim is 1 or 3 and it's much smaller than others, it's CHW
        if img_np.ndim == 3 and img_np.shape[0] in [1, 3] and img_np.shape[0] < img_np.shape[1]:
            img_np = img_np.transpose(1, 2, 0)

        # 4. Data Type & Scaling
        if np.issubdtype(img_np.dtype, np.floating):
            # Safe scale [0, 1] -> [0, 255]
            if img_np.max() <= 1.05:
                img_np = (img_np * 255).clip(0, 255).astype(np.uint8)
            else:
                img_np = img_np.astype(np.uint8)

        return img_np

    @property
    def points(self) -> Optional[np.ndarray]:
        """
        Standardized access to point cloud data.
        Returns (N, 3) or (N, 4) numpy array if ctx.data represents a point cloud.
        """
        if self.data is None:
            return None

        data = self.data
        if hasattr(data, "cpu") and hasattr(data, "numpy"):
            data = data.detach().cpu().numpy()

        arr = np.asanyarray(data)

        # Heuristic for point cloud: 2D array where last dim is 3 (XYZ) or 4 (XYZI)
        if arr.ndim == 2 and arr.shape[1] in [3, 4]:
            return arr

        return None

    @property
    def is_static(self) -> bool:
        """True if running in pre-computation/static mode."""
        return self.data is not None

    @property
    def is_dynamic(self) -> bool:
        """True if running during training (triggered by a metric)."""
        return self.subscribed_value is not None

    def latest(self, signal_name, default=float("nan"), require_fresh=False):
        """Most recent value of ANOTHER signal for THIS sample. Lets a signal
        ingest several other signals: read each with ``ctx.latest(name)`` and
        combine. Returns *default* if the signal has no value yet.

        With ``require_fresh=True`` this raises if the ingested signal has no
        value at the current step (``self.step``) — i.e. it was not logged, or
        was written after (not before) the trigger this step.
        """
        if self.logger is None:
            return default
        rows = self.logger.query_per_sample(signal_name, sample_ids=[self.sample_id])
        if require_fresh and (not rows or self.step is None or rows[-1][1] != self.step):
            raise StaleSignalError(
                f"ingested signal '{signal_name}' is not fresh at step {self.step} for "
                f"sample {self.sample_id} (log it with log=True and write it BEFORE the "
                f"subscribing signal fires).")
        return rows[-1][2] if rows else default   # rows ordered by seq -> last is newest


class BatchSignalContext:
    """Batched context for a vectorized ``@wl.signal(batched=True)``.

    Instead of one :class:`SignalContext` per sample, a batched signal receives
    the whole batch at once: ``sample_ids`` and ``subscribed_values`` are arrays
    of length B, so the signal computes over all samples with vector ops and
    returns one array of length B. It also exposes **batched** ledger reads
    (:meth:`history` runs a single query for the whole batch instead of one query
    per sample), which is where the large speed-ups come from.
    """
    def __init__(self, sample_ids, subscribed_values, logger=None, dataframe=None, origin=None,
                 step=None, logits=None, preds=None, targets=None, inputs=None):
        self.sample_ids = [int(s) for s in sample_ids]          # length B
        self.subscribed_values = np.asarray(subscribed_values, dtype=float)  # (B,)
        self.logger = logger
        self.dataframe = dataframe
        self.origin = origin
        self.step = step          # step the trigger fired at (for freshness checks)
        # Raw model output for this batch (subscribe_to path): logit-derived
        # signals compute from these, no save_signals. None on the inputs=[...] path.
        self.logits = logits      # (B, C)
        self.preds = preds
        self.targets = targets
        # Current-step values of each declared @wl.signal(inputs=[...]) input for
        # the whole batch, keyed by signal name: ``ctx.inputs["sig/entropy"]`` is a
        # ``(B,)`` array aligned to ``sample_ids``. Populated by the reactive
        # dispatch; empty for signals that don't declare inputs.
        self.inputs = inputs if inputs is not None else {}

    def history(self, signal_name):
        """Per-sample history of *signal_name* for every sample in the batch, in
        a SINGLE ledger query. Returns ``{sample_id: [values in step order]}``
        (empty list for samples with no history yet)."""
        out = {s: [] for s in self.sample_ids}
        if self.logger is None:
            return out
        # Read the bounded in-memory tail: O(batch). The full-history query this
        # replaced scanned the entire per_sample table on every call (140ms at
        # 20M rows, once per step, growing without bound).
        if not os.environ.get("WL_HISTORY_FROM_DB"):
            recent = self.logger.recent_per_sample(signal_name, self.sample_ids)
            for s in self.sample_ids:
                vals = recent.get(s)
                if vals:
                    out[s] = list(vals)
            return out
        # query_per_sample accepts a list of ids -> one scan for the whole batch.
        for sid, step, val, _ in self.logger.query_per_sample(signal_name, sample_ids=self.sample_ids):
            out.setdefault(int(sid), []).append(val)   # rows already ordered by seq (= step order)
        return out

    def latest(self, signal_name, default=float("nan"), require_fresh=False):
        """Most recent value of ANOTHER signal for each sample in the batch, in a
        single batched query. ``(B,)`` array aligned to ``self.sample_ids``. Use
        this to build a signal that ingests several other signals — call it once
        per input signal, then combine the arrays with vector ops.

        With ``require_fresh=True`` this raises unless EVERY sample has a value of
        *signal_name* at the current step (``self.step``) — catching a stale
        ingest (input not logged, or written after the trigger this step).
        """
        last = {}
        if self.logger is not None:
            for sid, step, val, _ in self.logger.query_per_sample(signal_name, sample_ids=self.sample_ids):
                last[int(sid)] = (step, val)   # rows ordered by seq -> last assignment wins
        if require_fresh:
            stale = [s for s in self.sample_ids
                     if s not in last or self.step is None or last[s][0] != self.step]
            if stale:
                raise StaleSignalError(
                    f"ingested signal '{signal_name}' is not fresh at step {self.step} for "
                    f"{len(stale)}/{len(self.sample_ids)} sample(s) (e.g. {stale[:3]}). Log it "
                    f"with log=True and write it BEFORE the subscribing signal fires.")
        return np.array([last.get(s, (None, default))[1] for s in self.sample_ids], dtype=float)


# #####################################################################################################################
# WEIGHTSLAB INTERNAL FUNCTIONS FOR LOGGING, SIGNAL EXTRACTION, WRAPPING, ETC. (not typically called directly by users)
# #####################################################################################################################

def _update_log_directory(new_log_dir: str = None):
    """Relocate the session log into the experiment's ``weightslab_logs/``.

    Logging is configured at ``import weightslab``, before any experiment
    directory is known, so the session log starts in ``$WEIGHTSLAB_ROOT_LOG_DIR``
    or a temp directory. This moves it under the ``root_log_dir`` that actually
    won — otherwise a run whose ``root_log_dir`` came from the config dict (the
    usual case) leaves its whole log behind in ``%TEMP%`` and the experiment
    directory has no log at all.

    Args:
        new_log_dir: The resolved experiment root. Falls back to the registered
            hyperparameters' ``root_log_dir`` when omitted.
    """
    root_log_dir = new_log_dir
    if not root_log_dir:
        try:
            root_log_dir = get_hyperparams().get('root_log_dir')
        except Exception as e:
            logger.debug(f"Could not read root_log_dir from hyperparameters: {e}")
    if not root_log_dir:
        return
    try:
        # Same layout setup_logging uses, so the file never moves between two
        # different conventions and whoever is tailing it keeps seeing it grow.
        set_log_directory(experiment_log_dir(root_log_dir))
    except Exception as e:
        logger.warning(f"Could not update log directory to {root_log_dir}: {e}")


def _get_age(self):
    return self.current_step


def _get_step(step: int | None = None) -> int:
    """
        Attempt to get the current training step from the model in the ledger, if available. This is used for logging signals with the correct global step.
        The function will try multiple approaches to find a valid step value:
        1. Try to get the model from the ledger and access `get_age()` if
              available (preferred for models that track age/step internally).
        2. If `get_age()` is not available, try to access `current_step` attribute on the model (common pattern for external checkpoint managers).
        3. If neither is available, fall back to 0 or the provided step argument
                and add a `current_step` attribute to the model for future tracking.

        TODO (GP): Still not sure because if train and loss computed, then model age at loss value is currently model age minus 1. However, if we start first by evaluation, here model age is 0 as not trained yet. ? To check
    """
    # Fallback: if get_model() failed (e.g. ambiguity), try to find a valid model
    m = None
    full_list = list_models()
    if full_list:
        # Prefer "experiment" or "main" or the first one
        if 'experiment' in full_list:
            m = get_model('experiment')
        elif 'main' in full_list:
            m = get_model('main')
        else:
            m = get_model(full_list[0])

    # A name in list_models() can be an empty placeholder proxy (any get_model()
    # read creates one). Such a handle has no age, and caching current_step on it
    # would pin every later signal to the first step it ever saw — which is what
    # flattened the x-axis of logger-only integrations. Ignore it and let the
    # caller's `step` stand.
    if m is not None and ledgers.Proxy.is_proxy(m) and not m.is_set():
        m = None

    if m is not None:
        # Safe attribute access (handle Proxy returning None for missing attr)
        if hasattr(m, 'get_age'):
            val = m.get_age() -1 # At this point, model already saw one batch, except if we started by evaluation
            if val is not None:
                step = max([int(val), 0]) # Use age-1 as step to reflect completed step; ensure non-negative

        elif hasattr(m, 'current_step'):
            val = m.current_step

            if val is not None:
                step = max([int(val), 0]) # Use current_step-1 as step to reflect completed step; ensure non-negative

            elif step is not None:
                # step = step # fallback to provided step
                m.current_step = step # add current_step attribute to model for future tracking

            m.get_age = types.MethodType(_get_age, m) # To make a proper bound method so `self` is passed correctly, we use types.MethodType

        elif step is not None:
            # If model doesn't have current_step, force it to 0 or try to infer from checkpoint manager
            m.current_step = step # add current_step attribute to model for future tracking
            m.get_age = types.MethodType(_get_age, m) # To make a proper bound method so `self` is passed correctly, we use types.MethodType

    elif step is None:
        # No model wrapped and no `step=` given: use the count of guarded
        # training steps (a point without a step can't be logged at all).
        step = _training_guard.current_step_without_model()

    return step


def _no_data_wrapped(caller: str) -> bool:
    """True when no dataset is wrapped, so there is no sample row to write to
    (said once per *caller*). An empty ledger Proxy equals None."""
    if DATAFRAME_M != None:  # noqa: E711
        return False
    if caller not in _WARNED_NO_DATA:
        _WARNED_NO_DATA.add(caller)
        logger.warning(
            f"{caller}: no data is wrapped, so its per-sample values are not stored (curves still are). "
            "Wrap the dataset with wl.watch_or_edit(dataset, flag='data') to keep them.")
    return True


def _extract_scalar_from_tensor(batch_scalar: th.Tensor | np.ndarray, out: th.Tensor | np.ndarray = None, ids: th.Tensor = None) -> tuple[float | None, th.Tensor | np.ndarray | None]:
    # extract scalar
    scalar = None
    try:
        # 1. Use manual batch scalar if provided (preferred for complex loss outputs)
        if batch_scalar is not None:
            if isinstance(batch_scalar, th.Tensor):
                batch_scalar = batch_scalar.detach().cpu()
                if batch_scalar.ndim == 0:
                    scalar = float(batch_scalar.item())
                else:
                    scalar = float(batch_scalar.mean().item())
            elif isinstance(batch_scalar, (dict, list)):
                # If it's already a dict/list, we assume it's pre-processed or a multi-signal object
                # Attempt to extract a mean if it's a list of numbers, otherwise skip scalar extraction
                try:
                    import numpy as _np
                    _tmp = _np.array(batch_scalar)
                    if _tmp.dtype.kind in 'fiu':
                        scalar = float(_tmp.mean())
                        if not isinstance(batch_scalar, dict):
                            batch_scalar = _tmp
                except Exception:
                    pass
            else:
                try:
                    import numpy as _np
                    _tmp = _np.array(batch_scalar)
                    scalar = float(_tmp.mean())
                    batch_scalar = _tmp
                except Exception:
                    pass
            # Merged batch scalar with ids. Vectorize the tensor->python
            # conversion: one .tolist() (a single device sync) instead of a
            # per-element .item() in a comprehension (B device syncs + B python
            # calls). This is on the per-step hot path — profiling showed the
            # per-element version was a top self-time cost.
            if isinstance(batch_scalar, (th.Tensor, np.ndarray)) and ids is not None and len(batch_scalar) == len(ids):
                _vals = (batch_scalar.detach().cpu().tolist() if isinstance(batch_scalar, th.Tensor)
                         else np.asarray(batch_scalar).tolist())
                if isinstance(ids, th.Tensor):
                    _keys = ids.detach().cpu().tolist()
                elif isinstance(ids, np.ndarray):
                    _keys = ids.tolist()
                else:
                    _keys = list(ids)
                batch_scalar = dict(zip(_keys, _vals))
        # 2. Otherwise fall back to extracting from 'out'
        elif out is not None:
            if isinstance(out, th.Tensor):
                batch_scalar = out.detach().cpu()
                if batch_scalar.ndim == 0:
                    scalar = float(batch_scalar.item())
                else:
                    scalar = float(batch_scalar.mean().item())
            else:
                try:
                    import numpy as _np
                    batch_scalar = _np.array(out)
                    scalar = float(batch_scalar.mean())
                except Exception:
                    pass
            # Merged batch scalar with ids
            batch_scalar = {ids[i].item() if isinstance(ids, th.Tensor) else ids[i]: batch_scalar[i].item() for i in range(len(batch_scalar))}
    except Exception:
        pass

    return scalar, batch_scalar


def _log_signal(scalar: float, signal_per_sample: dict, reg_name: str, step: int = 0, **kwargs) -> None:
    """
        Log the given scalar signal to the registered logger in the ledger, if available and logging is enabled.

        Args:
            scalar (float): The scalar value to log.
            signal_per_sample (dict): A dictionary containing per-sample signals.
            reg_name (str): The registration name of the signal, used as the key in logging.
            step (int, optional): The current training step to log as global_step. Defaults to 0.
            kwargs (dict, optional): Additional keyword arguments that may contain logging preferences. Defaults to {}.
    """
    # Check if logging is enabled
    if not kwargs.get('log', True):
        return

    # log if requested and logger present
    if scalar is not None:
        try:
            # try to get a ledger-registered logger
            logger = None
            try:
                logger = get_logger()
            except Exception:
                try:
                    logger = get_logger('main')
                except Exception:
                    logger = None

            if logger is not None and hasattr(logger, 'add_scalars'):
                # Add to logger
                logger.add_scalars(
                    reg_name,
                    {reg_name: scalar},
                    global_step=step,
                    signal_per_sample=signal_per_sample,
                    aggregate_by_step=kwargs.get('per_sample', True) # Aggregate per-sample signals by step for logging if per_sample is True,
                )
        except Exception:
            traceback.print_exc()
            pass


def _move_to_cpu(value: Any) -> Any:
    """Recursively move tensor containers to CPU."""
    if isinstance(value, th.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _move_to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_move_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_move_to_cpu(v) for v in value)
    return value


def _release_gpu_resources() -> None:
    """Best-effort migration of tracked Torch objects to CPU and CUDA cache cleanup."""
    try:
        model_names = list_models() or []
    except Exception:
        model_names = []

    for model_name in model_names:
        try:
            model_obj = get_model(model_name)

            # Try direct module first
            if hasattr(model_obj, 'to') and callable(getattr(model_obj, 'to')):
                model_obj.to('cpu')

            # Fallback for wrappers exposing an inner model/module
            inner_model = getattr(model_obj, 'model', None)
            if inner_model is not None and hasattr(inner_model, 'to') and callable(getattr(inner_model, 'to')):
                inner_model.to('cpu')

            module = getattr(model_obj, 'module', None)
            if module is not None and hasattr(module, 'to') and callable(getattr(module, 'to')):
                module.to('cpu')
        except Exception as e:
            logger.debug(f"Could not move model '{model_name}' to CPU: {e}")

    try:
        optimizer = get_optimizer()
        if optimizer is not None and hasattr(optimizer, 'state'):
            for _, state in optimizer.state.items():
                if isinstance(state, dict):
                    for key, value in state.items():
                        state[key] = _move_to_cpu(value)
    except Exception as e:
        logger.debug(f"Could not move optimizer state to CPU: {e}")

    # Clean cached data and free memory
    try:
        gc.collect()
    except Exception:
        pass

    cuda_module = getattr(th, 'cuda', None)
    if cuda_module is not None:
        try:
            cuda_initialized = bool(
                hasattr(cuda_module, 'is_initialized') and cuda_module.is_initialized()
            )
        except Exception:
            cuda_initialized = False

        # Important: avoid creating a fresh CUDA context just for cleanup,
        # which can reserve baseline VRAM in idle keep-serving mode.
        if cuda_initialized:
            try:
                cuda_module.empty_cache()
            except Exception as e:
                logger.debug(f"Could not empty CUDA cache: {e}")
            try:
                cuda_module.ipc_collect()
            except Exception:
                pass


@functools.lru_cache(maxsize=128)
def _fwd_params(fn):
    """Return the frozenset of parameter names accepted by *fn*. Cached per function."""
    try:
        return frozenset(inspect.signature(fn).parameters)
    except (ValueError, TypeError):
        return frozenset()

_WL_KWARGS = ('flag', 'batch_ids', 'group_id', 'preds', 'signals', 'targets', 'step')


def wrappered_fwd(original_forward, kwargs, reg_name, *a, **kw):
    """
        Wrapper for forward methods to log and save statistics.
        Args:
            original_forward (Callable): The original forward method.
            kwargs (dict): The keyword arguments passed to the forward method.
            reg_name (str): The registration name of the signal.
        Returns:
            The output of the original forward method.
    """

    # Pop WL-specific kwargs only when original_forward doesn't accept them,
    # so that forwards that declare e.g. batch_ids/preds receive them as usual.
    fwd_params = _fwd_params(original_forward)
    wl_kw = {k: kw.pop(k) for k in _WL_KWARGS if k in kw and k not in fwd_params}

    # Extract torch function parameters
    _ = wl_kw.get('flag')
    # Kept in-memory for ctx.logits (logit-derived signals); NOT persisted unless
    # ledger_store_preds_raw is set (see the gated save_signals below).
    preds_raw = a[0] if len(a) > 0 else None

    # User parameters
    batch_ids = wl_kw.get('batch_ids')
    # Snapshot the SAMPLE-level ids now. The per_instance branch below rebinds
    # batch_ids to one entry per annotation (detection/segmentation), which is
    # the right thing for save_instance_signals but would silently break the
    # projection's positional feature<->id pairing, since the forward hook saw
    # one feature row per SAMPLE.
    sample_batch_ids = batch_ids
    group_ids = wl_kw.get('group_id')
    batch_scalar = wl_kw.get('signals')
    preds = wl_kw.get('preds')
    targets = wl_kw.get('targets') if 'targets' in wl_kw else None

    # Make sure we always have targets if they are passed positionally (for backward compatibility), but allow them to be overridden by keyword if both are present
    targets = a[1] if len(a) > 1 and targets is None else targets

    # Original forward of the signal
    out = original_forward(*a, **kw)

    # discarded samples/tainted groups from the loss tensor.
    origin = kw.get('origin') or kwargs.get('origin') or get_active_origin()

    if origin and batch_ids is not None and hasattr(out, 'device') and out.ndim > 0:
        try:
            # Multi-sample Group Masking
            if group_ids is not None:
                mask = get_active_group_mask(group_ids, origin).to(out.device)
                if len(mask) == len(out):
                    out = out * mask

            # Per-sample Individual Masking
            else:
                mask = get_active_sample_mask(batch_ids, origin).to(out.device)
                if len(mask) == len(out):
                    out = out * mask
        except Exception as e:
            logger.debug(f"Automatic backend discard masking failed: {e}")

    # Per-instance handling: extract instance values + batch_idx mapping
    # and save per-annotation to dataframe. `out` may be a dict
    # {'instance', 'sample', 'batch'} or a flat tensor of instance values.
    per_instance = kwargs.get('per_instance', False)
    instance_values = None
    instance_batch_idx = None
    if per_instance:
        # Resolve instance tensor (dict from PerInstanceDetectionLoss, or flat tensor from PerInstanceIoU)
        if isinstance(out, dict) and 'instance' in out:
            instance_values = out['instance']
        else:
            instance_values = out

        if instance_batch_idx is None and 'batch_idx' in kw:
            instance_batch_idx = kw['batch_idx']
        elif instance_batch_idx is None and targets is not None and isinstance(targets, list):
            instance_batch_idx = [i for i, tars in enumerate(targets) for _ in tars] # Auto determine batch_idx from targets if not explicitly provided (assumes targets is list of lists of annotations)
        else:
            instance_batch_idx = ledgers.get_dataframe()._df.loc[batch_ids].index.get_level_values(1).tolist() # Query directly instance_ids related and ordered to the samples_ids in the batch
            batch_ids = ledgers.get_dataframe()._df.loc[batch_ids].index.get_level_values(0).tolist()

    # If output is a dict (from PerInstanceDetectionLoss), pick 'sample'
    # for downstream per-sample logging while keeping the original dict for
    # the caller (so they can still use out['batch'] for backward).
    out_original = out
    if isinstance(out, dict):
        if 'sample' in out:
            out = out['sample']
        elif 'instance' in out:
            out = out['instance']

    if kwargs.get('per_sample', False) and not isinstance(out, dict):
        if hasattr(out, 'ndim') and out.ndim > 1:
            out = out.mean(dim=tuple(range(1, out.ndim))) # Reduce to [B,]0

    # Extract scalar from tensor
    scalar, batch_scalar = _extract_scalar_from_tensor(batch_scalar, out, batch_ids)

    # Log if requested. A registered model's age always wins; the caller's
    # ``step=`` is the fallback, which is what makes wrapped signals usable
    # without the model level (logger-only integrations).
    step = _get_step(wl_kw.get('step'))

    # Save per-instance values to dataframe with annotation_id
    if per_instance and instance_values is not None:
        try:
            save_instance_signals(
                signals={reg_name: instance_values},
                batch_ids=batch_ids,
                batch_idx=instance_batch_idx,
                targets=targets,
                step=step,
                log=False, # already logged sample-level above
            )
        except Exception as e:
            traceback.print_exc() if os.environ.get('WEIGHTSLAB_LOG_LEVEL') == 'DEBUG' else None
            logger.debug(f"Per-instance signal save failed for {reg_name}: {e}")
    else:
        _log_signal(scalar, batch_scalar, reg_name, step=step, **kwargs)

    # Live 3-D projection. The forward hook captured this batch's penultimate
    # features but cannot see sample ids; we have the ids but not the
    # activations. Both describe the same batch in the same order, so this is
    # where they get paired -- the same arrangement ctx.logits already uses.
    # No-op (one attribute read) unless a projection is attached.
    _projection_observe_batch(sample_batch_ids, step)

    # CHECK FOR SUBSCRIBERS (Dynamic Signals)
    # Allows @wl.signal(subscribe_to="metric_name")
    dynamic_updates = {}
    ids_np = None
    if batch_ids is not None:
        if hasattr(batch_ids, 'detach'):
            ids_np = batch_ids.detach().cpu().numpy()
        else:
            try:
                # Handle list of tensors (common in Siamese/multi-output)
                ids_np = np.array([i.detach().cpu().numpy() if hasattr(i, 'detach') else i for i in batch_ids])
            except Exception:
                ids_np = np.asarray(batch_ids)

    if ids_np is not None:
         # Identify Subscribers for this specific signal (reg_name)
         subscribers = []
         for name, func in _REGISTERED_SIGNALS.items():
             meta = getattr(func, '_wl_signal_meta', {})
             if meta.get('subscribe_to') == reg_name:
                 subscribers.append((name, func))

         if subscribers:
             # Resolve generic value vector
             val_tensor = out
             if hasattr(val_tensor, 'detach'):
                  val_tensor = val_tensor.detach().cpu().numpy()
             else:
                  val_tensor = np.asarray(val_tensor)

             # Need (B,) vector for per-sample signals
             val_vec = None
             if val_tensor.ndim > 1:
                  val_vec = val_tensor.mean(axis=tuple(range(1, val_tensor.ndim)))
             elif val_tensor.ndim == 1:
                  val_vec = val_tensor

             if val_vec is not None and len(val_vec) == len(ids_np):
                 # Attempt to get current step for frequency control
                 current_step = 0
                 try:
                     # Quick check for common model names
                     m = None
                     if 'experiment' in list_models(): m = _gm('experiment')
                     elif 'main' in list_models(): m = _gm('main')

                     if m is not None:
                         val = getattr(m, 'current_step', None)
                         if val is not None: current_step = int(val)
                 except Exception:
                     pass

                 # Get Dataframe Proxy for injection
                 try:
                     df_proxy = get_dataframe()
                 except:
                     df_proxy = None

                 # Iterate subscribers
                 for name, func in subscribers:
                     meta = getattr(func, '_wl_signal_meta', {})
                     compute_every = meta.get('compute_every_n_steps', 1)
                     min_step = meta.get('min_step', 0)

                     # Warm-up gate: don't fire until we've reached min_step
                     # (e.g. a signal that needs enough per-sample history).
                     if current_step < min_step:
                         continue

                     # Frequency Check
                     if current_step % compute_every != 0:
                         continue

                     try:
                         _lg = ledgers.get_logger()
                         ingests = meta.get('ingests') or []
                         if meta.get('batched'):
                             # Vectorized path: build ONE context for the whole
                             # batch and call the signal once. It returns a length-B
                             # array. Avoids B Python calls + B SignalContext allocs,
                             # and lets the signal do batched ledger reads.
                             # inputs= must be populated here too: on the
                             # subscribe_to path the context was built without it,
                             # so b.inputs was {} and any signal declaring
                             # inputs=[...] raised KeyError on every call. The
                             # subscribed signal IS the declared input here, and
                             # its per-sample values are already in val_vec.
                             _decl = meta.get('inputs') or []
                             _sub = meta.get('subscribe_to')
                             _vals = [float(v) for v in val_vec]
                             _bin = {}
                             for _d in _decl:
                                 if _sub is None or _d == _sub or _d == reg_name:
                                     _bin[_d] = _vals
                             bctx = BatchSignalContext(
                                 sample_ids=[int(u) for u in ids_np],
                                 subscribed_values=_vals,
                                 inputs=_bin,
                                 logger=_lg,
                                 dataframe=df_proxy,
                                 origin=kwargs.get('origin', 'train'),
                                 step=step,
                                 logits=preds_raw.detach() if hasattr(preds_raw, 'detach') else preds_raw,
                                 preds=preds.detach() if hasattr(preds, 'detach') else preds,
                                 targets=targets.detach() if hasattr(targets, 'detach') else targets,
                             )
                             # Enforce that declared ingested signals are fresh.
                             for dep in ingests:
                                 bctx.latest(dep, require_fresh=True)
                             res = func(bctx)
                             res = res.tolist() if hasattr(res, 'tolist') else list(res)
                             signal_value = [float(x) for x in res]
                         else:
                             # Validate declared ingests once for the whole batch.
                             if ingests:
                                 _vctx = BatchSignalContext(
                                     sample_ids=[int(u) for u in ids_np],
                                     subscribed_values=[float(v) for v in val_vec],
                                     logger=_lg, step=step)
                                 for dep in ingests:
                                     _vctx.latest(dep, require_fresh=True)
                             batch_res = {}
                             for i, uid in enumerate(ids_np):
                                 # Generic 'value' argument
                                 val = float(val_vec[i])

                                 # Unified Context Pattern
                                 _lrow = preds_raw[i] if hasattr(preds_raw, '__getitem__') and preds_raw is not None else None
                                 ctx = SignalContext(
                                     sample_id=int(uid),
                                     subscribed_value=val,
                                     logger=_lg,
                                     dataframe=df_proxy,
                                     origin=kwargs.get('origin', 'train'),
                                     step=step,
                                     logits=_lrow.detach() if hasattr(_lrow, 'detach') else _lrow,
                                 )
                                 try:
                                     res = func(ctx) # Compute per sample result with unified context
                                 except TypeError:
                                     # Fallback for legacy subscriber functions
                                     res = func(sample_id=int(uid), value=val, dataframe=df_proxy)

                                 batch_res[uid] = res
                             signal_value = list(batch_res.values())
                         dynamic_updates[name] = signal_value
                         if dynamic_updates and meta.get('log', True):
                             logger.debug(f"Dynamic updates computed for signal '{reg_name}': {list(dynamic_updates.keys())}")
                             # Log per-sample keyed by id (dict), not a bare list —
                             # else it reaches the dataframe but not the logger's
                             # per_sample table, and reactive dependents can't read it.
                             _sv = {int(ids_np[i]): float(signal_value[i]) for i in range(len(ids_np))}
                             _log_signal(sum(signal_value)/len(signal_value), _sv, name, step=step, **kwargs) # Log custom subscribed signals
                     except StaleSignalError:
                         raise  # correctness enforcement: surface, don't swallow
                     except Exception as e:
                         logger.error(f"Dynamic signal {name} failed: {e}")
                         pass # User function error, skip

    # Save statistics if requested and applicable.
    # Skip the per-sample save path when per_instance=True — instance values
    # don't map 1:1 to batch_ids, so they're saved separately above via
    # save_instance_signals (keyed by (sample_id, annotation_id)).
    if not per_instance and ((batch_scalar is not None and batch_ids is not None) or dynamic_updates):
        signals = {
            reg_name: list(batch_scalar.values()) if isinstance(batch_scalar, dict) else batch_scalar.detach().cpu().tolist()
        } if batch_scalar is not None else {}
        if dynamic_updates:
            signals.update(dynamic_updates) # Merge dynamic signals

        preds = detach_to_cpu(preds)
        # preds_raw = detach_to_cpu(preds_raw)

        # Storing preds_raw (the (B,C) logits) every step is costly and only
        # needed for FiftyOne/report drill-down — signals already read them via
        # ctx.logits. Default off (dev disabled it); set the hyperparam to re-enable.
        try:
            _store_preds = bool(get_hyperparams().get('ledger_store_preds_raw', False))
        except Exception:
            _store_preds = False

        # Enqueue signals and data
        save_signals(
            signals=signals,
            batch_ids=batch_ids,
            preds_raw=preds_raw if _store_preds else None,
            preds=preds,
            targets=targets,
            log=False # Already logged above, no need to log again in save_signals; set to False to avoid duplicate logging if save_signals is called separately without logging
        )

    # Seed reactive dispatch with the watched metric AND subscribe_to results, so
    # a chain like conf_r<-entropy<-logits fires without any user save_signals.
    if not per_instance and batch_ids is not None:
        try:
            _seed = [reg_name] + [n for n in dynamic_updates.keys() if n != reg_name]
            _dispatch_or_enqueue(_seed, batch_ids, step, origin or 'train')
        except StaleSignalError:
            raise
        except Exception as e:
            logger.debug(f"reactive dispatch after {reg_name} failed: {e}")

    # Return the original output (dict for per-instance losses so caller can
    # use out['batch'] for backward, tensor for standard per-sample losses).
    return out_original if isinstance(out_original, dict) else out


# ##############################################################################################################
# USER FUNCTION EXPOSED TO SERVE SIGNALS, TAG SAMPLES, ETC. (can be called from training script to manually set)
# ##############################################################################################################

def watch_or_edit(obj: Callable, obj_name: str = None, flag: str = None, **kwargs) -> None:
    """
    Register or wrap an object so WeightsLab can observe and interact with it.

    Args:
        obj: Object to register. Common values are model, dataloader,
            optimizer, logger, metric/loss object, or hyperparameter config.
        obj_name: Optional explicit object name.
        flag: Registration mode. Supported values include ``model``,
            ``dataloader``/``dataset``/``data``, ``optimizer``, ``logger``,
            ``loss``/``metric``/``signal``, and
            ``hp``/``hyperparams``/``parameters``.
        **kwargs: Additional options forwarded to the corresponding wrapper.

    Custom wrapping parameters:
        forced_model_wrapping: Optional, force to load current model and not from a checkpoint.


    Returns:
        A ledger proxy when available, otherwise the wrapped/registered object.

    Raises:
        ValueError: If ``flag`` is missing or unsupported.
    """

    # Sanity check on obj name attribute
    if not hasattr(obj, '__name__'):
        if obj_name is None and 'name' not in kwargs:
            try:
                obj.__name__ = type(obj).__name__
            except Exception:
                if isinstance(obj, Callable):
                    obj.__name__ = str(time.time())
                    logger.warning(
                        "Warning: Watching or editing anonymous object '" +
                        f"{obj.__name__}'."
                    )
        else:
            if hasattr(obj, '__name__'):
                obj.__name__ = obj_name

    # Register logger in backend for model training
    if ledgers.get_logger() == None:
        LoggerQueue()
        logger.info('LoggerQueue for experiment history has been initialized and registered.')

    # Model
    if 'model' in flag.lower() or (hasattr(obj, '__name__') and 'model' in obj.__name__.lower()):
        # Ensure ledger has a placeholder (Proxy) for this name so callers
        # receive a stable handle that will be updated in-place when the
        # real wrapper is registered. `get_model` will create a Proxy if
        # the name is not yet present.
        _model = get_model()

        # Architecture operations require dependencies to be available.
        # Keep backward-compatible behavior by enabling dependency computation
        # unless the caller explicitly disables it.
        forced_model_wrapping = kwargs.pop('forced_model_wrapping', False)

        # Per-step training-dynamics signals (gradient/weight norms, activation
        # stats). Popped here rather than forwarded, because ModelInterface has
        # no business knowing about them: they are hooks ON a wrapped model, not
        # part of what wrapping means. See components/model_signals.py.
        track_signals = kwargs.pop('track_model_signals', False)
        signals_kwargs = {
            key: kwargs.pop(key)
            for key in ('model_signals_every_n_steps', 'model_signals_layer_ids')
            if key in kwargs
        }

        # Live 3-D projection options, popped for the same reason: it is a hook
        # ON a wrapped model, not part of what wrapping means. False opts out;
        # a dict steers layer/dim/cadence; a string is shorthand for
        # {'layer': ...}; absent (or True) means "the env var decides".
        projection_opts = kwargs.pop('projection', None)

        # Now construct the wrapper and let it register into the ledger.
        wrapper = ModelInterface(obj, **kwargs) if forced_model_wrapping or _model == None else _model

        # No rebind here since the model wrapper is designed to be a drop-in replacement for the original model

        if track_signals:
            from weightslab.components.model_signals import METRICS, track_model_signals as _track
            # `True` means "all of them"; a list/tuple narrows the set.
            if track_signals is True:
                metrics = METRICS
            elif isinstance(track_signals, str):
                metrics = (track_signals,)
            else:
                metrics = tuple(track_signals)
            try:
                _track(
                    _model if _model is not None else wrapper,
                    metrics=metrics,
                    every_n_steps=signals_kwargs.get('model_signals_every_n_steps', 1),
                    layer_ids=signals_kwargs.get('model_signals_layer_ids'),
                )
            except Exception as exc:
                # Instrumentation is observability, never a reason a training
                # script fails to start -- the run is still fully usable
                # without these curves.
                logger.warning(f"Could not install model signal tracking: {exc}")

        # Live parametric-UMAP projection of the penultimate features. On by
        # default (WEIGHTSLAB_PROJECTION=0 removes the hook entirely); pass
        # projection={'layer': 'backbone.fc', ...} to steer it, or
        # projection=False to opt this one model out. Same failure contract as
        # the signal tracking above: a projection that cannot install is a lost
        # view, never a failed run.
        if projection_opts is False:
            # One projection per process, and this is THE model now: a hook
            # left from a previous wrap would keep fitting on a model nobody
            # trains, and a checkpoint restore parked for it would be applied
            # to the next one that opts in.
            _detach_projection()
            from weightslab.projection import clear_pending_restore
            clear_pending_restore()
            logger.info("Live projection off for this model (projection=False)")
        else:
            try:
                if isinstance(projection_opts, dict):
                    opts = dict(projection_opts)
                elif isinstance(projection_opts, str):
                    opts = {'layer': projection_opts}
                else:
                    opts = {}
                _attach_projection(obj, layer=opts.pop('layer', None), **opts)
            except Exception as exc:
                logger.warning(f"Could not install live projection: {exc}")

        # Prefer returning the proxy (if one exists) so external callers hold
        # a stable reference that will see updates. If no proxy was
        # obtainable, return the wrapper itself.
        return _model if _model != None else wrapper

    # DataLoader
    elif 'data' in flag.lower() or flag.lower() == 'dataset' or flag.lower() == 'dataloader' or (hasattr(obj, '__name__') and 'data' in obj.__name__.lower()):
        # Ensure ledger has a placeholder (Proxy) for this name so callers
        # receive a stable handle that will be updated in-place when the
        # real wrapper is registered. `get_dataloader` will create a Proxy if
        # the name is not yet present.\[]
        try:
            _dataloader = get_dataloader(kwargs.get('loader_name', DEFAULT_NAME))
        except Exception:
            _dataloader = None

        # Auto-inject root_log_dir from hyperparameters if not provided
        if kwargs is None or 'root_log_dir' not in kwargs:
            try:
                from weightslab.backend.ledgers import resolve_hp_name
                hp_name = resolve_hp_name()
                if hp_name:
                    hp_dict = get_hyperparams(hp_name)

                    # Use root_log_dir from hyperparameters if available (a
                    # read-only viewer keeps its data view in its workspace)
                    from weightslab.backend.ledgers import get_viewer_workspace
                    if get_viewer_workspace():
                        kwargs['root_log_dir'] = get_viewer_workspace()
                    elif isinstance(hp_dict, dict) and 'root_log_dir' in hp_dict:
                        kwargs['root_log_dir'] = _adopted_root_log_dir(hp_dict['root_log_dir'])

                    # Update kwargs with relevant hyperparameters
                    kwargs.update(
                        {
                            u:v for u,v in hp_dict.get('data', {}).get(kwargs.get('loader_name', kwargs.get('name')), {}).items() if u not in kwargs
                        }
                    )

                    # Legacy support: set loader_name from name if not provided
                    if 'loader_name' not in kwargs and 'name' in kwargs:
                        kwargs['loader_name'] = kwargs['name']
            except Exception:
                pass # If we can't get hyperparameters, continue without root_log_dir

        # Now construct the wrapper and let it register into the ledger.
        wrapper = DataLoaderInterface(obj, **kwargs)
        _dataloader.__pl_saved_kwargs = kwargs # Force pytorch lightning compatibility

        # There is not rebind here because obj can be a dataloader or a dataset

        # Prefer returning the _dataloader (if one exists) so external callers hold
        # a stable reference that will see updates. If no _dataloader was
        # obtainable, return the wrapper itself.
        return _dataloader if _dataloader != None else wrapper

    # Optimizer
    elif 'optimizer' in flag.lower() or (hasattr(obj, '__name__') and 'opt' in obj.__name__.lower()):
        # Ensure ledger has a placeholder (Proxy) for this name so callers
        # receive a stable handle that will be updated in-place when the
        # real wrapper is registered. `get_optimizer` will create a Proxy if
        # the name is not yet present.
        try:
            _opt = get_optimizer()
        except Exception:
            _opt = None

        # Now construct the wrapper and let it register into the ledger.
        wrapper = OptimizerInterface(obj, **kwargs)

        # rebind caller,, i.e., in-place update
        _rebind_caller_local(obj, _opt)

        # Prefer returning the proxy (if one exists) so external callers hold
        # a stable reference that will see updates. If no proxy was
        # obtainable, return the wrapper itself.
        return _opt

    # Logger
    elif 'logger' in flag.lower() or (hasattr(obj, '__name__') and 'log' in obj.__name__.lower()):
        # Ensure there's a proxy placeholder if callers already requested the logger
        try:
            _logger = get_logger()
        except Exception:
            _logger = None

        # Register the logger into the ledger. This will update any proxy in-place.
        register_logger(obj)

        # rebind caller,, i.e., in-place update
        _rebind_caller_local(obj, _logger)

        # Return a stable handle (proxy) when available, otherwise the registered logger
        return _logger

    # Signals
    # # Loss
    elif 'loss' in flag.lower() or flag.lower() in ('criterion', 'signal', 'signals', 'watch'):
        # derive registration name from second part of flag if provided
        reg_name = kwargs.get('signal_name', kwargs.get('name'))
        if 'log' not in kwargs:
            kwargs['log'] = True

        # decide how to wrap: loss-like (forward) or metric-like (compute)
        # wrap forward
        try:
            if hasattr(obj, 'forward') and callable(getattr(obj, 'forward')):
                original_forward = obj.forward

                # New forward with logging and save stats
                @functools.wraps(original_forward)
                def new_forward(*a, **kw):
                    return wrappered_fwd(original_forward, kwargs, reg_name, *a, **kw)
                obj.forward = new_forward

            # register wrapped signal in ledger
            try:
                register_signal(obj, name=reg_name)
            except Exception:
                pass

            # Auto-detect for background loss-shape classification: any signal
            # registered specifically via flag="loss" is, by convention, a
            # reduction="none" per-sample criterion — exactly what the loss-shape
            # classifier expects. No opt-in call needed; see
            # auto_loss_shape_signal_names / LoggerQueue._autotag_loss_shapes.
            if reg_name and 'loss' in flag.lower():
                _AUTO_LOSS_SHAPE_SIGNALS.add(reg_name)

            # rebind caller, i.e., in-place update
            _loss = get_signal(reg_name)
            _rebind_caller_local(obj, _loss)

            return _loss

        except Exception:
            # fall back to hyperparams branch if something unexpected
            pass

    # # Metric
    elif 'metric' in flag.lower() or flag.lower() in ('signal', 'signals', 'watch'):
        # derive registration name from second part of flag if provided
        reg_name = kwargs.get('signal_name', kwargs.get('name'))

        # decide how to wrap: loss-like (forward) or metric-like (compute)
        # wrap forward
        try:
            if hasattr(obj, 'compute') and callable(getattr(obj, 'compute')):
                original_forward = obj.compute

                # New forward with logging and save stats
                @functools.wraps(original_forward)
                def new_forward(*a, **kw):
                    return wrappered_fwd(original_forward, kwargs, reg_name, *a, **kw)
                obj.compute = new_forward

            elif hasattr(obj, 'forward') and callable(getattr(obj, 'forward')):
                original_forward = obj.forward

                # New forward with logging and save stats
                @functools.wraps(original_forward)
                def new_forward(*a, **kw):
                    return wrappered_fwd(original_forward, kwargs, reg_name, *a, **kw)
                obj.forward = new_forward

            # register wrapped signal in ledger
            try:
                register_signal(obj, name=reg_name)
            except Exception:
                pass

            # rebind caller, i.e., in-place update
            _metric = get_signal(reg_name)
            _rebind_caller_local(obj, _metric)

            return _metric

        except Exception:
            # fall back to hyperparams branch if something unexpected
            pass

    # Hyper parameters
    else:
        # Support hyperparameters/watchable parameter dicts or YAML paths.
        if flag is None:
            raise ValueError("Obj name should contains at least 'model', 'data', 'optimizer' or 'hp'.")

        fl = flag.lower()
        if fl in ('hp', 'hyperparams', 'params', 'hyperparameters', 'parameters', 'config'):
            # If obj is a string, treat as a file path and start watcher
            try:
                # `obj` is either a live dict or a path to a YAML config. A path
                # carries no keys, so build the dict view we resolve settings
                # from by merging the file's content over `defaults`, and feed it
                # back as `defaults` so the registration below sees root_log_dir.
                if isinstance(obj, str):
                    _hp_cfg = dict(kwargs.get('defaults') or {})
                    if os.path.exists(obj):
                        try:
                            import yaml as _yaml
                            with open(obj, 'r') as _fh:
                                _hp_cfg.update(_yaml.safe_load(_fh) or {})
                        except Exception as _e:
                            logger.warning(
                                "Could not read hyperparameters file %r (%s); "
                                "using defaults only.", obj, _e)
                    kwargs['defaults'] = _hp_cfg
                else:
                    _hp_cfg = obj

                # Initialize CheckpointManager if we have a root dir (see
                # _resolve_configured_root_log_dir for the resolution order).
                _hp_cfg['root_log_dir'] = _resolve_configured_root_log_dir(
                    _hp_cfg.get('root_log_dir'))
                # checkpoint_manager.read_only: a viewer over the experiments found
                # under root_log_dir (see CheckpointManager). It writes its own
                # files to its workspace, never into root_log_dir.
                _cm_cfg = _hp_cfg.get('checkpoint_manager') if hasattr(_hp_cfg, 'get') else None
                _read_only = bool(_cm_cfg.get('read_only', False)) if hasattr(_cm_cfg, 'get') else False
                _workspace = _cm_cfg.get('workspace') if hasattr(_cm_cfg, 'get') else None
                if _read_only:
                    _workspace = os.path.abspath(str(_workspace or os.path.join(
                        str(_hp_cfg['root_log_dir']), CheckpointManager.VIEWER_WORKSPACE_DIRNAME)))
                _writes_to = _workspace if _read_only else _hp_cfg['root_log_dir']
                # The experiment directory is now settled, so move the session
                # log into it. Done here rather than in the branches below so it
                # happens for every route (dict, YAML path, hyperparameters
                # restored from a checkpoint), not only when the caller passed
                # root_log_dir through `defaults`/kwargs.
                _update_log_directory(_writes_to)
                # Publish where training ACTUALLY writes, so the UI lists this
                # run's reports/notebooks even when the two resolved their
                # directory by different routes.
                try:
                    from weightslab.utils.active_experiment import record_backend_experiment
                    record_backend_experiment(_writes_to)
                except Exception as _exc:  # noqa: BLE001 -- advisory only
                    logger.debug("Could not record the backend experiment dir: %s", _exc)
                try:
                    # Check if a checkpoint manager is already registered in ledger
                    try:
                        existing_manager = ledgers.get_checkpoint_manager()
                        if existing_manager is not None and not isinstance(existing_manager, ledgers.Proxy):
                            _checkpoint_manager = existing_manager
                            logger.info("Using checkpoint manager from ledger")
                        else:
                            raise KeyError("No manager in ledger")
                    except (KeyError, AttributeError):
                        # Create new manager and register it
                        _checkpoint_manager = CheckpointManager(root_log_dir=_hp_cfg['root_log_dir'],
                                                                read_only=_read_only, workspace=_workspace)
                        try:
                            ledgers.register_checkpoint_manager(_checkpoint_manager)
                            logger.info("Registered new checkpoint manager in ledger")
                        except Exception:
                            pass
                except Exception:
                    _checkpoint_manager = None

                # Check if hyperparameters are available in checkpoint manager
                checkpoint_hp_loaded = False
                try:
                    chkpt_manager = get_checkpoint_manager()
                    # A read-only viewer keeps its own hyperparameters (a run's
                    # saved config names that run's paths, not the viewer's).
                    if (chkpt_manager != None and isinstance(chkpt_manager, ledgers.Proxy)
                            and getattr(chkpt_manager, 'read_only', False) is not True):
                        # Try to get latest hash and load hyperparameters from checkpoint
                        latest_hash = None
                        if hasattr(chkpt_manager, 'current_exp_hash') and chkpt_manager.current_exp_hash:
                            latest_hash = chkpt_manager.current_exp_hash
                        elif hasattr(chkpt_manager, 'manifest') and chkpt_manager.manifest:
                            manifest = chkpt_manager.manifest
                            latest_hash = getattr(manifest, 'latest_hash', None)

                        if latest_hash:
                            checkpoint_data = chkpt_manager.load_checkpoint(
                                exp_hash=latest_hash,
                                load_model=False,
                                load_weights=False,
                                load_config=_hp_cfg.get('checkpoint_manager', {}).get('load_config', True),
                                force=True,
                                load_data=False
                            )
                            if checkpoint_data.get('config'):
                                config = checkpoint_data['config']
                                register_hyperparams(config)
                                logger.info(f"Loaded hyperparameters from checkpoint {latest_hash[:16]}")
                                checkpoint_hp_loaded = True
                except Exception:
                    pass # If checkpoint loading fails, proceed with normal registration

                defaults = kwargs.get('defaults', None)
                if not checkpoint_hp_loaded:
                    # Normal registration if no checkpoint hyperparameters were loaded
                    if isinstance(obj, str):
                        path = obj
                        # ensure proxy placeholder exists before registering
                        _hp = get_hyperparams()
                        # register empty/defaults if provided in kwargs
                        if defaults:
                            register_hyperparams(defaults)
                        # start ledger-managed watcher
                        watch_hyperparams_file(path, poll_interval=kwargs.get('poll_interval', 1.0))

                        # return the ledger handle (proxy or dict)
                        _hp = get_hyperparams()
                        _rebind_caller_local(obj, _hp)
                        return _hp

                    elif isinstance(obj, dict):
                        # ensure proxy placeholder exists before registering
                        get_hyperparams()
                        register_hyperparams(obj)

                        _hp = get_hyperparams()
                        _rebind_caller_local(obj, _hp)
                        return _hp
                    else:
                        # unsupported type for hp; attempt best-effort registration
                        try:
                            register_hyperparams(dict(obj))

                            _hp = get_hyperparams()
                            _rebind_caller_local(obj, _hp)
                            return _hp
                        except Exception:
                            raise ValueError('Unsupported hyperparams object; provide dict or YAML path')

                _hp = get_hyperparams()
                _rebind_caller_local(obj, _hp)
                return _hp
            except Exception:
                # bubble up original error
                raise

        raise ValueError(f"Obj name {obj} should contains at least 'model', 'data' or 'optimizer'.")


# ##############################################################################################################
# USER FUNCTION EXPOSED TO SERVE SIGNALS, TAG SAMPLES, ETC. (can be called from training script to manually set)
# ##############################################################################################################

def start_training(timeout: int = None) -> None:
    """Start WeightsLab training mode with optional background services.

    Args:
        timeout: Maximum number of seconds to keep running. If ``None``, runs
            until interrupted.
    """
    _warn_on_signal_cycles()  # surface circular reactive-signal deps (warn, don't raise)
    if timeout is not None and isinstance(timeout, int) and timeout > 0:
        logger.info(f"Starting WeightsLab training mode with a timeout of {timeout} seconds.")
        time.sleep(timeout)
    # Model-only workflows have no data hash to satisfy the normal resume
    # safeguard. Bypass it only when no dataloader is registered; data-backed
    # workflows retain the existing hash-completeness check.
    pause_ctrl.resume(force=not ledgers.list_dataloaders())


def pause_training() -> None:
    """Pause training from your own code — the Studio's pause button, as a call.

    The counterpart of :func:`start_training`. Takes effect at the next
    ``with wl.guard_training_context:``, which blocks until training is resumed
    (the Play button in the Studio header, or :func:`start_training`). The step
    in flight is not interrupted. While paused, the gRPC server, the Studio and
    the notebook keep running against the live model and data — which is the
    point: pause once the run has converged, then inspect it.

    Example:
        >>> if converged:
        ...     wl.pause_training()   # the next training step waits for Play
    """
    pause_ctrl.pause()


def _register_pid_with_ui_server() -> None:
    """Tell the ``weightslab start`` UI server that this training process
    exists, so stopping that workspace (Ctrl+C, closing the terminal) stops
    this process too.

    The UI server already kills PIDs registered with it on every termination
    path (``weightslab/ui/server.py``'s ``_TrackedProcesses``) -- but until
    now the ONLY thing that ever registered one was the agent remembering to
    POST it by hand right after launching something detached. That second
    step is skipped often enough to matter: the turn gets interrupted between
    launch and registration, the model forgets on a relaunch, or the run was
    started by hand in a terminal that never involved an agent at all. Each
    miss leaves an orphaned python process holding the GPU and the gRPC port
    after the UI is long gone. Registering from inside ``serve()`` makes it
    unskippable for anything that serves.

    Entirely best-effort, and off the calling thread: a stale/unreachable
    origin must never delay or break a training run. Only ever posts to
    loopback (the endpoint refuses anything else anyway).
    """
    origin = os.environ.get("WEIGHTSLAB_UI_ORIGIN")
    if not origin:
        return
    # A UI this process serves ITSELF (wl.serve()'s automatic Weights Studio)
    # also publishes WEIGHTSLAB_UI_ORIGIN. Registering with it would make that
    # server kill this very process when it shuts down at exit. (Not loaded
    # means not running: no need to import the UI server just to ask.)
    _embedded_ui = sys.modules.get("weightslab.ui.embedded")
    if _embedded_ui is not None and _embedded_ui.is_running():
        return

    def _post() -> None:
        try:
            import json as _json
            import ssl as _ssl
            import urllib.request as _urlreq

            payload = _json.dumps({"pid": os.getpid()}).encode("utf-8")
            request = _urlreq.Request(
                f"{origin.rstrip('/')}/agent-server/track-process",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            # `weightslab start --certs` serves the UI over HTTPS with its own
            # self-signed material, which nothing in this process trusts. The
            # payload is one integer going to loopback, so verification buys
            # nothing here and would just turn tracking off whenever certs are on.
            context = _ssl._create_unverified_context() if origin.startswith("https") else None
            with _urlreq.urlopen(request, timeout=3.0, context=context):
                pass
            logger.debug(f"Registered PID {os.getpid()} with the WeightsLab UI at {origin}.")
        except Exception as exc:
            logger.debug(f"Could not register this process with the WeightsLab UI at {origin}: {exc}")

    threading.Thread(target=_post, name="wl-track-process", daemon=True).start()


def serve(serving_cli: bool = True, serving_grpc: bool = True,
          spawn_cli_client: bool = False, serving_bore: bool = False,
          bore_port: int = None, allow_unconfigured: bool = True,
          serving_ui: bool = True, ui_port: int = None,
          ui_open_browser: bool = True, **kwargs):
    """Start WeightsLab services.

    With the defaults, ``wl.serve()`` starts the gRPC backend, Weights Studio
    (the web UI, opened in your browser) and a headless CLI server.

    Args:
        serving_cli: Start the interactive CLI server (headless unless
            ``spawn_cli_client`` is set; attach with ``weightslab cli``).
        serving_grpc: Start the gRPC server. In a notebook/Colab, if this is on
            but ``serving_bore`` is off, a message explains how to reach it from
            your own machine: a VPN (recommended, see the "Remote backend over a
            VPN" docs page) or ``serving_bore=True``.
            Also embeds a real Jupyter kernel (sharing this process's live
            objects) for the studio notebook panel and any external Jupyter
            client to attach to, unless this process is already itself a
            notebook/Colab kernel, `ipykernel`/`jupyter_client` aren't
            installed (``pip install weightslab[notebook-kernel]``), or
            ``WEIGHTSLAB_DISABLE_EMBEDDED_KERNEL=1`` is set. Only one kernel is
            ever embedded per process — a second ``serve()`` call reuses it.
        spawn_cli_client: When ``serving_cli`` is True, also open the interactive
            REPL in a new console window. Defaults to ``False``: the CLI server
            starts *headless* — it still advertises its port, so you can attach
            on demand from any terminal with ``weightslab cli`` (or
            ``weightslab cli --port <port>``).
        serving_bore: Expose the gRPC backend to the internet via a zero-signup
            `bore <https://github.com/ekzhang/bore>`_ raw-TCP relay, so a Weights
            Studio running on another machine can reach it (e.g. training in
            Google Colab, UI on your laptop). Prints the public endpoint and the
            two commands to run locally (``weightslab start`` +
            ``weightslab tunnel <endpoint>``). Implies a gRPC backend. Uses the
            shared public relay ``bore.pub`` — the random port is the only thing
            guarding it, so keep it to non-sensitive demos.
        bore_port: Port to expose when ``serving_bore`` is set. Defaults to the
            gRPC port (``grpc_port`` kwarg, else ``$GRPC_BACKEND_PORT``, else
            50051).
        allow_unconfigured: The serving-config guard. ``serve`` reads
            hyperparameters once, here, for TLS, ports and ``root_log_dir``; if
            none were wrapped (``wl.watch_or_edit(params, flag="hyperparameters")``)
            those settings fall back to env vars / defaults, and the backend may
            come up without TLS/auth. Defaults to ``True``: serving without
            config only logs a warning. Pass ``False`` to make network serving
            (``serving_grpc`` / ``serving_bore``) without config raise instead;
            ``WL_ALLOW_UNCONFIGURED_SERVE=1`` then downgrades it back to the
            warning. CLI-only serving always warns (never raises).
        serving_ui: Serve Weights Studio from this process, proxying to the
            gRPC backend, so no separate ``weightslab start`` is needed. The UI
            comes up with the backend and stops when this process exits.
            Skipped when ``serving_grpc`` is off, in Google Colab (the browser
            is on another machine: reach this backend over a VPN with
            ``weightslab start --backend-host <address>`` locally, or use
            ``serving_bore=True`` + ``weightslab tunnel``), when a
            ``weightslab start`` already serves this backend, when this process
            was launched from Weights Studio, or when the environment sets
            ``WEIGHTSLAB_SERVE_UI=0``. TLS follows the backend's.
        ui_port: Preferred port for Weights Studio. Defaults to ``ui_port`` in
            the config, else ``$WEIGHTSLAB_UI_PORT``, else 8080; a busy port
            falls back to a free one. The interface is ``$WEIGHTSLAB_UI_HOST``
            (default ``0.0.0.0``), as for ``weightslab start``.
        ui_open_browser: Open Weights Studio in the default browser once it is
            up (the URL is printed either way).
        **kwargs: Extra server options passed to underlying backends
            (e.g. ``cli_host``, ``cli_port``, ``grpc_host``, ``grpc_port``).

    Returns:
        The public ``host:port`` bore endpoint string when ``serving_bore`` is
        set and the tunnel came up, otherwise ``None``.

    Raises:
        RuntimeError: If ``allow_unconfigured=False`` and ``serving_grpc`` or
            ``serving_bore`` is requested before any serving config was wrapped
            (unless ``WL_ALLOW_UNCONFIGURED_SERVE=1``).
    """

    # ------------------------------------------------------------------
    # Serving-config guard. grpc_serve reads hyperparameters ONCE, at this
    # call, for TLS, ports and root_log_dir. Serving over the network before
    # config is wrapped can bring the backend up UNSECURED (TLS falls back to
    # GRPC_TLS_ENABLED, default off), so hard-fail on gRPC/bore; CLI-only is
    # local, so warn. Escape hatch: allow_unconfigured / WL_ALLOW_UNCONFIGURED_SERVE.
    # ------------------------------------------------------------------
    if not has_serving_config():
        network_serving = serving_grpc or serving_bore
        allow = allow_unconfigured or os.environ.get(
            "WL_ALLOW_UNCONFIGURED_SERVE", "0"
        ).lower() in ("1", "true", "yes")
        base_msg = (
            "wl.serve() was called before any serving config was wrapped. Wrap "
            'it first with wl.watch_or_edit(parameters, flag="hyperparameters") '
            "so TLS, ports and root_log_dir come from your config instead of "
            "falling back to environment variables / defaults."
        )
        if network_serving and not allow:
            raise RuntimeError(
                base_msg + " Refusing to expose an unconfigured backend over "
                "gRPC/bore — it may come up without TLS/auth. Pass "
                "allow_unconfigured=True (or set WL_ALLOW_UNCONFIGURED_SERVE=1) "
                "to override."
            )
        logger.warning(base_msg)

    # Before anything that can block: whatever happens next, this process
    # should not outlive the workspace that owns it.
    _register_pid_with_ui_server()

    # A read-only viewer over existing experiments shows the current (most
    # recent) one's last state from the first page load on.
    try:
        _cm = get_checkpoint_manager()
        if (_cm is not None and getattr(_cm, 'read_only', False) is True
                and not getattr(_cm, '_view_loaded', False)):
            load_experiment()
    except Exception as e:  # noqa: BLE001 -- never block serving on it
        logger.warning(f"Could not load the current experiment before serving: {e}")

    # Mirror tqdm progress bars into the session log. A bar paints itself onto
    # the terminal and never touches `logging`, so a log file read after the run
    # had no record of the run's own progress. Sampled on a timer, written to a
    # channel the terminal handler filters out (the live bar is already there).
    try:
        from weightslab.utils.tqdm_logging import start_tqdm_log_mirror
        start_tqdm_log_mirror()
    except Exception as e:  # noqa: BLE001 -- never block serving on the mirror
        logger.debug(f"Could not start the tqdm progress mirror: {e}")

    # Embed a real Jupyter kernel (shares this process's live objects) so the
    # studio notebook panel — and any external Jupyter client — can attach to
    # it, unless we're already inside a notebook/Colab kernel ourselves (mode
    # C) or the user opted out via WEIGHTSLAB_DISABLE_EMBEDDED_KERNEL.
    embed_kernel_decision = None
    if serving_grpc:
        embed_kernel_decision = not _running_in_notebook() and not _embedded_kernel_disabled()
        _notebook_service.configure_embedded_kernel(embed_kernel_decision)

    if serving_grpc:
        # Stamp the gRPC port on this backend's active-experiment record, so a
        # UI proxying to that port finds THIS experiment's directory rather
        # than whichever backend happened to start last (see
        # active_experiment._sole_live_dir). Advisory: never fail serving on it.
        try:
            from weightslab.utils.active_experiment import record_backend_experiment
            _grpc_port = (kwargs.get("grpc_port")
                          or int(os.getenv("GRPC_BACKEND_PORT", 50051)))
            _root_log_dir = None
            try:
                _hp = ledgers.get_hyperparams()
                _root_log_dir = _hp["root_log_dir"] if _hp is not None else None
            except Exception:  # noqa: BLE001 -- no hyperparameters registered
                _root_log_dir = None
            if _root_log_dir:
                record_backend_experiment(_root_log_dir, grpc_port=int(_grpc_port))
        except Exception as _exc:  # noqa: BLE001
            logger.debug("Could not record the backend gRPC port: %s", _exc)

        # Ctrl+C on Windows: a plain KeyboardInterrupt, not the Intel Fortran
        # runtime's "forrtl: error (200)" abort (weightslab/utils/interrupts.py).
        try:
            from weightslab.utils.interrupts import install_console_interrupt_handler
            install_console_interrupt_handler()
        except Exception as _exc:  # noqa: BLE001
            logger.debug("Could not install the Ctrl+C handler: %s", _exc)

        grpc_serve(**kwargs)

    if embed_kernel_decision:
        connection_file = _notebook_service.get_embedded_kernel_connection_file(wait_timeout=15.0)
        if connection_file is not None:
            print("=" * 60)
            print(" Embedded Jupyter kernel ready (shares live process memory):")
            print(f"     jupyter console --existing {connection_file}")
            print(" The studio notebook panel already uses this same kernel.")
            print("=" * 60)
        else:
            logger.warning(
                "Embedded notebook kernel did not come up in time (or "
                "ipykernel/jupyter_client are not installed) — the studio "
                "notebook panel will use the built-in executor instead."
            )

    # On a REMOTE host (Colab) the local Weights Studio cannot reach this backend
    # directly, so point at the ways in: a VPN (recommended) or a tunnel. A
    # LOCAL notebook serving as the backend (mode C) is reachable at
    # localhost, so it needs neither and gets no message.
    if serving_grpc and not serving_bore and _running_in_colab():
        logger.info(
            "Running in Colab: Weights Studio runs on your OWN machine. Reach "
            "this backend over a VPN (recommended): join Colab to your Tailscale "
            "network (the example notebooks' 'Connect your machine over "
            "Tailscale' cell) and run `weightslab start --backend-host "
            "<Colab's Tailscale address>` locally. Guide: " + _VPN_GUIDE_URL + ". "
            "Or open a public tunnel with wl.serve(serving_grpc=True, serving_bore=True)."
        )

    # Weights Studio itself, from this process (weightslab/ui/embedded.py), so
    # the UI no longer needs its own `weightslab start`. Not in Colab: the
    # browser is on another machine there (tunnel above). Never fatal.
    if serving_ui and serving_grpc and not _running_in_colab():
        try:
            from weightslab.ui import embedded as _embedded_ui
            _backend_port = int(kwargs.get("grpc_port")
                                or os.getenv("GRPC_BACKEND_PORT", 50051))
            _backend_host = str(kwargs.get("grpc_host")
                                or os.getenv("GRPC_BACKEND_HOST", "0.0.0.0"))
            if _backend_host in ("0.0.0.0", "::", "[::]", ""):
                _backend_host = "localhost"
            _ui_dir = None
            try:
                _hp = ledgers.get_hyperparams()
                _ui_dir = _hp["root_log_dir"] if _hp is not None else None
            except Exception:  # noqa: BLE001 -- no hyperparameters registered
                _ui_dir = None
            _embedded_ui.start(
                _backend_port,
                backend_host=_backend_host,
                experiment_dir=str(_ui_dir) if _ui_dir else None,
                ui_port=ui_port,
                open_browser=ui_open_browser,
            )
        except Exception as exc:  # noqa: BLE001 -- never break serving on the UI
            logger.warning(f"Could not start Weights Studio ({exc}); run `weightslab start`.")
    elif serving_ui and serving_grpc:
        logger.info("Weights Studio is not started in Colab: run `weightslab start "
                    "--backend-host <address>` on your own machine (see " + _VPN_GUIDE_URL + ").")

    bore_endpoint = None
    if serving_bore:
        from weightslab.tunnel import serve_bore
        port = (bore_port
                or kwargs.get("grpc_port")
                or int(os.getenv("GRPC_BACKEND_PORT", 50051)))
        if not serving_grpc:
            logger.warning(
                "serving_bore=True but serving_grpc=False — the tunnel will have "
                "no gRPC backend to expose. Set serving_grpc=True."
            )
        bore_endpoint = serve_bore(port=port)
        if bore_endpoint:
            print("=" * 60)
            print(f" Backend exposed via bore at: {bore_endpoint}")
            print(" On your local machine, run:")
            print("     weightslab start")
            print(f"     weightslab tunnel {bore_endpoint}")
            print("=" * 60)

    if serving_cli:
        # The explicit parameter is the source of truth; drop any duplicate
        # spawn_client passed through kwargs so we don't pass it twice.
        kwargs.pop("spawn_client", None)
        cli_serve(spawn_client=spawn_cli_client, **kwargs)

    return bore_endpoint


def keep_serving(timeout: int = None, release_gpu: bool = False) -> None:
    """Keep process alive while background WeightsLab services are running.

    Args:
        timeout: Maximum number of seconds to keep running. If ``None``, runs
            until interrupted.
        release_gpu: If ``True``, move tracked torch objects to CPU and release
            CUDA cached memory before entering the wait loop.
    """
    # Ensure sync first
    drain_signals()

    if release_gpu:
        _release_gpu_resources()
        logger.info("WeightsLab switched to CPU idle mode for serving.")

    start_time = time.time()
    try:
        while True:
            time.sleep(0.1)
            if timeout is not None and (time.time() - start_time) > timeout:
                logger.info("Timeout reached, stopping WeightsLab services.")
                break
    except KeyboardInterrupt:
        logger.info("Shutting down WeightsLab services.")


def signal(name: str, subscribe_to: str = None, compute_every_n_steps: int = 1,
           min_step: int = 0, **kwargs):
    """
    Decorator that registers a custom signal function.

    Static signals are typically computed from samples via
    :func:`compute_signals`. Dynamic signals can subscribe to a training metric
    and run every ``compute_every_n_steps``.

    Args:
        name: Public signal name. Defaults to decorated function name.
        subscribe_to: Optional signal/metric name this signal reacts to.
        compute_every_n_steps: Frequency for dynamic computation.
        min_step: Minimum training step before a subscribed (dynamic) signal
            starts firing. The signal is skipped while ``current_step <
            min_step``. Defaults to ``0`` (fire from the start). Useful when a
            signal needs enough history to be meaningful — e.g. a loss-shape
            classifier that should only run once each sample has a trajectory
            (``min_step=505``).
        **kwargs: Additional signal metadata stored in the ledger.

    Returns:
        Callable: A decorator that registers the function and returns it.

    Usage:
        @wl.signal(name="blue_pixels")
        def compute_blue(sample, **kwargs): ...

        @wl.signal(name="weighted_loss", subscribe_to="train_loss",
                   compute_every_n_steps=10, min_step=505)
        def compute_weighted(value, sample_id, **kwargs): ...
    """
    def decorator(func):
        reg_name = name or func.__name__
        if reg_name in _REGISTERED_SIGNALS:
            logger.warning(f"Overwriting already registered signal: {reg_name}")
        _REGISTERED_SIGNALS[reg_name] = func

        # Attach metadata
        func._wl_signal_meta = kwargs
        func._wl_signal_meta['subscribe_to'] = subscribe_to
        func._wl_signal_meta['compute_every_n_steps'] = compute_every_n_steps
        # Reactive dependency set. ``inputs=[...]`` is the unified form: the signal
        # fires when ALL its inputs are present at a step, order-independently
        # (subsumes subscribe_to + ingests). A single-input signal is the alias
        # ``inputs=["x"]`` == ``subscribe_to="x"``. Signals that use the legacy
        # ``subscribe_to`` keyword instead stay on the legacy dispatch.
        _inp = kwargs.get('inputs')
        func._wl_signal_meta['inputs'] = list(_inp) if _inp else None
        func._wl_signal_meta['min_step'] = min_step
        func._wl_signal_name = reg_name

        return func
    return decorator


def compute_signals(dataset_or_loader, origin: str = None, signals: list[str] = None):
    """
    Execute static registered signals over a dataset and persist results.

    Args:
        dataset_or_loader: Dataset, dataloader, or WeightsLab tracked loader.
        origin: Dataset split (for example ``train`` or ``val``). If omitted,
            this is inferred when possible.
        signals: Optional subset of signal names to run. If omitted, all
            registered static signals are used.

    Returns:
        None. Results are upserted into the global dataframe ledger.
    """
    global DATAFRAME_M
    if DATAFRAME_M is None:
        DATAFRAME_M = get_dataframe()

    # Unwrap loader if needed
    dataset = dataset_or_loader
    if hasattr(dataset_or_loader, "tracked_dataset"): # WeightsLab Loader
        dataset = dataset_or_loader.tracked_dataset
    elif hasattr(dataset_or_loader, "dataset"): # Loader
        dataset = dataset_or_loader.dataset

    # GP: Do not unwrap wrapped_dataset (DataSampleTrackingWrapper) blindly,
    # as it holds the 'unique_ids' map when compute_hash=True.
    # Only unwrap if it's a wrapper that doesn't provide IDs but obscures the underlying data?
    # For now, we trust the wrapper if it behaves like a dataset.

    # ... but we might need the raw dataset for specialized methods if the wrapper doesn't delegate.
    # DataSampleTrackingWrapper delegates __getitem__ and __len__, so it's fine.

    # Attempt to resolve origin
    if origin is None:
        if hasattr(dataset, "_dataset_split"):
            origin = dataset._dataset_split
        elif hasattr(dataset, "split"):
            origin = dataset.split
        else:
            origin = "unknown"

    # Resolve signals to run
    signal_fns = {}
    target_names = signals or _REGISTERED_SIGNALS.keys()

    for name in target_names:
        if name in _REGISTERED_SIGNALS:
            func = _REGISTERED_SIGNALS[name]
            # Only run static signals (compute_every is None or 0)
            compute_every = getattr(func, '_wl_signal_meta', {}).get('compute_every', 0)
            if not compute_every:
                signal_fns[name] = func

    if not signal_fns:
        logger.info("No signals to compute.")
        return

    logger.info(f"Computing {len(signal_fns)} signals for {len(dataset)} samples in '{origin}'...")

    batch_updates = []

    # helper for unpacking
    def _get_image(item):
        # Handle tuple (img, label) or dict/object
        if isinstance(item, (tuple, list)):
            return item[0]
        return item

    # Iterate
    # Note: Accessing dataset directly by index is assumed safe
    for i in tqdm(range(len(dataset)), desc=f"Signals [{origin}]"):
        try:
            sample_id = i
            # 1. Hashed ID (compute_hash=True)
            if hasattr(dataset, "unique_ids") and dataset.unique_ids is not None:
                try:
                    sample_id = dataset.unique_ids[i]
                except (IndexError, TypeError):
                    pass
            # 2. Dataset-specific mapping (legacy)
            elif hasattr(dataset, "get_index_from_sample_id"):
                try:
                    val = dataset.get_index_from_sample_id(i)
                    if val is not None:
                        sample_id = val
                except Exception:
                    pass

            # Retrieve raw item
            # We try to get the rawest form possible to avoid transforms if not needed,
            # but for consistency we often just use __getitem__
            if i == 0:
                logger.info(f"DEBUG: compute_signals first sample_id: {sample_id} (type: {type(sample_id)}) for origin: {origin}")

            raw_item = dataset[i]
            input_data = _get_image(raw_item)

            row = {
                "sample_id": str(sample_id),
                "origin": origin,
            }

            for sig_name, sig_func in signal_fns.items():
                try:
                    # Unified Context Pattern
                    ctx = SignalContext(
                        sample_id=sample_id,
                        data=input_data,
                        dataframe=DATAFRAME_M,
                        origin=origin
                    )
                    try:
                        val = sig_func(ctx)
                    except TypeError:
                        # Fallback for legacy static signals
                        val = sig_func(input_data)

                    # Prefix 'signals_' if not already present to group in UI
                    key = sig_name if sig_name.startswith("signals") else f"signals_{sig_name}"
                    row[key] = val
                except Exception as e:
                    logger.debug(f"Static signal {sig_name} failed: {e}")

            batch_updates.append(row)

        except Exception as e:
            logger.error(f"Failed to compute signals for index {i}: {e}")

    # Upsert to Ledger
    if batch_updates:
        import pandas as pd
        df_new = pd.DataFrame(batch_updates)
        logger.info(f"Registering {len(df_new)} signal records to global ledger.")

        # Use upsert with force_flush
        enqueue = getattr(DATAFRAME_M, 'upsert_df', None)
        if callable(enqueue):
            enqueue(df_new, force_flush=True)


def tag_samples(
    sample_ids: list[int],
    tag: str,
    mode: str = 'add'
) -> bool:
    """
    Add or remove tags from samples.

    Args:
        sample_ids: List of sample IDs to tag
        tag: Tag name to add/remove (e.g., 'difficult', 'outlier')
        mode: Operation mode - 'add', 'remove', or 'set' (override all tags)

    Returns:
        bool: True if successful

    Examples:
        >>> # Tag difficult samples
        >>> tag_samples([0, 5, 12], 'difficult', mode='add')

        >>> # Remove outlier tag
        >>> tag_samples([5, 12], 'outlier', mode='remove')

        >>> # Set exclusive tag (removes other tags)
        >>> tag_samples([0], 'validated', mode='set')
    """
    import pandas as pd
    from weightslab.backend.ledgers import get_dataframe

    df_manager = get_dataframe()
    if df_manager is None:
        logger.error("Dataframe manager not initialized. Call this after registering your dataloader.")
        return False

    # Build tag column name
    tag_col = f"{SampleStatsEx.TAG.value}:{tag.strip()}"

    try:
        if mode == 'add':
            # Set tag column to True for specified samples
            rows = [{"sample_id": sid, tag_col: True}
                    for sid in sample_ids]
        elif mode == 'remove':
            # Set tag column to False for specified samples
            rows = [{"sample_id": sid, tag_col: False}
                    for sid in sample_ids]
        elif mode == 'set':
            # Override: first clear all existing tags, then set new one
            # This would require more complex logic - for now just add
            logger.warning("Mode 'set' not fully implemented yet, using 'add' instead")
            rows = [{"sample_id": sid, tag_col: True}
                    for sid in sample_ids]
        else:
            logger.error(f"Invalid mode '{mode}'. Use 'add', 'remove', or 'set'")
            return False

        # Build directly on the (sample_id, annotation_id=0) multi-index: tags and
        # the discarded flag are SAMPLE-LEVEL, so they live on the canonical sample
        # row (annotation_id 0). Never hand upsert a bare single-level frame.
        df_update = pd.DataFrame(rows)
        df_update["annotation_id"] = 0
        df_update = df_update.set_index(["sample_id", "annotation_id"])
        df_manager.upsert_df(df_update, force_flush=True)

        logger.info(f"Tagged {len(sample_ids)} samples with '{tag}' (mode={mode})")
        return True

    except Exception as e:
        logger.error(f"Failed to tag samples: {e}", exc_info=True)
        return False


def register_categorical_tag(name: str, categories: list[str], replace: bool = False) -> list:
    """Declare a categorical (multi-value) tag and its allowed category values.

    Categorical tags hold one string value per sample chosen from a predefined
    set (e.g. ``weather`` -> ``rainy`` / ``sunny`` / ``cloudy``), as opposed to
    boolean tags which are simply present/absent. Declaring the tag up-front lets
    the UI render the full set of choices even before any sample uses a value,
    and ensures the complete category set survives the dataframe/H5 round-trip.

    Args:
        name: Tag name (with or without the ``tag:`` prefix), e.g. ``"weather"``.
        categories: Allowed category values, e.g. ``["rainy", "sunny", "cloudy"]``.
        replace: If True, replace any existing categories; otherwise merge.

    Returns:
        The resulting ordered list of allowed categories (empty on failure).

    Examples:
        >>> wl.register_categorical_tag("weather", ["rainy", "sunny", "cloudy"])
        >>> wl.set_categorical_tag([0, 3], "weather", "rainy")
    """
    from weightslab.backend.ledgers import get_dataframe

    df_manager = get_dataframe()
    if df_manager == None:
        logger.error("Dataframe manager not initialized. Call this after registering your dataloader.")
        return []
    try:
        return df_manager.register_categorical_tag(name, categories, replace=replace)
    except Exception as e:
        logger.error(f"Failed to register categorical tag '{name}': {e}", exc_info=True)
        return []


def set_categorical_tag(sample_ids: list[int], name: str, value: str) -> bool:
    """Set a categorical tag value on samples (e.g. weather='rainy').

    The tag is auto-registered and the value added to its allowed categories if
    not already present. Pass ``value=None`` or ``""`` to clear (unset) the tag.

    Args:
        sample_ids: Sample IDs to update.
        name: Categorical tag name (with or without ``tag:`` prefix).
        value: The category value to set, or None/"" to clear.

    Returns:
        bool: True if successful.
    """
    import pandas as pd
    from weightslab.backend.ledgers import get_dataframe

    df_manager = get_dataframe()
    if df_manager is None:
        logger.error("Dataframe manager not initialized. Call this after registering your dataloader.")
        return False

    pref = f"{SampleStatsEx.TAG.value}:"
    tag_name = name[len(pref):] if str(name).startswith(pref) else str(name).strip()
    tag_col = f"{pref}{tag_name}"
    cleaned = None if value is None or str(value).strip() == "" else str(value).strip()

    try:
        if cleaned is not None:
            df_manager.register_categorical_tag(tag_name, [cleaned])
        rows = [{"sample_id": sid, tag_col: cleaned} for sid in sample_ids]
        # Build directly on the (sample_id, annotation_id=0) multi-index: tags and
        # the discarded flag are SAMPLE-LEVEL, so they live on the canonical sample
        # row (annotation_id 0). Never hand upsert a bare single-level frame.
        df_update = pd.DataFrame(rows)
        df_update["annotation_id"] = 0
        df_update = df_update.set_index(["sample_id", "annotation_id"])
        df_manager.upsert_df(df_update, force_flush=True)
        logger.debug(f"Set categorical tag '{tag_name}'={cleaned!r} on {len(sample_ids)} samples")
        return True
    except Exception as e:
        logger.error(f"Failed to set categorical tag '{name}': {e}", exc_info=True)
        return False


def discard_samples(
    sample_ids: list[int],
    discarded: bool = True,
) -> bool:
    """
    Mark samples as discarded (excluded from training) or restore them.

    Args:
        sample_ids: List of sample IDs to discard/restore
        discarded: True to discard, False to restore

    Returns:
        bool: True if successful

    Examples:
        >>> # Discard corrupted samples
        >>> discard_samples([3, 7, 19], discarded=True)

        >>> # Restore previously discarded samples
        >>> discard_samples([3, 7], discarded=False)
    """
    import pandas as pd
    from weightslab.backend.ledgers import get_dataframe

    df_manager = get_dataframe()
    if df_manager is None:
        logger.error("Dataframe manager not initialized. Call this after registering your dataloader.")
        return False

    try:
        rows = [{"sample_id": sid, SampleStatsEx.DISCARDED.value: bool(discarded)}
                for sid in sample_ids]

        # Build directly on the (sample_id, annotation_id=0) multi-index: tags and
        # the discarded flag are SAMPLE-LEVEL, so they live on the canonical sample
        # row (annotation_id 0). Never hand upsert a bare single-level frame.
        df_update = pd.DataFrame(rows)
        df_update["annotation_id"] = 0
        df_update = df_update.set_index(["sample_id", "annotation_id"])
        df_manager.upsert_df(df_update, force_flush=True)

        action = "Discarded" if discarded else "Restored"
        logger.info(f"{action} {len(sample_ids)} samples ")
        return True

    except Exception as e:
        logger.error(f"Failed to update discard status: {e}", exc_info=True)
        return False


def _origin_df_view(df_manager, origin: str | None, limit: int | None):
    """Rows of the sample dataframe belonging to *origin* (a loader name).

    ``origin`` is matched against the ``origin`` column — the value the data
    wrapper writes per row, i.e. the ``loader_name`` given to
    ``wl.watch_or_edit(..., flag="data")`` (``"train_loader"``, ``"val_loader"``,
    ...). ``None`` keeps every split.
    """
    origin_col = SampleStatsEx.ORIGIN.value
    limit = -1 if not limit else int(limit)
    if origin is None:
        return df_manager.get_df_view(limit=limit)
    return df_manager.get_df_view(column=origin_col, value=origin, limit=limit)


def _sample_ids_of(df) -> list:
    """Unique ``sample_id`` values of *df*, whose index is
    ``(sample_id, annotation_id)``. Falls back to a flat index."""
    index = df.index
    if getattr(index, 'nlevels', 1) > 1:
        return index.get_level_values(0).unique().tolist()
    return index.unique().tolist()


def get_samples_by_tag(
    tag: str,
    origin: str = None,
    limit: int = None
) -> list[int]:
    """
    Get sample IDs that have a specific tag.

    Args:
        tag: Tag name to search for
        origin: Loader name to restrict to, as passed to
            ``wl.watch_or_edit(..., flag="data", loader_name=...)`` (for example
            ``'train_loader'``). ``None`` (default) searches every split.
        limit: Maximum number of sample IDs to return (None = all)

    Returns:
        List of sample IDs with the specified tag

    Examples:
        >>> # Get all difficult samples
        >>> difficult_ids = get_samples_by_tag('difficult', origin='train_loader')
        >>> print(f"Found {len(difficult_ids)} difficult samples")
    """
    from weightslab.backend.ledgers import get_dataframe

    df_manager = get_dataframe()
    if df_manager is None:
        logger.error("Dataframe manager not initialized.")
        return []

    try:
        tag_col = f"{SampleStatsEx.TAG.value}:{tag.strip()}"
        df = _origin_df_view(df_manager, origin, limit)

        if tag_col not in df.columns:
            logger.warning(f"Tag '{tag}' not found in {origin or 'any'} dataset")
            return []

        # Filter samples where tag column is True
        tagged_df = df[df[tag_col] == True]
        return _sample_ids_of(tagged_df)

    except Exception as e:
        logger.error(f"Failed to get samples by tag: {e}", exc_info=True)
        return []


def get_discarded_samples(
    origin: str = None,
    limit: int = None
) -> list[int]:
    """
    Get sample IDs that are marked as discarded.

    Args:
        origin: Loader name to restrict to, as passed to
            ``wl.watch_or_edit(..., flag="data", loader_name=...)`` (for example
            ``'train_loader'``). ``None`` (default) searches every split.
        limit: Maximum number of sample IDs to return (None = all)
    Returns:
        List of discarded sample IDs
    Examples:
        >>> # Get all discarded samples
        >>> discarded_ids = get_discarded_samples(origin='train_loader')
        >>> print(f"Found {len(discarded_ids)} discarded samples")
    """
    from weightslab.backend.ledgers import get_dataframe

    df_manager = get_dataframe()
    if df_manager is None:
        logger.error("Dataframe manager not initialized.")
        return []

    try:
        discard_col = SampleStatsEx.DISCARDED.value
        df = _origin_df_view(df_manager, origin, limit)

        if discard_col not in df.columns:
            logger.warning(
                f"Discard column not found in {origin or 'any'} dataset")
            return []

        # Filter samples where discard column is True
        discarded_df = df[df[discard_col] == True]
        return _sample_ids_of(discarded_df)

    except Exception as e:
        logger.error(f"Failed to get discarded samples: {e}", exc_info=True)
        return []


def save_signals(
    signals: dict,
    batch_ids: th.Tensor | np.ndarray | list ,
    preds_raw: th.Tensor | np.ndarray | dict = None,
    targets: th.Tensor | np.ndarray | dict = None,
    preds: th.Tensor | np.ndarray | dict = None,
    step: int | None = None,
    log: bool = False,
    _react: bool = True,
    _seen: bool = True,
):
    """Save **per-sample** statistics to the tracked dataset.

    This is the *one-value-per-sample* path: every array you pass is indexed by
    ``batch_ids`` and written onto that sample's canonical row — the
    ``(sample_id, annotation_id=0)`` row of the multi-index. Use this for losses,
    metrics, predictions and targets that describe the whole sample (e.g. the
    classification loss of an image, the per-image mAP, the predicted mask).

    For tasks where a single sample has *several* instances (detection boxes,
    segmentation masks, ...) and you want one value **per instance**, use
    :func:`save_instance_signals` instead — it writes to ``annotation_id >= 1``.

    Shapes / formats:
        - ``signals`` values: shape ``(B,)`` (one scalar per sample) or
          ``(B, ...)`` — extra dims are mean-reduced to ``(B,)`` before storage.
          Accepted types are ``th.Tensor``, ``np.ndarray``, ``list`` and scalar
          numbers; anything else raises ``TypeError`` rather than creating a
          column that is never written to.
        - ``batch_ids``: length ``B``; the i-th entry names the sample the i-th
          row of every other array belongs to. Coerced to ``str`` internally.
        - ``preds`` / ``preds_raw`` / ``targets``: array of length ``B`` (or a
          ``dict`` of such arrays, or a ``list`` of length ``B`` for
          inhomogeneous per-sample shapes). 1-D arrays get a trailing axis.

    Raises:
        TypeError: a value in *signals* is of a type that cannot be turned into
            one number per sample. This is deliberately loud: such a value used
            to be silently dropped, leaving a column in the dataframe that stayed
            empty forever with nothing anywhere saying why.

    Args:
        signals (dict | th.Tensor): ``{name: values}`` where ``values`` is a
            length-``B`` tensor/array (or a bare tensor → stored as
            ``signals//default``). Each becomes a ``signals//<name>`` column.
        batch_ids (th.Tensor | np.ndarray | list): Sample IDs, length ``B``.
        preds_raw (optional): Raw model outputs (e.g. logits), length ``B``.
            Skip it if a watched loss wrapper already saved it.
        targets (optional): Ground-truth targets, length ``B``.
        preds (optional): Post-processed predictions, length ``B``.
        step (int, optional): Training step. Inferred from the training context
            when omitted.
        log (bool, optional): Also push the (mean) scalar to the dashboard
            logger, not only to the per-sample row. Defaults to False.

    Examples:
        Classification — one loss scalar per image::

            for inputs, targets, ids in train_loader: # ids: sample IDs, len B
                logits = model(inputs) # (B, num_classes)
                loss = loss_fn(logits, targets) # (B,) per-sample loss
                wl.save_signals(
                    signals={"train_loss": loss}, # (B,) -> signals//train_loss
                    batch_ids=ids,
                    preds_raw=logits, # (B, num_classes)
                    targets=targets, # (B,)
                    step=current_step,
                    log=True,
                )

        Several named per-sample metrics at once::

            wl.save_signals(
                signals={"iou": iou_per_image, "dice": dice_per_image}, # each (B,)
                batch_ids=ids,
            )
    """

    global DATAFRAME_M
    if DATAFRAME_M is None:
        DATAFRAME_M = get_dataframe()

    # Honor an explicit step (as documented); only infer from the model when it
    # is omitted. Reactive backfill on the signal-worker thread depends on this —
    # it logs derived values at the job's step, not the live (ahead) model step.
    step = step if step is not None else _get_step()

    # Log if requested for each signals
    if log:
        for reg_name, batch_scalar in signals.items():
            # Extract scalar from tensor
            scalar, batch_scalar = _extract_scalar_from_tensor(batch_scalar, ids=batch_ids)

            # Log if requested
            _log_signal(scalar, batch_scalar, reg_name, step=step)

        if batch_ids is None or len(batch_ids) == 0:
            logger.warning("No batch IDs provided for signal saving; skipping logging and saving.")
            return

    # Convert tensors to numpy for lightweight buffering
    if isinstance(batch_ids, th.Tensor):
        batch_ids_np = [str(i) for i in batch_ids.detach().cpu().tolist()]
    else:
        batch_ids_np = [str(i) for i in batch_ids] if batch_ids is not None else None

    # Normalize to np arrays
    def to_numpy(t):
        # Text predictions/labels (e.g. an LLM's generated reply, or a
        # reference/target string): keep as a native str rather than
        # wrapping in a 0-d numpy array, so it survives the
        # DataFrameManager/H5 round-trip as a plain string and the
        # `isinstance(x, str)` checks in trainer_tools.py/data_service.py
        # (which build the actual RecordMetadata/DataStat the UI renders)
        # see a real str, not an ndarray. Forcing it through the
        # classification-label uint16 cast below would raise ValueError on
        # non-numeric text -- see the dict-label JSON-string fallback in
        # data_service.py for the precedent this generalizes.
        if isinstance(t, str):
            return t
        arr = t.detach().cpu().numpy() if isinstance(t, th.Tensor) else np.asarray(t)
        if np.issubdtype(arr.dtype, np.floating):
            return arr.astype(np.float32)
        if np.issubdtype(arr.dtype, np.str_) or np.issubdtype(arr.dtype, np.object_):
            return arr
        return arr.astype(np.uint16)

    def normalize(x):
        if x is None:
            return None
        if isinstance(x, list) and isinstance(x[0], list):
            rows = [[to_numpy(t) for t in row] for row in x]
            # A sample can legitimately have zero instances (e.g. no tracked
            # class visible in frame); fall back to an all-background mask
            # shaped like its neighbors instead of reducing an empty array.
            shape = next((r[0].shape for r in rows if r), None)
            dtype = next((r[0].dtype for r in rows if r), np.uint16)
            return [
                np.max(np.array(row), axis=0) if row
                else np.zeros(shape, dtype=dtype) if shape is not None else np.zeros(0, dtype=dtype)
                for row in rows
            ]
        elif isinstance(x, list):
            return [to_numpy(t) for t in x]
        if isinstance(x, th.Tensor):
            return to_numpy(x)
        # A bare numpy array is as ordinary an input as a tensor -- half of
        # WeightsLab's own signal helpers compute in numpy. Returning None for
        # it (as this used to) created the column and then wrote nothing into
        # it, which surfaces as a metric that silently stays empty forever.
        if isinstance(x, np.ndarray):
            return to_numpy(x)
        # Scalars, so a caller who computed one value per sample in a Python
        # list-comprehension is not silently dropped either.
        if isinstance(x, (int, float, np.number)):
            return to_numpy(np.asarray(x))
        return None

    preds_np = normalize(preds)
    preds_raw_np = normalize(preds_raw)
    target_np = normalize(targets)

    def _reduce_signal(arr):
        """Collapse a per-sample signal to one value per sample."""
        if isinstance(arr, np.ndarray) and arr.ndim > 1:
            return arr.mean(axis=tuple(range(1, arr.ndim)))
        return arr

    def _coerce_signal(name, value):
        """Normalize one signal value, and REFUSE to write nothing.

        Anything ``normalize`` cannot make sense of used to come back as
        ``None``, which ``enqueue_batch`` happily accepted: the column appeared
        in the dataframe, held no values, and nothing anywhere said why. That
        is the worst possible failure for an observability feature -- the user
        sees a column and concludes the metric is broken, not the call. Fail
        loudly at the call site that can still be fixed instead.
        """
        coerced = value.detach().cpu().numpy() if hasattr(value, 'detach') else normalize(value)
        if coerced is None:
            raise TypeError(
                f"save_signals: signal {name!r} has unsupported type "
                f"{type(value).__name__}. Pass a torch.Tensor, a numpy array, a "
                f"list, or a scalar -- one value per sample, aligned with "
                f"batch_ids. (A value of None would create the column and never "
                f"write to it.)"
            )
        return _reduce_signal(coerced)

    # Processing signals
    if isinstance(signals, dict):
        losses_data = {
            'signals//' + k: _coerce_signal(k, v) for k, v in signals.items()
        }
    elif signals is not None and isinstance(signals, (th.Tensor, np.ndarray, list)):
        losses_data = {"signals//default": _coerce_signal("default", signals)}
    else:
        losses_data = None

    # Enqueue to dataframe manager buffer for efficiency.
    #
    # _seen=False (internal) writes the values WITHOUT a step, which is what
    # bumps a sample's nb_seen/last_seen: projection coordinates describe where
    # a sample sits in a picture, not a step at which the model saw it.
    if not _no_data_wrapped("save_signals"):
        DATAFRAME_M.enqueue_batch(
            sample_ids=batch_ids_np,
            preds_raw=preds_raw_np if preds_raw_np is not None else preds_raw,
            preds=preds_np if preds_np is not None else preds,
            targets=target_np if target_np is not None else targets,
            losses=losses_data,
            step=step if _seen else None
        )

    # Live 3-D projection, for the usecases that never register a flag="loss"
    # criterion and write their per-sample values straight here (YOLO/Ultralytics
    # wrappers, custom eval loops, anything hand-rolled). Between this and the
    # loss wrapper, every supported way of producing a per-sample value feeds
    # the projection. Re-entrancy safe: the projection's own coordinate
    # write-back lands in this same function and is guarded there. Not for a
    # _seen=False write, which carries no batch the model just ran.
    if _seen:
        _projection_observe_batch(batch_ids, step)

    # Reactive signals: these just-logged signals may satisfy an inputs=[...]
    # signal. Only logged (queryable) signals can be inputs. _react=False on the
    # reactive persist path prevents re-entrant dispatch.
    if _react and log and isinstance(signals, dict):
        try:
            _dispatch_or_enqueue(list(signals.keys()), batch_ids, step,
                                 get_active_origin() or 'train')
        except StaleSignalError:
            raise
        except Exception as e:
            logger.debug(f"reactive dispatch after save_signals failed: {e}")


def save_instance_signals(
    signals: dict,
    batch_ids: th.Tensor | np.ndarray | list,
    batch_idx: th.Tensor | np.ndarray | list,
    step: int | None = None,
    origin: str | None = None,
    targets: th.Tensor | np.ndarray | dict = None,
    log: bool = False,
):
    """Save **per-instance** (per-annotation) signals to the dataframe.

    This is the *one-value-per-instance* counterpart of :func:`save_signals`.
    A sample can own several instances (detection boxes, segmentation masks,
    keypoints, ...); their values are stored on the instance rows
    ``(sample_id, annotation_id)`` with ``annotation_id >= 1`` (``annotation_id 0``
    stays reserved for the per-sample row written by :func:`save_signals`).

    **Flat, sample-major (Ultralytics) format**

    Instances are passed *flattened across the whole batch*, exactly the layout
    Ultralytics/YOLO uses for a detection batch: all targets of all images are
    concatenated into one ``(num_instances_total, ...)`` tensor, and a companion
    ``batch_idx`` tensor says which image each row belongs to. So you pass the
    Ultralytics ``batch["batch_idx"]`` straight through here:

        - ``signals[name]``: flat tensor of length ``num_instances_total``
          (one scalar per instance, in sample-major order).
        - ``batch_idx``: flat tensor of length ``num_instances_total``; entry
          ``i`` is the *position in* ``batch_ids`` (i.e. the image index within
          the batch, in ``[0, B)``) that instance ``i`` belongs to.
        - ``batch_ids``: the ``B`` sample IDs for the batch (one per image).

    The ``annotation_id`` is derived automatically: instances are numbered in the
    order they appear per sample → the first instance of a sample becomes
    ``annotation_id 1``, the second ``2``, and so on (1-based, since ``0`` is the
    sample row).

    Worked example — ``batch_ids = ["img7", "img3"]`` (B = 2), 5 boxes total::

        # box: 0 1 2 3 4
        batch_idx = [ 0, 0, 1, 1, 1 ] # boxes 0-1 -> img7, 2-4 -> img3
        ious = [0.91, 0.62, 0.50, 0.74, 0.30] # one IoU per box

        wl.save_instance_signals(
            signals={"iou_instance": ious}, # -> signals//iou_instance
            batch_ids=["img7", "img3"],
            batch_idx=batch_idx,
            origin="train",
        )
        # writes:
        # ("img7", 1)=0.91 ("img7", 2)=0.62
        # ("img3", 1)=0.50 ("img3", 2)=0.74 ("img3", 3)=0.30

    Typical detection loop using the Ultralytics batch dict directly::

        image, batch_ids, batch = inputs[0], inputs[1], inputs[3]["batch"]
        raw_preds = model(image)
        iou_per_box = compute_iou(raw_preds, batch) # flat [total_instances]
        wl.save_instance_signals(
            signals={"iou_instance": iou_per_box},
            batch_ids=batch_ids,
            batch_idx=batch["batch_idx"], # Ultralytics flat index
            step=current_step,
        )

    Persisting per-instance ground truth — pass ``targets`` as a **nested**
    per-sample list (``targets[s]`` = sample ``s``'s list of instance targets),
    in the same per-sample order ``batch_idx`` implies. It is flattened
    sample-major to align with the instances::

        targets = [ # batch_ids = ["img7", "img3"]
            [box7_0, box7_1], # img7's two boxes -> annotation_id 1, 2
            [box3_0, box3_1, box3_2], # img3's three boxes -> annotation_id 1, 2, 3
        ]
        wl.save_instance_signals(signals={"iou_instance": ious},
                                 batch_ids=["img7", "img3"],
                                 batch_idx=[0, 0, 1, 1, 1],
                                 targets=targets)

    Args:
        signals (dict): ``{name: values}`` with ``values`` a flat tensor/array of
            shape ``(num_instances_total,)`` (extra dims are mean-reduced). Each
            becomes a ``signals//<name>`` column on the instance rows.
        batch_ids (th.Tensor | np.ndarray | list): The ``B`` sample IDs of the
            batch (one per image). Coerced to ``str`` internally.
        batch_idx (th.Tensor | np.ndarray | list): Flat instance→image map of
            length ``num_instances_total``, values in ``[0, B)`` — the Ultralytics
            ``batch_idx``. Out-of-range entries are skipped.
        step (int, optional): Training step. Inferred from context when omitted.
        origin (str, optional): Dataset split (``"train"``, ``"val"``, ...). When
            omitted, the active training origin is used (fallback ``"train"``).
        targets (optional): Per-instance ground truth to persist alongside the
            signals — a **nested** ``list[B]`` where ``targets[s]`` is sample
            ``s``'s list of instance targets (or a ``dict`` of such). Flattened
            sample-major to match ``batch_idx``.
        log (bool, optional): Also push the per-sample aggregated mean of each
            signal to the dashboard logger. Defaults to False.
    """
    global DATAFRAME_M
    if DATAFRAME_M is None:
        DATAFRAME_M = get_dataframe()

    step = _get_step(step=step)

    # Normalize batch_idx to numpy ints (per-instance → batch-position map)
    if isinstance(batch_idx, th.Tensor):
        batch_idx_np = batch_idx.detach().cpu().numpy().astype(int).flatten()
    else:
        batch_idx_np = np.asarray(batch_idx).astype(int).flatten()

    if len(batch_idx_np) == 0:
        return

    # Build per-instance (sample_id, annotation_id) lists from the flat batch_idx map.
    # batch_idx[i] is the image position (in batch_ids) that instance i belongs to.
    # Both lists have length num_instances_total and are ALIGNED with the flat
    # signal/target order. enqueue_instance_batch zips sample_ids with annotation_ids
    # and requires len(sample_ids) == len(annotation_ids); passing the raw batch_ids
    # (length B) instead would trip its length guard and silently drop everything for
    # any batch with more instances than images.
    #
    # annotation_id is 1-based per sample (instance_id 0 is reserved for the sample
    # row): the k-th instance of a given image becomes annotation_id k (1, 2, ...).
    # Out-of-range batch_idx entries are kept as placeholders (annotation_id 0, which
    # enqueue_instance_batch skips) so the flat signal index stays aligned.
    def _coerce_sid(x):
        # Normalize a sample id (tensor/np scalar/float) to a clean string,
        # e.g. tensor(1) -> "1", 1.0 -> "1", "0" -> "0".
        if hasattr(x, "item"):
            try:
                x = x.item()
            except Exception:
                pass
        if isinstance(x, float) and x.is_integer():
            x = int(x)
        return str(x)

    num_images = len(batch_ids)
    instance_sample_ids: list = []
    instance_annotation_ids: list[int] = []
    _per_sample_count: dict = {}
    for img_pos in batch_idx_np.tolist():
        if 0 <= img_pos < num_images:
            sid = _coerce_sid(batch_ids[img_pos])
            _per_sample_count[sid] = _per_sample_count.get(sid, 0) + 1
            instance_sample_ids.append(sid)
            instance_annotation_ids.append(_per_sample_count[sid])
        else:
            instance_sample_ids.append(None)
            instance_annotation_ids.append(0)

    if not instance_sample_ids:
        return

    # Optionally log per-sample aggregated mean to dashboard
    if log:
        for name, values in signals.items():
            try:
                arr = values.detach().cpu().numpy() if hasattr(values, 'detach') else np.asarray(values)
                if arr.size == 0:
                    continue
                scalar = float(arr.mean())
                _log_signal(scalar, None, name, step=step)
            except Exception:
                pass

    # During evaluation mode, don't mutate dataframe state
    try:
        from weightslab.components.evaluation_controller import eval_controller
        if eval_controller.is_running():
            return
    except Exception:
        pass

    # Build losses dict with signals// prefix to match save_signals convention
    losses_data = {}
    for name, values in signals.items():
        key = name if name.startswith("signals//") else f"signals//{name}"
        try:
            arr = values.detach().cpu().numpy() if hasattr(values, 'detach') else np.asarray(values)
            if arr.ndim > 1:
                arr = arr.reshape(arr.shape[0], -1).mean(axis=1)
            losses_data[key] = arr.astype(np.float32)
        except Exception:
            continue

    if not losses_data:
        return

    # origin is intentionally NOT forwarded: instance rows (annotation_id >= 1) don't
    # carry an origin; the flush derives it from the sample row (annotation_id 0).
    if not _no_data_wrapped("save_instance_signals"):
        DATAFRAME_M.enqueue_instance_batch(
            sample_ids=instance_sample_ids,
            annotation_ids=instance_annotation_ids,
            losses=losses_data,
            step=step,
            targets=targets,
        )

    # Mirror scalar instance signals into the per-instance logger history so they
    # are queryable via query_instance_history / query_per_instance.
    try:
        _inst_logger = get_logger()
        if _inst_logger is not None and hasattr(_inst_logger, "add_instance_scalars"):
            _log_step = step if step is not None else 0
            for _key, _arr in losses_data.items():
                _sig_name = _key.replace("signals//", "")
                try:
                    _inst_logger.add_instance_scalars(
                        graph_name=_sig_name,
                        sample_ids=instance_sample_ids,
                        annotation_ids=instance_annotation_ids,
                        values=_arr,
                        global_step=_log_step,
                    )
                except Exception:
                    pass
    except Exception:
        pass


def get_active_group_mask(
    group_ids: list[str],
    origin: str,
) -> th.Tensor:
    """Return a boolean mask (one entry per group_id) indicating active (non-tainted) groups.

    A group is "tainted" when at least one of its members has been marked as
    discarded in the UI. Tainted groups should be excluded from group-level loss
    computations so the model is not updated based on broken pairs/triplets.

    This should be called **before** `.mean()` in your training step, so the
    gradient for tainted groups is properly zeroed, not just suppressed in the UI.

    Args:
        group_ids: List of group ID strings for the current batch (one per pair/group).
        origin: Dataset split name matching the ledger (e.g. 'train_loader').

    Returns:
        A float tensor of shape (len(group_ids),) with 1.0 for active groups
        and 0.0 for tainted groups. Safe to multiply against your loss vector.

    Example::

        # Cosine embedding loss — one value per pair in the batch
        loss_embed = loss_cosine(e1, e2, y) # shape: (B/2,)
        group_mask = wl.get_active_group_mask(group_ids, origin="train_loader")
        # Zero out tainted pairs so they don't update weights
        n_active = group_mask.sum().clamp(min=1)
        loss_embed = (loss_embed * group_mask).sum() / n_active
    """
    global DATAFRAME_M
    if DATAFRAME_M is None:
        DATAFRAME_M = get_dataframe()

    group_ids = [str(g) for g in group_ids]
    mask = th.ones(len(group_ids), dtype=th.float32)

    if DATAFRAME_M is None or not hasattr(DATAFRAME_M, 'get_tainted_group_ids'):
        return mask

    try:
        tainted = DATAFRAME_M.get_tainted_group_ids(group_ids, origin)
        if tainted:
            for i, gid in enumerate(group_ids):
                if gid in tainted:
                    mask[i] = 0.0
    except Exception:
        pass # Fail-safe: if check fails, treat all groups as active

    return mask


def get_active_sample_mask(
    sample_ids: list[str],
    origin: str,
) -> th.Tensor:
    """Return a boolean mask (one entry per sample_id) indicating active (non-discarded) samples.

    This ensures that any sample marked as discarded in the UI is immediately
    excluded from per-sample loss calculations, even if it is already in the
    current training batch (before the sampler's next epoch refresh).

    Args:
        sample_ids: List of sample ID strings/ints for the current batch.
        origin: Dataset split name (e.g. 'train_loader').

    Returns:
        A float tensor of shape (len(sample_ids),) with 1.0 for active samples
        and 0.0 for discarded samples.
    """
    global DATAFRAME_M
    if DATAFRAME_M is None:
        DATAFRAME_M = get_dataframe()

    sample_ids = [str(sid) for sid in sample_ids]
    mask = th.ones(len(sample_ids), dtype=th.float32)

    if DATAFRAME_M is None or not hasattr(DATAFRAME_M, 'get_discarded_sample_ids'):
        return mask

    try:
        discarded_ids = DATAFRAME_M.get_discarded_sample_ids(sample_ids, origin)
        if discarded_ids:
            for i, sid in enumerate(sample_ids):
                if sid in discarded_ids:
                    mask[i] = 0.0
    except Exception:
        pass

    return mask


def save_group_signals(
    signals: dict,
    group_ids: list[str] | th.Tensor,
    origin: str = 'train',
    step: int | None = None,
    log: bool = True
):
    """
    Save and broadcast group-level statistics (e.g., contrastive loss for an image pair).

    Args:
        signals: Dictionary of {name: value} metrics for the group.
        group_ids: List of group IDs the signals belong to.
        origin: Split name ('train', 'val').
        step: Optional training step.
        log: Whether to log to the global metrics dashboard.
    """
    global DATAFRAME_M
    if DATAFRAME_M is None:
        DATAFRAME_M = get_dataframe()

    # Get current model step
    step = _get_step(step=step)

    # Convert to standard format
    # Convert to standard format, forcing to strings for consistent ledger indexing
    if isinstance(group_ids, th.Tensor):
        group_ids = group_ids.detach().cpu().numpy().astype(str).tolist()
    else:
        group_ids = [str(gid) for gid in group_ids]

    # Process signals and handle batches
    batch_signals = {}
    scalar_signals = {}

    for k, v in signals.items():
        # Prefix for UI grouping
        key = k if k.startswith("signals//") else f"signals//{k}"

        # Detect if this is a batch vector matching group_ids
        val_to_log = v

        if hasattr(v, '__len__') and not isinstance(v, (str, dict)) and len(v) == len(group_ids):
            if hasattr(v, 'detach'):
                v = v.detach().cpu().numpy()
            batch_signals[key] = v
            val_to_log = np.mean(v)
        else:
            if hasattr(v, 'item'):
                v = v.item()
            scalar_signals[key] = v
            val_to_log = v

        # Log mean/scalar to dashboard
        if log:
            _log_signal(float(val_to_log), None, k, step=step)

    # During evaluation mode we must not mutate dataframe state.
    try:
        from weightslab.components.evaluation_controller import eval_controller
        if eval_controller.is_running():
            return
    except Exception:
        pass

    if _no_data_wrapped("save_group_signals"):
        return

    # --- Group-discard filtering ---
    # If any member of a group is discarded, skip the group loss for that group.
    # Per-sample losses (e.g. classification) are still computed since samples stay in the batch.
    tainted_group_ids: set = set()
    if DATAFRAME_M is not None and hasattr(DATAFRAME_M, 'get_tainted_group_ids'):
        try:
            tainted_group_ids = DATAFRAME_M.get_tainted_group_ids(group_ids, origin)
        except Exception:
            pass # Never block training on best-effort discard check

    # Look up each group's current NB_SEEN so we can increment it (it lives in the
    # ledger, not in the `updates` dict being built below, which starts empty every call).
    current_nb_seen_by_gid = {}
    if step is not None and DATAFRAME_M is not None and hasattr(DATAFRAME_M, 'get_group_column_values'):
        try:
            current_nb_seen_by_gid = DATAFRAME_M.get_group_column_values(
                group_ids, origin, SampleStatsEx.NB_SEEN.value)
        except Exception:
            pass # Never block training on best-effort NB_SEEN lookup

    # Broadcast to all members in ledger (skip tainted groups)
    all_updates = []
    active_group_ids = []
    for i, gid in enumerate(group_ids):
        if gid in tainted_group_ids:
            continue # Skip: at least one member was discarded; group loss is undefined

        # We also record the last seen step for all members
        updates = scalar_signals.copy()
        for k, v_batch in batch_signals.items():
            updates[k] = v_batch[i]

        if step is not None:
            updates[SampleStatsEx.LAST_SEEN.value] = step
            updates[SampleStatsEx.NB_SEEN.value] = current_nb_seen_by_gid.get(gid, 0) + 1

        all_updates.append(updates)
        active_group_ids.append(gid)

    if not active_group_ids:
        return # All groups were tainted; nothing to write

    # Bulk update for performance (avoids repeated dataframe scans)
    DATAFRAME_M.update_by_groups_bulk(origin=origin, group_ids=active_group_ids, updates_list=all_updates)


def _encode_one_media(item, kind: str, fps: float, audio, sample_rate: int,
                      dataset=None):
    """Encode one media item for transport. Returns (data, mime, poster, meta).

    ``poster`` is the still the grid and list render; the full payload is only
    fetched when the user opens the sample.
    """
    import io as _io
    import numpy as _np

    from weightslab.data import media_store as _ms
    from weightslab.data import video_utils as _vu
    from weightslab.trainer.services.data_image_utils import encode_image_webp

    def _to_numpy(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
        return _np.asarray(value)

    if kind == _ms.KIND_TEXT:
        # The item IS the text (a caption, a reference completion, ...) — no
        # array conversion, no poster: the studio shows a "<text>" tag, same
        # as an unstillable audio field.
        text = "" if item is None else str(item)
        data = text.encode("utf-8")
        return data, "text/plain", b"", {"length": len(text)}

    if item is None:
        return b"", "", b"", {}
    arr = _to_numpy(item)

    if kind == _ms.KIND_AUDIO:
        data = _vu.encode_audio_wav(arr, sample_rate)
        duration = (len(arr) / float(sample_rate)) if sample_rate else 0.0
        # Audio has no still; the list shows a "♪" chip instead of a thumbnail.
        return data, "audio/wav", b"", {
            "sample_rate": int(sample_rate or 0),
            "duration_seconds": round(float(duration), 3),
        }

    if kind == _ms.KIND_POINTCLOUD:
        from weightslab.data.point_cloud_utils import (
            get_pc_range, get_point_feature_names, pack_point_cloud,
            render_thumbnail_2d_for_dataset,
        )
        points = _np.asarray(arr, dtype=_np.float32)
        data, num_points, num_features = pack_point_cloud(points)
        poster = b""
        try:
            poster = encode_image_webp(
                render_thumbnail_2d_for_dataset(dataset, points), quality=70)
        except Exception as exc:
            logger.debug("point-cloud poster render failed: %r", exc)
        # pc_range/feature_names are what the interactive 3D viewer needs to
        # frame the camera and offer the right colour modes; without them here
        # a field-streamed cloud (GetPointCloud with `field` set) would open
        # with an unframed, unlabeled scene.
        pc_range = get_pc_range(dataset, points) or ()
        feature_names = get_point_feature_names(dataset, num_features)
        return data, "application/octet-stream", poster, {
            "num_points": int(num_points),
            "num_features": int(num_features),
            "pc_range": [float(v) for v in pc_range],
            "feature_names": list(feature_names),
        }

    if kind == _ms.KIND_VIDEO:
        # [T, C, H, W] is the common torch layout; normalize to [T, H, W, C].
        if arr.ndim == 4 and arr.shape[1] in (1, 3, 4) and arr.shape[1] < min(arr.shape[2], arr.shape[3]):
            arr = _np.transpose(arr, (0, 2, 3, 1))
        data, mime, has_audio = _vu.encode_clip(
            arr, fps, audio=audio, sample_rate=sample_rate)
        poster = b""
        try:
            poster = encode_image_webp(_vu.video_poster_frame(dataset, arr), quality=70)
        except Exception as exc:
            logger.debug("video poster render failed: %r", exc)
        return data, mime, poster, {
            "frame_count": int(arr.shape[0]),
            "fps": float(fps),
            "has_audio": bool(has_audio),
            "width": int(arr.shape[2]),
            "height": int(arr.shape[1]),
            "duration_seconds": round(float(arr.shape[0]) / max(1.0, float(fps)), 3),
        }

    # image / mask: a single still. [C, H, W] -> [H, W, C].
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[0] < min(arr.shape[1], arr.shape[2]):
        arr = _np.transpose(arr, (1, 2, 0))
    frame = _vu._frames_to_uint8(arr[None])[0]
    pil = _vu._frame_to_pil(frame)
    buffer = _io.BytesIO()
    pil.save(buffer, format="PNG")
    data = buffer.getvalue()
    poster = encode_image_webp(pil.convert("RGB"), quality=70)
    return data, "image/png", poster, {
        "width": int(pil.width), "height": int(pil.height),
    }


def save_media(
    field: str,
    batch_ids,
    media,
    kind: str = "image",
    fps: float = 8.0,
    audio=None,
    sample_rate: int = 0,
    origin: str | None = None,
    dataset=None,
):
    """Attach media to a metadata field so the studio can visualize it.

    This is what makes a **generated** result viewable next to its input: any
    field — not just the sample's own input — can carry an image, a mask, a
    video clip, an audio track or a point cloud. In the studio the field becomes
    a column showing a thumbnail per row (sized to the list's row height), and
    clicking a thumbnail opens the full viewer: zoomable image, mask overlay,
    video player with frame scrubbing and sound, or the interactive 3D cloud.

    Args:
        field: metadata field name, e.g. "pred_video". Stored in the dataframe
            as the column ``media:pred_video``.
        batch_ids: the sample ids this media belongs to (same order as ``media``).
        media: a sequence, one entry per id. Video entries are ``[T, H, W, C]``
            (or ``[T, C, H, W]``); images/masks are ``[H, W]``/``[H, W, C]``;
            point clouds are ``[N, F]`` float; audio is a 1-D waveform; text
            entries are plain strings.
        kind: one of "image", "mask", "video", "audio", "pointcloud", "text".
        fps: frame rate for video entries.
        audio: optional per-sample waveforms muxed into video entries; pass a
            single waveform to reuse it for every sample.
        sample_rate: sample rate for ``audio`` (required for it to be muxed).
        origin: loader name; defaults to the active one.
        dataset: optional dataset, used only for its poster/thumbnail hooks.

    Example:
        >>> generated = to_clip_space(sampled)          # [B, T, H, W, C] uint8
        >>> wl.save_media("pred_video", batch_ids=uids, media=generated,
        ...               kind="video", fps=8, audio=waveforms, sample_rate=16000)
    """
    from weightslab.data import media_store

    global DATAFRAME_M
    if DATAFRAME_M is None:
        DATAFRAME_M = get_dataframe()
    if DATAFRAME_M is None:
        logger.warning("save_media: no dataframe registered; skipping.")
        return

    if batch_ids is None or media is None:
        return
    if isinstance(batch_ids, th.Tensor):
        ids = [str(i) for i in batch_ids.detach().cpu().tolist()]
    else:
        ids = [str(i) for i in batch_ids]
    if len(ids) == 0:
        return

    origin = origin or get_active_origin() or "train_loader"
    column = media_store.media_column(field)

    # A single waveform is broadcast to every sample; a sequence is per-sample.
    audio_is_per_sample = (
        audio is not None
        and hasattr(audio, "__len__")
        and len(audio) == len(ids)
        and hasattr(audio[0], "__len__")
    )

    for index, sample_id in enumerate(ids):
        if index >= len(media):
            break
        try:
            item_audio = audio[index] if audio_is_per_sample else audio
            data, mime, poster, meta = _encode_one_media(
                media[index], kind=kind, fps=fps, audio=item_audio,
                sample_rate=sample_rate, dataset=dataset)
            if not data:
                continue
            entry = {
                "field": field, "sample_id": sample_id, "data": data,
                "mime": mime, "kind": kind, "poster": poster, "meta": meta,
            }
            media_store.put(field, sample_id, data, mime, kind,
                            poster=poster, meta=meta)
            # Only the small descriptor goes in the dataframe; the bytes stay in
            # the media store and are streamed on demand by GetMedia.
            DATAFRAME_M.update_values(
                origin=origin,
                sample_id=int(sample_id) if str(sample_id).isdigit() else sample_id,
                updates={column: media_store.descriptor_json(entry)},
            )
        except Exception as exc:
            logger.warning("save_media(%s) failed for sample %s: %r",
                           field, sample_id, exc)
def save_model_signals(
    signals: dict,
    step: int | None = None,
):
    """Save **per-step** scalars that describe the MODEL, not any sample.

    This is the step-keyed sibling of :func:`save_signals` (per sample),
    :func:`save_instance_signals` (per annotation) and
    :func:`save_group_signals` (per group). Those three all write onto
    dataframe rows, because every value they record belongs to something in
    the dataset. A gradient norm does not: it belongs to the optimization
    step that produced it, and the batch behind it is incidental. So nothing
    here touches the dataframe — each value becomes one point on its own
    signal curve, plotted exactly like a watched loss.

    Reach for this for training-dynamics values: gradient norms, weight
    norms, activation statistics, learning rate, gradient-to-weight ratios.
    Anything you would otherwise have had to fake by broadcasting one number
    across a whole batch of ``batch_ids`` — which pollutes every one of those
    samples' history with a value that was never about them.

    Naming is what groups the curves in the UI, since ``/`` is a path
    separator there. The convention the shipped examples use:

        ``metrics/global/<name>``            whole-model values
        ``metrics/layer/<layer_id>/<name>``  per-layer values

    Args:
        signals (dict): ``{name: value}``. Values may be Python numbers, or
            0-d / reducible tensors and arrays (mean-reduced to one scalar).
            Non-finite values (NaN/inf) are dropped rather than plotted —
            a diverging run should break the curve, not the dashboard.
        step (int, optional): Training step. Inferred from the watched
            model's age when omitted, same as every other ``save_*`` verb.

    Examples:
        Global gradient norm, straight after ``backward()``::

            total = sum(p.grad.pow(2).sum() for p in model.parameters()
                        if p.grad is not None)
            wl.save_model_signals({"metrics/global/grad_norm": total.sqrt()})

        Per-layer weight norm::

            wl.save_model_signals({
                f"metrics/layer/{lid}/weights_norm": layer.weight.norm()
                for lid, layer in tracked.items()
            })

    See also:
        :func:`track_model_signals` — collects all of the above for you via
        hooks, so a script never writes this loop by hand.
    """
    if not signals:
        return

    step = _get_step(step=step)

    for name, value in signals.items():
        # One scalar per name per step. `_extract_scalar_from_tensor` already
        # handles 0-d tensors, arrays and plain numbers (mean-reducing
        # anything with extra dims), so a caller can hand over whatever shape
        # their metric naturally has.
        scalar, _ = _extract_scalar_from_tensor(value)
        if scalar is None:
            try:
                scalar = float(value)
            except (TypeError, ValueError):
                logger.debug(f"save_model_signals: skipping non-numeric signal {name!r}")
                continue

        # A NaN/inf gradient norm is real information ("this run just blew
        # up"), but it is not a plottable point — it rescales the whole axis
        # and hides every healthy value before it. Drop the point and say so
        # once, so the gap in the curve is the signal.
        if not math.isfinite(scalar):
            logger.warning(f"save_model_signals: {name} is {scalar} at step {step}; point dropped")
            continue

        try:
            _logger_obj = get_logger()
        except Exception:
            _logger_obj = None
        if _logger_obj is None or not hasattr(_logger_obj, 'add_scalars'):
            return

        # `aggregate_by_step=False` + no per-sample map is the immediate path:
        # the point is appended to this signal's history as-is instead of
        # being averaged into a per-step bucket (see LoggerQueue.add_scalars).
        # That is what we want — there is only ever one value per step here,
        # so there is nothing to aggregate, and buffering it would delay the
        # point by a step for no benefit.
        _logger_obj.add_scalars(
            name,
            {name: scalar},
            global_step=step,
            signal_per_sample=None,
            aggregate_by_step=False,
        )


def track_model_signals(model=None, **kwargs):
    """Instrument a watched model so its training dynamics log themselves.

    Thin re-export of
    :func:`weightslab.components.model_signals.track_model_signals`; see that
    function for the full argument list. Equivalent to passing
    ``track_model_signals=True`` to ``watch_or_edit(model, flag="model")``.
    """
    from weightslab.components.model_signals import track_model_signals as _track
    return _track(model, **kwargs)


def clear_all():
    """Clear all WeightsLab registries (models, dataloaders, etc.)."""
    global DATAFRAME_M
    ledgers.clear_all()
    # The cached dataframe handle is a ledger Proxy that clear_all just
    # orphaned: the next registration creates a NEW proxy, and save_signals
    # kept writing to the dead one ("Proxy target not set"). Re-resolve lazily.
    DATAFRAME_M = None
    _training_guard.steps_without_model = 0
    # The projection hooks the model the ledger just let go of; a later wrap
    # would re-attach anyway, but until then nothing should keep capturing its
    # forward passes, nor apply a parked checkpoint restore to the next model.
    _detach_projection()
    from weightslab.projection import clear_pending_restore
    from weightslab.projection.registry import clear_registry
    clear_pending_restore()
    clear_registry()


def _unpack_batch(batch, device=None):
    """Heuristically unpack (inputs, targets, ids) from a batch.

    Supports tuple/list of 1-3 elements and dict-style batches.
    Returns ``(inputs, targets, ids, metadata)`` — targets, ids, and metadata may be ``None``.
    """
    inputs = targets = ids = metadata = None

    if isinstance(batch, (list, tuple)):
        n = len(batch)
        if n >= 1:
            inputs = batch[0]
        if n >= 2:
            ids = batch[1]
        if n >= 3:
            targets = batch[2]
        if n >= 4:
            metadata = batch[3]
    elif isinstance(batch, dict):
        for key in ("image", "input", "x", "data"):
            if key in batch:
                inputs = batch[key]
                break
        if inputs is None and batch:
            inputs = next(iter(batch.values()))
        for key in ("label", "target", "y", "mask"):
            if key in batch:
                targets = batch[key]
                break
        for key in ("id", "sample_id", "idx", "index"):
            if key in batch:
                ids = batch[key]
                break
        for key in ("metadata", "meta", "info"):
            if key in batch:
                metadata = batch[key]
                break
    else:
        inputs = batch

    if device is not None:
        for obj in (inputs, targets):
            if obj is not None and hasattr(obj, "to"):
                try:
                    obj = obj.to(device)
                except Exception:
                    pass
        # re-assign after potential device move
        if isinstance(batch, (list, tuple)):
            inputs = inputs
            targets = targets

    return inputs, ids, targets, metadata


# ##############################################################################################################
# EVALUATION MODE PUBLIC API
# ##############################################################################################################

def _resolve_module_device(module):
    """Where a module's tensors live: parameters, else buffers, else the GPU.

    Returns None only when there is genuinely nothing to go on (no torch, no
    tensors, no accelerator) — in which case leaving the batch where it is, is
    the only honest option.
    """
    try:
        import torch as _th
    except Exception:
        return None

    for getter in ("parameters", "buffers"):
        try:
            fn = getattr(module, getter, None)
            if fn is None:
                continue
            for tensor in fn():
                return tensor.device
        except Exception:
            continue

    # A module with neither (or a proxy that forwards neither) still has to
    # meet its batch somewhere: prefer the accelerator, since a CPU batch
    # reaching a CUDA model is the failure this exists to prevent.
    try:
        if _th.cuda.is_available():
            return _th.device("cuda")
    except Exception:
        pass
    return None


def _move_to_device(value, device):
    """Move tensors to ``device``, descending into tuples/lists/dicts.

    Anything that is not a tensor (ids, strings, metadata dicts) is returned
    unchanged, and a failure to move is not fatal — the caller still reports
    the forward error, which is more informative than a half-moved batch.
    """
    if device is None or value is None:
        return value
    if hasattr(value, "to") and hasattr(value, "device"):
        try:
            return value.to(device)
        except Exception:
            return value
    if isinstance(value, dict):
        return {k: _move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        moved = [_move_to_device(v, device) for v in value]
        return type(value)(moved) if isinstance(value, list) else tuple(moved)
    return value


def _make_default_eval_fn(model):
    """Return a default evaluation callable that uses all registered ledger signals.

    This is used when no ``@wl.eval_fn`` decorator was applied. For every
    batch it:

    1. Unpacks ``(inputs, targets, ids)`` using a heuristic (tuple/list/dict).
    2. Runs ``model(inputs)`` → ``preds`` under ``torch.no_grad()``.
    3. Calls every signal registered in the ledger as
       ``signal(preds, targets, batch_ids=ids)`` so the wrapped
       ``forward`` / ``compute`` methods fire and log averages to the
       evaluation-mode buffer.

    Loss-style signals (wrapped ``forward``) and metric-style signals
    (wrapped ``compute``) are both handled. Per-signal errors are silently
    skipped so a missing target or shape mismatch does not abort the whole
    evaluation.
    """
    def _default_eval(loader):
        from weightslab.backend.ledgers import list_signals, get_signal

        try:
            model.eval()
        except Exception:
            pass

        try:
            import torch as _th
            no_grad_ctx = _th.no_grad()
            no_grad_ctx.__enter__()
        except Exception:
            no_grad_ctx = None

        try:
            # Resolve where the model actually lives, and put the batch there.
            #
            # This used to read the first parameter and swallow every failure,
            # leaving device=None — and a None device means the batch is never
            # moved, so a CUDA model meets a CPU batch and every forward dies
            # with "found at least two devices". Fall back through buffers (a
            # model can be all-buffers) and then to the accelerator, so the
            # answer is CUDA whenever CUDA is in play.
            device = _resolve_module_device(model)

            # Re-home the module onto that device. Non-persistent buffers are
            # absent from a state_dict, so a checkpoint restore can leave them
            # behind on CPU while the parameters are on CUDA; .to() is a no-op
            # for anything already there and fixes exactly that case.
            if device is not None:
                try:
                    model.to(device)
                except Exception:
                    pass

            # Signals retired mid-pass because they raised (see below).
            _failed_signals = set()

            # Resolve registered signals once before the loop.
            signal_names = []
            try:
                signal_names = list_signals() or []
            except Exception:
                pass

            for batch in loader:
                try:
                    inputs, ids, targets, _ = _unpack_batch(batch, device)

                    if inputs is None:
                        continue

                    # Move recursively: a model can take a tuple/list/dict of
                    # tensors, and a top-level hasattr(x, "to") check silently
                    # leaves every one of those on the CPU.
                    inputs = _move_to_device(inputs, device)
                    targets = _move_to_device(targets, device)

                    preds = model(inputs) # infer predictions

                    # Call each registered signal so its wrapped forward/compute
                    # fires and feeds into the evaluation-mode logger buffer.
                    for sig_name in signal_names:
                        if sig_name in _failed_signals:
                            continue
                        try:
                            sig = get_signal(sig_name)
                            if sig is None:
                                continue
                            # Signal wrappers are not uniform: some accept
                            # batch_ids, some only (preds, targets), and a few
                            # only predictions. Try the richest signature first
                            # then fall back gracefully.
                            attempted = False
                            if targets is not None and ids is not None:
                                try:
                                    sig(preds, targets, batch_ids=ids)
                                    attempted = True
                                except TypeError:
                                    pass

                            if not attempted and targets is not None:
                                try:
                                    sig(preds, targets)
                                    attempted = True
                                except TypeError:
                                    pass

                            if not attempted and ids is not None:
                                try:
                                    sig(preds, batch_ids=ids)
                                    attempted = True
                                except TypeError:
                                    pass

                            if not attempted:
                                sig(preds)
                        except Exception as _se:
                            # Retire the signal for the rest of this pass.
                            #
                            # These calls hand a signal the model's RAW output,
                            # which not every metric accepts: a binary metric
                            # given [B, num_classes] indexes out of bounds. On
                            # CPU that is the IndexError we just caught; on
                            # CUDA the same index is a device-side assert that
                            # poisons the context for the WHOLE process, so the
                            # next training step dies somewhere unrelated.
                            # Repeating it once per batch turns one bad
                            # contract into a guaranteed kill.
                            _failed_signals.add(sig_name)
                            logger.warning(
                                "[wl.default_eval] signal '%s' failed and is "
                                "skipped for this evaluation: %s | preds=%s "
                                "targets=%s. Signals are called with the "
                                "model's raw output — a metric that needs a "
                                "different shape must adapt it in update().",
                                sig_name, _se,
                                tuple(getattr(preds, "shape", ())) or "n/a",
                                tuple(getattr(targets, "shape", ())) or "n/a",
                            )

                except Exception as _be:
                    # A device mismatch here used to surface as a bare debug
                    # line repeated once per batch, with nothing saying WHICH
                    # tensor was where. Name the devices so the next one is
                    # diagnosable from the log alone.
                    _where = ""
                    if "two devices" in str(_be):
                        try:
                            _where = (f" (model on {_resolve_module_device(model)}, "
                                      f"inputs on {getattr(inputs, 'device', 'n/a')})")
                        except Exception:
                            pass
                    logger.warning(
                        "[wl.default_eval] batch forward failed: %s%s", _be, _where)
        finally:
            if no_grad_ctx is not None:
                try:
                    no_grad_ctx.__exit__(None, None, None)
                except Exception:
                    pass

        try:
            model.train()
        except Exception:
            pass

    return _default_eval


def load_experiment(exp_hash: str = None) -> bool:
    """Load an experiment's last state into this process.

    Its per-sample state replaces the data grid's -- last signal values, tags,
    discards and predictions, from its data store (``checkpoints/data/data.h5``
    and ``arrays.h5``) or, when only that remains, its newest
    ``*_dataframe.parquet`` export -- and its weights are loaded when a model is
    registered. The UI's run restore does the same.

    Made for a viewer over finished runs: wrap hyperparameters with
    ``root_log_dir`` set to the folder holding the runs (each in its own
    subfolder, at any depth up to 3) and ``checkpoint_manager: {read_only:
    True}``. The current experiment is then the most recent run found, no new
    experiment is created, nothing is written into the runs, and every run is
    listed in the UI's runs popup, ready to load. ``serve()`` loads the current
    one when nothing was loaded yet.

    Args:
        exp_hash: The run to load (any hash listed in the runs popup, from any
            discovered folder). Default: the current experiment.

    Returns:
        True when the state was applied.
    """
    cm = get_checkpoint_manager()
    if cm is None or not hasattr(cm, 'load_experiment'):
        logger.warning("load_experiment: no checkpoint manager (wrap hyperparameters with root_log_dir first)")
        return False
    ok = bool(cm.load_experiment(exp_hash))
    if not ok:
        logger.warning(f"load_experiment: could not load {exp_hash or 'the current experiment'}")
    return ok


def on_experiment_load(func):
    """Decorator: run ``func(exp_hash, root_dir)`` after each experiment load
    (``load_experiment``, the UI's run restore, auto-resume).

    ``root_dir`` is the experiment folder owning ``exp_hash``. Use it to attach
    what WeightsLab did not persist for that run, e.g. predictions the training
    script kept in its own files::

        @wl.on_experiment_load
        def show_predictions(exp_hash, root_dir):
            z = np.load(root_dir / "preds.npz")
            wl.save_signals(signals={"pred_pixels": z["masks"].sum((1, 2))},
                            batch_ids=z["ids"], preds=z["masks"], log=False)
    """
    from weightslab.components.checkpoint_manager import register_experiment_load_hook
    return register_experiment_load_hook(func)


def eval_fn(func):
    """Decorator that registers a function as the evaluation runner.

    The decorated function receives a single *loader* argument — a
    ``_EvalManagedLoader`` wrapping the requested split's
    ``DataLoaderInterface``. It should iterate that loader and compute
    the watched criteria / metrics exactly as in a normal test pass. All
    ``add_scalars`` calls are intercepted by the logger's evaluation-mode
    buffer.

    Usage::

        @wl.eval_fn
        def eval_pass(loader):
            model.eval()
            with torch.no_grad():
                for batch in loader:
                    inputs, targets = batch[:2]
                    preds = model(inputs)
                    criterion(preds, targets)
    """
    global _REGISTERED_EVAL_FN
    _REGISTERED_EVAL_FN = func
    return func


def pointcloud_thumbnail(func):
    """Register a custom 2D thumbnail renderer for point-cloud samples.

    For ``task_type = "detection_pointcloud"`` the studio previews each sample
    as a server-rendered 2D image (default: BEV; ``range`` for a LiDAR
    scan-style spherical projection). This decorator overrides that with your
    own function, e.g. a range/spherical projection:

        @wl.pointcloud_thumbnail
        def to_range_image(points): # points: [M, 2..F] float
            return my_range_projection(points) # -> (H, W, 3) uint8 or PIL.Image

    (Note: ``@wl.3d_pc_thumb`` isn't valid Python — identifiers can't start
    with a digit — so the verb is spelled out.) A ``render_thumbnail_2d``
    method on the dataset takes precedence over this global registration.
    See also [[detection-3d-pipeline]].
    """
    from weightslab.data.point_cloud_utils import register_thumbnail_fn
    return register_thumbnail_fn(func)


def pointcloud_boxes(func):
    """Register a custom box projector for point-cloud thumbnails/overlays.

    Maps metric boxes ([N, 7..9] 3D or [N, 4..6] 2D rows) to normalized
    ``[x1, y1, x2, y2, cls, conf]`` boxes in the thumbnail image frame, so the
    overlay lines up with a custom ``@wl.pointcloud_thumbnail`` projection:

        @wl.pointcloud_boxes
        def boxes_to_range(boxes):
            return my_boxes_in_range_frame(boxes) # -> [N, 6] normalized

    A ``project_boxes_2d`` method on the dataset takes precedence.
    """
    from weightslab.data.point_cloud_utils import register_boxes_fn
    return register_boxes_fn(func)


def trigger_pending_evaluation_async() -> bool:
    """Start a background worker to execute the pending evaluation.

    Model, loaders, and eval function are resolved automatically from the
    ledger (registered via ``wl.watch_or_edit`` and ``@wl.eval_fn``).

    Returns ``True`` when a worker is active or started, ``False`` when
    there is no pending/running evaluation to service.
    """
    from weightslab.components.evaluation_controller import eval_controller

    if not (eval_controller.is_pending() or eval_controller.is_running()):
        return False

    def _worker() -> None:
        global _EVAL_WORKER_THREAD
        try:
            while True:
                _ = run_pending_evaluation()

                if not (eval_controller.is_pending() or eval_controller.is_running()):
                    break

                time.sleep(0.02)
        except Exception as exc:
            logger.exception("[wl.trigger_pending_evaluation_async] worker failed: %s", exc)
        finally:
            with _EVAL_WORKER_LOCK:
                _EVAL_WORKER_THREAD = None
            # Belt-and-suspenders: if the controller is somehow still in a live
            # state after the worker exits (e.g. unhandled exception bypassed the
            # mark_error call inside run_pending_evaluation), forcibly mark it as
            # errored so the UI and watchdog both see a terminal state.
            try:
                from weightslab.components.evaluation_controller import eval_controller as _ec
                if _ec.is_running() or _ec.is_pending():
                    _ec.mark_error("Evaluation worker terminated unexpectedly")
            except Exception:
                pass

    global _EVAL_WORKER_THREAD
    with _EVAL_WORKER_LOCK:
        if _EVAL_WORKER_THREAD is not None and _EVAL_WORKER_THREAD.is_alive():
            return True

        _EVAL_WORKER_THREAD = threading.Thread(
            target=_worker,
            name="WL-EvalWorker",
            daemon=True,
        )
        _EVAL_WORKER_THREAD.start()

    return True


def run_pending_evaluation(
    loaders: dict = None,
    model=None,
    eval_fn=None,
    device=None,
) -> bool:
    """Check for a pending evaluation request and execute it if one is present.

    All parameters are optional — when omitted, each is resolved from the
    ledger automatically (model registered via ``wl.watch_or_edit``,
    loaders via ``wl.watch_or_edit(..., flag='data')``, eval function via
    the ``@wl.eval_fn`` decorator).

    Can still be called from the training loop with explicit arguments for
    backwards-compatibility::

        if wl.run_pending_evaluation(): # ledger mode — no args needed
            continue

    Args:
        loaders: Optional mapping of *loader_name* → ``DataLoaderInterface``.
                  When ``None``, the loader is looked up by split name from
                  the ledger.
        model: Optional tracked model instance (used to read ``get_age()``).
                  When ``None``, resolved from the ledger.
        eval_fn: Optional callable with signature ``eval_fn(loader) -> None``.
                  When ``None``, the function registered via ``@wl.eval_fn``
                  is used.
        device: Unused; kept for API symmetry.

    Returns:
        ``True`` if an evaluation was executed (caller should ``continue``
        the training loop), ``False`` otherwise.
    """
    from weightslab.components.evaluation_controller import eval_controller
    from weightslab.components.global_monitoring import pause_controller
    from weightslab.backend.ledgers import get_logger, get_checkpoint_manager

    req = eval_controller.consume_request()
    if req is None:
        return False

    split_name: str = req.get("split_name", "")
    tags: list = req.get("tags", [])
    use_full_set: bool = req.get("use_full_set", True)
    was_paused: bool = req.get("was_paused", False)
    max_steps = req.get("max_steps", None)

    logger_obj = logging.getLogger(__name__)
    logger_obj.info(
        "[wl.run_pending_evaluation] split=%s tags=%s full_set=%s was_paused=%s max_steps=%s",
        split_name, tags, use_full_set, was_paused, max_steps,
    )

    # Resolve model from ledger when not provided explicitly.
    _model = model
    if _model is None:
        try:
            _model = get_model()
        except Exception:
            _model = None
    if _model == None:  # noqa: E711 -- an empty ledger Proxy: no model wrapped
        _model = None

    # Resolve eval_fn from decorator registry → fall back to built-in default.
    _eval_fn = eval_fn if eval_fn is not None else _REGISTERED_EVAL_FN
    if _eval_fn is None:
        if _model is not None:
            _eval_fn = _make_default_eval_fn(_model)
        else:
            eval_controller.mark_error(
                "No evaluation function and no model available. Register a model with "
                "wl.watch_or_edit(model, flag='model') or decorate your eval function with @wl.eval_fn."
            )
            if was_paused:
                pause_controller.pause()
            return True

    # Get the target DataLoaderInterface from explicit loaders dict or ledger.
    if loaders is not None:
        loader_if = loaders.get(split_name)
    else:
        try:
            loader_if = get_dataloader(split_name)
        except Exception:
            loader_if = None

    if loader_if is None:
        available = list(loaders.keys()) if loaders is not None else "(from ledger)"
        eval_controller.mark_error(
            f"Loader '{split_name}' not found. Available: {available}"
        )
        if was_paused:
            pause_controller.pause()
        return True

    # ------------------------------------------------------------------
    # 1. Save sampler state and force shuffle=False during evaluation
    # ------------------------------------------------------------------
    sampler = _resolve_eval_sampler(loader_if)
    prev_shuffle = bool(getattr(sampler, "shuffle", False)) if sampler is not None else False
    if sampler is not None and hasattr(sampler, "shuffle"):
        sampler.shuffle = False

    # ------------------------------------------------------------------
    # 2. Apply tag filter via eval allow-list (similar to discard logic)
    # ------------------------------------------------------------------
    prev_eval_allow_list = None
    filtered_count = None
    if not use_full_set and tags and (sampler is None or not hasattr(sampler, "_eval_allow_list")):
        eval_controller.mark_error(
            f"Loader '{split_name}' does not support tag-filter evaluation"
        )
        _restore_eval_state(sampler, prev_shuffle, prev_eval_allow_list)
        if was_paused:
            pause_controller.pause()
        return True

    if sampler is not None and hasattr(sampler, "_eval_allow_list"):
        prev_eval_allow_list = getattr(sampler, "_eval_allow_list", None)
        if not use_full_set and tags:
            allow_list = _build_eval_allow_list(loader_if, tags, split_name)
            sampler._eval_allow_list = allow_list
        else:
            sampler._eval_allow_list = None
        # After setting allow-list, check if any samples remain
        try:
            filtered_count = len(loader_if)
        except Exception:
            filtered_count = None
        if filtered_count == 0:
            eval_controller.mark_error(f"Evaluation set is empty after filtering (tags={tags}, split={split_name})")
            logger_obj.error(f"[wl.run_pending_evaluation] Evaluation set is empty after filtering (tags={tags}, split={split_name})")
            # Restore sampler state
            _restore_eval_state(sampler, prev_shuffle, prev_eval_allow_list)
            if was_paused:
                pause_controller.pause()
            return True

    # Reset dataloader iterator so we start from index 0
    if hasattr(loader_if, "reset_iterator"):
        try:
            loader_if.reset_iterator()
        except Exception:
            if hasattr(loader_if, "_iterator"):
                loader_if._iterator = None
    elif hasattr(loader_if, "_iterator"):
        loader_if._iterator = None

    # ------------------------------------------------------------------
    # 3. Compute eval hash and start logger evaluation mode
    # ------------------------------------------------------------------
    chkpt_mgr = get_checkpoint_manager()
    base_hash = chkpt_mgr.get_current_experiment_hash() if chkpt_mgr else "unknown"
    signal_logger = get_logger()

    eval_count = 1
    eval_hash = f"{base_hash}_{eval_count}"
    if signal_logger is not None:
        eval_count = signal_logger.get_next_evaluation_count(base_hash)
        eval_hash = f"{base_hash}_{eval_count}"
        signal_logger.start_evaluation_mode(split_name, eval_hash, evaluation_tags=tags)

    # ------------------------------------------------------------------
    # 4. Compute total samples for progress reporting
    # ------------------------------------------------------------------
    try:
        total_batches = len(loader_if)
    except Exception:
        total_batches = 0

    try:
        if max_steps is not None:
            max_steps = int(max_steps)
            if max_steps > 0:
                total_batches = min(total_batches, max_steps) if total_batches > 0 else max_steps
        else:
            max_steps = None
    except Exception:
        max_steps = None

    eval_controller.report_progress(0, total_batches, f"Evaluating '{split_name}'…")

    # ------------------------------------------------------------------
    # 5. Run evaluation with bounded timeout + cancellation checks
    # ------------------------------------------------------------------
    # Freeze model age during evaluation by switching to EVAL tracking mode.
    _prev_tracking_mode = None
    if _model is not None and hasattr(_model, "set_tracking_mode"):
        try:
            from weightslab.components.tracking import TrackingMode as _TrackingMode
            _prev_tracking_mode = getattr(_model, "tracking_mode", None)
            _model.set_tracking_mode(_TrackingMode.EVAL)
            _model.eval() if hasattr(_model, 'eval') else None
        except Exception:
            pass

    controlled_loader = _EvalManagedLoader(loader_if, split_name, total_batches, max_batches=max_steps)
    eval_error = None

    # Set evaluation context (exempt from watchdog timeouts) and guarding
    from weightslab.components.global_monitoring import set_in_evaluation, reset_in_evaluation
    eval_context_token = set_in_evaluation(True)

    try:
        with th.no_grad():
            _eval_fn(controlled_loader)
    except _EvalCanceled as exc:
        logger_obj.warning("[wl.run_pending_evaluation] canceled: %s", exc)
        eval_controller.mark_canceled(str(exc))
        if signal_logger is not None and hasattr(signal_logger, "abort_evaluation_mode"):
            signal_logger.abort_evaluation_mode()
        _restore_eval_state(sampler, prev_shuffle, prev_eval_allow_list, model=_model, prev_tracking_mode=_prev_tracking_mode)
        if was_paused:
            pause_controller.pause()
        return True
    except _EvalTimeout as exc:
        logger_obj.error("[wl.run_pending_evaluation] timeout: %s", exc)
        eval_error = f"Evaluation timeout: {exc}"
        eval_controller.mark_error(eval_error)
        if signal_logger is not None and hasattr(signal_logger, "abort_evaluation_mode"):
            signal_logger.abort_evaluation_mode()
        _restore_eval_state(sampler, prev_shuffle, prev_eval_allow_list, model=_model, prev_tracking_mode=_prev_tracking_mode)
        if was_paused:
            pause_controller.pause()
        return True
    except Exception as exc:
        import traceback
        tb_str = traceback.format_exc()
        eval_error = f"{type(exc).__name__}: {exc}"
        logger_obj.error("[wl.run_pending_evaluation] eval_fn raised: %s\n%s", exc, tb_str)
        eval_controller.mark_error(eval_error)
        if signal_logger is not None and hasattr(signal_logger, "abort_evaluation_mode"):
            signal_logger.abort_evaluation_mode()
        _restore_eval_state(sampler, prev_shuffle, prev_eval_allow_list, model=_model, prev_tracking_mode=_prev_tracking_mode)
        if was_paused:
            pause_controller.pause()
        return True
    finally:
        # Reset evaluation context
        reset_in_evaluation(eval_context_token)

    # A cancel request can arrive just as eval_fn returns. In that race window,
    # honor cancellation before finalizing marker persistence.
    if eval_controller.is_cancel_requested():
        cancel_reason = f"Evaluation on '{split_name}' canceled by user"
        logger_obj.warning("[wl.run_pending_evaluation] canceled after eval_fn return: %s", cancel_reason)
        eval_controller.mark_canceled(cancel_reason)
        if signal_logger is not None and hasattr(signal_logger, "abort_evaluation_mode"):
            signal_logger.abort_evaluation_mode()
        _restore_eval_state(sampler, prev_shuffle, prev_eval_allow_list, model=_model, prev_tracking_mode=_prev_tracking_mode)
        if was_paused:
            pause_controller.pause()
        return True

    # ------------------------------------------------------------------
    # 6. Finalise: stop eval mode → creates average markers in logger
    # ------------------------------------------------------------------
    if eval_controller.is_cancel_requested():
        cancel_reason = f"Evaluation on '{split_name}' canceled by user"
        logger_obj.warning("[wl.run_pending_evaluation] canceled before marker finalization: %s", cancel_reason)
        eval_controller.mark_canceled(cancel_reason)
        if signal_logger is not None and hasattr(signal_logger, "abort_evaluation_mode"):
            signal_logger.abort_evaluation_mode()
        _restore_eval_state(sampler, prev_shuffle, prev_eval_allow_list, model=_model, prev_tracking_mode=_prev_tracking_mode)
        if was_paused:
            pause_controller.pause()
        return True

    model_age = 0
    try:
        model_age = _model.get_age() - 1 if _model is not None and hasattr(_model, "get_age") else 0 # Model anticipates a step after eval, so subtract 1 to report the age corresponding to the just-evaluated checkpoint.
    except Exception:
        pass

    # One more cancel check immediately before marker finalization - this catches
    # cancel requests that arrived during the very end of eval_fn execution.
    if eval_controller.is_cancel_requested():
        cancel_reason = f"Evaluation on '{split_name}' canceled by user (final pre-marker check)"
        logger_obj.warning("[wl.run_pending_evaluation] canceled before marker finalization (final): %s", cancel_reason)
        eval_controller.mark_canceled(cancel_reason)
        if signal_logger is not None and hasattr(signal_logger, "abort_evaluation_mode"):
            signal_logger.abort_evaluation_mode()
        _restore_eval_state(sampler, prev_shuffle, prev_eval_allow_list, model=_model, prev_tracking_mode=_prev_tracking_mode)
        if was_paused:
            pause_controller.pause()
        return True

    result: dict = {}
    if signal_logger is not None:
        result = signal_logger.stop_evaluation_mode(model_age)

    # Another narrow race window exists between stop_evaluation_mode() and
    # mark_done(); if cancel arrives here, purge that eval hash and report canceled.
    if eval_controller.is_cancel_requested():
        cancel_reason = f"Evaluation on '{split_name}' canceled by user"
        logger_obj.warning("[wl.run_pending_evaluation] canceled after marker finalization: %s", cancel_reason)
        if signal_logger is not None:
            # Remove evaluation hash from history and pending queue
            if hasattr(signal_logger, "remove_evaluation_hash"):
                signal_logger.remove_evaluation_hash(eval_hash)
            # Also abort any remaining evaluation mode state for extra safety
            if hasattr(signal_logger, "abort_evaluation_mode"):
                signal_logger.abort_evaluation_mode()
        eval_controller.mark_canceled(cancel_reason)
        _restore_eval_state(sampler, prev_shuffle, prev_eval_allow_list, model=_model, prev_tracking_mode=_prev_tracking_mode)
        if was_paused:
            pause_controller.pause()
        return True

    eval_controller.report_progress(total_batches, total_batches, "Done")

    # ------------------------------------------------------------------
    # 7. Restore shuffle + allow-list + tracking mode
    # ------------------------------------------------------------------
    _restore_eval_state(sampler, prev_shuffle, prev_eval_allow_list, model=_model, prev_tracking_mode=_prev_tracking_mode)

    # ------------------------------------------------------------------
    # 8. Pause training
    # ------------------------------------------------------------------
    pause_controller.pause()

    # Atomic completion: if cancel was requested in the final race window,
    # convert to canceled and purge markers for this eval hash.
    if hasattr(eval_controller, "mark_done_unless_canceled"):
        marked_done = eval_controller.mark_done_unless_canceled(result)
        if not marked_done:
            if signal_logger is not None:
                if hasattr(signal_logger, "remove_evaluation_hash"):
                    signal_logger.remove_evaluation_hash(eval_hash)
                if hasattr(signal_logger, "abort_evaluation_mode"):
                    signal_logger.abort_evaluation_mode()
            return True
    else:
        eval_controller.mark_done(result)

    # Console output — visible even without Weights Studio connected.
    logger.info(f"\n{'='*70}")
    logger.info(f"[WeightsLab] Evaluation Results")
    logger.info(f"{'='*70}")
    logger.info(f" Split: {split_name}")
    logger.info(f" Model Step: {model_age}")
    logger.info(f" Tags: {tags}")
    logger.info(f" Total Samples: {filtered_count if filtered_count is not None else 'unknown'}")
    logger.info(f" Total Batches: {total_batches}")
    logger.info(f" Eval Hash: {eval_hash}")

    if result:
        logger.info(f" Metrics:\n")
        for k, v in result.items():
            if isinstance(v, float):
                logger.info(f" {k:30s} = {v:.6f}")
            else:
                logger.info(f" {k:30s} = {v}")
    else:
        logger.info(f" Status: No metrics recorded")
        error_msg = (
            f"Evaluation did not produce any metrics.\n"
            f" Possible causes:\n"
            f" • Evaluation function is not compatible with the experiment setup\n"
            f" • No signals were computed during evaluation\n"
            f" • Model or data loader not registered in the ledger\n\n"
            f" Solution: Create a custom evaluation function decorated with @wl.eval_fn.\n"
            f" This function should:\n"
            f" 1. Accept only one parameter: loader\n"
            f" 2. Be fully based on the WeightsLab ledger\n"
            f" 3. Retrieve model, device, and metrics from wl.ledger.*\n"
            f" 4. Register loss/metric functions with wl.watch_or_edit(..., flag='loss/metric')\n\n"
            f" Example from detection use case:\n"
            f" @wl.eval_fn\n"
            f" def validate(loader):\n"
            f" model = wl.ledger.get_model()\n"
            f" device = wl.ledger.get_device()\n"
            f" for batch in loader:\n"
            f" ...\n\n"
            f" See documentation: https://grayboxtech.github.io/weightslab/latest/index.html"
        )
        logger.warning(error_msg)

    logger.info(f"{'='*70}\n")

    logger_obj.info(
        "[wl.run_pending_evaluation] Evaluation complete on '%s' @ step %d: %s",
        split_name, model_age, result,
    )
    return True


def _build_eval_allow_list(loader_if, tags: list, split_name: str) -> set:
    """Build a set of sample UIDs that have ALL the requested tags.

    Uses the DataFrameManager associated with the loader's tracked dataset
    to filter by tag columns (same logic as Break-By-Slice).
    """
    from weightslab.data.sample_stats import SampleStatsEx
    from weightslab.backend.ledgers import get_dataframe

    allow_set: set = set()
    try:
        df_manager = get_dataframe()
        if df_manager is None:
            # No dataframe → return all UIDs (effectively no filter)
            tracked = getattr(loader_if, "tracked_dataset", None)
            if tracked is not None:
                uids = getattr(tracked, "unique_ids", None) or getattr(tracked, "physical_uids", None)
                if uids is not None:
                    return {str(u) for u in uids}
            return allow_set

        df = df_manager.get_df_view()

        # Build compound mask: sample must have ALL tags set to True
        mask = None
        for tag in tags:
            col = f"{SampleStatsEx.TAG.value}:{tag}"
            if col in df.columns:
                col_mask = df[col] == True # noqa: E712
                mask = col_mask if mask is None else (mask & col_mask)

        if mask is None:
            # Tags not found → return all (no filter)
            allow_set = {str(idx) for idx in df.index}
            return allow_set

        # Filter by origin if the split name appears in index
        filtered = df[mask]

        # Support both MultiIndex (origin, sample_id) and flat index
        if isinstance(filtered.index, type(None)):
            return allow_set

        import pandas as pd
        if isinstance(filtered.index, pd.MultiIndex):
            # Try to filter by origin matching split_name (either exact or prefix match)
            origin_level = filtered.index.get_level_values(SampleStatsEx.ORIGIN.value) \
                if SampleStatsEx.ORIGIN.value in filtered.index.names else \
                filtered[filtered[SampleStatsEx.ORIGIN.value] == split_name].index.get_level_values(0)
            sub = filtered.loc[origin_level]
            # Extract sample_id level
            sid_level_name = SampleStatsEx.SAMPLE_ID.value \
                if SampleStatsEx.SAMPLE_ID.value in sub.index.names else None
            if sid_level_name:
                allow_set = {str(v) for v in sub.index.get_level_values(sid_level_name)}
            else:
                allow_set = {str(v) for v in sub.index.get_level_values(1)}
        else:
            allow_set = {str(idx) for idx in filtered.index}
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "[_build_eval_allow_list] Could not build allow list: %s", exc
        )
        # Fallback: no filter (evaluate all)
        tracked = getattr(loader_if, "tracked_dataset", None)
        if tracked is not None:
            uids = getattr(tracked, "unique_ids", None) or getattr(tracked, "physical_uids", None)
            if uids is not None:
                return {str(u) for u in uids}
    return allow_set


def _restore_eval_state(sampler, prev_shuffle: bool, prev_eval_allow_list, model=None, prev_tracking_mode=None) -> None:
    """Restore sampler shuffle, allow-list, and model tracking mode to pre-evaluation values."""
    if model is not None and prev_tracking_mode is not None and hasattr(model, "set_tracking_mode"):
        try:
            model.set_tracking_mode(prev_tracking_mode)
            if prev_tracking_mode == 'train':
                model.train() if hasattr(model, 'train') else None
        except Exception:
            pass
    if sampler is None:
        return
    if hasattr(sampler, "shuffle"):
        sampler.shuffle = prev_shuffle
    if hasattr(sampler, "_eval_allow_list"):
        sampler._eval_allow_list = prev_eval_allow_list


def _resolve_eval_sampler(loader_if):
    """Best-effort resolution of the sampler used by the evaluation loader."""
    sampler = getattr(loader_if, "_mutable_batch_sampler", None)
    if sampler is not None:
        return sampler

    dataloader = getattr(loader_if, "dataloader", None)
    if dataloader is None:
        dataloader = loader_if

    batch_sampler = getattr(dataloader, "batch_sampler", None)
    if batch_sampler is not None:
        return batch_sampler

    return getattr(dataloader, "sampler", None)


def _get_eval_timeout_config() -> tuple[float, float, float]:
    """Return (multiplier, min_seconds, absolute_seconds_override)."""

    try:
        multiplier = max(1.0, float(os.getenv("WEIGHTSLAB_EVAL_TIMEOUT_MULTIPLIER", "13")))
    except Exception:
        multiplier = 1.3

    try:
        min_seconds = max(0.0, float(os.getenv("WEIGHTSLAB_EVAL_TIMEOUT_MIN_SECONDS", "5")))
    except Exception:
        min_seconds = 5.0

    try:
        absolute_timeout = max(0.0, float(os.getenv("WEIGHTSLAB_EVAL_TIMEOUT_SECONDS", "0")))
    except Exception:
        absolute_timeout = 0.0

    return multiplier, min_seconds, absolute_timeout


class _EvalCanceled(RuntimeError):
    pass


class _EvalTimeout(RuntimeError):
    pass


class _EvalManagedLoader:
    """Iterator wrapper adding progress, cancel checks, and timeout enforcement."""

    def __init__(self, loader, split_name: str, total_batches: int, max_batches: Optional[int] = None) -> None:
        from weightslab.components.evaluation_controller import eval_controller

        self._loader = loader
        self._split_name = split_name
        self._total_batches = max(0, int(total_batches))
        self._max_batches = int(max_batches) if isinstance(max_batches, int) and max_batches > 0 else None
        self._controller = eval_controller

        self._start_time = time.monotonic()
        self._processed_batches = 0
        self._avg_batch_seconds = 0.0
        self._multiplier, self._min_seconds, self._absolute_timeout = _get_eval_timeout_config()

        # UL deps
        self.dataset = loader.dataset if hasattr(loader, 'dataset') else None

    def _check_cancel_or_timeout(self) -> None:
        if self._controller.is_cancel_requested():
            raise _EvalCanceled(f"Evaluation on '{self._split_name}' canceled by user")

        if self._total_batches <= 0 or self._processed_batches <= 0 or self._avg_batch_seconds <= 0:
            return

    def __len__(self):
        return len(self._loader)

    def __iter__(self):
        it = iter(self._loader)
        try:
            while True:
                if self._max_batches is not None and self._processed_batches >= self._max_batches:
                    return

                self._check_cancel_or_timeout()
                try:
                    batch = next(it)
                except StopIteration:
                    return

                batch_started = time.monotonic()
                yield batch

                batch_seconds = max(1e-6, time.monotonic() - batch_started)
                self._processed_batches += 1
                self._avg_batch_seconds = (
                    (self._avg_batch_seconds * (self._processed_batches - 1)) + batch_seconds
                ) / self._processed_batches

                progress_total = self._total_batches
                progress_current = min(self._processed_batches, progress_total) if progress_total > 0 else self._processed_batches
                self._controller.report_progress(
                    progress_current,
                    progress_total,
                    f"Evaluating '{self._split_name}'…",
                )
        finally:
            # Any exit that isn't `it` itself raising StopIteration (max_batches
            # cap, cancel/timeout, or the caller breaking/erroring out of its
            # `for batch in loader:` — which closes this generator via
            # GeneratorExit) leaves `is_a_loop` stuck True on the wrapped
            # loader (set by Proxy.__iter__ in ledgers.py and only cleared on
            # a natural StopIteration). If `self._loader` is the *training*
            # loader (e.g. an "evaluate N steps on train split" request),
            # that stuck flag makes the next plain `next(train_loader)` call
            # in the user's training loop wrongly propagate StopIteration at
            # the next epoch boundary instead of transparently auto-resetting.
            #
            # Release only THIS loop's hold (the proxy iterator's close()), never
            # the flag outright: the training script may be mid-way through its
            # own `for batch in` the same loader, and clearing the flag under it
            # turned that loop endless.
            close = getattr(it, 'close', None)
            underlying = getattr(it, '_it', None)
            try:
                if callable(close):
                    close()
                elif underlying is not None:
                    underlying.is_a_loop = False
            except Exception:
                pass


# ##############################################################################################################
# SIGNAL HISTORY QUERY HELPERS
# ##############################################################################################################

def get_current_experiment_hash() -> str | None:
    """Return the hash of the currently active experiment run.

    Reads the hash from the registered checkpoint manager. Returns ``None``
    when no experiment is active or no checkpoint manager has been registered.

    Example::

        h = wl.get_current_experiment_hash()
        wl.write_history("/tmp/run", experiment_hash=h)
    """
    try:
        cm = get_checkpoint_manager()
        if cm is None:
            return None
        h = cm.get_current_experiment_hash()
        return h if isinstance(h, str) else None
    except Exception:
        return None


def query_signal_history(
    signal_name: str,
    exp_hash: str | None = None,
    sample_ids: list | None = None,
) -> list:
    """Return per-sample history for *signal_name*.

    Returns a list of ``(sample_id, step, value, experiment_hash)`` tuples.
    Pass *exp_hash* to restrict to a single experiment run, and *sample_ids*
    to restrict to specific samples (default ``None`` = every sample).

    Example::

        history = wl.query_signal_history("train/loss")
        for sample_id, step, loss, h in history:
            print(sample_id, step, loss)
    """
    _lg = get_logger()
    if _lg is None:
        return []
    return _lg.query_per_sample(signal_name, sample_ids=sample_ids, exp_hash=exp_hash)


def query_sample_history(
    sample_id: str,
    signal_name: str | None = None,
    exp_hash: str | None = None,
) -> list:
    """Return the full logged history for a given *sample_id*.

    Returns a list of ``(signal_name, step, value, experiment_hash)`` tuples.
    Pass *signal_name* to restrict to a single metric; pass *exp_hash* to
    restrict to a single experiment run.

    Example::

        for sig, step, val, h in wl.query_sample_history("img_0042"):
            print(sig, step, val)
    """
    _lg = get_logger()
    if _lg is None:
        return []
    names = (
        [signal_name]
        if signal_name
        else _lg.list_sample_signal_names()
    )
    results = []
    for name in names:
        for sid, step, val, h in _lg.query_per_sample(
            name, sample_ids=[sample_id], exp_hash=exp_hash
        ):
            results.append((name, step, val, h))
    return results


def query_instance_history(
    sample_id: str,
    annotation_id: int,
    signal_name: str | None = None,
    exp_hash: str | None = None,
) -> list:
    """Return the full logged history for a ``(sample_id, annotation_id)`` instance.

    *annotation_id* is 1-based (0 is the per-sample row; instances start at 1).
    Returns a list of ``(signal_name, step, value, experiment_hash)`` tuples.

    Example::

        for sig, step, val, h in wl.query_instance_history("img_0042", annotation_id=1):
            print(sig, step, val)
    """
    _lg = get_logger()
    if _lg is None:
        return []
    names = (
        [signal_name]
        if signal_name
        else _lg.list_instance_signal_names()
    )
    results = []
    for name in names:
        for sid, aid, step, val, h in _lg.query_per_instance(
            name, sample_id=sample_id, annotation_id=annotation_id, exp_hash=exp_hash
        ):
            results.append((name, step, val, h))
    return results


def _parquet_safe_frame(df):
    """Return *df* with object columns that hold non-scalar values (lists,
    dicts, tuples, numpy arrays — e.g. per-instance detection ``target`` / box
    columns) JSON-encoded as strings, so pyarrow can write them.

    Arrow rejects a single column that mixes list and non-list values
    ("cannot mix list and non-list, non-null values"); encoding the *whole*
    offending column with ``json.dumps`` makes it a uniform string column that
    still round-trips via ``json.loads``. Columns with no non-scalar values are
    left untouched, so numeric / bool / plain-string columns keep their native
    Arrow types. The input is never mutated (copy-on-write only when needed).

    Lazy ``ArrayH5Proxy`` cells (``array_return_proxies=True``, e.g. a
    ``prediction`` column) are written as their H5 reference string, e.g.
    ``"arrays.h5:/0/prediction"`` -- Arrow can't encode the proxy object, and
    loading every sample's array just to dump it would defeat the proxy.
    """
    import json as _json2
    import numpy as _np2
    from weightslab.data.array_proxy import ArrayH5Proxy as _Proxy

    _NONSCALAR = (list, dict, tuple, set, _np2.ndarray)
    out = df
    _copied = False
    for _col in df.columns:
        _s = df[_col]
        if _s.dtype != object:
            continue
        if _s.map(lambda v: isinstance(v, _Proxy)).any():
            if not _copied:
                out = df.copy()
                _copied = True
            _s = _s.map(lambda v: v.path_ref if isinstance(v, _Proxy) else v)
            out[_col] = _s
        # Skip columns that are already uniformly scalar (the common case).
        if not _s.map(lambda v: isinstance(v, _NONSCALAR)).any():
            continue
        if not _copied:
            out = df.copy()
            _copied = True
        # Encode every non-null cell (not just the list ones) so the column is
        # uniformly string-typed; keep None/NaN as real nulls.
        out[_col] = _s.map(
            lambda v: None if (v is None or (isinstance(v, float) and v != v))
            else _json2.dumps(v, default=str)
        )
    return out


def write_history(
    path: str | None = None,
    format: str | None = None,
    type_of_history=None,
    graph_name=None,
    experiment_hash: str | None = None,
    sample_id=None,
    orient: str = "columns",
    instance_id=None,
    verbose: bool = False,
) -> str:
    """Dump signal history to *path* as Parquet, JSON, or CSV.

    Parameters
    ----------
    path : str, optional
        Output file path **or** directory. When omitted (``None``), the
        ``root_log_dir`` from the active checkpoint manager is used as the
        output directory.

        - If *path* points to a file (has an extension) the file is written
          directly.
        - If *path* has no extension or is an existing directory, a filename
          is auto-generated as ``<hash>_history.<format>`` inside that
          directory, where ``<hash>`` is an 8-character hex MD5 of the
          normalized call parameters (*type_of_history*, *graph_name*,
          *experiment_hash*, *sample_id*, *instance_id*). The same filter
          combination always produces the same filename; different filters
          produce different filenames.
        - The directory is created automatically if it does not exist.
    format : {"parquet", "json", "csv"}, optional
        Output format. When omitted, it is inferred from *path*'s extension
        (``.parquet`` / ``.json`` / ``.csv``), defaulting to ``"parquet"`` when
        *path* carries no extension (a bare directory or ``None`` — the common
        periodic-export case). Parquet is fast, compact and dtype-preserving,
        and scales to large per-sample/instance logs far better than JSON; it
        needs a parquet engine (``pip install pyarrow``) and falls back to JSON
        with a warning if none is installed or a column can't be encoded, so a
        checkpoint dump never crashes the run. ``"json"`` keeps the nested
        per-section shape (``{"global": ..., "sample": ..., "instance": ...}``);
        ``"parquet"`` and ``"csv"`` are flat tables with a ``type`` column
        discriminating the sections.
    type_of_history : {None, "all", "global", "sample", "instance", "instances"}
        Which history to include. ``None`` or ``"all"`` writes every type.
        ``"global"`` writes the aggregated training-curve history.
        ``"sample"`` writes per-sample history.
        ``"instance"`` / ``"instances"`` writes per-instance history.
    graph_name : str or list of str, optional
        Restrict to one or more signal / metric names.
    experiment_hash : str, optional
        ``None`` (default) — use the current experiment hash from the
        checkpoint manager. ``"all"`` — include every hash.
        Any other string — restrict to that specific experiment run.
    sample_id : str or list of str, optional
        Restrict per-sample and per-instance rows to one or more sample IDs.
        Has no effect on global history.
    instance_id : int or list of int, optional
        Restrict per-instance rows to one or more annotation IDs.
        Has no effect on global or per-sample history.
    orient : str, optional
        JSON layout for each section (``"global"``/``"sample"``/``"instance"``),
        forwarded to ``pandas.DataFrame.to_json``. Default ``"columns"``
        (``{column: {row_index: value}}``) — compact, since each column name
        is written once per section instead of once per row. Pass
        ``"records"`` for the row-list-of-dicts shape
        (``[{"graph_name": ..., "step": ..., ...}, ...]``) if that's more
        convenient downstream. Ignored for ``format="csv"``.

    Returns
    -------
    str
        Absolute path of the file that was written.

    Examples
    --------
    Write all history — directory inferred from ``root_log_dir``::

        wl.write_history()

    Write all history into a specific directory::

        wl.write_history(r"C:\\tmp\\myrun")

    Write only per-sample data for one experiment to CSV::

        wl.write_history(
            r"C:\\tmp\\myrun",
            format="csv",
            type_of_history="sample",
            experiment_hash="abc123",
        )

    Get the row-list-of-dicts JSON shape instead of the compact default::

        wl.write_history("history.json", orient="records")
    """
    import csv as _csv
    import json as _json
    import os as _os
    import hashlib as _hashlib

    logger.debug(
        "write_history called: path=%r, format=%r, type_of_history=%r, "
        "graph_name=%r, experiment_hash=%r, sample_id=%r, instance_id=%r",
        path, format, type_of_history, graph_name, experiment_hash,
        sample_id, instance_id,
    )

    # Progress lines are INFO only when verbose; otherwise DEBUG (quiet by
    # default so periodic exports don't spam a training log).
    _log = logger.info if verbose else logger.debug

    _lg = get_logger()
    if _lg is None:
        logger.warning(
            "write_history: no active logger (get_logger() returned None); "
            "nothing to write. Returning path=%r.", path or "."
        )
        return path or "."

    # Resolve path: fall back to root_log_dir from the checkpoint manager
    if path is None:
        try:
            _cm = _lg.chkpt_manager
            if _cm is not None:
                _rld = _cm.root_log_dir
                path = str(_rld) if _rld is not None else "."
            else:
                path = "."
        except Exception as _e:
            logger.debug("write_history: failed to resolve root_log_dir (%s); "
                         "falling back to current directory.", _e)
            path = "."
        _log("write_history: no path given, using output directory %r.", path)

    # Resolve format: explicit arg wins; otherwise infer from the path's
    # extension, defaulting to parquet when the path carries no format hint.
    if format is not None:
        fmt = format.lower().strip()
    else:
        _ext = _os.path.splitext(str(path))[1].lower()
        fmt = {".parquet": "parquet", ".json": "json", ".csv": "csv"}.get(_ext, "parquet")

    # --- Normalize all parameters first (needed for the auto-filename hash) ---

    # Resolve experiment_hash:
    # None → use the current hash from the checkpoint manager (default)
    # "all" → no filter, include every hash
    # any str → filter to that specific hash
    if experiment_hash is None or experiment_hash == 'last':
        try:
            _current = (
                _lg.chkpt_manager.get_current_experiment_hash()
                if _lg.chkpt_manager is not None
                else None
            )
            experiment_hash = _current if isinstance(_current, str) else None
        except Exception:
            experiment_hash = None
    elif experiment_hash == "all":
        experiment_hash = None # sentinel: skip hash filtering below

    # Normalize graph_name → set or None
    _gn_filter = None
    if graph_name is not None:
        _gn_filter = {graph_name} if isinstance(graph_name, str) else set(graph_name)

    # Normalize sample_id → list or None
    _sid_filter = None
    if sample_id is not None:
        _sid_filter = [sample_id] if isinstance(sample_id, str) else list(sample_id)

    # Normalize instance_id → list or None
    _aid_filter = None
    if instance_id is not None:
        _aid_filter = [instance_id] if isinstance(instance_id, int) else list(instance_id)

    _type = (type_of_history or "all").lower().strip()
    if _type == "instances":
        _type = "instance"
    write_global = _type in ("all", "global")
    write_sample = _type in ("all", "sample")
    write_instance = _type in ("all", "instance")

    _log(
        "write_history: resolved filters → type=%r, experiment_hash=%s, "
        "graph_name=%s, sample_id=%s, instance_id=%s",
        _type,
        experiment_hash if experiment_hash is not None else "<all>",
        sorted(_gn_filter) if _gn_filter is not None else "<all>",
        _sid_filter if _sid_filter is not None else "<all>",
        _aid_filter if _aid_filter is not None else "<all>",
    )

    # --- Resolve output path ---
    # When path has no file extension (or is an existing directory), generate a
    # filename from a short hash of the normalized call parameters so that the
    # same filter combination always produces the same filename.
    _base = _os.path.basename(path)
    if not _os.path.splitext(_base)[1] or _os.path.isdir(path):
        _params_key = (
            _type,
            tuple(sorted(_gn_filter)) if _gn_filter is not None else None,
            experiment_hash,
            tuple(sorted(_sid_filter)) if _sid_filter is not None else None,
            tuple(sorted(int(x) for x in _aid_filter)) if _aid_filter is not None else None,
        )
        _phash = _hashlib.md5(str(_params_key).encode()).hexdigest()[:8]
        path = _os.path.join(path, f"{_phash}_history.{fmt}")
        _log("write_history: auto-generated filename %r (params hash "
             "%s).", _os.path.basename(path), _phash)
    _os.makedirs(_os.path.dirname(_os.path.abspath(path)), exist_ok=True)
    _log("write_history: output file → %s", _os.path.abspath(path))

    global_rows: list = []
    sample_rows: list = []
    instance_rows: list = []

    if write_global:
        # An export must be complete, so this is the uncapped path -- but it
        # streams tuples instead of calling get_signal_history(max_points=None),
        # which would first build a nested dict holding a ~9-key metadata dict
        # per row. Filtering is pushed into SQL so excluded graphs/hashes are
        # never read at all.
        for gn, h, step, val in _lg.iter_signal_rows(
                metric_names=list(_gn_filter) if _gn_filter is not None else None,
                exp_hashes=[experiment_hash] if experiment_hash is not None else None):
            global_rows.append({
                "graph_name": gn,
                "experiment_hash": h if h is not None else "",
                "step": step,
                "metric_value": val,
            })
        logger.debug("write_history: collected %d global row(s).",
                     len(global_rows))

    if write_sample:
        graphs_s = (
            list(_gn_filter)
            if _gn_filter is not None
            else _lg.list_sample_signal_names()
        )
        for gn in graphs_s:
            for sid, step, val, h in _lg.query_per_sample(
                gn,
                sample_ids=_sid_filter,
                exp_hash=experiment_hash,
            ):
                sample_rows.append({
                    "graph_name": gn,
                    "experiment_hash": h if h is not None else "",
                    "sample_id": sid,
                    "step": step,
                    "metric_value": val,
                })
        logger.debug("write_history: collected %d sample row(s) across %d "
                     "graph(s).", len(sample_rows), len(graphs_s))

    if write_instance:
        graphs_i = (
            list(_gn_filter)
            if _gn_filter is not None
            else _lg.list_instance_signal_names()
        )
        # query_per_instance filters by a single (sample_id, annotation_id); iterate when multiple given
        _sid_iter = _sid_filter if _sid_filter is not None else [None]
        _aid_iter = _aid_filter if _aid_filter is not None else [None]
        for gn in graphs_i:
            for _sid in _sid_iter:
                for _aid in _aid_iter:
                    for sid, aid, step, val, h in _lg.query_per_instance(
                        gn,
                        sample_id=_sid,
                        annotation_id=_aid,
                        exp_hash=experiment_hash,
                    ):
                        instance_rows.append({
                            "graph_name": gn,
                            "experiment_hash": h if h is not None else "",
                            "sample_id": sid,
                            "annotation_id": aid,
                            "step": step,
                            "metric_value": val,
                        })
        logger.debug("write_history: collected %d instance row(s) across %d "
                     "graph(s).", len(instance_rows), len(graphs_i))

    import pandas as _pd

    # Requested sections, in stable order. JSON keeps this nested shape;
    # parquet/csv flatten it into rows with a `type` discriminator.
    payload = {}
    if write_global:
        payload["global"] = global_rows
    if write_sample:
        payload["sample"] = sample_rows
    if write_instance:
        payload["instance"] = instance_rows

    _FLAT_FIELDS = [
        "type", "graph_name", "experiment_hash", "step", "metric_value",
        "sample_id", "annotation_id",
    ]

    def _write_json(_target):
        # Stream the nested {section: <orient-shaped>} structure straight to
        # disk via pandas' C writer with native `indent`. The old
        # to_json → json.loads → json.dump round-trip rebuilt every row as
        # Python objects just to pretty-print — the slow, memory-heavy path on
        # large per-sample/instance logs. Default orient "columns"
        # ({column: {row_index: value}}) writes each column name once per
        # section; orient="records" gives the row-list-of-dicts shape.
        _sections = list(payload.items())
        with open(_target, "w", encoding="utf-8") as fh:
            fh.write("{\n")
            for _i, (_section, _rows) in enumerate(_sections):
                _body = _pd.DataFrame(_rows).to_json(
                    orient=orient, default_handler=str, indent=2)
                fh.write(f"  {_json.dumps(_section)}: {_body}")
                fh.write(",\n" if _i < len(_sections) - 1 else "\n")
            fh.write("}\n")

    if fmt == "parquet":
        _all_rows = (
            [{"type": "global", **r} for r in global_rows]
            + [{"type": "sample", **r} for r in sample_rows]
            + [{"type": "instance", **r} for r in instance_rows]
        )
        _flat = _pd.DataFrame(_all_rows, columns=_FLAT_FIELDS)
        try:
            try:
                _flat.to_parquet(path, index=False)
            except Exception:
                # JSON-encode any object column that mixes list/non-list values
                # and retry before giving up on the fast parquet path.
                _parquet_safe_frame(_flat).to_parquet(path, index=False)
        except Exception as _e:
            # Never let a periodic checkpoint dump crash the run: no engine
            # (pyarrow/fastparquet) or an unencodable column → JSON + a warning.
            _fallback = _os.path.splitext(path)[0] + ".json"
            if isinstance(_e, ImportError):
                _reason = ("no parquet engine installed — run `pip install pyarrow` "
                           "to enable the fast default")
            else:
                _reason = f"parquet write failed ({type(_e).__name__}: {_e})"
            logger.warning(
                "write_history: %s. Falling back to JSON at %s.", _reason, _fallback,
            )
            path = _fallback
            _write_json(path)

    elif fmt == "json":
        _write_json(path)

    elif fmt == "csv":
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = _csv.DictWriter(fh, fieldnames=_FLAT_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for row in global_rows:
                writer.writerow({"type": "global", **row})
            for row in sample_rows:
                writer.writerow({"type": "sample", **row})
            for row in instance_rows:
                writer.writerow({"type": "instance", **row})

    else:
        logger.error("write_history: unsupported format %r (expected 'parquet', "
                     "'json' or 'csv').", format)
        raise ValueError(
            f"write_history: unsupported format {format!r}. Use 'parquet', 'json' or 'csv'."
        )

    _total = len(global_rows) + len(sample_rows) + len(instance_rows)
    _written_fmt = _os.path.splitext(path)[1].lstrip(".") or fmt
    _log(
        "write_history: wrote %d row(s) (global=%d, sample=%d, instance=%d) "
        "as %s to %s",
        _total, len(global_rows), len(sample_rows), len(instance_rows),
        _written_fmt, _os.path.abspath(path),
    )
    if _total == 0:
        logger.warning(
            "write_history: output is empty — no rows matched the given "
            "filters (type=%r, experiment_hash=%r). Check that the signals "
            "have been logged for the requested experiment hash.",
            _type, experiment_hash,
        )

    return path


# Signal names registered via watch_or_edit(..., flag="loss") — populated
# automatically (see the loss branch above), so the background flush thread
# can auto-classify every per-sample loss without the user calling anything.
_AUTO_LOSS_SHAPE_SIGNALS: set = set()


def auto_loss_shape_signal_names() -> list:
    """Every signal name currently registered via ``flag="loss"`` — the
    automatic loss-shape classification target set. Used internally by
    :class:`weightslab.backend.logger.LoggerQueue`'s background flush thread;
    read it yourself only for introspection/debugging."""
    return sorted(_AUTO_LOSS_SHAPE_SIGNALS)


LOSS_SHAPES = ["monotonic", "plateaued", "Flat_high", "high_variance", "U_Shape", "Spiked", "Forgotten"]

# Two standard statistical conventions -- not per-label tuned magic numbers --
# applied uniformly everywhere classify_loss_shape has to decide "is this a
# real change, or just noise": a ~95%-confidence z-score, and the textbook
# "cv > 1" rule of thumb for a series being more noise than signal.
_Z_SIGNIFICANT = 2.0
_CV_HIGH_VARIABILITY = 1.0
_MIN_POINTS = 5


def _noise_floor(y):
    """Robust per-step noise estimate for *y*, independent of any trend.

    Uses the discrete second difference (cancels a locally linear trend --
    including a plain monotonic rise or fall -- leaving curvature + noise),
    then estimates the *typical* spread from it after trimming the single
    most extreme deviation. That trim (rather than a median/MAD) is what
    keeps this usable at the short lengths this classifier actually runs on:
    a lone spike contaminates ~3 consecutive second-difference entries, and
    with only a handful of points total, those 3 can outnumber a plain
    median's breakdown margin. Explicitly setting aside the one largest
    deviation -- exactly the one candidate anomaly this classifier looks for
    -- lets the rest describe the noise floor even when there are few of
    them. Falls back to the first difference for a 2-point series.

    The floor for a near-zero spread (most steps exactly flat) is scaled to
    *y*'s own magnitude, not a bare absolute constant: an absolute floor
    would be swamped by ordinary floating-point rounding from the smoothing
    convolution on real-scale data, making trivial arithmetic residue
    register as a "statistically significant" difference.
    """
    if y.size >= 3:
        d, scale = np.diff(y, n=2), np.sqrt(6.0)   # Var(e[i+2]-2e[i+1]+e[i]) = 6*Var(e)
    else:
        d, scale = np.diff(y), np.sqrt(2.0)         # Var(e[i+1]-e[i]) = 2*Var(e)
    abs_dev = np.abs(d - np.median(d)) if d.size else d
    if abs_dev.size >= 2:
        spread = float(np.mean(np.delete(abs_dev, int(np.argmax(abs_dev)))))
    elif abs_dev.size == 1:
        spread = float(abs_dev[0])
    else:
        spread = 0.0
    rel_floor = 1e-6 * (float(np.abs(y).max()) + 1e-12)
    return max(1.4826 * spread / scale, rel_floor)


def trajectory_stats(values):
    """Scale- and noise-invariant summary stats of one sample's trajectory —
    the reusable feature layer. Returns a dict (or ``None`` with < 2 points)
    so you can build a custom classifier on top without re-deriving the
    features::

        def my_clf(v):
            s = wl.trajectory_stats(v)
            return None if s is None else ("fast" if s["drop_z"] > 3 else "slow")

    Every ``*_z`` value is a z-score against *this trajectory's own* noise
    floor (see :func:`_noise_floor`) rather than a fraction of some fixed
    constant -- the same underlying change reads as "significant" whether the
    sample's loss lives in the single digits or the thousands, and whether
    the curve is clean or inherently noisy. There is nothing to tune here:
    the normalization comes from the data itself.
    """
    y = np.asarray(values, dtype=float)
    if y.size < 2:
        return None
    n = y.size
    noise = _noise_floor(y)

    w = max(1, min(n // 4, 9))
    if w > 1:
        pad = w // 2
        kernel = np.ones(w) / w
        sm = np.convolve(np.pad(y, (pad, pad), mode="edge"), kernel, mode="valid")[:n]
    else:
        sm = y

    first, last = float(sm[0]), float(sm[-1])
    valley_idx = int(np.argmin(sm))
    valley = float(sm[valley_idx])

    diffs = np.diff(y)
    jump_idx = int(np.argmax(diffs))
    pre_jump = float(sm[jump_idx])
    after_jump = sm[jump_idx + 2:] if jump_idx + 2 < n else sm[-1:]

    # How much of the time since the low point has the series actually spent
    # settled? Walk backward from the end, growing the window while its own
    # spread stays within noise -- the longest such suffix, as a fraction of
    # the whole post-valley period. Doesn't care whether the climb up was one
    # sharp jump or a slow ramp, only whether it has since stopped moving,
    # and for how long.
    post_valley = sm[valley_idx:]
    lo = hi = float(post_valley[-1])
    settled_n = 1
    for i in range(len(post_valley) - 2, -1, -1):
        v = float(post_valley[i])
        new_lo, new_hi = min(lo, v), max(hi, v)
        if (new_hi - new_lo) > _Z_SIGNIFICANT * noise:
            break
        lo, hi = new_lo, new_hi
        settled_n += 1
    settled_frac = settled_n / len(post_valley) if len(post_valley) else 0.0

    return {
        "n": n,
        "noise": noise,
        "drop_z": (first - last) / noise,           # net change, start -> end
        "dip_z": (first - valley) / noise,           # start -> low point
        "rebound_z": (last - valley) / noise,        # low point -> end
        "jump_z": float(diffs[jump_idx]) / noise,    # biggest single-step rise
        "revert_z": abs(float(after_jump.mean()) - pre_jump) / noise,  # gap left after that jump
        "trend_z": (float(sm.max()) - float(sm.min())) / noise,  # any discernible movement at all
        "level_cv": noise / (abs(float(y.mean())) + 1e-8),        # noise relative to the series' own scale
        "settled_n": settled_n,
        "settled_frac": settled_frac,
    }


def classify_loss_shape(values):
    """Default classifier -> one of :data:`LOSS_SHAPES` (or ``None`` with too
    few points). Built on :func:`trajectory_stats`; every decision below is a
    z-score against that trajectory's own noise floor, checked against the
    same ``_Z_SIGNIFICANT`` (~95% confidence) convention everywhere -- not a
    different hand-picked fraction per label, and nothing to tune: the
    classifier normalizes itself to each sample's own scale and noise.

    - ``Spiked`` needs a one-step jump that's statistically real (``jump_z``)
      *and* a reversion afterwards (``revert_z`` small, i.e. indistinguishable
      from noise) -- a jump that never comes back down isn't a spike, it's a
      lasting change, so it falls through to the checks below instead.
    - A real dip (``dip_z``) followed by a real rebound (``rebound_z``) is
      ``Forgotten`` if the series has since settled (``settled_frac`` -- at
      least half its time since the dip spent flat), else ``U_Shape`` (still
      moving, not confirmed permanent).
    - No statistically discernible trend at all (``trend_z``) is either
      ``Flat_high`` or ``high_variance``, split on whether the noise itself
      exceeds the series' own level (``level_cv`` > 1 -- the standard
      "coefficient of variation" high-variability convention).
    - A real net drop (``drop_z``) that has since settled is ``plateaued``;
      still moving is ``monotonic``.

    Override the whole thing by passing your own ``classifier`` to
    :func:`write_signal_shapes`.
    """
    s = trajectory_stats(values)
    if s is None or s["n"] < _MIN_POINTS:
        return None
    settled = s["settled_n"] >= 3 and s["settled_frac"] >= 0.5
    if s["jump_z"] > _Z_SIGNIFICANT and s["revert_z"] < _Z_SIGNIFICANT:
        return "Spiked"
    if s["dip_z"] > _Z_SIGNIFICANT and s["rebound_z"] > _Z_SIGNIFICANT:
        return "Forgotten" if settled else "U_Shape"
    if s["trend_z"] <= _Z_SIGNIFICANT:
        return "high_variance" if s["level_cv"] > _CV_HIGH_VARIABILITY else "Flat_high"
    if s["drop_z"] > _Z_SIGNIFICANT:
        return "plateaued" if settled else "monotonic"
    return "Flat_high"


# User-registered signal-shape classifiers (see @signal_classifier). A classifier
# is a callable ``trajectory(list[float]) -> label (str) | None``. Per-signal
# entries win over the global default; the built-in classify_loss_shape is the
# final fallback. Consulted by write_signal_shapes (and thus the background
# auto-tagger) and enable_loss_shape_signal.
_REGISTERED_CLASSIFIERS: dict = {}   # {signal_name: classifier}
_GLOBAL_CLASSIFIER = None            # classifier for any signal without its own


def signal_classifier(signal=None):
    """Register a custom signal-shape classifier, overriding the built-in
    :func:`classify_loss_shape`. A classifier is
    ``trajectory(list[float]) -> label (str) | None`` (return ``None`` to leave a
    sample untagged).

    Two binding modes:

    - ``@signal_classifier(signal="loss_sample")`` — classify only that signal.
    - ``@signal_classifier`` / ``@signal_classifier()`` — become the global
      default for every signal without its own classifier.

    Resolution order is per-signal → global → built-in. The registered classifier
    applies everywhere shapes are computed: the background auto-tagger, the
    report-time :func:`write_signal_shapes` / :func:`write_loss_shapes`, and the
    live :func:`enable_loss_shape_signal`. Labels are free-form strings — the
    six-way :data:`LOSS_SHAPES` set is just the built-in's vocabulary; a custom
    classifier can emit any labels (e.g. a binary ``monotonic``/``not_monotonic``).

    Example — a binary monotonic / not_monotonic classifier for one signal::

        @wl.signal_classifier(signal="loss_sample")
        def monotonic_or_not(values):
            s = wl.trajectory_stats(values)
            if s is None:
                return None
            return "monotonic" if s["drop_z"] > 2 else "not_monotonic"
    """
    def _register(fn):
        global _GLOBAL_CLASSIFIER
        if signal is None:
            _GLOBAL_CLASSIFIER = fn
        else:
            _REGISTERED_CLASSIFIERS[str(signal)] = fn
        return fn
    # Bare @signal_classifier (no parens): `signal` is actually the function.
    if callable(signal):
        fn, signal = signal, None
        return _register(fn)
    return _register


def resolve_signal_classifier(signal_name):
    """The active classifier for *signal_name*: its own registered one, else the
    global default (if set via bare ``@signal_classifier``), else the built-in
    :func:`classify_loss_shape`."""
    if signal_name in _REGISTERED_CLASSIFIERS:
        return _REGISTERED_CLASSIFIERS[signal_name]
    return _GLOBAL_CLASSIFIER or classify_loss_shape


_SHAPE_LABELS: dict = {}


def _label_counts(cache):
    out = {}
    for lab in cache.values():
        out[lab] = out.get(lab, 0) + 1
    return out


def write_signal_shapes(signal_name, tag_name=None, classifier=None, exp_hash=None, sample_ids=None):
    """Reusable engine: classify each sample's own trajectory of *signal_name*
    into a categorical tag and return the ``{label: count}`` distribution.
    Works for ANY per-sample signal — loss, accuracy, a second loss, any
    metric. *classifier* (trajectory -> label|None) defaults to whatever
    :func:`resolve_signal_classifier` returns for *signal_name* — a user
    ``@signal_classifier``, else the built-in loss-shaped one (for a
    decreasing metric). *tag_name* defaults to ``'<signal>_shape'``.
    *exp_hash* restricts each sample's trajectory to a single experiment run
    (default ``None`` = every hash merged together). *sample_ids* restricts
    classification (and the tags written) to specific samples — used by the
    background auto-tagger to reclassify only the samples that got new data,
    since one sample's shape never depends on another's; default ``None``
    classifies every sample logged for the signal (a full end-of-report
    reduction)."""
    clf = classifier or resolve_signal_classifier(signal_name)
    if tag_name is None:
        tag_name = signal_name + "_shape" if signal_name.endswith('_loss') else signal_name + "_loss_shape"

    # Labels for samples this pass does not reclassify are carried here, so an
    # incremental call still returns a distribution over the WHOLE dataset, and
    # a sample whose label is unchanged is not re-written to the ledger.
    cache = _SHAPE_LABELS.setdefault(signal_name, {})
    if sample_ids is not None and not list(sample_ids):
        return _label_counts(cache)

    series = {}
    for sid, step, val, _ in query_signal_history(signal_name, exp_hash=exp_hash, sample_ids=sample_ids):
        series.setdefault(sid, []).append((step, val))
    by_label = {}
    for sid, pts in series.items():
        label = clf([v for _, v in sorted(pts)])
        if label is None:
            continue
        if cache.get(sid) == label:
            continue                      # unchanged -> no ledger write needed
        cache[sid] = label
        by_label.setdefault(label, []).append(sid)
    for label, sids in by_label.items():
        set_categorical_tag(sids, tag_name, label)
    return _label_counts(cache)


def write_loss_shapes(loss_signal="loss_sample", classifier=None):
    """Convenience wrapper over :func:`write_signal_shapes` for the loss signal
    (tag ``loss_shape``, default loss classifier)."""
    return write_signal_shapes(loss_signal, tag_name="loss_shape", classifier=classifier)


def enable_loss_shape_autotag(loss_signal=None, tag_name=None, classifier=None):
    """Customize automatic loss-shape tagging — **not required to turn it on**.

    Every signal registered via ``wl.watch_or_edit(criterion, flag="loss", ...)``
    is already auto-classified in the background with zero setup: the logger's
    periodic flush thread (``WL_LOGGER_FLUSH_INTERVAL_SECONDS`` env var, default
    2s) discovers it automatically and re-tags it as ``'<signal>_shape'`` every
    tick, once it has enough per-sample history to classify (see
    :func:`classify_loss_shape`'s ``min_points``) — no call needed, and no
    ``write_dataframe(loss_shape_signal=...)`` required either.

    Call this only to override the tag name or classifier used for one specific
    *loss_signal* (e.g. it isn't a decreasing loss, so the default classifier is
    wrong for it). Re-enables that signal if it was previously disabled via
    :func:`disable_loss_shape_autotag`.
    """
    if loss_signal is None:
        raise ValueError(
            "enable_loss_shape_autotag: loss_signal is required — every "
            "flag='loss' signal is already auto-classified without calling "
            "this; only call it to override the tag_name/classifier for one."
        )
    lg = get_logger()
    if lg is None:
        raise RuntimeError(
            "enable_loss_shape_autotag: no logger registered yet — call this "
            "after wl.watch_or_edit(criterion, flag='loss', log=True)."
        )
    lg.set_loss_shape_override(loss_signal, tag_name=tag_name, classifier=classifier)


def disable_loss_shape_autotag(loss_signal=None):
    """Stop automatic loss-shape tagging for *loss_signal*, or for every
    signal (including ones registered later) if *loss_signal* is ``None``."""
    lg = get_logger()
    if lg is not None:
        lg.disable_loss_shape_autotag(loss_signal)


def enable_loss_shape_signal(loss_signal="loss_sample", name="sig/loss_shape",
                             every=1, classifier=None):
    """Register a LIVE per-step ``@wl.signal`` that classifies each sample's
    loss-trajectory-so-far into an int-coded shape (index into ``LOSS_SHAPES``,
    ``-1`` before there's enough history), updated every *every* steps.

    This is the live counterpart to :func:`write_loss_shapes` (report-time). It's
    heavier — it reads history on every fire — so throttle with *every* or prefer
    the report-time path for a definitive, full-coverage tag."""
    clf = classifier or resolve_signal_classifier(loss_signal)

    @signal(name=name, inputs=[loss_signal], batched=True, compute_every_n_steps=every)
    def _live_shape(b):
        hist = b.history(loss_signal)
        # int-code into LOSS_SHAPES; a custom classifier may emit labels outside
        # that vocabulary (or None before enough history) -> -1.
        return np.array([(LOSS_SHAPES.index(lbl) if (lbl := clf(hist[s])) in LOSS_SHAPES else -1)
                         for s in b.sample_ids], dtype=float)
    return _live_shape


def write_dataframe(
    path: str | None = None,
    format: str | None = None,
    columns=None,
    sample_id=None,
    instance_id=None,
    orient: str = "columns",
    verbose: bool = False,
    loss_shape_signal: str | None = None,
) -> str:
    """Dump the WeightsLab sample dataframe to *path* as Parquet, JSON, or CSV.

    Every ``flag="loss"`` signal is already auto-classified into a
    ``'<signal>_shape'`` tag in the background with zero setup (see
    :func:`enable_loss_shape_autotag`'s docstring), so you normally don't need
    *loss_shape_signal* at all. It remains as a one-off: when set (e.g.
    ``"loss_sample"``), the classifier runs synchronously first so this
    specific report is guaranteed fresh at the moment it's written, rather than
    whatever the background thread last computed.

    Every ``flag="loss"`` signal is already auto-classified into a
    ``'<signal>_shape'`` tag in the background with zero setup (see
    :func:`enable_loss_shape_autotag`'s docstring), so you normally don't need
    *loss_shape_signal* at all. It remains as a one-off: when set (e.g.
    ``"loss_sample"``), the classifier runs synchronously first so this
    specific report is guaranteed fresh at the moment it's written, rather than
    whatever the background thread last computed.

    Parameters
    ----------
    path : str, optional
        Output file path **or** directory. When omitted (``None``), the
        ``root_log_dir`` from the active checkpoint manager is used.

        - If *path* has a file extension the file is written directly.
        - If *path* has no extension or is an existing directory, a filename is
          auto-generated as ``<hash>_dataframe.<format>`` inside that directory.
          ``<hash>`` is an 8-character MD5 hex digest of the normalized call
          parameters (*columns*, *sample_id*, *instance_id*). Same filters →
          same filename (idempotent overwrite); different filters → different
          file.
        - The directory is created automatically if it does not exist.
    format : {"parquet", "json", "csv"}, optional
        Output format. When omitted, it is inferred from *path*'s extension
        (``.parquet`` / ``.json`` / ``.csv``), falling back to ``"parquet"`` when
        *path* carries no extension (a bare directory or ``None`` — the common
        periodic-export case). Parquet is a compact, fast, dtype-preserving
        columnar dump that scales to large frames (300k+ rows) far better than
        JSON; it needs a parquet engine (``pip install pyarrow``) and falls back
        to JSON with a warning if none is installed or a column can't be
        encoded, so a checkpoint dump never crashes the run. Pass ``"json"``
        explicitly for a human-readable dump or ``"csv"`` for flat tabular data.
    columns : str or list of str, optional
        Which columns to include (index levels ``sample_id`` / ``annotation_id``
        are always written).

        - ``None`` / ``"all"`` — every column.
        - ``"tags"`` — only columns prefixed with ``tag:`` (categorical and
          boolean tags, e.g. ``tag:loss_shape``, ``tag:weather``).
        - ``"signals"`` — only columns prefixed with ``signals`` (per-sample
          signals logged by ``wl.watch_or_edit`` or ``wl.save_signals``).
        - ``"discarded"`` — only the boolean ``discarded`` column.
        - A list of any mix of the above group names and/or exact column names.
    sample_id : str or list of str, optional
        Restrict to one or more sample IDs (index level 0). ``None`` keeps all.
    instance_id : int or list of int, optional
        Restrict to one or more annotation IDs (index level 1, 0 = sample row,
        ≥ 1 = per-instance rows). ``None`` keeps all.

    Returns
    -------
    str
        Absolute path of the file that was written.

    Notes
    -----
    The function calls ``flush()`` on the dataframe manager before reading so
    that any in-flight writes are included in the output. Pass
    ``instance_id=0`` to keep only sample-level rows; pass ``instance_id=[1,2]``
    to keep specific annotation rows.

    Examples
    --------
    Dump everything (path inferred from ``root_log_dir``)::

        wl.write_dataframe()

    Dump only tags to CSV::

        wl.write_dataframe("tags.csv", format="csv", columns="tags")

    Dump signals + discarded for specific samples::

        wl.write_dataframe(
            "subset.json",
            columns=["signals", "discarded"],
            sample_id=["img_001", "img_042"],
        )
    """
    import os as _os
    import hashlib as _hashlib

    # If reactive signals run on the worker thread, process every queued job
    # before reading, so the report includes the latest steps' derived signals.
    drain_signals()

    logger.debug(
        "write_dataframe called: path=%r, format=%r, columns=%r, "
        "sample_id=%r, instance_id=%r",
        path, format, columns, sample_id, instance_id,
    )

    # INFO only when verbose; DEBUG otherwise (quiet periodic exports).
    _log = logger.info if verbose else logger.debug

    _dm = get_dataframe()
    if _dm is None:
        logger.warning(
            "write_dataframe: no active dataframe manager; nothing to write. "
            "Returning path=%r.", path or "."
        )
        return path or "."

    # Resolve path: fall back to root_log_dir from the checkpoint manager
    if path is None:
        _lg = get_logger()
        try:
            _cm = _lg.chkpt_manager if _lg is not None else None
            _rld = _cm.root_log_dir if _cm is not None else None
            path = str(_rld) if _rld is not None else "."
        except Exception as _e:
            logger.debug("write_dataframe: failed to resolve root_log_dir (%s); "
                         "falling back to current directory.", _e)
            path = "."
        _log("write_dataframe: no path given, using output directory %r.", path)

    # Resolve format: explicit arg wins; otherwise infer from the path's
    # extension, defaulting to parquet when the path carries no format hint.
    if format is not None:
        fmt = format.lower().strip()
    else:
        _ext = _os.path.splitext(str(path))[1].lower()
        fmt = {".parquet": "parquet", ".json": "json", ".csv": "csv"}.get(_ext, "parquet")

    # Normalize sample_id → list[str] or None
    _sid_filter = None
    if sample_id is not None:
        _sid_filter = [str(sample_id)] if isinstance(sample_id, str) else [str(s) for s in sample_id]

    # Normalize instance_id → list[int] or None
    _iid_filter = None
    if instance_id is not None:
        _iid_filter = [int(instance_id)] if isinstance(instance_id, int) else [int(x) for x in instance_id]

    # Normalize columns filter
    _col_filter = None
    if columns is not None and not (isinstance(columns, str) and columns.lower() == "all"):
        _col_filter = [columns] if isinstance(columns, str) else list(columns)

    _log(
        "write_dataframe: resolved filters → columns=%s, sample_id=%s, instance_id=%s",
        _col_filter if _col_filter is not None else "<all>",
        _sid_filter if _sid_filter is not None else "<all>",
        _iid_filter if _iid_filter is not None else "<all>",
    )

    # Resolve output path (same convention as write_history)
    _base = _os.path.basename(path)
    if not _os.path.splitext(_base)[1] or _os.path.isdir(path):
        _params_key = (
            "dataframe",
            tuple(sorted(_col_filter)) if _col_filter is not None else None,
            tuple(sorted(_sid_filter)) if _sid_filter is not None else None,
            tuple(sorted(_iid_filter)) if _iid_filter is not None else None,
        )
        _phash = _hashlib.md5(str(_params_key).encode()).hexdigest()[:8]
        path = _os.path.join(path, f"{_phash}_dataframe.{fmt}")
        _log("write_dataframe: auto-generated filename %r (params hash %s).",
             _os.path.basename(path), _phash)
    _os.makedirs(_os.path.dirname(_os.path.abspath(path)), exist_ok=True)
    _log("write_dataframe: output file → %s", _os.path.abspath(path))

    # Flush pending buffer to H5 before reading
    try:
        _dm.flush()
        logger.debug("write_dataframe: buffer flushed to H5.")
    except Exception as _e:
        logger.warning("write_dataframe: flush failed (%s); proceeding with "
                       "in-memory data only.", _e)

    # Retrieve the full dataframe
    try:
        _df = _dm.get_combined_df()
    except Exception as _e:
        logger.error("write_dataframe: failed to retrieve dataframe (%s).", _e)
        raise

    import pandas as _pd
    if _df is None or _df.empty:
        logger.warning("write_dataframe: dataframe is empty; writing empty output.")
        _df = _pd.DataFrame()

    df_out = _df

    # Filter by sample_id (MultiIndex level 0)
    if _sid_filter is not None and not df_out.empty:
        _sid_set = set(_sid_filter)
        mask = df_out.index.get_level_values(0).astype(str).isin(_sid_set)
        df_out = df_out.loc[mask]
        logger.debug("write_dataframe: after sample_id filter → %d row(s).", len(df_out))

    # Filter by instance_id / annotation_id (MultiIndex level 1)
    if _iid_filter is not None and not df_out.empty:
        _iid_set = set(_iid_filter)
        try:
            mask = df_out.index.get_level_values(1).astype(int).isin(_iid_set)
            df_out = df_out.loc[mask]
        except Exception:
            pass # non-integer annotation_ids — skip this filter
        logger.debug("write_dataframe: after instance_id filter → %d row(s).", len(df_out))

    # Filter columns by group or exact name
    if _col_filter is not None and not df_out.empty:
        _selected: list = []
        for _item in _col_filter:
            _lc = str(_item).lower()
            if _lc == "tags":
                _selected += [
                    c for c in df_out.columns
                    if str(c).startswith("tag:") or str(c).startswith("TAG:")
                ]
            elif _lc == "signals":
                _selected += [
                    c for c in df_out.columns
                    if str(c).lower().startswith("signals")
                ]
            elif _lc == "discarded":
                if "discarded" in df_out.columns:
                    _selected.append("discarded")
            else:
                if _item in df_out.columns:
                    _selected.append(_item)
        _selected = list(dict.fromkeys(_selected)) # deduplicate, preserve order
        df_out = df_out[_selected] if _selected else df_out[[]]
        logger.debug("write_dataframe: column filter → %d column(s): %s",
                     len(_selected), _selected)

    # Reset index so sample_id / annotation_id appear as regular columns in output
    df_out = df_out.reset_index()

    if fmt == "parquet":
        try:
            try:
                df_out.to_parquet(path, index=False)
            except Exception:
                # pyarrow rejects object columns that mix list/non-list values
                # (e.g. a per-instance `target` column). JSON-encode just those
                # columns and retry so we still get the fast parquet path
                # instead of falling all the way back to JSON.
                _parquet_safe_frame(df_out).to_parquet(path, index=False)
        except Exception as _e:
            # Parquet is the fast default, but a periodic checkpoint dump must
            # never crash a run: if there's no engine (pyarrow/fastparquet) or a
            # column still can't be encoded, fall back to a JSON dump and warn.
            _fallback = _os.path.splitext(path)[0] + ".json"
            if isinstance(_e, ImportError):
                _reason = ("no parquet engine installed — run `pip install pyarrow` "
                           "to enable the fast default")
            else:
                _reason = f"parquet write failed ({type(_e).__name__}: {_e})"
            logger.warning(
                "write_dataframe: %s. Falling back to JSON at %s.", _reason, _fallback,
            )
            path = _fallback
            df_out.to_json(path, orient=orient, indent=2, default_handler=str)

    elif fmt == "json":
        # Stream straight to the file via pandas' C writer with native `indent`.
        # The previous to_json → json.loads → json.dump round-trip rebuilt the
        # whole frame as Python objects just to pretty-print it — the slow,
        # memory-heavy path on large frames (300k+ rows).
        df_out.to_json(path, orient=orient, indent=2, default_handler=str)

    elif fmt == "csv":
        df_out.to_csv(path, index=False, encoding="utf-8")

    else:
        logger.error("write_dataframe: unsupported format %r (expected 'parquet', 'json' or 'csv').", format)
        raise ValueError(
            f"write_dataframe: unsupported format {format!r}. Use 'parquet', 'json' or 'csv'."
        )

    _written_fmt = _os.path.splitext(path)[1].lstrip(".") or fmt
    logger.info(
        "write_dataframe: wrote %d row(s) × %d column(s) as %s to %s",
        len(df_out), len(df_out.columns), _written_fmt, _os.path.abspath(path),
    )
    if df_out.empty:
        logger.warning(
            "write_dataframe: output is empty — no rows matched the given filters "
            "(sample_id=%r, instance_id=%r).",
            _sid_filter, _iid_filter,
        )

    return path


def export_annotations(
    fmt: str,
    path: str | None = None,
    origin: str | None = None,
    class_names: dict | list | None = None,
    use_predictions: bool = False,
    tags: list[str] | None = None,
) -> str:
    """Export bounding-box/segmentation annotations to a relabeling-tool format.

    Reads ground-truth (or, with *use_predictions*, model-predicted) boxes and
    segmentation masks from the registered dataframe and writes them to
    *path* in *fmt*, ready to hand off to an outsourced relabeling pass.

    Parameters
    ----------
    fmt : {"cvat", "label_studio", "v7"}
        Target format:

        - ``"cvat"`` — a single CVAT XML 1.1 file.
        - ``"label_studio"`` — a single Label Studio JSON file.
        - ``"v7"`` — a zip of per-image V7/Darwin JSON 2.0 files (Darwin
          matches annotations to images by filename on import).
    path : str, optional
        Output file path **or** directory. When omitted (``None``), the
        ``root_log_dir`` from the active checkpoint manager is used, with the
        format's default filename (e.g. ``annotations_cvat.xml``). If *path*
        is a directory (or has no extension), the default filename is
        appended inside it.
    origin : str, optional
        Restrict export to one registered split/loader (e.g. ``"train_loader"``).
        ``None`` exports every registered split.
    class_names : dict or list, optional
        Explicit class-id -> name mapping, overriding any auto-detected
        ``dataset.class_names`` attribute. Without either, labels fall back
        to ``"class_<id>"``.
    use_predictions : bool, optional
        Export model predictions instead of ground-truth targets.
    tags : list of str, optional
        Restrict export to samples carrying ANY of these tags (``tag:``
        prefix optional, e.g. ``["ToReview"]``), matching either a boolean
        tag set via :func:`tag_samples` or a categorical value set via
        :func:`set_categorical_tag`. ``None`` (default) exports every sample.

    Returns
    -------
    str
        Absolute path of the file (or zip) that was written.

    Notes
    -----
    Only annotation coordinates + a filename are exported — image files
    themselves are neither copied nor embedded. Ensure the filenames used
    when uploading images to CVAT/Label Studio/V7 match the ones in the
    export (real image paths are resolved best-effort from the dataset
    object; unresolved samples get a synthetic ``sample_<id>.jpg`` name).

    Segmentation polygon export requires OpenCV (``pip install
    weightslab[export]``); bounding-box export needs no extra dependency.

    Examples
    --------
    Export everything to CVAT, auto-named under ``root_log_dir``::

        wl.export_annotations("cvat")

    Export only the validation split to Label Studio, with explicit class names::

        wl.export_annotations(
            "label_studio", "val_annotations.json",
            origin="val_loader", class_names=["background", "cat", "dog"],
        )

    Export only the samples tagged "ToReview" to CVAT, for a relabeling pass::

        wl.export_annotations("cvat", tags=["ToReview"])
    """
    import os as _os

    from weightslab.export.exporter import save_export

    if path is None:
        _lg = get_logger()
        try:
            _cm = _lg.chkpt_manager if _lg is not None else None
            _rld = _cm.root_log_dir if _cm is not None else None
            path = str(_rld) if _rld is not None else "."
        except Exception as _e:
            logger.debug("export_annotations: failed to resolve root_log_dir (%s); "
                         "falling back to current directory.", _e)
            path = "."
        logger.debug("export_annotations: no path given, using output directory %r.", path)

    written_path = save_export(
        fmt, path,
        origin=origin, class_names=class_names, use_predictions=use_predictions, tags=tags,
    )
    return _os.path.abspath(written_path)


def _live_data_service():
    """The DataService of the experiment running in THIS process, if any.

    ``DataService.__init__`` publishes itself to ``weightslab.backend.cli``
    (that is also how the CLI console reaches the agent), which makes it the
    one process-wide handle to the live service — and therefore to the live
    agent — without importing the gRPC service layer from here."""
    try:
        import weightslab.backend.cli as _cli_backend
        return _cli_backend._get_cli_data_service()
    except Exception:
        return None


def ai_report_generation(
    signals: list | None = None,
    output_path: str | None = None,
    root_log_dir: str | None = None,
    use_agent: bool = True,
    distributions: list | None = None,
) -> str:
    """Generate the experiment health report and return the path written.

    Same artifact, same code path as the Weights Studio report button and the
    agent's ``generate_experiment_report`` action (and the CLI console's
    ``report`` command): signal trajectory plots, a health label per signal,
    per-sample outliers, loss-shape tag counts, dataset stats, and a written
    analysis produced by the agent's LLM from those exact numbers. Call it
    from your training script or a notebook whenever you want a snapshot —
    typically at the end of a run, or periodically from a callback.

    The report is written to ``<root_log_dir>/reports/experiment_report_<stamp>.html``
    unless *output_path* says otherwise.

    Parameters
    ----------
    signals : list of str, optional
        Report on these signals only. Default (``None``): every registered
        signal with at least 2 logged points, "loss" ones first — see
        :func:`weightslab.reporting.select_important_signals`.
    output_path : str, optional
        Write the HTML here instead of the default timestamped path.
    root_log_dir : str, optional
        Experiment directory to report on. Defaults to the active checkpoint
        manager's ``root_log_dir``.
    use_agent : bool, default True
        Write the Analysis section with the agent's LLM. ``False`` skips the
        LLM call entirely (no provider needed, no tokens spent) and produces
        the same report minus the prose. With ``True`` but no agent available
        (none configured, or no experiment being served in this process), the
        report is still written — just without the analysis, never an error.
    distributions : list of str, optional
        Add a "Distributions" section with a value-distribution histogram for
        each named column/signal (e.g. ``["train_loss"]``), computed over the
        CURRENT per-sample dataframe rather than the aggregated training
        curve. Omitted (default): no Distributions section at all.

    Raises
    ------
    RuntimeError
        If there is no experiment directory or no logger to report on — there
        is no report to return in that case.

    Example::

        import weightslab as wl

        wl.ai_report_generation()                          # everything, with analysis
        wl.ai_report_generation(signals=["train_loss"])    # one signal
        wl.ai_report_generation(use_agent=False)           # no LLM call
        wl.ai_report_generation(distributions=["train_loss"])  # + a histogram section
    """
    return _ai_report_generation_result(
        signals=signals, output_path=output_path,
        root_log_dir=root_log_dir, use_agent=use_agent,
        distributions=distributions,
    )["path"]


def _ai_report_generation_result(
    signals: list | None = None,
    output_path: str | None = None,
    root_log_dir: str | None = None,
    use_agent: bool = True,
    distributions: list | None = None,
) -> dict:
    """:func:`ai_report_generation`'s implementation, keeping the full
    ``reporting.generate_report`` result dict (path + signal count + narrative
    state) instead of just the path. The public function returns the path
    because that is all a training script wants; the CLI console's ``report``
    command uses this one to also tell the user how many signals went in and
    whether the written analysis made it."""
    from weightslab import reporting

    # Reactive signals may still be queued on the worker thread; process them
    # so the report reflects the latest steps (same as write_dataframe).
    drain_signals()

    service = _live_data_service()

    if root_log_dir is None:
        root_log_dir = getattr(service, "_root_log_dir", None)
    if root_log_dir is None:
        try:
            _cm = get_checkpoint_manager()
            # An unresolved ledger Proxy raises on attribute access — getattr's
            # default covers "no checkpoint manager registered" either way.
            root_log_dir = getattr(_cm, "root_log_dir", None)
        except Exception:
            root_log_dir = None
    if not root_log_dir:
        # A logger-only integration registers no model/config, so no checkpoint
        # manager exists to ask. Fall back to the directory `weightslab start
        # [DIR]` advertises, which is also what such a script exports itself.
        env_dir = os.environ.get("WEIGHTSLAB_ROOT_LOG_DIR")
        if env_dir and os.path.isdir(env_dir):
            root_log_dir = env_dir
    if not root_log_dir:
        raise RuntimeError(
            "ai_report_generation: no experiment directory available. Start an "
            "experiment (wl.watch_or_edit / wl.serve), set WEIGHTSLAB_ROOT_LOG_DIR, "
            "or pass root_log_dir=..."
        )

    logger_q = get_logger()
    if logger_q is None or not hasattr(logger_q, "get_graph_names"):
        raise RuntimeError(
            "ai_report_generation: no experiment logger available; nothing to report on."
        )

    try:
        _dm = get_dataframe()
        df = _dm.get_combined_df() if _dm is not None else None
    except Exception as _e:
        # Warn (not debug): if get_combined_df() raises — e.g. array/media proxy
        # conversion choking on a video-generation dataframe — the report would
        # otherwise silently degrade to "No sample dataframe data available yet"
        # and read as broken for no visible reason. Surface it, keep going.
        logger.warning(
            "ai_report_generation: sample dataframe unavailable (%s); the report's "
            "Dataset/Media sections will be empty.", _e, exc_info=True)
        df = None

    # The narrative comes from the live agent — the same LLM call the Studio
    # button makes. Without a served experiment there is no agent to ask, so
    # the report degrades to "no written analysis" instead of failing.
    narrative_fn = None
    if use_agent:
        agent = getattr(service, "_agent", None)
        if agent is not None:
            narrative_fn = agent.generate_report_narrative
        else:
            logger.info(
                "ai_report_generation: no live agent in this process; writing the "
                "report without a written analysis."
            )

    result = reporting.generate_report(
        root_log_dir, logger_q, df, signals=signals,
        output_path=output_path, narrative_fn=narrative_fn,
        distributions=distributions,
    )
    if result["narrative_error"]:
        logger.warning(
            "ai_report_generation: analysis section skipped — the agent LLM "
            "failed (%s). The report itself was still written.",
            result["narrative_error"],
        )
    logger.info(
        "ai_report_generation: wrote report on %d signal(s) to %s",
        result["n_signals"], result["path"],
    )
    return result


# ##############################################################################################################
# MAIN EXAMPLES USAGE (can be called from training script to manually set)
# ##############################################################################################################

if __name__ == "__main__":
    from weightslab import tag_samples, discard_samples, get_samples_by_tag

    # Init the global dataframe manager
    # ...

    # In your training script after registering dataloader:
    # Tag difficult samples
    tag_samples([0, 5, 12, 19], 'difficult', origin='train', mode='add')

    # Tag outliers
    tag_samples([5, 12], 'outlier', origin='train', mode='add')

    # Discard corrupted samples
    discard_samples([99, 100], discarded=True, origin='train')

    # Query and process tagged samples
    difficult_ids = get_samples_by_tag('difficult', origin='train')
    logger.info(f"Found {len(difficult_ids)} difficult samples")

    # Remove tag after review
    tag_samples([5], 'outlier', mode='remove')

    # Keep script alive
    keep_serving(timeout=60)
