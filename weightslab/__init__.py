"""weightslab package

Expose commonly used helpers at package level so users can do::

    import weightslab as wl
    wl.watch_or_edit(...)

This file re-exports selected symbols from `weightslab.src`.
"""
import os
import logging
import threading
import importlib

# Before anything can load the Intel Fortran runtime (MKL builds of numpy /
# scipy / torch): without this, Ctrl+C aborts the process with "forrtl: error
# (200)" before Python's exit hooks run. See weightslab/utils/interrupts.py.
os.environ.setdefault("FOR_DISABLE_CONSOLE_CTRL_HANDLER", "1")

# Only lightweight, torch-free helpers are imported eagerly (needed by the
# package-init side effects below). The banner and logging utilities pull in no
# heavy scientific stack.
from .art import _BANNER
from .utils.logs import (
    setup_logging, set_log_directory, is_main_process, get_log_file_path,
    flush_logs, ensure_logging_intact,
)

# --- Lazy re-exports (PEP 562) --------------------------------------------- #
# The training API (`.src`, ledger, guards, seed_everything) transitively
# imports torch/numpy, which costs several seconds. Resolving these lazily means
# `import weightslab` — and in particular the `weightslab` CLI process, which
# only serves the UI and never touches a model — stays torch-free until the
# training helpers are actually used. A user's training script triggers the
# import the moment it first calls e.g. `wl.watch_or_edit(...)`, right where
# they'd import torch themselves anyway, so nothing changes for them.
_LAZY_EXPORTS = {
    # ledger + guards + seeding live outside .src
    "ledger": (".backend.ledgers", "GLOBAL_LEDGER"),
    "seed_everything": (".utils.tools", "seed_everything"),
    "guard_training_context": (".components.global_monitoring", "guard_training_context"),
    "guard_testing_context": (".components.global_monitoring", "guard_testing_context"),
    "compare_predictions": (".diagnostics", "compare_predictions"),
    # Keep YOLO(...).train(trainer=wl.WLAwareTrainer, ...) available without a
    # deep import. Ultralytics is optional: load it only when a name is used.
    "WLAwareTrainer": (".integrations.ultralytics", "WLAwareTrainer"),
    "WLAwareSegmentationTrainer": (".integrations.ultralytics", "WLAwareSegmentationTrainer"),
    "WLAwareDataset": (".integrations.ultralytics", "WLAwareDataset"),
    "WLAwareSegmentationDataset": (".integrations.ultralytics", "WLAwareSegmentationDataset"),
}
# Give users the install command when an optional export's dependency is absent.
_MISSING_EXTRA = {
    ".integrations.ultralytics": ("ultralytics", "weightslab[ultralytics]"),
}
# Everything re-exported straight from .src (attribute name == export name).
for _name in (
    "watch_or_edit", "start_training", "pause_training", "serve", "keep_serving", "save_signals",
    "save_instance_signals", "save_group_signals", "save_media", "tag_samples",
    "save_model_signals", "track_model_signals",
    "register_categorical_tag", "set_categorical_tag", "discard_samples",
    "get_samples_by_tag", "get_discarded_samples", "signal", "eval_fn",
    "compute_signals", "SignalContext", "BatchSignalContext", "StaleSignalError",
    "drain_signals", "clear_all", "run_pending_evaluation",
    "trigger_pending_evaluation_async", "query_signal_history",
    "query_sample_history", "query_instance_history", "write_history",
    "write_dataframe", "export_annotations", "classify_loss_shape", "trajectory_stats",
    "write_loss_shapes", "write_signal_shapes", "enable_loss_shape_signal",
    "enable_loss_shape_autotag", "disable_loss_shape_autotag",
    "auto_loss_shape_signal_names",
    "signal_classifier", "resolve_signal_classifier",
    "LOSS_SHAPES", "get_current_experiment_hash", "pointcloud_thumbnail",
    "pointcloud_boxes", "ai_report_generation", "project_dataset",
    "save_projection_coords", "load_experiment", "on_experiment_load",
):
    _LAZY_EXPORTS[_name] = (".src", _name)
del _name


def __getattr__(name):  # PEP 562 module-level lazy attribute access
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = target
    try:
        module = importlib.import_module(module_name, __name__)
    except ImportError as error:
        extra = _MISSING_EXTRA.get(module_name)
        if extra is None or extra[0] not in str(error):
            raise
        package, install = extra
        raise ImportError(
            f"weightslab.{name} needs the optional {package!r} package: "
            f"pip install '{install}' (in a uv project: uv add '{install}')"
        ) from error
    value = getattr(module, attr)
    globals()[name] = value  # cache so __getattr__ isn't hit again
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))

# If you already have other top-level exports, keep them.
# This snippet ensures __version__ is available even when setuptools_scm hasn't written the file yet.


# Change the name of the current (main) thread
threading.current_thread().name = "WL-MainThread"

# Auto-initialize logging on import. Python's module cache (sys.modules) makes
# this block run once per process — but spawned/forked workers (e.g. PyTorch
# DataLoader workers, which on Windows' 'spawn' start method re-import this
# package) are separate processes and would each re-emit the banner and create
# their own temp log file during training. The noisy parts below are therefore
# gated to the main process; workers keep a quiet console-only logger.
log_level = os.getenv('WEIGHTSLAB_LOG_LEVEL', 'INFO')
log_to_file = os.getenv('WEIGHTSLAB_LOG_TO_FILE', 'true').lower() == 'true'

_IS_MAIN_PROCESS = is_main_process()

# `weightslab mcp` speaks JSON-RPC on stdout, and this module runs before the
# CLI's main(): send the console log to stderr and skip the banner for it.
import sys as _sys
_MCP_STDIO = (os.path.basename(_sys.argv[0] or "").startswith("weightslab")
              and _sys.argv[1:2] == ["mcp"])

setup_logging(log_level, log_to_file=(log_to_file and _IS_MAIN_PROCESS),
              console_stream=_sys.stderr if _MCP_STDIO else None)

logger = logging.getLogger(__name__)
if _IS_MAIN_PROCESS:
    logger.info(f"WeightsLab package initialized - Log level: {log_level}, Log to file: {log_to_file}")
    if os.getenv('WEIGHTSLAB_SUPPRESS_BANNER', '0') != '1' and not _MCP_STDIO:
        logger.info(_BANNER)

# Auto-install the OpenCode agent binary on first import, in the background and
# logged, so `import weightslab` / `weightslab start` / `weightslab start example`
# all leave the agent ready with no manual step (installation only — signing in
# stays opt-in via `weightslab agent init`). Guards: main process only (never
# DataLoader workers); skipped under pytest and when
# WEIGHTSLAB_OPENCODE_AUTOINSTALL is falsey or the download is disabled. The
# call itself no-ops instantly when the binary is already present.
def _autoinstall_opencode_on_import():
    import sys as _sys
    if os.environ.get('WEIGHTSLAB_OPENCODE_AUTOINSTALL', '1').strip().lower() in {'0', 'false', 'no', 'off'}:
        return
    if 'pytest' in _sys.modules or os.environ.get('PYTEST_CURRENT_TEST'):
        return
    try:
        from weightslab import opencode_binary
        opencode_binary.ensure_managed_binary_in_background(
            reason="import weightslab", logger=logger)
    except Exception as _exc:  # pragma: no cover - best-effort
        logger.debug("OpenCode auto-install skipped: %s", _exc)


if _IS_MAIN_PROCESS:
    _autoinstall_opencode_on_import()

grpc_tls_enabled = os.environ.get('GRPC_TLS_ENABLED', 'true').lower() == 'true'
if _IS_MAIN_PROCESS and grpc_tls_enabled and os.environ.get('WEIGHTSLAB_SKIP_SECURE_INIT', 'false').lower() != 'true':
    try:
        from weightslab.security import CertAuthManager

        enable_auth = os.environ.get('WL_ENABLE_GRPC_AUTH_TOKEN', 'true').lower() == 'true'
        manager = CertAuthManager.from_env_or_default(enable_auth=enable_auth)

        success, msg = manager.check_and_apply()
        if success:
            logger.warning(f"Secure environment applied: {msg}")
        else:
            logger.warning("Running in unsecured mode - no certs found. To set up: weightslab se")
    except Exception as e:
        logger.info(f"Secure environment check skipped: {e}")

# Get Package Metadata. Resolve the version from the most authoritative source
# available, so a live/editable checkout reports the CURRENT git tag rather than
# a stale generated file. weightslab/_version.py is written by setuptools_scm at
# BUILD time only — in a working tree it goes stale as new tags land, which is
# why the banner used to show an old version. Preference order:
#   1. live git checkout  -> derive from the current (or nearest older) git tag
#   2. built/installed pkg -> the generated _version.py, else dist metadata
#   3. committed release   -> weightslab/VERSION, the last release tag, written
#                             onto main by release.yml (sync-version-file)
#   4. last resort         -> a UTC timestamp (keeps import from ever failing)
def _resolve_version() -> str:
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(pkg_dir)

    # 1. Live checkout: the generated file may lag behind, so ask git first.
    # Gated to the main process — spawned DataLoader workers re-import this
    # package and must not each shell out to git; they fall through to the
    # generated file below (they never display/report the version anyway).
    if _IS_MAIN_PROCESS and os.path.isdir(os.path.join(repo_root, ".git")):
        # Drop setuptools_scm's local segment ("+g<sha>.d<date>") to honor
        # local_scheme="no-local-version" from pyproject at runtime too.
        def _clean(v: str) -> str:
            return v.split("+", 1)[0]
        # setuptools_scm (a build dep; may be absent at runtime) yields a full
        # PEP 440 version incl. commits-since-tag, e.g. 1.3.1.dev3.
        try:
            from setuptools_scm import get_version # type: ignore
            return _clean(get_version(root=repo_root))
        except Exception:
            pass
        # Plain git as a lighter fallback: the nearest reachable tag (older tags
        # included), normalized from e.g. "v1.3.1-dev0" -> "1.3.1-dev0".
        try:
            import subprocess
            out = subprocess.run(
                ["git", "describe", "--tags", "--abbrev=0"],
                cwd=repo_root, capture_output=True, text=True,
            )
            tag = out.stdout.strip()
            if tag:
                return tag[1:] if tag.startswith("v") else tag
        except Exception:
            pass

    # 2. Built/installed package: the generated file (or dist metadata) is authoritative.
    try:
        from ._version import __version__ as _v # type: ignore
        if _v:
            return _v
    except Exception:
        pass
    try:
        from importlib.metadata import version as _dist_version
        return _dist_version("weightslab")
    except Exception:
        pass

    # 3. Committed release file: reached only with no git, no build and no
    # install (e.g. a source copy without .git), so it never masks the more
    # precise versions above — it is the last release, not this commit.
    try:
        with open(os.path.join(pkg_dir, "VERSION"), encoding="utf-8") as fh:
            _v = fh.read().strip()
        if _v:
            return _v
    except Exception:
        pass

    # 4. Never let version resolution break the import.
    from datetime import datetime
    return datetime.utcnow().strftime("%Y%m%d%H%M%S")


__version__ = _resolve_version()

if _IS_MAIN_PROCESS:
    try:
        from weightslab.utils.telemetry import ping_import
        ping_import(__version__)
    except Exception as e:
        logger.debug("Telemetry ping failed: %s", e)

__author__ = 'Alexandru-Andrei ROTARY'
__maintainer__ = 'Guillaume PELLUET'
__credits__ = 'GrayBx'
__license__ = 'PolyForm-Noncommercial-1.0.0'  # commercial use: paid licence, see LICENSE
__all__ = [
    "compare_predictions",
    "watch_or_edit",
    "serve",
    "keep_serving",
    "save_signals",
    "save_instance_signals",
    "save_group_signals",
    "save_media",
    "save_model_signals",
    "track_model_signals",
    "signal",
    "compute_signals",
    "set_log_directory",
    "get_log_file_path",
    "flush_logs",
    "ensure_logging_intact",
	"tag_samples",
  	"discard_samples",
  	"get_samples_by_tag",
    "get_discarded_samples",
    "SignalContext",
    "BatchSignalContext",
    "StaleSignalError",
    "drain_signals",
    "clear_all",
  	"seed_everything",
    "run_pending_evaluation",
	"eval_fn",
	"trigger_pending_evaluation_async",
  	"guard_training_context",
    "guard_testing_context",
    "ledger",
	"start_training",
    "pause_training",
	"register_categorical_tag",
	"set_categorical_tag",
    "get_current_experiment_hash",
    "query_signal_history",
    "query_sample_history",
    "query_instance_history",

    "write_history",
    "write_dataframe",
    "export_annotations",
    "ai_report_generation",
    "project_dataset",
    "save_projection_coords",
    "load_experiment",
    "on_experiment_load",
    "classify_loss_shape",
    "write_loss_shapes",
    "write_signal_shapes",
    "trajectory_stats",
    "enable_loss_shape_signal",
    "enable_loss_shape_autotag",
    "disable_loss_shape_autotag",
    "auto_loss_shape_signal_names",
    "signal_classifier",
    "resolve_signal_classifier",
    "LOSS_SHAPES",

    "pointcloud_thumbnail",
    "pointcloud_boxes",

    "WLAwareTrainer",
    "WLAwareSegmentationTrainer",
    "WLAwareDataset",
    "WLAwareSegmentationDataset",

    "_BANNER",
    "__version__",
    "__license__",
    "__author__",
    "__maintainer__",
    "__credits__"
]
