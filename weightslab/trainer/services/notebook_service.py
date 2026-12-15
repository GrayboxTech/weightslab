"""
services/notebook_service.py
============================
gRPC surface + shared in-process kernel for the studio notebook.

The notebook is an extension of the running backend: cells execute in ONE shared
Python namespace living inside the training process, so ``df``, the model, and the
checkpoints are the very objects the training loop uses -- not copies. Cells are
run one at a time on a single dedicated kernel thread so they never block the gRPC
worker pool and never race each other.

Rights are constrained by guardrails, not by OS isolation (Python cannot be safely
sandboxed in-process): while a cell runs, file WRITES are only permitted under the
experiment ``root_log_dir`` -- everywhere else is read-only. Every cell is recorded
through the existing AuditLogger. This is pragmatic protection for a trusted single
operator; it is explicitly NOT a defence against a determined user who already
controls the process.

The notebook document itself is persisted as ``root_log_dir/notebook.ipynb`` (nbformat
v4 JSON) so reloading an experiment and reopening the notebook restores it; a default
template is written on first use.

Wire-up (in ExperimentService):
    notebook_service = NotebookService(data_service, root_log_dir)
"""

import io
import gc
import os
import re
import ast
import sys
import json
import time
import atexit
import ctypes
import queue
import shutil
import logging
import builtins
import hashlib
import threading
import traceback
from concurrent.futures import Future, TimeoutError as FuturesTimeoutError
import contextlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import weightslab.proto.experiment_service_pb2 as pb2

from weightslab.backend import ledgers
from weightslab.trainer.services.utils.tools import safe_grpc
from weightslab.utils.logs import ensure_logging_intact

logger = logging.getLogger(__name__)

# How long a finished GenerateNotebookCode result stays collectable by a client
# that reconnects (a browser refresh mid-generation). Long enough to cover a
# reload plus the user reopening the notebook, short enough that a later
# identical re-ask is a genuine new generation rather than a replay.
_GEN_CACHE_TTL_S = float(os.environ.get("WL_NOTEBOOK_GEN_TTL_S", "900"))
# Longest a single RPC blocks waiting on a generation. The OpenCode chain has
# its own (shorter) timeout, so reaching this means something is wedged; the
# entry stays cached either way, so the client can re-ask and collect it.
_GEN_WAIT_TIMEOUT_S = float(os.environ.get("WL_NOTEBOOK_GEN_WAIT_S", "180"))


# The notebook file lives directly under root_log_dir so it travels with the
# experiment's checkpoints/logs.
NOTEBOOK_FILENAME = "notebook.ipynb"

# Cap on a single streamed text chunk so a runaway print loop cannot buffer an
# unbounded string before the "done" chunk is sent.
_MAX_TEXT_CHARS = 200_000


def _async_raise(thread_id: int, exc_type) -> bool:
    """Best-effort: asynchronously raise `exc_type` in another thread at its
    next bytecode boundary (the canonical ctypes recipe for interrupting a
    thread we don't otherwise control). Our kernels aren't subprocesses --
    ipykernel's normal signal-based interrupt doesn't apply here (it also
    can't be installed at all on a non-main thread, which is what an embedded
    kernel always runs on) -- so this is the only way to stop a runaway cell.
    """
    res = ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_long(thread_id), ctypes.py_object(exc_type))
    if res > 1:
        # Hit more than one thread (shouldn't happen with a real ident) --
        # undo it per the canonical recipe so we don't corrupt thread state.
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_long(thread_id), None)
        return False
    return res == 1


# ---------------------------------------------------------------------------
# Write-guard
# ---------------------------------------------------------------------------

class _WriteGuard:
    """Best-effort filesystem write restriction, active only while a notebook cell
    runs on the kernel thread.

    It patches ``builtins.open`` and the common destructive ``os`` / ``shutil``
    entry points ONCE, process-wide, but each patched function is a no-op unless a
    thread-local "enforcing" flag is set -- and only the kernel thread ever sets it.
    So the training loop and gRPC workers are never affected.

    When enforcing, writes must resolve to a path under ``root_log_dir``. Relative
    paths passed to ``open`` are rewritten to live under ``root_log_dir`` so that a
    plain ``open("out.csv", "w")`` lands there instead of the process CWD.
    """

    _installed = False
    _lock = threading.Lock()
    _local = threading.local()
    # Instances keyed by nothing -- the guard is global; the active root is stored
    # per-thread so multiple experiments in one process each enforce their own root.

    _orig_open = None
    _orig_os = {}
    _orig_shutil = {}

    @classmethod
    def install(cls):
        with cls._lock:
            if cls._installed:
                return
            cls._orig_open = builtins.open

            def guarded_open(file, mode="r", *args, **kwargs):
                if cls._enforcing() and cls._is_write_mode(mode):
                    file = cls._check_and_rewrite(file)
                return cls._orig_open(file, mode, *args, **kwargs)

            builtins.open = guarded_open

            for name in ("remove", "unlink", "rmdir", "mkdir", "makedirs"):
                if hasattr(os, name):
                    cls._orig_os[name] = getattr(os, name)
                    setattr(os, name, cls._make_os_guard(cls._orig_os[name]))
            for name in ("rename", "replace"):
                if hasattr(os, name):
                    cls._orig_os[name] = getattr(os, name)
                    setattr(os, name, cls._make_os_guard2(cls._orig_os[name]))
            for name in ("rmtree", "move", "copy", "copyfile", "copytree"):
                if hasattr(shutil, name):
                    cls._orig_shutil[name] = getattr(shutil, name)
                    setattr(shutil, name, cls._make_shutil_guard(name, cls._orig_shutil[name]))

            cls._installed = True

    # -- enforcement scope -------------------------------------------------
    @classmethod
    @contextlib.contextmanager
    def enforce(cls, root_log_dir: Path):
        prev_root = getattr(cls._local, "root", None)
        prev_on = getattr(cls._local, "on", False)
        cls._local.root = Path(root_log_dir).resolve()
        cls._local.on = True
        try:
            yield
        finally:
            cls._local.on = prev_on
            cls._local.root = prev_root

    @classmethod
    def _enforcing(cls) -> bool:
        return getattr(cls._local, "on", False)

    @classmethod
    def _root(cls) -> Path:
        return getattr(cls._local, "root", None)

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _is_write_mode(mode) -> bool:
        try:
            m = str(mode)
        except Exception:
            return False
        return any(ch in m for ch in ("w", "a", "x", "+"))

    @classmethod
    def _resolve(cls, path) -> Path:
        root = cls._root()
        p = Path(os.fspath(path))
        if not p.is_absolute():
            p = root / p
        return p

    @classmethod
    def _within_root(cls, path) -> bool:
        root = cls._root()
        if root is None:
            return True
        try:
            resolved = cls._resolve(path).resolve()
            resolved.relative_to(root)
            return True
        except Exception:
            return False

    @classmethod
    def _check_and_rewrite(cls, path):
        """For open(): rewrite relatives under root, reject anything outside it."""
        rewritten = cls._resolve(path)
        try:
            rewritten.resolve().relative_to(cls._root())
        except Exception:
            raise PermissionError(
                f"Notebook kernel may only write under {cls._root()} "
                f"(attempted: {os.fspath(path)})"
            )
        # Preserve the original argument type where possible.
        if not Path(os.fspath(path)).is_absolute():
            return str(rewritten)
        return os.fspath(path)

    @classmethod
    def _deny(cls, path):
        raise PermissionError(
            f"Notebook kernel may only write under {cls._root()} "
            f"(attempted: {os.fspath(path)})"
        )

    @classmethod
    def _make_os_guard(cls, orig):
        def guard(path, *a, **k):
            if cls._enforcing() and not cls._within_root(path):
                cls._deny(path)
            return orig(path, *a, **k)
        return guard

    @classmethod
    def _make_os_guard2(cls, orig):
        def guard(src, dst, *a, **k):
            if cls._enforcing() and not cls._within_root(dst):
                cls._deny(dst)
            return orig(src, dst, *a, **k)
        return guard

    @classmethod
    def _make_shutil_guard(cls, name, orig):
        def guard(*a, **k):
            if cls._enforcing() and len(a) >= (1 if name == "rmtree" else 2):
                target = a[0] if name == "rmtree" else a[1]
                if not cls._within_root(target):
                    cls._deny(target)
            return orig(*a, **k)
        return guard


# ---------------------------------------------------------------------------
# Shared namespace builder -- used by both NotebookKernel (below) and the
# embedded real-kernel bridge, so both engines bind identical objects.
# ---------------------------------------------------------------------------

def get_df(data_service):
    """Fetch a fresh live view of the ledger dataframe from ``data_service``."""
    try:
        if hasattr(data_service, "_pull_into_all_data_view_df"):
            return data_service._pull_into_all_data_view_df()
    except Exception as exc:
        logger.debug("get_df pull failed, falling back: %s", exc)
    return getattr(data_service, "_all_datasets_df", None)


def _unwrap_proxy(value):
    try:
        if ledgers.Proxy.is_proxy(value):
            return value.get()
    except Exception:
        pass
    return value


def build_notebook_namespace(data_service, root_log_dir, plt=None) -> dict:
    """The dict every execution engine seeds a cell's namespace with."""
    import numpy as np
    import pandas as pd
    import weightslab as wl

    def _safe(getter):
        try:
            return _unwrap_proxy(getter())
        except Exception as exc:
            logger.debug("namespace seed skipped (%s)", exc)
            return None

    root = Path(root_log_dir).resolve()
    return {
        "__name__": "__wl_notebook__",
        "pd": pd, "np": np, "wl": wl, "plt": plt,
        "get_df": lambda: get_df(data_service),
        "df": get_df(data_service),
        "model": _safe(ledgers.get_model),
        "cm": _safe(ledgers.get_checkpoint_manager),
        "logger": _safe(ledgers.get_logger),
        "hp": _safe(ledgers.get_hyperparams),
        "root_log_dir": str(root),
    }


# ---------------------------------------------------------------------------
# Embedded real-kernel support (optional; requires
# `pip install weightslab[notebook-kernel]`). wl.serve() calls
# configure_embedded_kernel() once, before the first NotebookService is
# constructed; NotebookService._get_kernel() attaches to the resulting real
# Jupyter kernel when available and falls back to NotebookKernel otherwise.
# ---------------------------------------------------------------------------

_EMBED_ENABLED = False
_EMBED_LOCK = threading.Lock()
# "started" means an attempt has BEGUN; "done" is set once that attempt has
# CONCLUDED (kernel up, ipykernel missing, or timed out). Waiters must key off
# "done" -- keying off "started" makes them give up the instant the attempt is
# launched, before the kernel has had any chance to write its connection file.
_EMBED_STATE = {"started": False, "connection_file": None, "kernel_thread_id": None,
                "done": threading.Event(), "thread": None}
# Rebound on every NotebookService construction (i.e. every watchdog restart)
# so the one long-lived embedded kernel thread always refreshes df/root_log_dir
# against whichever data_service/root_log_dir is currently live.
_ACTIVE_BINDING = {"data_service": None, "root_log_dir": None}


def _guard_shell_atexit(app) -> None:
    """Keep a second Ctrl+C at exit from printing a traceback out of IPython.

    The kernel's shell registers ``InteractiveShell.atexit_operations`` with
    ``atexit`` when it is created (inside ``app.initialize()``). It ends in
    ``gc.collect()``, which can take a moment on a training process; a Ctrl+C
    pressed again while the script exits lands there and prints
    "Exception ignored in atexit callback ... KeyboardInterrupt". Swap it for a
    guarded copy, registered at the same point of the exit order (still before
    _shutdown_embedded_kernel, registered next, so still run after it).
    """
    shell = getattr(app, "shell", None)
    operations = getattr(shell, "atexit_operations", None)
    if operations is None:
        return

    def _guarded_atexit_operations() -> None:
        try:
            operations()
        except BaseException:  # noqa: BLE001 -- exiting: an interrupt here is noise
            pass

    try:
        atexit.unregister(operations)
        atexit.register(_guarded_atexit_operations)
    except Exception:  # noqa: BLE001
        pass


def _shutdown_embedded_kernel(timeout: float = 5.0) -> None:
    """Stop the embedded kernel's event loop and wait for its thread to finish.

    Registered with ``atexit`` when the kernel starts, because the thread is a
    daemon running ``app.start()`` -- a tornado/zmq loop that never returns on
    its own. Without this, the thread is still live when CPython begins
    finalizing, and the shutdown sequence races itself: the interpreter closes
    the zmq sockets, tornado's zmqstream notices ("Got events for stream ...
    attached to closed socket") and calls ``gen_log.warning``, and logging then
    writes to a stderr whose buffer lock is already being torn down. That is a
    hard abort, not an exception::

        Fatal Python error: _enter_buffered_busy: could not acquire lock for
        <_io.BufferedWriter name='<stderr>'> at interpreter shutdown, possibly
        due to daemon threads
        ... Aborted (core dumped)

    It killed a CI run whose tests had all passed -- the suite finished, the
    process died on the way out, and the job failed on the exit code. It is not
    test-only: any script that enables the notebook takes the same risk at
    exit, which is why this lives here and not in tests/conftest.py.

    atexit runs before interpreter finalization, so stopping the loop here lets
    app.start() return and the thread exit while logging still works.

    It must also run BEFORE ipykernel's own atexit hooks: ``app.initialize()``
    registers ``app.close`` (closes every socket and terminates the zmq
    context) and ``IOPubThread.stop``. atexit runs handlers last-registered
    first, so _run_embedded_kernel registers this one right after
    initialize(). Registered before it (it used to be, at thread creation),
    app.close ran first and pulled the sockets out from under the
    still-running loop -- the same warnings as above, then ``terminate called
    without an active exception`` and a core dump on Linux CI.
    """
    thread = _EMBED_STATE.get("thread")
    if thread is None or not thread.is_alive():
        return

    # Stop the loop app.start() is ACTUALLY blocked on, which is not the one
    # this module creates: _run_embedded_kernel sets up an asyncio loop for the
    # thread, but ipykernel builds its own AsyncIOMainLoop underneath
    # app.io_loop, and that is what runs. Stopping the loop we made is a no-op
    # -- measured: stored loop id ...692880 vs app's ...181904, and the thread
    # stayed alive through a 10s join. IOLoop.add_callback is documented
    # thread-safe, which is what lets us reach into it from here.
    app = None
    try:
        from ipykernel.kernelapp import IPKernelApp
        app = IPKernelApp.instance()
        io_loop = getattr(app, "io_loop", None)
        if io_loop is not None:
            io_loop.add_callback(io_loop.stop)
    except Exception:
        # ipykernel missing, never initialized, or already torn down.
        pass

    # Bounded: a kernel that refuses to stop must not hang the process on the
    # way out. Worst case we are back to the old behaviour.
    thread.join(timeout=timeout)

    # IPythonKernel adds a gc callback and never removes it. A collection
    # during finalization then calls it with the threading module already torn
    # down: "Exception ignored while calling GC callback ... 'NoneType' object
    # has no attribute 'enumerate'" after an otherwise clean exit.
    try:
        gc.callbacks.remove(app.kernel._clean_thread_parent_frames)
    except (AttributeError, ValueError):
        pass  # no kernel, or an ipykernel that never registered it


def configure_embedded_kernel(enabled: bool) -> None:
    """Record wl.serve()'s enable/disable decision for the embedded kernel."""
    global _EMBED_ENABLED
    _EMBED_ENABLED = bool(enabled)


def _embedded_exec_timeout() -> float | None:
    """Seconds EmbeddedKernelBridge waits for a single cell to finish, or None
    for unbounded (the product default -- see EmbeddedKernelBridge.__init__).

    Override via WEIGHTSLAB_NOTEBOOK_EXEC_TIMEOUT for environments (CI) where a
    dead/unresponsive kernel failing fast matters more than letting a
    legitimately long-running cell finish -- an unbounded wait there wedges
    every later test against the same shared kernel behind the first hang.
    """
    raw = os.environ.get("WEIGHTSLAB_NOTEBOOK_EXEC_TIMEOUT", "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _ipykernel_available() -> bool:
    try:
        import ipykernel  # noqa: F401
        import jupyter_client  # noqa: F401
        return True
    except Exception:
        return False


def _wait_for_connection_file(path: Path, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.05)
    return False


def ensure_embedded_kernel(data_service, root_log_dir: Path) -> None:
    """Idempotent: starts the real kernel at most once per process."""
    _ACTIVE_BINDING["data_service"] = data_service
    _ACTIVE_BINDING["root_log_dir"] = Path(root_log_dir).resolve()

    if not _EMBED_ENABLED:
        return
    with _EMBED_LOCK:
        if _EMBED_STATE["started"]:
            return
        _EMBED_STATE["started"] = True  # attempted once; never retry
        if not _ipykernel_available():
            _EMBED_STATE["failed"] = True
            logger.warning(
                "Embedded notebook kernel requested but `ipykernel`/"
                "`jupyter_client` are not installed; the studio notebook "
                "panel will use the built-in executor. Install with "
                "`pip install weightslab[notebook-kernel]`."
            )
            _EMBED_STATE["done"].set()
            return
        connection_file = _ACTIVE_BINDING["root_log_dir"] / "notebook_kernel.json"
        _kernel_thread = threading.Thread(
            target=_run_embedded_kernel, args=(connection_file,),
            name="WL-Embedded-Jupyter-Kernel", daemon=True,
        )
        _EMBED_STATE["thread"] = _kernel_thread
        # The atexit hook that stops this thread is registered by the thread
        # itself, after ipykernel's own -- see _shutdown_embedded_kernel().
        _kernel_thread.start()
        try:
            if _wait_for_connection_file(connection_file, timeout=15.0):
                _EMBED_STATE["connection_file"] = connection_file
            else:
                logger.warning(
                    "Embedded kernel did not write its connection file within "
                    "15s (%s); RunNotebookCell will fall back to the built-in "
                    "executor.", connection_file)
        finally:
            # Publish the outcome even on an unexpected error, so waiters in
            # get_embedded_kernel_connection_file() are never left hanging
            # until their own timeout expires.
            _EMBED_STATE["done"].set()


def get_embedded_kernel_connection_file(wait_timeout: float = 8.0):
    """Returns the connection file once the embedded kernel is up, or None if
    embedding wasn't requested or definitively failed."""
    if not _EMBED_ENABLED:
        return None
    deadline = time.monotonic() + wait_timeout
    while time.monotonic() < deadline:
        if _EMBED_STATE["connection_file"] is not None:
            return _EMBED_STATE["connection_file"]
        # Only stop polling once the attempt has CONCLUDED. Checking "started"
        # here returned None the moment the kernel thread was launched -- so a
        # kernel that came up perfectly well a fraction of a second later was
        # still reported as "did not come up in time", and the studio panel
        # dropped to the built-in executor for the rest of the session.
        if _EMBED_STATE["done"].is_set():
            return _EMBED_STATE["connection_file"]
        time.sleep(0.05)
    return _EMBED_STATE["connection_file"]


# Ident of the thread currently running a notebook cell, or None while the
# kernel is idle. Set/cleared by the pre_execute/post_execute hooks, which run
# on the kernel's own execution thread -- so this needs no assumption about
# which thread ipykernel picked for the shell channel.
_CELL_THREAD = {"ident": None}


class _ThreadRoutedStream:
    """stdout/stderr proxy that lets only the *cell's own* thread reach the
    notebook; every other thread keeps writing to the real console.

    The embedded kernel shares its process with the trainer, and ipykernel's
    ``init_io()`` swaps ``sys.stdout``/``sys.stderr`` process-wide for an
    OutStream that ships everything to iopub. So a training loop's tqdm bar --
    another thread entirely, writing continuously -- landed in whichever cell
    was last executed ("Training: 193497 steps ... train_loss=..." showing up
    in a cell that never asked for it). Routing happens per write instead:
    while a cell runs, its own thread reaches the kernel stream; anything else,
    at any time, goes to the stream the process would have had without a
    kernel.
    """

    def __init__(self, kernel_stream, console_stream):
        self._kernel = kernel_stream
        self._console = console_stream

    def _target(self):
        ident = _CELL_THREAD["ident"]
        if ident is not None and ident == threading.get_ident():
            return self._kernel
        return self._console if self._console is not None else self._kernel

    def write(self, s):
        return self._target().write(s)

    def writelines(self, lines):
        target = self._target()
        for line in lines:
            target.write(line)

    def flush(self):
        for stream in (self._kernel, self._console):
            if stream is None:
                continue
            try:
                stream.flush()
            except Exception:  # noqa: BLE001 -- a closed console must not break a cell
                pass

    # Routed too, not delegated: tqdm asks isatty() once, when it is built, and
    # a bar built on the training thread must get the console's answer (
    # refreshes) rather than the kernel OutStream's flat False.
    def isatty(self):
        try:
            return bool(self._target().isatty())
        except Exception:  # noqa: BLE001
            return False

    def fileno(self):
        return self._target().fileno()

    def writable(self):
        return True

    def __getattr__(self, name):
        # encoding, errors, buffer, _original_stdstream_copy, ... -- whatever
        # ipykernel or a library reaches for beyond the file protocol above.
        return getattr(self._kernel, name)


def _install_thread_routed_streams(console_stdout, console_stderr) -> None:
    """Wrap ipykernel's OutStreams so only cell threads publish to the notebook.

    Call after ``IPKernelApp.initialize()`` (which installs the OutStreams) and
    before ``app.start()``.
    """
    import sys as _sys
    _sys.stdout = _ThreadRoutedStream(_sys.stdout, console_stdout)
    _sys.stderr = _ThreadRoutedStream(_sys.stderr, console_stderr)


def _run_embedded_kernel(connection_file: Path) -> None:
    import asyncio
    from ipykernel.kernelapp import IPKernelApp

    # Recorded so EmbeddedKernelBridge.interrupt() can target the thread that
    # actually executes cell code (NOT the client-side thread that calls
    # execute_interactive() and blocks waiting for it).
    _EMBED_STATE["kernel_thread_id"] = threading.get_ident()

    # ipykernel's IOLoop needs a running asyncio loop on THIS thread. Note this
    # is NOT the loop app.start() ends up blocked on -- ipykernel builds its own
    # AsyncIOMainLoop under app.io_loop -- so _shutdown_embedded_kernel() goes
    # through the app, not through this.
    asyncio.set_event_loop(asyncio.new_event_loop())

    ns = build_notebook_namespace(
        _ACTIVE_BINDING["data_service"], _ACTIVE_BINDING["root_log_dir"])

    # The real console streams, grabbed before initialize() swaps them for
    # ipykernel's OutStream -- _ThreadRoutedStream hands every non-cell thread
    # back to these.
    console_stdout, console_stderr = sys.stdout, sys.stderr

    app = IPKernelApp.instance(connection_file=str(connection_file), matplotlib="inline")
    # Without this, ipykernel replaces fd 1/2 with a pipe it forwards to iopub,
    # which would swallow the console writes _ThreadRoutedStream routes back to
    # the terminal (and re-publish the trainer's output into a cell anyway).
    # The cost is that output written straight to the fds by C extensions no
    # longer reaches the notebook -- for an in-process kernel sharing a
    # terminal with the trainer, that is the better trade.
    app.capture_fd_output = False
    # IPKernelApp.initialize() installs a SIGINT handler, and signal handlers
    # can only be installed on the main thread -- which an embedded kernel is
    # never on. ipykernel catches the resulting ValueError but logs it as
    # "ERROR | Unable to initialize signal:" plus a full traceback, which reads
    # like a real failure. The handler would be dead weight anyway: runaway
    # cells are stopped via _async_raise() (see above), not SIGINT. Skip it so
    # the logs only carry problems that are actually actionable.
    app.init_signal = lambda: None
    try:
        app.initialize([])
        _guard_shell_atexit(app)
        # After initialize(), which registers ipykernel's own atexit hooks, so
        # this one runs before them (atexit is LIFO). See
        # _shutdown_embedded_kernel() for why the order decides between a clean
        # exit and a core dump.
        atexit.register(_shutdown_embedded_kernel)
        # traitlets configures logging while building any Application, and
        # logging.config.dictConfig CLOSES every handler in the process on its
        # way in (_clearExistingHandlers -> logging.shutdown) without detaching
        # them from the root logger. weightslab's file handler therefore keeps
        # accepting records and silently dropping them: the session log stops
        # dead right here, mid-run, while the terminal carries on as if nothing
        # happened. Repair before anything else logs.
        ensure_logging_intact()
        # ipykernel's OutStream batches stdout/stderr writes and only ships
        # them to iopub every `flush_interval` seconds (default 0.2s) -- fine
        # for a notebook server with many kernels, but sluggish for a single
        # embedded kernel where we want prints to show up close to instantly.
        # MUST happen before the wrapping below: once sys.stdout is a
        # _ThreadRoutedStream, this sets the attribute on the wrapper and the
        # real OutStream keeps batching at 0.2s -- which stops cell output
        # streaming live (see test_stdout_streams_live_not_buffered_...).
        for _stream in (sys.stdout, sys.stderr):
            if hasattr(_stream, "flush_interval"):
                _stream.flush_interval = 0.05
        # Wrap immediately after initialize(), not after the shell/matplotlib
        # setup below: initialize() has just swapped sys.stdout/sys.stderr for
        # ipykernel's OutStream, and anything that captures a stream in the gap
        # is bound to the unrouted one for good. That gap was a couple of
        # seconds, and the trainer builds its tqdm bar in it -- which is why the
        # training progress bar disappeared from the terminal once the notebook
        # kernel was enabled.
        _install_thread_routed_streams(console_stdout, console_stderr)
        # Lowercase: IPython 9 deprecates "NoColor"; IPython 8 matches caselessly.
        app.shell.colors = "nocolor"
        try:
            app.shell.enable_matplotlib("inline")
        except Exception:
            pass
        # IPython execs cell code as exec(code, user_global_ns, user_ns) --
        # user_global_ns defaults to a *different*, unrelated module's
        # __dict__ (whatever default module the shell created during
        # app.initialize() above) unless user_module/user_ns are rebuilt
        # together. A plain `kernel.user_ns = ns` (what ipykernel's own
        # observer does) only replaces user_ns, leaving user_global_ns
        # pointing at that stale empty module -- so top-level code sees `ns`
        # (LOAD_NAME checks locals first) but any `def f(): ...` defined in a
        # cell gets `__globals__ = user_global_ns` and raises NameError on
        # module-level names like `logger`/`df` the moment it's *called*.
        # prepare_user_module(None, ns) is IPython's own recipe (used for
        # normal, non-embedded interactive sessions) for making user_ns and
        # user_global_ns the SAME dict, so nested functions see everything
        # top-level code does.
        # IPython execs cell code as exec(code, user_global_ns, user_ns) --
        # user_global_ns defaults to a *different*, unrelated module's
        # __dict__ (whatever default module the shell created during
        # app.initialize() above) unless user_module/user_ns are rebuilt
        # together. A plain `kernel.user_ns = ns` (what ipykernel's own
        # observer does) only replaces user_ns, leaving user_global_ns
        # pointing at that stale empty module -- so top-level code sees `ns`
        # (LOAD_NAME checks locals first) but any `def f(): ...` defined in a
        # cell gets `__globals__ = user_global_ns` and raises NameError on
        # module-level names like `logger`/`df` the moment it's *called*.
        # prepare_user_module(None, ns) is IPython's own recipe (used for
        # normal, non-embedded interactive sessions) for making user_ns and
        # user_global_ns the SAME dict, so nested functions see everything
        # top-level code does.
        app.shell.user_module, app.shell.user_ns = app.shell.prepare_user_module(None, ns)
        app.shell.init_user_ns()
        app.shell.ns_table["user_global"] = app.shell.user_module.__dict__
        app.shell.ns_table["user_local"] = app.shell.user_ns
        app.shell.set_completer_frame()
        _install_kernel_hooks(app.shell)
        logger.info("Embedded Jupyter kernel connection file: %s", connection_file)
        app.start()  # blocks this thread forever (event loop)
    except Exception:
        logger.error("Embedded notebook kernel crashed during startup", exc_info=True)


# How long a cell waits for the training step in flight to finish once it has
# paused training (see pause_training_for_cell).
_PAUSE_BARRIER_TIMEOUT_S = 30.0

PAUSED_FOR_CELL_NOTE = (
    "[WeightsLab] Training paused to run this cell -- press Play in the header "
    "to resume.\n")


def pause_training_for_cell(timeout_s: float = _PAUSE_BARRIER_TIMEOUT_S):
    """Pause a running training before a notebook cell executes.

    A cell runs in the SAME process as the training loop, against the live
    model, dataframe and checkpoints. Letting the loop keep stepping underneath
    it means a cell that reads features, computes a t-SNE, or inspects weights
    sees a model that changes mid-cell -- the numbers describe no single state
    of the run. So executing a cell pauses training first, exactly like the
    header's pause button (same controller, so the UI shows it paused), and it
    STAYS paused: resuming is the user's call, via Play.

    pause() only stops the loop at its next step; the step in flight runs to
    the end, holding the training lock. Taking that lock once (and releasing it
    at once) is the barrier that waits it out -- the next step then blocks in
    wait_if_paused() before it can take the lock again.

    Returns the note to print in the cell's output when it paused a running
    training, else None (already paused, or no training at all).
    """
    try:
        from weightslab.components.global_monitoring import (
            pause_controller, weightslab_rlock)
    except Exception:
        return None
    try:
        if pause_controller.is_paused():
            return None
        pause_controller.pause()
    except Exception as exc:
        logger.warning("notebook: could not pause training before the cell: %s", exc)
        return None
    note = PAUSED_FOR_CELL_NOTE
    try:
        if weightslab_rlock.acquire(timeout=timeout_s):
            weightslab_rlock.release()
        else:
            note += ("[WeightsLab] (the training step in progress had not finished "
                     f"after {timeout_s:.0f}s; it completes alongside this cell.)\n")
    except Exception:
        pass
    logger.info("notebook: training paused to run a cell")
    return note


def _install_kernel_hooks(shell) -> None:
    """Bracket every cell with the same write-guard + df-refresh the legacy
    kernel applies -- but as IPython events, which run ON the kernel's own
    execution thread (unlike the legacy path's executor thread)."""
    _WriteGuard.install()
    box = {"guard_cm": None}

    def _pre_execute():
        # This hook runs on the thread that executes the cell -- the one
        # _ThreadRoutedStream lets through to the notebook.
        _CELL_THREAD["ident"] = threading.get_ident()
        # Code reaching the embedded kernel some other way than the Studio's
        # RunNotebookCell (`jupyter console --existing`) pauses training too.
        # From the Studio this is a no-op: RunNotebookCell already paused it.
        note = pause_training_for_cell()
        if note:
            print(note, end="")
        try:
            shell.user_ns["df"] = get_df(_ACTIVE_BINDING["data_service"])
        except Exception:
            pass
        cm = _WriteGuard.enforce(_ACTIVE_BINDING["root_log_dir"])
        cm.__enter__()
        box["guard_cm"] = cm

    def _post_execute():
        _CELL_THREAD["ident"] = None
        cm = box.pop("guard_cm", None)
        if cm is not None:
            cm.__exit__(None, None, None)

    shell.events.register("pre_execute", _pre_execute)
    shell.events.register("post_execute", _post_execute)


def _capped(kind: str, payload):
    """Truncate a single output message so a runaway print can't buffer an
    unbounded string before it reaches the client (applied per-message now
    that output streams live, rather than once over the whole cell)."""
    if kind in ("stdout", "stderr", "result_text", "error_traceback") and len(payload) > _MAX_TEXT_CHARS:
        return payload[:_MAX_TEXT_CHARS]
    return payload


def _append_iopub_output(emit, msg: dict) -> None:
    """Translate one iopub message into `emit(kind, payload)` call(s), live --
    `emit` is called as each message arrives (e.g. a queue.put), not collected
    into a list, so RunNotebookCell can stream chunks to the client as the
    cell actually produces them."""
    msg_type = msg.get("msg_type") or msg.get("header", {}).get("msg_type")
    content = msg.get("content", {})
    if msg_type == "stream":
        name = content.get("name", "stdout")
        kind = name if name in ("stdout", "stderr") else "stdout"
        emit(kind, _capped(kind, content.get("text", "")))
    elif msg_type in ("execute_result", "display_data"):
        data = content.get("data", {})
        text = data.get("text/plain")
        png_b64 = data.get("image/png")
        # Always show text/plain for execute_result (the auto-printed last
        # expression). For display_data (explicit display(...) calls), only
        # fall back to text when there's no image -- otherwise a matplotlib
        # figure's plain-text repr ("<Figure size ...>") would show up as
        # noise alongside the PNG it's already rendered as.
        if text and (msg_type == "execute_result" or not png_b64):
            emit("result_text", _capped("result_text", text))
        if png_b64:
            import base64
            emit("image_png", base64.b64decode(png_b64))
    elif msg_type == "error":
        tb = "\n".join(content.get("traceback", []))
        emit("error_traceback", _capped("error_traceback", tb))


class EmbeddedKernelBridge:
    """Adapts the real, already-embedded Jupyter kernel to a streaming
    interface: ``run_streaming(code)`` is a generator yielding ``(kind,
    payload)`` tuples LIVE as the cell produces them (iopub messages arrive
    while ``execute_interactive`` is still running), ending with a
    ``("__done__", {"ok":..., "exec_count":...})`` marker. Not safe for
    concurrent calls (jupyter_client's ZMQ channels are single-writer/
    single-reader), so it serializes with its own lock rather than relying on
    NotebookService's kernel-construction lock.
    """

    def __init__(self, connection_file: Path, startup_timeout: float = 30.0,
                 exec_timeout: float | None = None):
        from jupyter_client import BlockingKernelClient
        self._lock = threading.Lock()
        self._busy = False
        # None (the default) preserves the product's actual contract: a cell
        # may legitimately run for a long time (e.g. training) and is meant to
        # be stopped via interrupt(), never by a hidden deadline. Only pass a
        # finite value where a dead/unresponsive kernel failing fast matters
        # more than that contract -- e.g. WEIGHTSLAB_NOTEBOOK_EXEC_TIMEOUT in
        # CI (see _get_kernel()): an unbounded wait here would otherwise hold
        # `self._lock` forever, wedging every later cell run against the same
        # shared kernel behind it.
        self._exec_timeout = exec_timeout
        self._client = BlockingKernelClient(connection_file=str(connection_file))
        self._client.load_connection_file()
        self._client.start_channels()
        self._client.wait_for_ready(timeout=startup_timeout)

    def run_streaming(self, code: str):
        q = queue.Queue()
        _DONE = object()

        def _work():
            try:
                with self._lock:
                    self._busy = True
                    try:
                        reply = self._client.execute_interactive(
                            code, allow_stdin=False, timeout=self._exec_timeout,
                            output_hook=lambda msg: _append_iopub_output(
                                lambda kind, payload: q.put((kind, payload)), msg),
                        )
                    finally:
                        self._busy = False
                content = reply.get("content", {})
                final = {
                    "ok": content.get("status") == "ok",
                    "exec_count": content.get("execution_count") or 0,
                }
            except Exception as exc:
                final = {"ok": False, "exec_count": 0, "error": str(exc)}
            q.put((_DONE, final))

        threading.Thread(target=_work, daemon=True, name="WL-Notebook-Cell-Run").start()
        while True:
            item = q.get()
            if item[0] is _DONE:
                final = item[1]
                break
            yield item
        if final.get("error"):
            yield ("error_traceback", final["error"])
        yield ("__done__", {"ok": final["ok"], "exec_count": final["exec_count"]})

    def interrupt(self) -> bool:
        """Best-effort: only fires while a cell is actually executing, so an
        idle kernel's own message-processing loop is never touched."""
        if not self._busy:
            return False
        tid = _EMBED_STATE.get("kernel_thread_id")
        if tid is None:
            return False
        return _async_raise(tid, KeyboardInterrupt)

    def close(self):
        try:
            self._client.stop_channels()
        except Exception:
            pass


class _LiveStream:
    """Write-only file-like object that forwards each write directly to
    ``emit(kind, text)`` instead of buffering into a StringIO -- lets stdout/
    stderr reach the gRPC client as the cell actually prints, rather than only
    after the whole cell finishes.

    Only writes from the kernel worker thread are forwarded. redirect_stdout()
    swaps ``sys.stdout`` for the whole process, and this kernel shares its
    process with the trainer -- so without the thread check a training loop's
    tqdm bar ends up in the output of whatever cell happens to be running.
    Other threads keep writing to ``console``, the stream that was in place
    before the redirect.
    """

    def __init__(self, kind: str, emit, console=None, owner=None):
        self._kind = kind
        self._emit = emit
        self._console = console
        self._owner = owner if owner is not None else threading.get_ident()

    def write(self, s):
        if not s:
            return 0
        if threading.get_ident() != self._owner:
            if self._console is not None:
                return self._console.write(s)
            return len(s)
        self._emit(self._kind, _capped(self._kind, s))
        return len(s)

    def flush(self):
        if self._console is not None:
            try:
                self._console.flush()
            except Exception:  # noqa: BLE001 -- a closed console must not break a cell
                pass

    def isatty(self):
        if threading.get_ident() != self._owner and self._console is not None:
            try:
                return bool(self._console.isatty())
            except Exception:  # noqa: BLE001
                return False
        return False


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------

class NotebookKernel:
    """A single shared Python namespace executed on one dedicated thread.

    Namespace is seeded from the ledger accessors so the notebook sees the live
    experiment objects. stdout/stderr stream live via ``run_streaming()`` as the
    cell prints; the last-expression repr, matplotlib figures, and any traceback
    are only known once the cell finishes and are yielded right before it.
    """

    def __init__(self, data_service, root_log_dir: Path):
        self._data_service = data_service
        self._root_log_dir = Path(root_log_dir).resolve()
        self._exec_count = 0
        self._ns = {}
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="WL-Notebook-Kernel"
        )
        self._busy = False
        self._current_thread_id = None
        _WriteGuard.install()
        self._plt = self._try_import_matplotlib()
        self._seed_namespace()

    def interrupt(self) -> bool:
        """Best-effort: only fires while a cell is actually executing, so we
        never inject an exception into the worker thread while it's idly
        blocked waiting for the next submitted cell (that thread is reused
        for every future cell -- an ill-timed interrupt there could corrupt
        ThreadPoolExecutor's own internal bookkeeping)."""
        if not self._busy or self._current_thread_id is None:
            return False
        return _async_raise(self._current_thread_id, KeyboardInterrupt)

    # -- setup -------------------------------------------------------------
    @staticmethod
    def _try_import_matplotlib():
        try:
            import matplotlib
            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt
            return plt
        except Exception as exc:
            logger.info("matplotlib unavailable in notebook kernel: %s", exc)
            return None

    @staticmethod
    def _unwrap(value):
        return _unwrap_proxy(value)

    def _get_df(self):
        """Fetch a fresh live view of the ledger dataframe."""
        return get_df(self._data_service)

    def _seed_namespace(self):
        ns = self._ns
        ns.clear()
        ns.update(build_notebook_namespace(self._data_service, self._root_log_dir, plt=self._plt))

    # -- execution ---------------------------------------------------------
    def run_streaming(self, code: str):
        """Generator: yields (kind, payload) tuples LIVE as the cell prints to
        stdout/stderr (the exec itself runs on the single kernel-worker thread;
        this generator drains a queue fed by that thread as it produces
        output), then result_text/image_png/error_traceback -- only knowable
        once the cell finishes -- and finally a
        ("__done__", {"ok":..., "exec_count":...}) marker.
        """
        q = queue.Queue()
        _DONE = object()

        def _emit(kind, payload):
            q.put((kind, payload))

        def _work():
            final = self._run_on_kernel_thread(code, _emit)
            q.put((_DONE, final))

        self._executor.submit(_work)
        while True:
            item = q.get()
            if item[0] is _DONE:
                final = item[1]
                break
            yield item

        if final["result_repr"] is not None:
            yield ("result_text", _capped("result_text", final["result_repr"]))
        for png in final["figures"]:
            yield ("image_png", png)
        if final["tb_text"]:
            yield ("error_traceback", _capped("error_traceback", final["tb_text"]))
        yield ("__done__", {"ok": final["ok"], "exec_count": final["exec_count"]})

    def _run_on_kernel_thread(self, code: str, emit):
        self._exec_count += 1
        ok = True
        tb_text = None
        self._current_thread_id = threading.get_ident()
        self._busy = True

        # Refresh the "df" convenience binding to the current view before each run
        # (users can still rebind it; get_df() always returns the freshest).
        try:
            self._ns["df"] = self._get_df()
        except Exception:
            pass

        if self._plt is not None:
            try:
                self._plt.close("all")
            except Exception:
                pass

        # Captured before the redirect so _LiveStream can hand other
        # threads' writes (the trainer's, typically) back to the console
        # instead of publishing them into this cell's output.
        console_stdout, console_stderr = sys.stdout, sys.stderr
        owner = threading.get_ident()

        try:
            with _WriteGuard.enforce(self._root_log_dir):
                with contextlib.redirect_stdout(
                        _LiveStream("stdout", emit, console_stdout, owner)), \
                     contextlib.redirect_stderr(
                        _LiveStream("stderr", emit, console_stderr, owner)):
                    result_repr = self._exec_with_last_expr(code)
        except BaseException:  # noqa: BLE001 -- surface any user error (incl. an
            # interrupt() -injected KeyboardInterrupt) as a cell error, not a crash.
            ok = False
            tb_text = traceback.format_exc()
            result_repr = None
        finally:
            self._busy = False

        return {
            "ok": ok,
            "exec_count": self._exec_count,
            "result_repr": result_repr,
            "tb_text": tb_text,
            "figures": self._collect_figures(),
        }

    def _exec_with_last_expr(self, code: str):
        """Exec ``code`` in the shared namespace; if the last statement is a bare
        expression, evaluate it and return its repr (Jupyter-style)."""
        try:
            parsed = ast.parse(code, mode="exec")
        except SyntaxError:
            # Let exec raise the SyntaxError with a proper traceback.
            exec(compile(code, "<notebook-cell>", "exec"), self._ns)
            return None

        last_expr = None
        if parsed.body and isinstance(parsed.body[-1], ast.Expr):
            last_expr = ast.Expression(parsed.body.pop().value)

        if parsed.body:
            exec(compile(parsed, "<notebook-cell>", "exec"), self._ns)
        if last_expr is not None:
            value = eval(compile(last_expr, "<notebook-cell>", "eval"), self._ns)
            if value is not None:
                try:
                    return repr(value)
                except Exception:
                    return f"<unrepr-able {type(value).__name__}>"
        return None

    def _collect_figures(self):
        pngs = []
        if self._plt is None:
            return pngs
        try:
            for num in self._plt.get_fignums():
                fig = self._plt.figure(num)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight")
                pngs.append(buf.getvalue())
            self._plt.close("all")
        except Exception as exc:
            logger.debug("figure capture failed: %s", exc)
        return pngs


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

# The default notebook's second cell: the model's layers, which one the live
# projection reads, and how to point it at another. Inert until LAYER is set:
# re-projecting reads a whole split, which no "run all" should start by itself.
_PROJECTION_LAYER_CELL = '''\
# Projection: which layer the parametric UMAP reads, and how to change it.
# `model` is the live model's ledger handle; resolve_module finds the real
# nn.Module behind it, whose named_modules() are the layers to choose from.
from weightslab.backend import ledgers

net = wl.projection.resolve_module(model) if model is not None else None
live = wl.projection.get_tracker()
current = getattr(live, "layer_name", None)
if live is not None:
    print(f"The projection reads {current} ({getattr(live, 'layer_detail', '')})"
          f" -> '{live.signal_prefix}'\\n")
else:
    print("No live projection in this run (projection=False, or no model yet).\\n")

# a) Every layer, by index and name.
layers = [(n, m) for n, m in net.named_modules() if n] if net is not None else []
for i, (name, module) in enumerate(layers):
    own = sum(p.numel() for p in module.parameters(recurse=False))
    mark = "   <- projection" if name == current else ""
    print(f"{i:4d}  {name:<40} {type(module).__name__:<18} {own:>12,} params{mark}")

# b) Re-project from another layer: set LAYER to a name above, or to its
#    index, and run this cell again. It reads that layer's features over the
#    whole split and fits the UMAP encoder on them. Written to the live
#    prefix, training then carries on from this fit (on a large dataset, pass
#    max_samples= to fit on fewer samples first).
LAYER = None            # e.g. "fc1", or 12
loaders = ledgers.list_dataloaders()
SPLIT = "train_loader" if "train_loader" in loaders else (loaders[0] if loaders else None)

if LAYER is not None:
    name = layers[LAYER][0] if isinstance(LAYER, int) else LAYER
    result = wl.project_dataset(
        model, ledgers.get_dataloader(SPLIT), layer=name,
        prefix=live.signal_prefix if live is not None else "umap",
        # prefix="umap_" + name.replace(".", "_"),  # or keep both, to compare in the board's picker
    )
    print(f"{result['samples']:,} {SPLIT} samples re-projected from {name} -> {result['columns']}")
    # For this run. To start from that layer next time, give it to the script:
    #   wl.watch_or_edit(model, flag="model", projection={"layer": name})
'''


class NotebookService:
    """gRPC facade for notebook cell execution, persistence, and code generation."""

    def __init__(self, data_service, root_log_dir: str = None):
        self._data_service = data_service
        self._root_log_dir = self._resolve_root_log_dir(root_log_dir)
        self._kernel = None
        self._kernel_lock = threading.Lock()
        # Base name (file stem, no .ipynb) of the notebook currently in use this
        # session. None until the first Get/Save resolves it.
        self._active_name = None
        # In-flight and recently-finished GenerateNotebookCode calls, keyed by
        # the hash of (prompt, context_code). See GenerateNotebookCode.
        self._gen_lock = threading.Lock()
        self._generations = {}
        # Eager: start (or rebind) the embedded kernel as soon as we know
        # data_service/root_log_dir, so external tools (`jupyter console
        # --existing <file>`) and the studio panel can both attach without
        # waiting on a lazy first-cell trigger.
        ensure_embedded_kernel(self._data_service, self._root_log_dir)

    # -- helpers -----------------------------------------------------------
    def _resolve_root_log_dir(self, root_log_dir) -> Path:
        candidates = [root_log_dir]
        try:
            cm = ledgers.get_checkpoint_manager()
            if ledgers.Proxy.is_proxy(cm):
                cm = cm.get()
            if cm is not None:
                candidates.append(getattr(cm, "root_log_dir", None))
        except Exception:
            pass
        candidates.append(getattr(self._data_service, "_root_log_dir", None))
        candidates.append(os.environ.get("WEIGHTSLAB_ROOT_LOG_DIR"))
        for c in candidates:
            if c:
                return Path(c).resolve()
        return Path("./logs").resolve()

    @staticmethod
    def _sanitize_stem(name: str) -> str:
        """Reduce a user-supplied notebook name to a safe file stem (no .ipynb)."""
        stem = (name or "").strip()
        if stem.lower().endswith(".ipynb"):
            stem = stem[:-len(".ipynb")]
        stem = os.path.basename(stem)                     # drop any path components
        stem = re.sub(r"[^A-Za-z0-9._ -]", "_", stem).strip()
        return stem or Path(NOTEBOOK_FILENAME).stem       # fall back to "notebook"

    def _path_for(self, stem: str) -> Path:
        return self._root_log_dir / f"{stem}.ipynb"

    def _active_path(self) -> Path:
        """The current notebook file: the one used this session, else the most
        recently modified *.ipynb under root_log_dir, else the default."""
        if self._active_name:
            return self._path_for(self._active_name)
        try:
            existing = sorted(self._root_log_dir.glob("*.ipynb"),
                              key=lambda p: p.stat().st_mtime, reverse=True)
            if existing:
                self._active_name = existing[0].stem
                return existing[0]
        except Exception:
            pass
        self._active_name = Path(NOTEBOOK_FILENAME).stem
        return self._path_for(self._active_name)

    def _unique_path(self, stem: str, keep: Path = None) -> Path:
        """A non-colliding path for ``stem``.ipynb; indexes ``-1, -2, …`` when the
        name is already taken by a *different* file. ``keep`` (the current file)
        never counts as a collision, so renaming to the same name is a no-op."""
        candidate = self._path_for(stem)
        if not candidate.exists() or (keep is not None and candidate == keep):
            return candidate
        i = 1
        while True:
            candidate = self._path_for(f"{stem}-{i}")
            if not candidate.exists() or (keep is not None and candidate == keep):
                return candidate
            i += 1

    def _get_kernel(self):
        with self._kernel_lock:
            if self._kernel is not None:
                return self._kernel
            connection_file = get_embedded_kernel_connection_file()
            if connection_file is not None:
                try:
                    self._kernel = EmbeddedKernelBridge(
                        connection_file, exec_timeout=_embedded_exec_timeout())
                    logger.info(
                        "NotebookService: attached to embedded Jupyter kernel (%s)",
                        connection_file)
                    return self._kernel
                except Exception as exc:
                    logger.warning(
                        "Embedded kernel connect failed (%s); falling back to "
                        "built-in executor", exc)
            self._kernel = NotebookKernel(self._data_service, self._root_log_dir)
            return self._kernel

    @property
    def _agent(self):
        return getattr(self._data_service, "_agent", None)

    def _audit(self, action_type, status, details=None, error=None):
        al = getattr(self._data_service, "audit_logger", None)
        if al is None:
            return
        try:
            al.log_event(action_type=action_type, status=status, details=details or {}, error=error)
        except Exception:
            pass

    @staticmethod
    def _default_notebook() -> dict:
        """A minimal nbformat v4 notebook shown on first open: two worked
        examples -- df + logger + checkpoint hash, then the model's layers and
        which one the projection reads (see _PROJECTION_LAYER_CELL) -- and one
        blank cell whose placeholder text (rendered client-side, see the
        studio's CodeMirror setup) demonstrates the "> ..." agent convention."""
        def code(src):
            return {"cell_type": "code", "metadata": {}, "source": src,
                    "execution_count": None, "outputs": []}

        cells = [
            code(
                "# WeightsLab notebook: df / logger / cm are the live ledger objects\n"
                "# for this experiment -- no re-loading or re-importing needed.\n"
                "import matplotlib.pyplot as plt\n"
                "\n"
                "fig, axes = plt.subplots(1, 2, figsize=(10, 4))\n"
                "\n"
                "# a) Dataframe view: how samples are distributed across the "
                "train/val/test split.\n"
                "# `origin` is normally an index level here, not a column -- read it via\n"
                "# get_level_values (df['origin'] would raise KeyError).\n"
                "origin_series = None\n"
                "if df is not None and len(df):\n"
                "    if \"origin\" in df.columns:\n"
                "        origin_series = df[\"origin\"]\n"
                "    elif \"origin\" in (df.index.names or []):\n"
                "        origin_series = df.index.get_level_values(\"origin\")\n"
                "if origin_series is not None:\n"
                "    origin_series.value_counts().plot(kind=\"bar\", ax=axes[0], color=\"#4c8bf5\")\n"
                "else:\n"
                "    axes[0].text(0.5, 0.5, \"df has no samples yet\", ha=\"center\", va=\"center\")\n"
                "axes[0].set_title(\"Samples per split (df)\")\n"
                "axes[0].set_xlabel(\"origin\")\n"
                "axes[0].set_ylabel(\"count\")\n"
                "\n"
                "# b) Logger view: distribution of a logged signal's recent values\n"
                "# (e.g. training loss) -- signal names are discovered, never hardcoded,\n"
                "# since they depend on how this experiment's training script logs them.\n"
                "signal_names = logger.get_graph_names() if logger is not None else []\n"
                "loss_like = [n for n in signal_names if \"loss\" in n.lower()]\n"
                "target_signal = loss_like[0] if loss_like else (signal_names[0] if signal_names else None)\n"
                "if target_signal:\n"
                "    history = logger.get_current_signaL_history(target_signal)\n"
                "    values = [p[\"metric_value\"] for p in history[-100:]]\n"
                "    axes[1].hist(values, bins=20, color=\"#e06c75\")\n"
                "    axes[1].set_title(f\"'{target_signal}' distribution (last {len(values)} steps)\")\n"
                "else:\n"
                "    axes[1].text(0.5, 0.5, \"no logged signals yet\", ha=\"center\", va=\"center\")\n"
                "    axes[1].set_title(\"Logger signal distribution\")\n"
                "\n"
                "plt.tight_layout()\n"
                "\n"
                "# Bonus: the current experiment/checkpoint hash, straight from the\n"
                "# checkpoint manager (also a live ledger call, like df and logger above).\n"
                "print(\"Current experiment hash:\", cm.get_current_experiment_hash() if cm is not None else None)"
            ),
            code(_PROJECTION_LAYER_CELL),
            code(""),
        ]
        return {
            "cells": cells,
            "metadata": {"kernelspec": {"name": "weightslab", "display_name": "WeightsLab (shared)"}},
            "nbformat": 4,
            "nbformat_minor": 5,
        }

    # -- gRPC methods ------------------------------------------------------
    @safe_grpc(lambda msg: pb2.InterruptNotebookCellResponse(ok=False, error=msg))
    def InterruptNotebookCell(self, request, context):
        # Deliberately reads self._kernel directly, NOT _get_kernel() -- that
        # would lazily construct a fresh kernel just to report nothing is
        # running on it.
        kernel = self._kernel
        if kernel is None or not kernel.interrupt():
            return pb2.InterruptNotebookCellResponse(ok=False, error="No cell is currently running.")
        self._audit("notebook_interrupt", "success", {})
        return pb2.InterruptNotebookCellResponse(ok=True, error="")

    def RunNotebookCell(self, request, context):
        """Server-streaming: execute one cell, yielding each output chunk LIVE
        as the kernel produces it (not buffered until the cell finishes)."""
        cell_id = request.cell_id or ""
        code = request.code or ""
        started = time.perf_counter()
        exec_count = 0
        ok = True
        # Before the kernel starts: the cell must see one state of the run, not
        # a model the training loop keeps stepping underneath it.
        note = pause_training_for_cell()
        if note:
            self._audit("notebook_pause_training", "success", {"cell_id": cell_id})
            yield pb2.NotebookCellChunk(cell_id=cell_id, stdout=note)
        try:
            kernel = self._get_kernel()
            for kind, payload in kernel.run_streaming(code):
                if kind == "__done__":
                    exec_count = payload["exec_count"]
                    ok = payload["ok"]
                    break
                if kind == "image_png":
                    yield pb2.NotebookCellChunk(cell_id=cell_id, image_png=payload)
                else:
                    yield pb2.NotebookCellChunk(cell_id=cell_id, **{kind: payload})
        except Exception as exc:  # kernel-level failure (not a user error)
            logger.error("RunNotebookCell kernel failure: %s", exc, exc_info=True)
            self._audit("notebook_run", "error", {"cell_id": cell_id}, error=str(exc))
            yield pb2.NotebookCellChunk(cell_id=cell_id, error_traceback=str(exc))
            yield pb2.NotebookCellChunk(
                cell_id=cell_id, done=pb2.NotebookCellDone(exec_count=0, ok=False))
            return

        yield pb2.NotebookCellChunk(
            cell_id=cell_id,
            done=pb2.NotebookCellDone(exec_count=exec_count, ok=ok),
        )
        self._audit(
            "notebook_run",
            "success" if ok else "error",
            {"cell_id": cell_id, "code": code[:2000],
             "elapsed_s": round(time.perf_counter() - started, 3)},
        )

    @safe_grpc(lambda msg: pb2.NotebookResponse(ipynb_json="", existed=False, path="", name=""))
    def GetNotebook(self, request, context):
        path = self._active_path()
        if path.exists():
            text = path.read_text(encoding="utf-8")
            return pb2.NotebookResponse(ipynb_json=text, existed=True, path=str(path), name=path.stem)
        # Write the default template on first use (inside root_log_dir).
        default = json.dumps(self._default_notebook(), indent=1)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(default, encoding="utf-8")
        except Exception as exc:
            logger.warning("could not persist default notebook: %s", exc)
        return pb2.NotebookResponse(ipynb_json=default, existed=False, path=str(path), name=path.stem)

    @safe_grpc(lambda msg: pb2.SaveNotebookResponse(ok=False, path="", error=msg, name=""))
    def SaveNotebook(self, request, context):
        ipynb = request.ipynb_json or ""
        # Validate it is JSON before writing so we never persist a corrupt file.
        try:
            json.loads(ipynb)
        except Exception as exc:
            return pb2.SaveNotebookResponse(
                ok=False, path="", error=f"invalid notebook JSON: {exc}",
                name=(self._active_name or ""))

        current = self._active_path()
        requested = (getattr(request, "name", "") or "").strip()
        if requested:
            stem = self._sanitize_stem(requested)
            target = current if stem == current.stem else self._unique_path(stem, keep=current)
        else:
            target = current

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(ipynb, encoding="utf-8")
            # Rename semantics: when the name actually changed, drop the old file.
            if target != current and current.exists():
                try:
                    current.unlink()
                except Exception:
                    pass
            self._active_name = target.stem
        except Exception as exc:
            return pb2.SaveNotebookResponse(ok=False, path=str(target), error=str(exc), name=current.stem)
        self._audit("notebook_save", "success", {"path": str(target), "bytes": len(ipynb)})
        return pb2.SaveNotebookResponse(ok=True, path=str(target), error="", name=target.stem)

    @safe_grpc(lambda msg: pb2.GenerateNotebookCodeResponse(code="", explanation="", ok=False, error=msg))
    def GenerateNotebookCode(self, request, context):
        """Propose code for a ">" notebook cell.

        Deduplicated and cached by the hash of (prompt, context_code), which is
        what lets a generation survive a browser refresh. The call used to be a
        plain blocking invoke: refreshing the studio cancelled the grpc-web
        request, but gRPC never interrupts a running sync handler, so OpenCode
        finished the work, the audit log recorded a success, and the generated
        code was written to a stream nobody was reading -- unrecoverable, since
        OpenCodeChat creates a fresh session per call and agent.history keeps
        only breadcrumbs, never the code.

        Now the work runs on its own thread behind a Future, and the request
        key is what identifies it. The reloaded page replays the identical
        request, so it either attaches to the still-running generation or picks
        up its finished result immediately. Entries expire after
        _GEN_CACHE_TTL_S so a stale key can never shadow a genuine re-ask.
        """
        agent = self._agent
        if agent is None:
            return pb2.GenerateNotebookCodeResponse(
                code="", explanation="", ok=False, error="Agent backend is not running.")

        prompt = request.prompt or ""
        context_code = request.context_code or ""
        key = hashlib.sha256(
            f"{len(prompt)}:{prompt}{context_code}".encode("utf-8", "replace")).hexdigest()

        future, started = self._generation_future(agent, key, prompt, context_code)
        if started:
            logger.debug("GenerateNotebookCode: started generation %s", key[:8])
        else:
            logger.debug("GenerateNotebookCode: joined existing generation %s", key[:8])

        try:
            code, explanation = future.result(timeout=_GEN_WAIT_TIMEOUT_S)
        except FuturesTimeoutError:
            # The work is still running and stays cached -- the client can ask
            # again with the same key and pick it up rather than restarting it.
            return pb2.GenerateNotebookCodeResponse(
                code="", explanation="", ok=False,
                error="Still generating — this cell will pick up the result shortly.")
        except Exception as exc:
            logger.info("GenerateNotebookCode failed: %s", exc)
            return pb2.GenerateNotebookCodeResponse(
                code="", explanation="", ok=False, error=str(exc))

        # Audited once per generation, by the thread that produced it, not once
        # per client that collects it (see _run_generation).
        return pb2.GenerateNotebookCodeResponse(
            code=code, explanation=explanation, ok=True, error="")

    def _generation_future(self, agent, key, prompt, context_code):
        """Future for this request key, starting the work if nobody has yet.

        Returns ``(future, started_here)``. Expired entries are swept on the
        way through, which is enough: the cache only grows on real requests.
        """
        now = time.time()
        with self._gen_lock:
            for stale in [k for k, e in self._generations.items()
                          if now - e["at"] > _GEN_CACHE_TTL_S and e["future"].done()]:
                self._generations.pop(stale, None)

            entry = self._generations.get(key)
            if entry is not None:
                return entry["future"], False

            future = Future()
            self._generations[key] = {"future": future, "at": now}

        thread = threading.Thread(
            target=self._run_generation,
            args=(agent, key, prompt, context_code, future),
            name=f"wl-notebook-gen-{key[:8]}",
            daemon=True,
        )
        thread.start()
        return future, True

    def _run_generation(self, agent, key, prompt, context_code, future):
        """Run one generation to completion regardless of who is still waiting."""
        try:
            code, explanation = agent.generate_code(prompt, context_code)
        except Exception as exc:
            # Drop the entry so a retry actually retries instead of replaying
            # the same failure for the rest of the TTL.
            with self._gen_lock:
                self._generations.pop(key, None)
            future.set_exception(exc)
            return
        self._audit("notebook_generate_code", "success", {"prompt": prompt[:500]})
        future.set_result((code, explanation))
