"""A quiet Ctrl+C for a serving training script.

Three things used to print on Ctrl+C once ``wl.serve()`` was running, on top of
the script's own ``KeyboardInterrupt`` traceback:

1. ``forrtl: error (200): program aborting due to control-C event`` (Windows).
   The Intel Fortran runtime, loaded with MKL builds of numpy/scipy/torch,
   installs its own console Ctrl+C handler, which aborts the process before
   Python's ``atexit`` hooks get to run. ``FOR_DISABLE_CONSOLE_CTRL_HANDLER``
   stops it from installing one -- but only if set before that DLL loads, and a
   script usually imports torch before weightslab. So
   :func:`install_console_interrupt_handler` also registers a handler of its
   own: Windows calls the most recently registered handler first, and this one
   raises Python's SIGINT itself (the ``KeyboardInterrupt`` the user expects)
   and stops the event there, so the Fortran handler never sees it.
2. ``RuntimeError: cannot schedule new futures after shutdown`` from gRPC's
   ``_serve`` thread -- see :func:`stop_grpc_server_before_executors`.
3. A second ``KeyboardInterrupt`` inside IPython's ``atexit_operations`` (the
   embedded notebook kernel) -- guarded in ``notebook_service``.

Nothing here may raise: interrupt handling is best effort.
"""

from __future__ import annotations

import atexit
import logging
import os
import signal
import threading

logger = logging.getLogger(__name__)

_FORTRAN_ENV = "FOR_DISABLE_CONSOLE_CTRL_HANDLER"

# The ctypes callback must stay referenced for as long as it is registered.
_CONSOLE_HANDLER = None


def disable_fortran_ctrl_c_abort() -> None:
    """Ask the Intel Fortran runtime not to install its Ctrl+C handler.

    Effective only when called before that runtime loads; a value the user set
    is kept.
    """
    os.environ.setdefault(_FORTRAN_ENV, "1")


def install_console_interrupt_handler() -> bool:
    """On Windows, deliver Ctrl+C / Ctrl+Break as Python's SIGINT, and only that.

    Returns whether a handler was installed. A no-op elsewhere, off the main
    thread, or when the script replaced Python's default SIGINT handler with
    "ignore" (its choice is respected).
    """
    global _CONSOLE_HANDLER
    if os.name != "nt" or _CONSOLE_HANDLER is not None:
        return False
    if threading.current_thread() is not threading.main_thread():
        return False
    try:
        if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
            return False
        import ctypes
        from ctypes import wintypes

        ctrl_c_event, ctrl_break_event = 0, 1
        handler_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

        def _on_console_event(event: int) -> bool:
            if event not in (ctrl_c_event, ctrl_break_event):
                return False  # close / logoff / shutdown: leave to the others
            try:
                # Runs Python's own C-level SIGINT handler, as a real Ctrl+C
                # would: KeyboardInterrupt in the main thread, sleeps woken up.
                signal.raise_signal(signal.SIGINT)
            except Exception:  # noqa: BLE001
                return False
            return True  # handled: later handlers (the Fortran abort) are skipped

        callback = handler_type(_on_console_event)
        if not ctypes.windll.kernel32.SetConsoleCtrlHandler(callback, True):
            return False
        _CONSOLE_HANDLER = callback
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not install the console Ctrl+C handler: %s", exc)
        return False


def stop_grpc_server_before_executors(server) -> None:
    """Stop *server* at interpreter exit, before thread pools are shut down.

    At exit, ``concurrent.futures`` shuts every ThreadPoolExecutor down (a
    ``threading._register_atexit`` hook, run when the main thread finishes and
    BEFORE ordinary ``atexit`` handlers). gRPC's ``_serve`` thread keeps
    accepting calls -- the Studio polls every second -- and submitting one to
    the shut pool raises ``cannot schedule new futures after shutdown``.
    ``threading`` runs its exit hooks last-registered first, so a hook
    registered here, after the executors module registered its own at import,
    stops the server first.
    """
    def _stop() -> None:
        try:
            server.stop(grace=0).wait(timeout=1.0)
        except BaseException:  # noqa: BLE001 -- exiting; never raise here
            pass

    try:
        threading._register_atexit(_stop)  # type: ignore[attr-defined]
    except (AttributeError, RuntimeError):
        # No private hook in this Python, or shutdown already under way.
        atexit.register(_stop)
