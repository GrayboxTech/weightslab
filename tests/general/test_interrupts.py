"""A quiet Ctrl+C: weightslab/utils/interrupts.py and the kernel's atexit guard."""

import atexit
import os
import threading
import unittest
from unittest import mock

from weightslab.utils import interrupts


class TestStopGrpcServerBeforeExecutors(unittest.TestCase):
    def test_registers_a_threading_exit_hook_that_stops_the_server(self):
        server = mock.Mock()
        hooks = []
        with mock.patch.object(threading, "_register_atexit", side_effect=hooks.append, create=True):
            interrupts.stop_grpc_server_before_executors(server)
        self.assertEqual(len(hooks), 1)
        hooks[0]()
        server.stop.assert_called_once_with(grace=0)

    def test_falls_back_to_atexit_once_shutdown_has_begun(self):
        server = mock.Mock()
        with mock.patch.object(threading, "_register_atexit", side_effect=RuntimeError, create=True), \
                mock.patch.object(atexit, "register") as register:
            interrupts.stop_grpc_server_before_executors(server)
        register.assert_called_once()

    def test_the_hook_never_raises(self):
        server = mock.Mock()
        server.stop.side_effect = KeyboardInterrupt
        hooks = []
        with mock.patch.object(threading, "_register_atexit", side_effect=hooks.append, create=True):
            interrupts.stop_grpc_server_before_executors(server)
        hooks[0]()  # swallowed: exiting


class TestConsoleInterruptHandler(unittest.TestCase):
    def test_a_no_op_off_windows(self):
        with mock.patch.object(interrupts.os, "name", "posix"):
            self.assertFalse(interrupts.install_console_interrupt_handler())

    def test_a_no_op_off_the_main_thread(self):
        result = []
        with mock.patch.object(interrupts.os, "name", "nt"), \
                mock.patch.object(interrupts, "_CONSOLE_HANDLER", None):
            t = threading.Thread(target=lambda: result.append(interrupts.install_console_interrupt_handler()))
            t.start()
            t.join()
        self.assertEqual(result, [False])


class TestFortranEnv(unittest.TestCase):
    def test_importing_weightslab_disables_the_fortran_ctrl_c_abort(self):
        import weightslab  # noqa: F401 -- the import sets it
        self.assertIn("FOR_DISABLE_CONSOLE_CTRL_HANDLER", os.environ)

    def test_a_value_the_user_set_is_kept(self):
        with mock.patch.dict(os.environ, {"FOR_DISABLE_CONSOLE_CTRL_HANDLER": "0"}):
            interrupts.disable_fortran_ctrl_c_abort()
            self.assertEqual(os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"], "0")


class TestShellAtexitGuard(unittest.TestCase):
    def test_an_interrupt_in_ipython_atexit_is_swallowed(self):
        from weightslab.trainer.services import notebook_service

        calls = []

        class Shell:
            def atexit_operations(self):
                calls.append(1)
                raise KeyboardInterrupt

        app = mock.Mock()
        app.shell = Shell()
        registered = []
        with mock.patch.object(atexit, "unregister") as unregister, \
                mock.patch.object(atexit, "register", side_effect=registered.append):
            notebook_service._guard_shell_atexit(app)
        unregister.assert_called_once_with(app.shell.atexit_operations)
        self.assertEqual(len(registered), 1)
        registered[0]()  # no KeyboardInterrupt escapes
        self.assertEqual(calls, [1])


if __name__ == "__main__":
    unittest.main()
