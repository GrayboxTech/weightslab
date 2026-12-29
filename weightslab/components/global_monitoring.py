import os
import contextvars
import threading
import time
import logging
import traceback

from typing import Any, Optional
from enum import Enum
from threading import Event

from weightslab.backend.ledgers import get_hyperparams, set_hyperparam, resolve_hp_name, get_checkpoint_manager, register_checkpoint_manager, get_dataframe, get_model, get_dataloader, list_models, list_dataloaders, list_hyperparams, Proxy
from weightslab.components.tracking import TrackingMode
from weightslab.watchdog.lock_monitor import MonitoredRLock


# Module-level logger
logger = logging.getLogger(__name__)

# Global locks
# weightslab_rlock is a MonitoredRLock so the watchdog can detect when it is
# held too long and raise _WatchdogInterrupt in the holder thread, causing
# any finally/with block to release it cleanly.
weightslab_rlock = MonitoredRLock()

# Timeout for acquiring weightslab_rlock in gRPC handlers.
# Mirrors GRPC_WATCHDOG_STUCK_SECONDS so an RPC that cannot grab the lock fails
# cleanly before the watchdog would flag it as an infinite hang.
# TODO (GP): Now set to -1 (no timeout) to avoid interrupting long-running RPCs that are doing heavy work while holding the lock. We should eventually remove this timeout and rely solely on the watchdog to detect and handle stuck locks, to avoid unintended interruptions.
_GRPC_LOCK_TIMEOUT_S: float = float(os.getenv("GRPC_WATCHDOG_STUCK_SECONDS", "-1"))


def try_acquire_rlock(timeout_s: float = _GRPC_LOCK_TIMEOUT_S) -> bool:
    """Try to acquire weightslab_rlock with a watchdog-aligned timeout.

    Returns True if the lock was acquired (caller must release it).
    Returns False if timed out — caller should abort the RPC instead of hanging.
    """
    return weightslab_rlock.acquire(timeout=timeout_s)


# Context management for training vs testing
class Context(Enum):
    """Enum for current execution context (training or testing)."""
    TRAINING = "training"
    TESTING = "testing"
    UNKNOWN = "unknown"


# Thread-local context variable to track current context
_current_context: contextvars.ContextVar[Context] = contextvars.ContextVar(
    'weightslab_context', default=Context.UNKNOWN
)

# NEW: Track active dataset origin (e.g. 'train_loader')
_active_origin: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    'weightslab_origin', default=None
)

# Track whether evaluation is currently running (exempt from watchdog timeouts)
_in_evaluation: contextvars.ContextVar[bool] = contextvars.ContextVar(
    'weightslab_in_evaluation', default=False
)


def get_current_context() -> Context:
    """Get the current WeightsLab execution context (training or testing)."""
    return _current_context.get()


def set_current_context(context: Context) -> contextvars.Token[Context]:
    """Set the current WeightsLab execution context and return a token for restoration."""
    return _current_context.set(context)


def get_active_origin() -> Optional[str]:
    """Get the current active dataset origin name."""
    return _active_origin.get()


def set_active_origin(origin: Optional[str]) -> contextvars.Token[Optional[str]]:
    """Set the current active dataset origin name."""
    return _active_origin.set(origin)


def is_in_evaluation() -> bool:
    """Check if evaluation is currently running (exempt from watchdog timeouts)."""
    return _in_evaluation.get()


def set_in_evaluation(value: bool) -> contextvars.Token[bool]:
    """Set evaluation state and return a token for restoration."""
    return _in_evaluation.set(value)


def reset_in_evaluation(token: contextvars.Token[bool]) -> None:
    """Reset evaluation state using a token from set_in_evaluation()."""
    _in_evaluation.reset(token)


def _any_registered(list_names, get_handle) -> bool:
    """True when a ledger registry holds at least one *real* registration.

    Any ``get_*()`` read inserts an empty placeholder proxy, so a name showing up
    in ``list_models()`` / ``list_dataloaders()`` / ``list_hyperparams()`` is not
    by itself proof that the level was wrapped.
    """
    try:
        for name in list_names() or []:
            handle = get_handle(name)
            if Proxy.is_proxy(handle) and not handle.is_set():
                continue
            if handle is not None:
                return True
    except Exception:
        return False
    return False


class PauseController:
    """
        Shared between model (reader: wait) and control thread (writer: pause/resume).
    """
    def __init__(self):
        # Event is used for efficient waiting in the main thread during pause, and for signaling resume.
        self._event = Event()
        self._event.clear()

        # Get checkpoint manager instance
        self.checkpoint_manager = None

        # Get the proxy that wraps our dict
        self.hyperparams = get_hyperparams()

    def wait_if_paused(self, skip_pause: bool = False):
        # Called from main thread / model forward. Blocks if paused.
        # Use timeout to allow signal handlers (Ctrl+C, SIGTERM) to be processed.
        # Also wakes up early when an evaluation is pending/running so the
        # training loop and dataloaders can service evaluation mode.
        while not self._event.wait(timeout=0.5):
            # Timeout occurred – check for evaluation request before looping
            try:
                if skip_pause:
                    # An eval was requested while paused: unblock so the
                    # training loop can reach run_pending_evaluation().
                    return
            except Exception:
                pass

    def pause(self):
        self._event.clear()
        set_hyperparam(key_path='is_training', value=False)
        set_hyperparam(key_path='pause_at_step', value=0)
        logger.info('\nTraining paused.')

    def _resume(self):
        self._event.set()
        set_hyperparam(key_path='is_training', value=True)

    def hold(self, reason: str) -> None:
        """Keep training paused until release(): resume() is refused meanwhile
        (a repair in the failure analysis trains the live weights itself)."""
        self._hold_reason = str(reason or "busy")

    def release(self) -> None:
        self._hold_reason = ""

    def held_reason(self) -> str:
        return getattr(self, "_hold_reason", "")

    def resume(self, force: bool = False) -> bool:
        if self.held_reason():
            logger.warning(f'\nCannot resume training: {self.held_reason()}.')
            return False
        hash_by_module = None
        logger.info('\nAttempting to resume training...')

        # On resume, first dump any pending changes to checkpoint manager
        self._get_checkpoint_manager()
        if self.checkpoint_manager == None:
            self.create_manager_for_data_only()
        if self.checkpoint_manager != None:
            self.checkpoint_manager.update_experiment_hash(first_time=True)
            self.checkpoint_manager.save_pending_changes() # Write pending change to disk
            hash_by_module = self.checkpoint_manager.hash_by_module
        else:
            logger.warning('Cannot access checkpoint manager on resume.')
        logger.info(f'Hashes by module: {hash_by_module}')

        # Then resume execution
        if self.checkpoint_manager == None or self._is_hash_computed() or force:
            logger.info('Resuming training now...')
            dfm = get_dataframe()
            if getattr(dfm, 'store_held', False) is True:   # a run of another folder was loaded
                dfm.release_store(rewrite=True)
            self._resume()
            logger.info(f'Hashes by module on resume: {hash_by_module}')
            logger.info(f'\nTraining resumed as modules hashes have been computed: {hash_by_module}.')
            return True
        else:
            logger.warning(f'Cannot resume training: experiment hash not computed yet for every modules {hash_by_module}.')
            return False

    def is_paused(self):
        return not self._event.is_set()

    def _get_checkpoint_manager(self):
        # The manager the ledger holds NOW, never a cached one: clear_all() (a
        # new experiment in the same process, or simply the next test)
        # registers a fresh manager behind a fresh proxy, and the old reference
        # kept dumping this experiment's checkpoints into the previous one's
        # manifest -- where a reload by the current hash could not find them.
        self.checkpoint_manager = get_checkpoint_manager()

    def create_manager_for_data_only(self, existing_only: bool = False):
        """Give a run that wraps data only its checkpoint manager.

        Wrapping hyperparameters or a model creates it; with neither, nothing
        did, and the run had no hash: not listed, its tags and discards not
        saved per run, its curves lost at exit. It goes where the data's own
        state already is. Done on resume, when everything a script wraps is
        wrapped (its hyperparameters or model would bring their own directory).

        ``existing_only``: only when runs were already saved there, so a new
        session can list and load them before it resumes.
        """
        try:
            for name in list_dataloaders():
                loader = get_dataloader(name)
                root = getattr(getattr(loader, 'tracked_dataset', None), '_root_log_dir', None)
                if root is None or existing_only and not (root / "checkpoints" / "manifest.yaml").is_file():
                    continue
                from weightslab.components.checkpoint_manager import CheckpointManager
                # The session's tags and discards are the live ones: load nothing over them.
                register_checkpoint_manager(CheckpointManager(root_log_dir=str(root), load_model=False, load_data=False))
                self._get_checkpoint_manager()
                logger.info(f"Only data is wrapped: this run is saved under {root}")
                return
        except Exception as e:
            logger.warning(f"Could not create a checkpoint manager for this data-only run: {e}")

    def _is_hash_computed(self):
        self._get_checkpoint_manager()
        if self.checkpoint_manager == None:
            return False

        # Only levels the user actually registered can ever produce a hash. A
        # single-level integration (model-only, data-only, logger-only, ...)
        # leaves the others at "00000000" forever, so gating on all three would
        # make resume() impossible there and the first guarded step would block
        # for good. Wait on the registered components, ignore the absent ones.
        components = (
            (list_hyperparams, get_hyperparams, self.checkpoint_manager.get_hp_hash),
            (list_models, get_model, self.checkpoint_manager.get_model_hash),
            (list_dataloaders, get_dataloader, self.checkpoint_manager.get_data_hash),
        )

        for list_names, get_handle, get_hash in components:
            if not _any_registered(list_names, get_handle):
                continue
            if get_hash() == "00000000":
                return False

        return True


# Global pause controller instance
pause_controller = PauseController()


class GuardContext:
    """
    The actual context manager class that handles __enter__ and __exit__.
    It holds a reference to the outer WeightsLab instance.
    """
    def __init__(self, for_training: bool):
        self.for_training = for_training
        self.architecture_guard = weightslab_rlock
        self.model = None
        self._context_token = None
        # Guarded training steps done with no model wrapped: what stands in for
        # the model's age then (steps of signals, "train N steps").
        self.steps_without_model = 0

    def current_step_without_model(self) -> int:
        """The step a signal belongs to when no model is wrapped: the training
        step running now, else the last one done (as a model's age - 1 is)."""
        running = get_current_context() == Context.TRAINING
        return self.steps_without_model if running else max(self.steps_without_model - 1, 0)

    def _maybe_pause_at_step(self):
        # Explicit "pause at step N": flag the pause before the lock is taken so
        # wait_if_paused() blocks lock-free; pause() zeroes pause_at_step (fires once).
        if not self.for_training:
            return
        try:
            model = get_model()
            m_age = model.get_age() if model != None else self.steps_without_model
            if m_age <= 0:
                return
            hp = get_hyperparams(resolve_hp_name())
            if not hp or m_age != hp.get("pause_at_step", -1):
                return
            logger.info(f"Reached pause_at_step={m_age}; pausing training.")
            pause_controller.pause()
        except Exception:
            pass

    def __enter__(self, f: bool = False):
        """
        Executed upon entering the 'with' block. Sets the model to training mode.
        """
        self._maybe_pause_at_step()
        if not is_in_evaluation():
            if f:
                pause_controller.resume(force=f)
            pause_controller.wait_if_paused()
        self.architecture_guard.__enter__()

        # Set the current context for this execution
        context = Context.TRAINING if self.for_training else Context.TESTING
        self._context_token = set_current_context(context)

        # Update model — always resolve from the current ledger so stale references
        # from previous calls never bleed through. get_model() returns a Proxy(None)
        # placeholder when nothing is registered; treat that as "no model".
        _model = get_model()
        try:
            _target = object.__getattribute__(_model, '_obj')
            self.model = _model if _target is not None else None
        except AttributeError:
            # _model is a plain (non-Proxy) object; use it directly
            self.model = _model

        # The exact logic requested by the user:
        if self.model is not None:
            # Save current mode to restore on exit
            self._prev_training_mode = getattr(self.model, 'training', True)

            # Check for Audit Mode override
            is_audit = False
            try:
                hp_name = resolve_hp_name()
                hp = get_hyperparams(hp_name)
                if hp and (bool(hp.get('auditorMode')) or bool(hp.get('auditor_mode'))):
                    is_audit = True
            except Exception:
                pass

            if self.for_training and not is_audit:
                self.model.set_tracking_mode(TrackingMode.TRAIN)
                self.model.train()
            elif self.for_training and is_audit:
                # In audit mode: keep TRAIN tracking so current_step increments
                # and the signal logger can flush its buffer on each step change.
                # Weight updates are already blocked by OptimizerInterface.step().
                # We also set the model to eval() mode to freeze BN stats and Dropout.
                self.model.set_tracking_mode(TrackingMode.TRAIN)
                self.model.eval()

                # Throttle logging
                if not hasattr(self, '_last_audit_msg'):
                    self._last_audit_msg = 0
                if time.time() - self._last_audit_msg > 10.0:
                    logger.info("[WeightsLab] Audit Mode active: Model set to eval() (BN stats frozen).")
                    self._last_audit_msg = time.time()
            else:
                self.model.set_tracking_mode(TrackingMode.EVAL)
                self.model.eval()

    def __exit__(self, exc_type: Any, exc_value: Any, traceback_: Any, f: bool = False) -> bool:
        """
        Executed upon exiting the 'with' block (after user code runs).
        Reverts the model state.
        """

        if f:
            pause_controller.pause()

        # One training step just finished and the gradients are still there: let the
        # model level log its own signals. Without this a model-only integration
        # (no wrapped loss/metric) would never write anything to the logger.
        if self.for_training and self.model is not None and exc_type is None:
            try:
                log_signals = getattr(self.model, 'log_model_signals', None)
                if callable(log_signals):
                    log_signals()
            except Exception as e:
                logger.debug(f"Model-level signal logging failed: {e}")

        if self.for_training and self.model is None and exc_type is None:
            self.steps_without_model += 1

        # Revert the model state
        if self.model is not None and hasattr(self, '_prev_training_mode'):
            self.model.train(self._prev_training_mode)

        # Reset contxt to unknown
        if self._context_token is not None:
            _current_context.reset(self._context_token)
            self._context_token = None

        if exc_type is RuntimeError:
            logger.debug(f"Suppressing exception: {exc_value} in GuardContext.__exit__:")
            traceback.print_exc() if os.getenv("WEIGHTSLAB_LOG_LEVEL", "0") == "1" else None
            self.architecture_guard.__exit__(exc_type, exc_value, traceback_)
            return True # suppress the exception

        self.architecture_guard.__exit__(exc_type, exc_value, traceback_)

        return False


# Define Global Object here
guard_training_context = GuardContext(for_training=True)
guard_testing_context = GuardContext(for_training=False)


# Background sync: keep ledger hyperparam `is_training` and pause_controller in sync.
# Behavior:
# - If ledger `is_training` == True and controller is paused -> resume controller.
# - If ledger `is_training` == False and controller is running -> pause controller.
# - If controller is paused/resumed externally, update ledger `is_training` to match.

_enable_pause_sync_thread = os.environ.get('WL_ENABLE_HP_SYNC', True)
_pause_sync_thread_started = bool(_enable_pause_sync_thread) and _enable_pause_sync_thread != '0'
checkpoint_manager = get_checkpoint_manager()

def _pause_hp_sync_loop(poll_interval: float = 3):
    firstresume = True
    while True:
        try:
            name = resolve_hp_name()
            if name is None:
                time.sleep(poll_interval)
                continue

            # lazy-resolve hyperparams proxy
            try:
                hp = get_hyperparams(name)
            except Exception:
                time.sleep(poll_interval)
                continue

            # hp logger issue
            if hp == None:
                logger.warning(f"Hyperparams proxy is None for name {name}. Check if the ledger is properly initialized and the hyperparams are set up. Retrying in {poll_interval} seconds...")

            # Check if hp is dict-like (has required methods) rather than isinstance
            if not hasattr(hp, '__getitem__') or not hasattr(hp, '__setitem__'):
                time.sleep(poll_interval)
                continue

            # Training status from ledger
            try:
                # Use .get() if available (dict or Proxy with dict), otherwise use []
                hp_is_training = hp.get('is_training') if hasattr(hp, 'get') else hp['is_training']
            except (KeyError, TypeError, AttributeError):
                time.sleep(poll_interval)
                continue
            if hp_is_training is not None:
                controller_paused = pause_controller.is_paused()

                # TODO (GP): The logic here is a bit tricky because we want to avoid race conditions where both the controller and the ledger are trying to update each other at the same time. The current approach is:
                # - The controller is the source of truth for the paused state, since it's what actually blocks the training loop. The ledger's `is_training` is a reflection of that state for visibility in the UI and for external control.
                # - On each loop, we check the ledger's `is_training` against the controller's state. If they are out of sync, we update the controller to match the ledger. This allows external changes to the ledger to take effect.
                # - After potentially updating the controller, we check if the controller is paused and if this is not the first resume (to avoid overwriting the ledger state on startup). If the controller is paused but the ledger does
                # not reflect that, we update the ledger to match the controller. This ensures that if the controller is paused externally (e.g. via pause_controller.pause()), the ledger state is updated accordingly.

                # # Drive controller from ledger when ledger explicitly sets the flag
                # controller_running = not controller_paused
                # if isinstance(hp_is_training, bool):
                # if controller_paused and hp_is_training:
                # resumed = pause_controller.resume()
                # firstresume = False if resumed else True
                # elif controller_running and not hp_is_training:
                # pause_controller.pause()

                # Re-evaluate controller state after potential changes
                controller_paused = pause_controller.is_paused()

                # Propagate controller state back to ledger if it differs
                if controller_paused and not firstresume:
                    try:
                        set_hyperparam(key_path='is_training', value=False)
                    except Exception:
                        set_hyperparam(key_path='is_training', value=False)

        except Exception as e:
            # swallow to keep thread alive
            logger.debug(f"Exception in pause-hp sync loop: {e}")
            pass

        time.sleep(poll_interval)

def start_hp_sync_thread_event():
    t = threading.Thread(target=_pause_hp_sync_loop, name='WL-HP_Sync_Loop', daemon=True)
    t.start()

# Start sync thread once at module import
if _pause_sync_thread_started:
    _pause_sync_thread_started = False # already activated
    start_hp_sync_thread_event()
