import logging
import os
import torch as th
import weightslab as wl

from torch.fx.passes.shape_prop import ShapeProp
from torch.fx import symbolic_trace

from weightslab.components.checkpoint_manager import CheckpointManager
from weightslab.components.tracking import TrackingMode
from weightslab.models.model_with_ops import NetworkWithOps
from weightslab.modules.neuron_ops import NeuronWiseOperations

from weightslab.utils.plot_graph import plot_fx_graph_with_details
from weightslab.models.monkey_patcher import monkey_patch_modules
from weightslab.utils.computational_graph import \
    generate_graph_dependencies_from_torchfx, \
    generate_layer_dependencies_from_onnx, \
    generate_index_maps
from weightslab.components.global_monitoring import guard_training_context, guard_testing_context
from weightslab.backend.ledgers import get_hyperparams, get_optimizer, get_optimizers, register_model
from weightslab.backend import ledgers
from weightslab.utils.tools import restore_rng_state
from weightslab.utils.neuron_graph import NeuronEditor


# Global logger
logger = logging.getLogger(__name__)


def _to_device(example, device):
    if isinstance(example, th.Tensor):
        return example.to(device)
    if isinstance(example, dict):
        return {k: _to_device(v, device) for k, v in example.items()}
    if isinstance(example, (list, tuple)):
        return type(example)(_to_device(v, device) for v in example)
    return example


def _first_input_tensor(example):
    if isinstance(example, th.Tensor):
        return example
    if isinstance(example, dict):
        values = example.values()
    elif isinstance(example, (list, tuple)):
        values = example
    else:
        return None
    for value in values:
        found = _first_input_tensor(value)
        if found is not None:
            return found
    return None


def _hf_dummy_inputs(model):
    """A Hugging Face ``PreTrainedModel``'s own example (``dummy_inputs``: a
    dict of keyword arguments), or None for any other model."""
    if not hasattr(model, "config") or not hasattr(type(model), "dummy_inputs"):
        return None
    try:
        dummy = model.dummy_inputs
    except Exception:
        return None
    if isinstance(dummy, dict) and dummy and all(isinstance(v, th.Tensor) for v in dummy.values()):
        return dict(dummy)
    return None


def _example_input(model, device):
    """An input the model accepts, from ``model.input_shape``: token ids for
    models that read them (``vocab_size`` / an integer ``input_dtype``)."""
    shape = tuple(model.input_shape)
    dtype = getattr(model, "input_dtype", None)
    vocab = getattr(model, "vocab_size", None)
    if (isinstance(dtype, th.dtype) and not dtype.is_floating_point) or (vocab and dtype is None):
        high = int(vocab) if vocab else 2
        return th.randint(0, high, shape, dtype=dtype if isinstance(dtype, th.dtype) else th.long).to(device)
    return th.randn(shape).to(device)


class ModelInterface(NetworkWithOps):
    def __init__(
            self,
            model: th.nn.Module,
            dummy_input: th.Tensor | dict = None,
            device: str = None,
            print_graph: bool = False,
            print_graph_filename: str = None,
            opset_version: int = 17,
            name: str = None,
            register: bool = True,
            use_onnx: bool = False,
            compute_dependencies: bool = False,
            weak: bool = False,
            skip_previous_auto_load: bool = False,
            log_model_signals: bool = True,
            optimizer_factory=None,
            architecture_signature: str = None,
            **_
    ):
        """
        Initializes the WatcherEditor instance.

        This constructor sets up the model for watching and editing by tracing
        it, propagating shapes, generating graph visualizations, patching the
        model with WeightsLab features, and defining layer dependencies.

        Args:
            model (th.nn.Module): The PyTorch model to be wrapped and edited.
            dummy_input (th.Tensor, optional): A dummy input tensor required for
                symbolic tracing and shape propagation. Defaults to None.
            device (str, optional): The device ('cpu' or 'cuda') on which the model
                and dummy input should be placed. Defaults to 'cpu'.
            print_graph (bool, optional): If True, a visualization of the model's
                computational graph will be generated. Defaults to False.
            print_graph_filename (str, optional): The filename for saving the
                generated graph visualization. Required if `print_graph` is True.
                Defaults to None.
            name (str, optional): The name to assign to this model interface.
                Defaults to None.
            register (bool, optional): If True, the model interface will be
                registered in the global ledger. Defaults to True.
            use_onnx (bool, optional): If True, ONNX export will be used for
                dependency extraction instead of torch.fx tracing. Defaults to False.
            opset_version (int, optional): The ONNX opset version to use if `use_onnx` is True. Defaults to 17.
            compute_dependencies (bool, optional): If True, computes the
                computational graph dependencies for the wrapped model (using
                torch.fx or ONNX according to `use_onnx`) so that layer and
                operation relationships can be analyzed by WeightsLab. Defaults
                to False.
            weak (bool, optional): If True, registers the model with a weak
                reference in the ledger. Defaults to False.
            skip_previous_auto_load (bool, optional): If True, skips the automatic loading
                of previous checkpoints during initialization. Defaults to False.
            log_model_signals (bool, optional): If True, log the signals the model
                level owns — ``model/grad_norm`` and ``model/parameters`` — once per
                training step, so a model-only integration (no wrapped
                loss/metric) still produces experiment history for the UI, the
                report and ``wl.write_history()``. Defaults to True.
            optimizer_factory (callable, optional): ``fn(model) -> torch optimizer``
                used when the optimizer has to be rebuilt for new parameters (a
                checkpoint restore that replaced the model, an architecture edit).
                For optimizers whose param groups matter; by default the same class
                is instantiated with one group and the current learning rate.
            architecture_signature (str, optional): Added to the model hash, for
                models whose layer names and types do not tell two architectures
                apart.

        Returns:
            None: This method initializes the object and does not return any value.
        """
        super(ModelInterface, self).__init__()

        self._log_model_signals = bool(log_model_signals)
        self._optimizer_factory = optimizer_factory
        self.architecture_signature = architecture_signature

        # Sanity check of the compute_dependencies and use_onnx flags
        # if compute_dependencies:
            # raise ValueError("compute_dependencies functionality is disabled for now and will be re-enabled in a future release. Please set compute_dependencies=False for now.")

        # Reinit IDS when instanciating a new torch model
        NeuronWiseOperations().reset_id()

        # Proxy class_names if available on the wrapped model
        if hasattr(model, 'class_names'):
             self.class_names = model.class_names

        # Define variables
        # # Disable tracking for implementation
        self.tracking_mode = TrackingMode.DISABLED
        self.name = "Default Name" if name is None else name
        # Handle device resolution: if not specified, try to infer from model
        if not device:
            inferred_device = None
            # Try to infer device from model parameters
            try:
                first_param = next(model.parameters())
                inferred_device = first_param.device
            except (StopIteration, AttributeError):
                # If no parameters, try to infer from buffers
                try:
                    first_buffer = next(model.buffers())
                    inferred_device = first_buffer.device
                except (StopIteration, AttributeError):
                    inferred_device = None
            device = inferred_device or 'cpu'

        # Normalize device: accept 'auto', 'cuda', 'cuda:N', 'cpu', or torch.device.
        # Previous exact-string match dropped 'cuda:0' / torch.device('cuda') to CPU.
        if device in (None, '', 'auto'):
            self.device = 'cuda' if th.cuda.is_available() else 'cpu'
        else:
            try:
                self.device = 'cuda' if th.device(device).type == 'cuda' else 'cpu'
            except (RuntimeError, TypeError):
                self.device = 'cpu'
        self.model = model.to(self.device) if hasattr(model, 'to') else model
        self.skip_previous_auto_load = skip_previous_auto_load

        # Generate dummy input if not provided and sanity check
        if compute_dependencies:
            # A Hugging Face model brings its own example (``dummy_inputs``,
            # a dict of keyword arguments such as ``input_ids``).
            if dummy_input is None and not hasattr(model, 'input_shape'):
                dummy_input = _hf_dummy_inputs(model)
            # First ensure that the model has module input_shape
            if not hasattr(model, 'input_shape'):
                if dummy_input is None:
                    raise ValueError("Model object must have 'input_shape' attribute for proper registration with WeightsLab.")
                first = _first_input_tensor(dummy_input)
                if first is not None:
                    self.model.input_shape = tuple(first.shape[1:]) # Exclude batch dimension

            # Move dummy input to the correct device, or create a default one if not provided
            if dummy_input is not None:
                self.dummy_input = _to_device(dummy_input, self.device)
            else:
                self.dummy_input = _example_input(model, self.device)

        self.traced_model = None
        self.print_graph = print_graph
        if compute_dependencies and not use_onnx:
            self.print_graph_filename = print_graph_filename
            try:
                self.traced_model = symbolic_trace(self.model)
                self.traced_model.name = "N.A."
            except Exception as exc:
                # torch.fx cannot trace every model (data-dependent slicing,
                # control flow ...). The neuron graph does not need it.
                logger.info(
                    f"torch.fx cannot trace {type(model).__name__} ({type(exc).__name__}: {exc}); "
                    "neuron prune / add use the neuron graph.")
                self.traced_model = None
        # self.guard_training_context = guard_training_context
        # self.guard_testing_context = guard_testing_context

        # Init attributes from super object (i.e., self.model)
        self.init_attributes(self.model)

        # Compute dependencies and generate graph visualization if enabled
        if compute_dependencies:
            if not use_onnx and self.traced_model is not None:
                # Only propagate shapes if we need them for visualization
                if self.print_graph:
                    self.shape_propagation()
                    # Clean up any leftover threads from shape propagation
                    # import gc
                    # gc.collect()

                # Generate the graph vizualisation
                self.generate_graph_vizu()

            # Generate the graph dependencies
            self.define_deps(use_onnx=use_onnx, dummy_input=self.dummy_input, opset_version=opset_version)

        # Clean - Optionally register wrapper in global ledger
        if register:
            self._registration(
                weak=weak
            )

        # Set the optimizer hook for model architecture changes if we
        # are computing dependencies (i.e., we have the graph info to
        # know when they happen)
        if compute_dependencies:
            if not use_onnx:
                self.traced_model = None

        # Hook optimizer update on architecture change
        self.register_hook_fn_for_architecture_change(
            lambda model: self._update_optimizer(model)
        )

        # # Set Model Training Guard
        guard_training_context.model = self
        guard_testing_context.model = self

        # Set global self.hp_config
        self.hp_config = get_hyperparams()

        # Initialize checkpoint manager and attempt early auto-load before any model-dependent setup
        _checkpoint_auto_every_steps = 0
        _root_log_dir = None
        _skip_checkpoint_load = self.skip_previous_auto_load
        try:
            if isinstance(self.hp_config, dict):
                _root_log_dir = self.hp_config.get('root_log_dir') or self.hp_config.get('root-log-dir') or self.hp_config.get('root')
                _checkpoint_auto_every_steps = self.hp_config.get('experiment_dump_to_train_steps_ratio') or self.hp_config.get('experiment-dump-to-train-steps-ratio') or 100
                if not _skip_checkpoint_load:
                    _skip_checkpoint_load = self.hp_config.get('skip_checkpoint_load', False)
        except Exception:
            _root_log_dir = None
            _checkpoint_auto_every_steps = 0
        self._checkpoint_auto_every_steps = int(_checkpoint_auto_every_steps or 0)

        # Initialize CheckpointManager if we have a root dir. Without wrapped
        # hyperparameters (a model-only integration) fall back to the directory
        # `weightslab start [DIR]` advertises, so the run still lands where the UI
        # looks, and only then to ./root_log_dir.
        _env_root_log_dir = os.environ.get('WEIGHTSLAB_ROOT_LOG_DIR')
        if not _root_log_dir and _env_root_log_dir and os.path.isdir(_env_root_log_dir):
            _root_log_dir = _env_root_log_dir
        root_log_dir = _root_log_dir or os.path.join('.', 'root_log_dir')

        # Ensure the wrapper is registered in the ledger to load the checkpoint manager if it exists, or to register a new one if not. This is needed for the auto-load logic to work correctly.
        self._registration(
            weak=weak
        )

        # Check if a checkpoint manager is already registered in ledger
        existing_manager = ledgers.get_checkpoint_manager()
        if existing_manager != None and isinstance(existing_manager, ledgers.Proxy):
            existing_manager = existing_manager
            logger.info("Using checkpoint manager from ledger")

            if _skip_checkpoint_load:
                attention_message = (
                    f"[ATTENTION] Checkpoint data auto-load is disabled for model. "
                    "Hyperparameters requested skip_checkpoint_load=True, so previous model checkpoint will not be restored."
                )
                logger.warning(attention_message)
            else:
                # Early auto-load latest model architecture and weights if checkpoints exist
                try:
                    # Try to get the latest experiment hash
                    latest_hash = None
                    if hasattr(existing_manager, 'current_exp_hash') and existing_manager.current_exp_hash:
                        latest_hash = existing_manager.current_exp_hash
                    elif hasattr(existing_manager, 'manifest') and existing_manager.manifest:
                        manifest = existing_manager.manifest
                        latest_hash = getattr(manifest, 'latest_hash', None)

                    if latest_hash:
                        # Use checkpoint manager's load_checkpoint to get weights
                        checkpoint_data = existing_manager.load_checkpoint(
                            exp_hash=latest_hash,
                            load_model=False,
                            load_weights=self.hp_config.get('checkpoint_manager', {}).get('load_weights', True),
                            load_config=False,
                            load_data=False,
                            force=True
                        )

                        if checkpoint_data.get('weights'):
                            # Only weights available, load into existing model
                            weights = checkpoint_data['weights']
                            if 'model_state_dict' in weights:
                                try:
                                    self.load_state_dict(weights['model_state_dict'], strict=True)
                                    self.current_step = weights.get('step', -1)

                                    # Restore RNG state if available
                                    checkpoint_rng_state = weights.get('rng_state')
                                    if checkpoint_rng_state:
                                        restore_rng_state(checkpoint_rng_state)
                                        logger.debug(f"Restored RNG state from checkpoint")

                                    # Restore optimizer state
                                    if 'optimizer_state_dict' in weights:
                                        try:
                                            optimizer = get_optimizer()
                                            if hasattr(optimizer, 'get') and callable(optimizer.get):
                                                optimizer = optimizer.get()
                                            if optimizer is not None:
                                                optimizer.load_state_dict(weights.get('optimizer_state_dict'))
                                                logger.info("Loaded optimizer state")
                                        except Exception as e:
                                            logger.warning(f"Could not load optimizer state: {e}")

                                    logger.info(f"Auto-loaded model weights from checkpoint {latest_hash[:16]} (step {self.current_step})")
                                except Exception as e:
                                    logger.warning(f"Failed to load weights state dict: {e}")

                except Exception as e:
                    logger.debug(f"Could not auto-load model checkpoint: {e}")

        else:
            existing_manager = CheckpointManager(root_log_dir=root_log_dir, load_model=True, load_config=False, load_data=False)
            try:
                ledgers.register_checkpoint_manager(existing_manager)
                logger.info("Registered new checkpoint manager in ledger")
            except Exception:
                pass

        # Setup backward and optimizer.step() overrides for audit mode (skip gradients/updates when in eval)
        self._setup_backward_override()
        self._setup_optimizer_step_override()

    @property
    def audit_mode(self) -> bool:
        """Return True if model is in audit mode (eval/no-gradient mode).

        Audit mode is active if:
        - Model is in eval() mode (model.training is False), OR
        - Model's tracking_mode is DISABLED (if it has this attribute)
        """
        if not self.is_training():
            return True

        if hasattr(self.model, 'tracking_mode'):
            from weightslab.components.tracking import TrackingMode
            if self.model.tracking_mode in [TrackingMode.DISABLED, TrackingMode.EVAL]:
                return True

        return False

    @staticmethod
    def _active_model_in_audit_mode() -> bool:
        """Return True iff the *currently registered* experiment model is in audit mode.

        The backward/optimizer overrides below are installed on the torch classes
        exactly once, process-wide. They must therefore consult whichever model is
        active *now* (resolved from the ledger, the same way GuardContext does) —
        NOT the ModelInterface instance that happened to install the patch first.
        Capturing a single instance in the closure is a bug: a transient eval-mode
        model (e.g. one built only for dependency extraction) would then make every
        backward()/step() in the whole process a silent no-op.
        """
        try:
            model = ledgers.get_model()
        except Exception:
            return False
        # get_model() may hand back a Proxy(None) placeholder when nothing is
        # registered; unwrap it and treat "no model" as "not in audit mode".
        try:
            model = object.__getattribute__(model, '_obj')
        except AttributeError:
            pass
        if model is None:
            return False
        return bool(getattr(model, 'audit_mode', False))

    def _setup_backward_override(self):
        """Set up monkey-patch to disable backward() when model is in audit/eval mode.

        When the model is in audit mode (eval or tracking disabled), calling backward()
        on loss tensors is a no-op. This allows training scripts to work unchanged in
        audit mode without explicitly checking for gradients.
        """
        # Store the original backward method
        original_backward = th.Tensor.backward

        def backward_override(tensor_self, gradient=None, retain_graph=False, create_graph=False, inputs=None):
            """Override backward to be a no-op in audit mode."""
            # Resolve the active model at call time (never a stale captured ref).
            if ModelInterface._active_model_in_audit_mode():
                return

            # Otherwise, call the original backward
            original_backward(
                tensor_self,
                gradient=gradient,
                retain_graph=retain_graph,
                create_graph=create_graph,
                inputs=inputs
            )

        # Monkey-patch only if not already patched
        if not hasattr(th.Tensor.backward, '_wl_patched'):
            th.Tensor.backward = backward_override
            th.Tensor.backward._wl_patched = True
            logger.debug("Installed backward override for audit mode support")

    def _setup_optimizer_step_override(self):
        """Set up monkey-patch to disable optimizer.step() when model is in audit mode.

        When in audit mode (no gradient computation), optimizer.step() is a no-op
        since there are no gradients to apply. This prevents unnecessary state updates
        and keeps the optimizer consistent with the audit mode semantics.
        """
        # Store the original step method
        original_step = th.optim.Optimizer.step

        def step_override(self, closure=None):
            """Override step to be a no-op in audit mode."""
            # Resolve the active model at call time (never a stale captured ref).
            if ModelInterface._active_model_in_audit_mode():
                return

            # Otherwise, call the original step
            return original_step(self, closure=closure)

        # Monkey-patch only if not already patched
        if not hasattr(th.optim.Optimizer.step, '_wl_patched'):
            th.optim.Optimizer.step = step_override
            th.optim.Optimizer.step._wl_patched = True
            logger.debug("Installed optimizer.step() override for audit mode support")

    def __getattr__(self, name):
        # 1. Try nn.Module's attribute store (parameters, buffers, submodules)
        try:
            return super().__getattr__(name)
        except AttributeError:
            pass
        # 2. Return None for anything else (ultralytics compat)
        return None

    def __setattr__(self, name, value):
        # Check if it's a read-only property on ModelInterface
        for cls in type(self).__mro__:
            if name in cls.__dict__ and isinstance(cls.__dict__[name], property):
                # Store in instance __dict__ directly, bypassing the property
                self.__dict__[name] = value
                return
        # Normal setattr for everything else
        object.__setattr__(self, name, value)

    def _apply(self, fn, recurse=True):
        # Propagate .to / .half / .float / .cuda / .cpu to self.model. nn.Module._apply
        # iterates self._modules / _parameters / _buffers, but self.model lives in
        # self.__dict__ (kept out of _modules so custom __getattr__ keeps working),
        # so it'd be skipped by the default recursion.
        if recurse:
            m = self.__dict__.get('model')
            if isinstance(m, th.nn.Module):
                m._apply(fn, recurse=recurse)
        return super()._apply(fn, recurse=recurse)

    def train(self, mode: bool = True):
        # Propagate train/eval to self.model — same reason as _apply above.
        super().train(mode)
        m = self.__dict__.get('model')
        if isinstance(m, th.nn.Module):
            m.train(mode)
        return self

    def __enter__(self):
        """
        Executed when entering the 'with' block.

        This method is part of the context manager protocol. It is called
        when the 'with' statement is entered, allowing for setup operations
        or resource acquisition.

        Returns:
            WatcherEditor: The instance of the WatcherEditor itself, which
            will be bound to the variable after 'as' in the 'with' statement.
        """
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Executed when exiting the 'with' block (whether by success or error).

        This method is part of the context manager protocol. It is called
        when the 'with' statement is exited, allowing for cleanup operations
        or resource release. It resets the `visited_nodes` set and handles
        any exceptions that might have occurred within the 'with' block.

        Args:
            exc_type (Optional[Type[BaseException]]): The type of the exception
                that caused the 'with' block to be exited. None if no exception occurred.

        Returns:
            bool: False if an exception occurred and it should be re-raised,
            or if no exception occurred and the context manager handled its exit.
            True if an exception occurred and it was successfully handled by
            this method, preventing it from being re-raised.
        """
        self.visited_nodes = set() # Reset NetworkWithOps nodes visited
        if exc_type is not None:
            logger.error(
                f"[{self.__class__.__name__}]: An exception occurred: \
                    {exc_type.__name__} with {exc_val} and {exc_tb}.")
            return False
        return False

    def __getattr__(self, name):
        """Delegate attribute access to the underlying model if not found on wrapper.

        This allows the ModelInterface to properly expose nn.Module methods like
        parameters(), state_dict(), eval(), train(), etc. when they're not already
        bound to the wrapper instance.
        """
        try:
            return object.__getattribute__(self, name)
        except AttributeError:
            # Try to get the attribute from the wrapped model
            model = object.__getattribute__(self, 'model')
            return getattr(model, name)

    def _registration(self, weak: bool = False):
        register_model(self, weak=weak)

    def get(self):
        return self.model

    def load_state_dict(self, state_dict, strict: bool = True):
        """
        Loads the state dictionary into the wrapped model.

        This method forwards the provided `state_dict` to the underlying
        model's `load_state_dict` method, allowing for the restoration
        of model parameters and buffers from a saved state.

        Args:
            state_dict (dict): A state dictionary containing model parameters
                and buffers to be loaded.
            strict (bool, optional): Whether to strictly enforce that the keys
                in `state_dict` match the keys returned by the model's
                `state_dict()` function. Defaults to True.

        Returns:
            None: This method does not return any value; it modifies the
            state of the wrapped model in-place.

        Note: `assign=False` is explicitly passed so that parameter tensors
        are updated **in-place** (data copy) rather than replaced with new
        objects. Replacing parameter objects (assign=True, the NetworkWithOps
        default) would silently invalidate any optimizer that was created
        before this load_state_dict call, because the optimizer holds
        references to the old Parameter objects.

        Weights of another architecture are refused before anything is
        touched: torch copies every tensor that fits and only then raises, so
        the model (and its age) ended up half another run's.
        """
        if strict:
            self._check_shapes(state_dict)
        super().load_state_dict(state_dict, strict=strict, assign=False)

    def _check_shapes(self, state_dict) -> None:
        own = self.model.state_dict()
        wrong = []
        for name, value in state_dict.items():
            mine = own.get(name)
            if not isinstance(value, th.Tensor) or not isinstance(mine, th.Tensor):
                continue
            if th.nn.parameter.is_lazy(mine) or mine.ndim == 0 or value.shape == mine.shape:
                continue
            wrong.append(f"{name} is {tuple(value.shape)} in the checkpoint, {tuple(mine.shape)} in the model")
        if wrong:
            more = f" (and {len(wrong) - 3} more)" if len(wrong) > 3 else ""
            raise RuntimeError(f"size mismatch: {'; '.join(wrong[:3])}{more}")

    def parameters(self, recurse = True):
        return self.model.parameters(recurse)

    def init_attributes(self, obj):
        """Expose attributes and methods from the wrapped `obj`.

        Implementation strategy (direct iteration):
        - Iterate over `vars(obj)` to obtain instance attributes and
          create class-level properties that forward to `obj.<attr>`.
        - Iterate over `vars(obj.__class__)` to find callables (methods)
          and bind the model's bound method to this wrapper instance so
          calling `mi.method()` invokes `mi.model.method()`.

        This avoids using `dir()` and directly inspects the object's
        own dictionaries. Existing attributes on `ModelInterface` are
        preserved and not overwritten.
        """
        # Existing names on the wrapper instance/class to avoid overwriting
        existing_instance_names = set(self.__dict__.keys())
        existing_class_names = set(getattr(self.__class__, '__dict__', {}).keys())

        # 1) Expose model instance attributes as properties on the wrapper class
        model_vars = getattr(obj, '__dict__', {})
        for name, value in model_vars.items():
            if name.startswith('_'):
                continue
            if name in existing_instance_names or name in existing_class_names:
                continue

            # Create a property on the ModelInterface class that forwards to
            # the underlying model attribute. Using a property keeps the
            # attribute live (reads reflect model changes).
            try:
                def _make_getter(n):
                    return lambda inst: getattr(inst.model, n)

                getter = _make_getter(name)
                prop = property(fget=getter)
                setattr(self.__class__, name, prop)
            except Exception:
                # Best-effort: skip if we cannot set the property
                continue

        # 2) Bind model class-level callables (methods) to this instance
        model_cls_vars = getattr(obj.__class__, '__dict__', {})
        for name, member in model_cls_vars.items():
            if name.startswith('_'):
                continue
            if name in existing_instance_names or name in existing_class_names:
                continue

            # Only consider callables defined on the class (functions/descriptors)
            if callable(member):
                try:
                    # getattr(obj, name) returns the bound method
                    bound = getattr(obj, name)
                    # Attach the bound method to the wrapper instance so that
                    # calling mi.name(...) calls model.name(...)
                    setattr(self, name, bound)
                except Exception:
                    # If we cannot bind, skip gracefully
                    continue

    def _update_optimizer(self, model=None):
        if model is None:
            model = self.model
        for opt_name in get_optimizers():
            # Overwrite the optimizer with the same class and lr, updated
            opt = get_optimizer(opt_name)

            # Robust LR extraction: handle both OptimizerInterface and raw torch optimizers
            if hasattr(opt, 'get_lr'):
                lrs = opt.get_lr()
            elif hasattr(opt, 'param_groups'):
                lrs = [i['lr'] for i in opt.param_groups]
            else:
                lrs = [1e-3] # Fallback

            # If we don't have a valid optimizer or can't extract LR, skip updating
            if opt == None:
                return

            if self._optimizer_factory is not None:
                wl.watch_or_edit(self._optimizer_factory(model), flag='optimizer')
                continue

            # Create a new optimizer instance with the same class, but updated parameters and lr
            optimizer_class = type(opt.optimizer)

            try:
                _optimizer = optimizer_class(
                    model.parameters(),
                    lr=lrs
                )
            except Exception:
                if isinstance(lrs, list) and len(lrs) > 0:
                    _optimizer = optimizer_class(
                        model.parameters(),
                        lr=lrs[0]
                    )
                else:
                    logger.warning(f"Could not update optimizer {opt_name} due to missing learning rate. Skipping optimizer update.")
            wl.watch_or_edit(_optimizer, flag='optimizer')

    def _sync_dynamic_hyperparams(self):
        """Sync dynamic hyperparameters from the ledger."""
        # Sync audit mode flag
        is_audit = False
        try:
            # Check for Audit Mode override to completely prevent checkpointing
            if self.hp_config and (bool(self.hp_config.get('auditorMode')) or bool(self.hp_config.get('auditor_mode'))):
                is_audit = True
        except Exception:
            pass

        # Sync checkpoint auto-dump steps ratio if specified
        if self.hp_config and not is_audit:
            # Resolve the value from the proxy if it is one
            new_ratio = self.hp_config.get('experiment_dump_to_train_steps_ratio') or self.hp_config.get('experiment-dump-to-train-steps-ratio')
            val = new_ratio._resolve() if hasattr(new_ratio, '_resolve') else new_ratio

            if val is not None:
                try:
                    _log = self._checkpoint_auto_every_steps != int(val)
                    self._checkpoint_auto_every_steps = int(val)
                    if _log:
                        logger.debug(f"Updated checkpoint auto-dump steps ratio to {self._checkpoint_auto_every_steps} based on hyperparameters")
                except Exception as e:
                    logger.warning(f"Failed to update checkpoint auto-dump steps ratio from hyperparameters: {e}")

        return is_audit

    def _maybe_auto_dump(self):
        # Called from base class hook after step update.
        # Auto-dump: save model weights only (and architecture if changed).
        existing_manager = ledgers.get_checkpoint_manager()
        try:
            # Check for Audit Mode override to completely prevent checkpointing
            is_audit = self._sync_dynamic_hyperparams()
            if is_audit or not self.is_training() or existing_manager == None or self._checkpoint_auto_every_steps <= 0:
                return

            # Only auto-dump if we have a checkpoint manager and we're in training mode with a positive auto-dump ratio
            batched_age = int(self.get_age())
            if batched_age > 0 and (batched_age % self._checkpoint_auto_every_steps) == 0:
                try:
                    # Something changed since the last dump (a tag, a setting, a
                    # model registered after training started): the steps from here
                    # on belong to a new run. Record it now, training is not going
                    # to be "resumed" -- left pending, the run was missing from the
                    # manifest and its weights could never be loaded back.
                    existing_manager.update_experiment_hash()
                    existing_manager.save_pending_changes()
                except Exception as e:
                    logger.warning(f"Could not record the run being trained: {e}")
                try:
                    # Save model weights checkpoint (no pending dump here)
                    existing_manager.save_model_checkpoint(
                        save_optimizer=True,
                        force_dump_pending=False,
                        update_manifest=True,
                        rotate=True,
                    )
                except Exception:
                    pass
        except Exception:
            pass

    def log_model_signals(self) -> None:
        """Log the signals the model level owns, once per training step.

        ``model/grad_norm`` (global L2 norm of the gradients that were just
        computed) and ``model/parameters`` (trainable parameter count, which jumps
        whenever an architecture operation resizes a layer).

        This is what gives a **model-only** integration real experiment history:
        without it, nothing writes to the logger until a loss or metric is wrapped
        (the logger level), so the UI, the report and ``wl.write_history()`` would
        all be empty. Disable with
        ``wl.watch_or_edit(model, flag="model", log_model_signals=False)``.
        """
        if not getattr(self, '_log_model_signals', True):
            return

        logger_q = ledgers.get_logger()
        if logger_q is None or not hasattr(logger_q, 'add_scalars'):
            return

        try:
            step = int(self.get_age())
        except Exception:
            return

        signals = {}
        try:
            with th.no_grad():
                total = 0.0
                count = 0
                trainable = 0
                for param in self.parameters():
                    if param.requires_grad:
                        trainable += param.numel()
                    if param.grad is None:
                        continue
                    total += float(param.grad.detach().float().pow(2).sum().item())
                    count += 1
            if count:
                signals['model/grad_norm'] = total ** 0.5
            signals['model/parameters'] = float(trainable)
        except Exception as e:
            logger.debug(f"Could not compute model-level signals: {e}")
            return

        for name, value in signals.items():
            try:
                logger_q.add_scalars(
                    name, {name: value}, global_step=step,
                    signal_per_sample=None, aggregate_by_step=False,
                )
            except Exception as e:
                logger.debug(f"Could not log model-level signal {name}: {e}")

    def update_optimizer(self):
        """Public method to update the optimizer, can be called after architecture changes."""
        try:
            self._update_optimizer()
        except Exception as e:
            logger.warning(f"Could not update optimizer after architecture change: {e}")

    def eval(self):
        try:
            return self.model.eval()
        except (RuntimeError, Exception):
            logger.warning(
                f"[{self.__class__.__name__}]: Caught RuntimeError during eval(): {Exception}. \
                This may be due to certain layers not supporting eval mode. Continuing without eval()."
            )
            return self

    def train(self, mode: bool = True):
        try:
            return self.model.train(mode=mode)
        except (RuntimeError, Exception):
            logger.warning(
                f"[{self.__class__.__name__}]: Caught RuntimeError during train(): {Exception}. \
                This may be due to certain layers not supporting train mode. Continuing without train()."
            )
            return self

    def is_training(self) -> bool:
        """
        Checks if the model is currently in training mode.

        This method returns a boolean indicating whether the wrapped model
        is set to training mode (`True`) or evaluation mode (`False`).

        Returns:
            bool: `True` if the model is in training mode, `False` otherwise.
        """
        return self.training if not hasattr(self.model, 'training') else self.model.training

    def monkey_patching(self):
        """
        Applies monkey patching to the model's modules.

        This method iterates through all submodules of the `self.model` and applies
        a monkey patch. The purpose of this patching is to inject additional
        functionality, specifically `LayerWiseOperations`, into each `torch.nn.Module`
        instance, enabling features like neuron-wise tracking and manipulation.

        Args:
            self: The instance of the WatcherEditor class.

        Returns:
            None: This method modifies the `self.model` in-place and does not
            return any value.
        """

        # Monkey patch every nn.Module of the model
        self.model.apply(monkey_patch_modules)

    def shape_propagation(self):
        """Propagates shapes through the traced model.

        This method uses `torch.fx.passes.shape_prop.ShapeProp` to infer and
        attach shape information (input and output dimensions) to each node
        in the `self.traced_model`'s computational graph. This shape information
        is crucial for generating graph visualizations and defining dependencies
        between layers.

        Args:
            self: The instance of the WatcherEditor class.

        Returns:
            None: This method modifies the `self.traced_model` in-place by
            adding shape metadata to its nodes and does not return any value.
        """
        ShapeProp(self.traced_model).propagate(self.dummy_input)

    def children(self):
        """
        Generates a list of all immediate child modules (layers) of the wrapped model.

        This method provides access to the direct submodules of the `self.model`,
        which are typically the individual layers or sequential blocks defined
        within the PyTorch model.

        Returns:
            list[torch.nn.Module]: A list containing all immediate child modules
            of the `self.model`.
        """
        # Return every model layers with ops
        childs = list(self.model.children())
        return childs

    def generate_graph_vizu(self):
        """Generates a visualization of the model's computational graph.

        This method creates a visual representation of the `self.traced_model`'s
        computational graph, including details about dependencies between layers.
        The visualization is generated only if `self.print_graph` is True.
        It uses `generate_graph_dependencies` to determine the connections
        and `plot_fx_graph_with_details` to render the graph to a file.

        Args:
            self: The instance of the WatcherEditor class.

        Returns:
            None: This method does not return any value; it generates a file
            as a side effect if `self.print_graph` is True.
        """
        if self.print_graph:
            logger.info("--- Generated Graph Dependencies (FX Tracing) ---")
            or_dependencies = generate_graph_dependencies_from_torchfx(
                self.model,
                self.traced_model.graph
            )
            plot_fx_graph_with_details(
                self.traced_model,
                custom_dependencies=or_dependencies,
                filename=self.print_graph_filename
            )

    def define_deps(self, use_onnx: bool = False, dummy_input: th.Tensor = None, opset_version: int = 17):
        """Generates and registers the computational graph dependencies for the model.

        This method first calls `generate_graph_dependencies` to determine the
        connections and data flow between the layers of the `self.model` based
        on its `self.traced_model`. These dependencies are then stored in
        `self.dependencies_with_ops` and subsequently registered with the
        `WatcherEditor` instance using `self.register_dependencies`.
        This registration is crucial for operations that require understanding
        the model's structure and layer relationships.

        Args:
            self: The instance of the WatcherEditor class.

        Returns:
            None: This method modifies the instance's state by setting
            `self.dependencies_with_ops` and calling `self.register_dependencies`.
        """

        # Patch the torch model with WeightsLab features
        self.monkey_patching()
        self._legacy_onnx = bool(use_onnx)
        self._opset_version = opset_version

        # Layer-to-layer dependencies (torch.fx / ONNX): what freeze / reset
        # propagate along. Not every model can be analysed this way; prune /
        # add do not need it (the neuron graph below covers any model).
        try:
            self.dependencies_with_ops, self.mapped_dependencies_with_ops = \
                self._legacy_dependencies(use_onnx, dummy_input, opset_version)
            self._legacy_deps = True
        except Exception as exc:
            logger.info(
                f"Layer dependency analysis unavailable for {type(self.model).__name__} "
                f"({type(exc).__name__}: {exc}); freeze / reset act on the layer itself.")
            self._clear_legacy_state()
            self.dependencies_with_ops, self.mapped_dependencies_with_ops = [], []
            self._legacy_deps = False

        # Register the dependencies
        self.register_dependencies(self.mapped_dependencies_with_ops)

        # Neuron graph: which neurons of which tensors go together, for
        # prune / add on any model (weightslab.utils.neuron_graph).
        self._neuron_editor = None
        try:
            self._neuron_editor = NeuronEditor(self.model, dummy_input)
        except Exception as exc:
            logger.warning(
                f"Neuron graph unavailable for {type(self.model).__name__} "
                f"({type(exc).__name__}: {exc}); prune / add use the layer dependencies.")

    def _legacy_dependencies(self, use_onnx: bool, dummy_input, opset_version: int):
        if not use_onnx:
            if self.traced_model is None:
                raise RuntimeError("torch.fx could not trace the model")
            deps = generate_graph_dependencies_from_torchfx(
                self.model,
                self.traced_model.graph
            )
        else:
            deps = generate_layer_dependencies_from_onnx(
                self.model,
                dummy_input=dummy_input,
                opset_version=opset_version
            )
        # Map dependencies between layers and their operations
        return deps, generate_index_maps(deps)

    def _clear_legacy_state(self):
        """Forget the layer-to-layer index maps (they describe an old architecture)."""
        for layer in self.layers:
            for attr in ("src_to_dst_mapping_tnsrs", "dst_to_src_mapping_tnsrs",
                         "related_src_to_dst_mapping_tnsrs", "related_dst_to_src_mapping_tnsrs"):
                if hasattr(layer, attr):
                    setattr(layer, attr, {})
            if "bypass" in layer.__dict__:
                del layer.bypass
            if getattr(layer, "wl_same_flag", False) and not list(layer.parameters(recurse=False)):
                # Pass-through layers learn their size from their neighbours.
                for attr in ("in_neurons", "out_neurons"):
                    if attr in layer.__dict__:
                        setattr(layer, attr, None)
        self._dep_manager.dependency_2_id_2_id.clear()

    def _rebuild_legacy_dependencies(self):
        """After a neuron edit: layer dependencies for the new architecture."""
        if not getattr(self, "_legacy_deps", False):
            return
        self._clear_legacy_state()
        try:
            if not self._legacy_onnx:
                self.traced_model = symbolic_trace(self.model)
            deps, mapped = self._legacy_dependencies(
                self._legacy_onnx, self.dummy_input, getattr(self, "_opset_version", 17))
            self.register_dependencies(mapped)
            self.dependencies_with_ops, self.mapped_dependencies_with_ops = deps, mapped
        except Exception as exc:
            logger.warning(
                f"Layer dependencies could not be rebuilt after the edit ({type(exc).__name__}: {exc}); "
                "freeze / reset now act on the layer itself.")
            self._clear_legacy_state()
            self.dependencies_with_ops, self.mapped_dependencies_with_ops = [], []
            self._legacy_deps = False
        finally:
            self.traced_model = None

    def forward(self, *args, **kwargs) -> th.Tensor:
        """
        Performs a forward pass through the wrapped model, optionally updating its age.

        This method first calls `self.maybe_update_age(x)` to potentially update
        internal state related to the model's "age" or tracking, and then
        executes the forward pass of the underlying `self.model` with the
        provided input tensor `x`.

        Args:
            x (th.Tensor): The input tensor to the model.

        Returns:
            th.Tensor: The output tensor from the model's forward pass.
        """

        # Forward pass through the model with age update if applicable
        out = self.model(*args, **kwargs)
        self.maybe_update_age()

        return out

    def apply_architecture_op(self, op_type, layer_id, neuron_indices=None):
        """
            Applies an architecture operation to the model within a managed context.
        """
        # Every op starts a new run on resume and is noted on it, as the
        # Modeling tab's edits (ManipulateWeights, the agent): the checkpoint
        # manager saves the run's weights before it (and, for ADD / PRUNE,
        # both architectures on resume).
        from weightslab.components.model_representation import (
            _checkpoint_manager, _note_structural_edit, _note_weight_edit, _record_model_edit)
        name = getattr(op_type, "name", str(op_type))
        structural = name in ("ADD", "PRUNE")
        checkpoints = _checkpoint_manager()
        (_note_structural_edit if structural else _note_weight_edit)(checkpoints, self)
        with self as m:
            m.operate(layer_id=layer_id, op_type=op_type, neuron_indices=neuron_indices)
        verb = {"ADD": "added", "PRUNE": "pruned", "FREEZE": "froze", "RESET": "reset"}.get(name, name.lower())
        if neuron_indices:
            n = len(neuron_indices) if hasattr(neuron_indices, "__len__") else 1
            what = f"{n} neuron(s) of layer {layer_id}"
        else:
            what = f"layer {layer_id}"
        _record_model_edit(checkpoints, f"{verb} {what}", structural)

    def __repr__(self):
        """
        Overrides the behavior of print(model).
        It mimics the standard PyTorch format but includes a custom module ID.
        """
        string = f"{self.__class__.__name__}(\n"

        # Iterate over all named child modules
        for name, module in self.model.named_children():
            # Standard PyTorch module representation
            module_repr = repr(module)

            # --- Custom Logic to Inject ID ---
            # Check if the module has the get_module_id method
            # (i.e., if it's one of your custom layers)
            if hasattr(module, 'get_module_id'):
                try:
                    module_id = module.get_module_id()
                    # Inject the ID into the module's representation string
                    module_repr = f"ID={module_id} | {module_repr}"
                except Exception:
                    # Fallback if get_module_id fails
                    pass
            elif isinstance(module, th.nn.modules.container.Sequential):
                seq_string = "\n"
                for seq_name, seq_module in module.named_children():
                    seq_module_repr = repr(seq_module)
                    if hasattr(seq_module, 'get_module_id'):
                        try:
                            seq_module_id = seq_module.get_module_id()
                            # Inject the ID into the module's representation string
                            seq_module_repr = f"ID={seq_module_id} | {seq_module_repr}"
                        except Exception:
                            # Fallback if get_module_id fails
                            pass
                    seq_lines = seq_module_repr.split('\n')
                    # The first line is formatted with the name, the rest are indented
                    seq_string += f" ({seq_name}): {seq_lines[0]}\n"
                    for seq_line in seq_lines[1:]:
                        seq_string += f" {seq_line}\n"
                module_repr = f"{seq_string}"
            else:
                module_repr = f"ID=None | {module_repr}"

            # -----------------------------------
            # Indent and append the module's details
            # We use string manipulation to correctly format and indent nested
            # modules
            lines = module_repr.split('\n')

            # The first line is formatted with the name, the rest are indented
            string += f" ({name}): {lines[0]}\n"
            for line in lines[1:]:
                string += f" {line}\n"

        string += ")"
        return string
