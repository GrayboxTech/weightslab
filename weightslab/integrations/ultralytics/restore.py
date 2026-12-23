"""Loading another run's checkpoint into a live Ultralytics trainer.

Runs of one experiment root rarely share one model: another size
(yolo11n / yolo11s), another number of classes, frozen layers. Their weights
then do not fit the live model, and a live UL model cannot be pickled as an
architecture file (its criterion holds WeightsLab's signal hooks). So every
checkpoint also carries the model without its weights, and the run's model is
rebuilt from that.

UL's `model.yaml` is not enough to rebuild it: fine-tuning keeps the source
model's classification branch (80 channels for a COCO checkpoint) whatever the
new number of classes, which the yaml does not say.

A restore also moves more than the model: UL keeps an EMA shadow (what it
validates, and what its own `best.pt` / `last.pt` are made of), an optimizer
with named param groups and a scheduler on top of it. `RunRestorer` brings all
of them to the restored run.
"""
from __future__ import annotations

import copy
import hashlib
import io
import itertools
import logging
from typing import Any, Dict, Optional

import torch as th

from weightslab.backend import ledgers
from weightslab.backend.model_interface import ModelInterface
from weightslab.components.checkpoint_manager import (
    register_experiment_load_hook,
    register_model_spec,
)
from weightslab.components.global_monitoring import pause_controller
from weightslab.components.model_representation import FrozenRows
from weightslab.projection import mirror_projection
from weightslab.projection.parametric_umap import resolve_module

from .signals import detection_criterion, install_per_sample_signals


logger = logging.getLogger(__name__)

_HOLD = "the loaded run was trained on fewer classes"


# ─── a model without its weights ───────────────────────────────────────
def _tensors(model):
    return itertools.chain(model.parameters(), model.buffers())


def pack_structure(model) -> bytes:
    """*model* serialized as UL serializes one, minus the weights: each
    parameter / buffer is one zero expanded to its shape."""
    memo: Dict[int, Any] = {}
    for tensor in _tensors(model):
        blank = th.zeros((), dtype=tensor.dtype).expand(tensor.shape)
        if isinstance(tensor, th.nn.Parameter):
            blank = th.nn.Parameter(blank, requires_grad=tensor.requires_grad)
        memo[id(tensor)] = blank
    for attr in ("args", "criterion"):          # the live trainer's, set again on unpacking
        if getattr(model, attr, None) is not None:
            memo[id(getattr(model, attr))] = None
    buffer = io.BytesIO()
    th.save(copy.deepcopy(model, memo), buffer)
    return buffer.getvalue()


def unpack_structure(blob: bytes) -> th.nn.Module:
    model = th.load(io.BytesIO(blob), weights_only=False, map_location="cpu")
    for tensor in _tensors(model):
        tensor.data = th.zeros(tensor.shape, dtype=tensor.dtype)
    return model


def architecture_signature(model) -> str:
    """Tells apart models that only differ by their sizes: the layer names and
    types are the same for yolo11n and yolo11s, and for 2 or 80 classes."""
    shapes = "|".join(f"{n}:{tuple(p.shape)}" for n, p in model.named_parameters())
    return hashlib.sha256(shapes.encode()).hexdigest()[:8]


# ─── the live trainer ──────────────────────────────────────────────────
class RunRestorer:
    """Keeps a UL trainer consistent with what the checkpoint manager loads."""

    # The last trainer started in this process is the one a load applies to.
    _active: Optional["RunRestorer"] = None

    def __init__(self, trainer, signals_cfg: dict):
        self.trainer = trainer
        self.signals_cfg = signals_cfg
        self.channels: Optional[dict] = None
        self._stale = False
        self._rebuilt = False
        self._adopt(resolve_module(trainer.model))
        RunRestorer._active = self
        register_model_spec(_describe_active_model, _rebuild_active_model)
        register_experiment_load_hook(_on_experiment_loaded)

    def _adopt(self, inner) -> None:
        self.inner = inner
        self.signature = architecture_signature(inner)
        self.structure = pack_structure(inner)      # before any WeightsLab hook

    # -- model -----------------------------------------------------------
    def install_signals(self) -> None:
        self.channels = install_per_sample_signals(self.inner, self.signals_cfg, self.channels)

    def wrap_options(self) -> dict:
        """Wrapping options every model object of this trainer needs."""
        return dict(
            compute_dependencies=False,
            optimizer_factory=self._make_optimizer,
            architecture_signature=self.signature,
        )

    def _freezes(self) -> Dict[str, Any]:
        hooks = ((n, FrozenRows.of(m)) for n, m in self.inner.named_modules())
        rows = {n: sorted(hook.indices()) for n, hook in hooks if hook is not None}
        return {
            "frozen": sorted(n for n, p in self.inner.named_parameters() if not p.requires_grad),
            "frozen_neurons": {n: idx for n, idx in rows.items() if idx},
        }

    def describe(self) -> Dict[str, Any]:
        return {"library": "ultralytics", "signature": self.signature,
                "structure": self.structure, **self._freezes()}

    def rebuild(self, spec: Dict[str, Any]) -> Optional[ModelInterface]:
        """Replace the trainer's model by the one *spec* describes (the
        checkpoint manager loads the weights next). None when the live model
        already is that one: its weights are then loaded in place."""
        if spec.get("library") != "ultralytics":
            return None
        freezes = {k: spec.get(k) or type(v)() for k, v in self._freezes().items()}
        if spec.get("signature") == self.signature and freezes == self._freezes():
            return None
        trainer, old = self.trainer, self.inner
        if getattr(trainer, "world_size", 1) > 1:
            raise ValueError("a run with another model cannot be loaded into a multi-GPU training")

        new = unpack_structure(spec["structure"])
        new.args = trainer.args
        new.to(next(old.parameters()).device)
        for name, param in new.named_parameters():
            if param.dtype.is_floating_point:
                param.requires_grad_(name not in freezes["frozen"])

        if getattr(trainer, "ema", None) is not None:
            shadow = copy.deepcopy(new).eval()      # clean of hooks, as UL's own
            for param in shadow.parameters():
                param.requires_grad_(False)
            trainer.ema.ema = shadow
        self._adopt(new)
        for name, indices in freezes["frozen_neurons"].items():
            module = new.get_submodule(name)
            FrozenRows.of(module, create=True).set(module, indices)
        self.install_signals()
        if isinstance(getattr(trainer, "loss_items", None), dict):
            # The validation UL may run next sums the losses named here.
            names = detection_criterion(new).loss_names
            trainer.loss_items = {n: th.zeros((), device=next(new.parameters()).device) for n in names}
        self._stale = self._rebuilt = True
        return ModelInterface(new, skip_previous_auto_load=True, **self.wrap_options())

    def before_batch(self) -> None:
        """Called by the training thread right before each forward."""
        self.sync()
        if self._rebuilt:
            self._rebuilt = False
            self._forget_losses()

    def _forget_losses(self) -> None:
        """UL averages the losses over the epoch by name, and a model without
        DFL reports an `l1_loss` instead: start the average over. (Only between
        two batches: UL reads the average at the end of the epoch.)"""
        trainer = self.trainer
        if not isinstance(getattr(trainer, "tloss", None), dict):
            return
        if isinstance(getattr(trainer, "metrics", None), dict):
            for key in trainer.label_loss_items(prefix="val"):
                trainer.metrics.pop(key, None)
        trainer.tloss, trainer.loss_names = None, ()

    def _make_optimizer(self, _model) -> th.optim.Optimizer:
        """UL's own optimizer for the live model: the same class and settings
        as the current one, with UL's named param groups and the scheduler."""
        trainer, handle = self.trainer, self.trainer.optimizer
        old = getattr(handle, "optimizer", handle)
        groups = old.param_groups
        optimizer = trainer.build_optimizer(
            model=self.inner,
            name=type(old).__name__,
            lr=min(g.get("initial_lr", g["lr"]) for g in groups),
            momentum=trainer.args.momentum,
            decay=max(g.get("weight_decay", 0.0) for g in groups),
        )
        scheduler = getattr(trainer, "scheduler", None)
        if scheduler is not None:
            trainer.optimizer = optimizer   # LambdaLR wants the torch optimizer
            try:
                trainer._setup_scheduler()
                trainer.scheduler.last_epoch = scheduler.last_epoch
            finally:
                trainer.optimizer = handle  # the ledger handle, updated by the caller
        return optimizer

    # -- after a load ----------------------------------------------------
    def mark_stale(self) -> None:
        self._stale = True

    def sync(self) -> None:
        """Bring the EMA shadow, the scheduler and the neuron freezes to the
        weights that were just loaded. No-op when nothing was."""
        if not self._stale:
            return
        self._stale = False
        trainer = self.trainer
        # A neuron-level freeze puts the values it holds back before every
        # forward: they must be the loaded run's, not the previous one's.
        for module in self.inner.modules():
            hook = FrozenRows.of(module)
            if hook is not None:
                hook.recapture(module)
        ema = getattr(trainer, "ema", None)
        if ema is not None:
            # Left alone, UL would keep validating (and saving) the previous
            # run's average for thousands of steps.
            ema.ema.load_state_dict(self.inner.state_dict())
            if hasattr(ema, "_pairs"):
                ema._pairs = None   # recent UL keeps the tensors it averages
            mirror_projection(ema.ema)
        scheduler = getattr(trainer, "scheduler", None)
        if scheduler is not None:
            initial = [g.get("initial_lr") for g in trainer.optimizer.param_groups]
            if len(initial) == len(scheduler.base_lrs) and None not in initial:
                scheduler.base_lrs = initial
        self._check_classes()

    def _check_classes(self) -> None:
        """A run with fewer classes than the loaded dataset can be looked at,
        not trained: UL's loss would index past the model's classes."""
        have = getattr(self.inner, "nc", None)
        need = (getattr(self.trainer, "data", None) or {}).get("nc")
        if isinstance(have, int) and isinstance(need, int) and have < need:
            reason = f"{_HOLD} ({have}) than the current dataset has ({need})"
            logger.warning(f"{reason}: it can be inspected, but training stays paused until "
                           "a run that fits this dataset is loaded.")
            pause_controller.hold(reason)
        elif pause_controller.held_reason().startswith(_HOLD):
            pause_controller.release()


def _active_restorer(model) -> Optional[RunRestorer]:
    """The active trainer's restorer, if *model* is that trainer's."""
    restorer = RunRestorer._active
    return restorer if restorer is not None and resolve_module(model) is restorer.inner else None


def _describe_active_model(model) -> Optional[Dict[str, Any]]:
    restorer = _active_restorer(model)
    return restorer.describe() if restorer is not None else None


def _rebuild_active_model(spec: Dict[str, Any]) -> Optional[ModelInterface]:
    restorer = _active_restorer(ledgers.get_model())
    return restorer.rebuild(spec) if restorer is not None else None


def _on_experiment_loaded(_exp_hash, _root_dir) -> None:
    restorer = _active_restorer(ledgers.get_model())
    if restorer is not None:
        restorer.mark_stale()
        restorer.sync()
