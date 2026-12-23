"""WL-aware UL trainers — DetectionTrainer / SegmentationTrainer subclasses
that wire WL through the canonical pattern.

What these trainers do for you:
  * Build both `train_loader` and `test_loader` through
    `wl.watch_or_edit(flag='data', loader_name=...)` so each split has its
    own `DataSampleTrackingWrapper` with a disjoint uid range — no
    cross-origin collisions in the shared ledger.
  * Register the optimizer and model with WL on `on_train_start`.
  * Install per-sample TRAIN signals (cls/box/dfl per image + live NMS
    predictions overlay).
  * Install per-sample VAL signals (per-image IoU + AP@0.5 + post-NMS
    predictions overlay).
  * Ship aggregate train losses + val metrics (P/R/mAP50/mAP50-95/fitness)
    as curves through WL channels.
  * Wrap each train/val batch in WL's training/testing guard contexts.

Two public trainers, one shared wiring mixin:
  * `WLAwareTrainer`            — `detect` task (YOLO*n.pt).
  * `WLAwareSegmentationTrainer` — `segment` task (YOLO*n-seg.pt). Reuses the
    detection signal pack: `v8SegmentationLoss` calls the same
    `get_assigned_targets_and_loss` sync point, `Segment` subclasses `Detect`,
    and `SegmentationValidator._process_batch(preds, batch)` matches the
    val-IoU tap — so per-sample box/cls/dfl + box-IoU flow unchanged. Masks are
    trained on (they ride through the collate) but tracked at the bbox level;
    per-sample mask signals/overlays are a future addition. Segmentation-only
    overlay quirks are absorbed by `_ship_round`'s best-effort guards.

Aggregate curves shipped via UL callbacks:
  * `train/{box,cls,dfl}` (+ `train/seg` for segmentation) from
    `trainer.loss_items`
  * `val/{precision,recall,mAP50,mAP50-95,fitness}` (+ mask `(M)` variants for
    segmentation) from `validator.metrics.results_dict`
"""
from __future__ import annotations

import torch
from torch.nn import Identity

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.models.yolo.segment import SegmentationTrainer

import weightslab as wl
from weightslab.backend import ledgers
from weightslab.components.global_monitoring import pause_controller
from weightslab.projection import mirror_projection
from weightslab.projection.parametric_umap import resolve_module

from .collate import wl_ul_dict_collate
from .dataset import WLAwareDataset, WLAwareSegmentationDataset
from .restore import RunRestorer
from .signals import detection_criterion, install_per_sample_val_signals


# ─── per-task wiring config ─────────────────────────────────────────────
# `loss_items` per task — a dict keyed "<name>_loss" on UL >= 8.4.15x, a
# flat tensor in this same order before that (drives channel names, and the
# index mapping on the tensor path):
#   detect : (box, cls, dfl)
#   segment: (box, seg, cls, dfl, sem)  ← we ship the first four; sem is 0 for
#            models without a semantic head.
# A model without distribution bins (YOLO26) has an `l1_loss` where the others
# have `dfl_loss`: see `_train_loss_names`.
_WL_TRAIN_LOSS_NAMES = {
    "detect": ("box", "cls", "dfl"),
    "segment": ("box", "seg", "cls", "dfl"),
}

# (results_dict key -> WL channel key). Segmentation adds the mask `(M)` metrics
# alongside the box `(B)` ones.
_WL_VAL_METRICS = {
    "detect": (
        ("metrics/precision(B)", "val/precision"),
        ("metrics/recall(B)", "val/recall"),
        ("metrics/mAP50(B)", "val/mAP50"),
        ("metrics/mAP50-95(B)", "val/mAP50-95"),
        ("fitness", "val/fitness"),
    ),
    "segment": (
        ("metrics/precision(B)", "val/precision"),
        ("metrics/recall(B)", "val/recall"),
        ("metrics/mAP50(B)", "val/mAP50"),
        ("metrics/mAP50-95(B)", "val/mAP50-95"),
        ("metrics/precision(M)", "val/precision_mask"),
        ("metrics/recall(M)", "val/recall_mask"),
        ("metrics/mAP50(M)", "val/mAP50_mask"),
        ("metrics/mAP50-95(M)", "val/mAP50-95_mask"),
        ("fitness", "val/fitness"),
    ),
}


def _train_loss_names(task, criterion):
    """The task's loss names, for the model *criterion* belongs to."""
    names = _WL_TRAIN_LOSS_NAMES[task]
    if not getattr(criterion, "use_dfl", True):
        names = tuple("l1" if n == "dfl" else n for n in names)
    return names


def _embedding_layer(model):
    """The layer the live projection reads on a UL model: the last block before
    the head (``model.model[-2]``, the P5 neck output for YOLO detect/segment),
    whose output is pooled over H x W. Same layer UL's own ``YOLO.embed()``
    pools. ``None`` when *model* is not a UL layer stack (auto-pick then).

    Passed explicitly because the auto-pick ("input of the last conv") lands
    in the head, on one scale's class branch at best -- and before frozen
    layers were skipped, on the DFL box decoder, which training never runs.
    """
    layers = getattr(model, "model", None)
    if isinstance(layers, torch.nn.Sequential) and len(layers) >= 2:
        return layers[-2]
    return None


class _WLTrainerMixin:
    """Shared WL callback wiring + dataloader construction for UL trainers.

    Concrete subclasses set two class attributes:
      * `_WL_TASK`        — "detect" | "segment"
      * `_WL_DATASET_CLS` — the `WLAwareDataset` subclass to re-class the
                            UL-built dataset onto.
    """

    _WL_TASK = "detect"
    _WL_DATASET_CLS = WLAwareDataset

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        task = self._WL_TASK
        val_metrics = _WL_VAL_METRICS[task]
        state = {"channels": {}, "restorer": None, "validating": False}

        def _register_train_channels():
            # Also after a restore: another model may report other losses.
            ch = state["channels"]
            names = _train_loss_names(task, detection_criterion(state["restorer"].inner))
            for n in names:
                if f"train/{n}" not in ch:
                    ch[f"train/{n}"] = wl.watch_or_edit(
                        Identity(), flag="loss", name=f"train/{n}", log=True,
                    )
            return names

        def _register_channels():
            _register_train_channels()
            ch = state["channels"]
            for _ul_key, wl_key in val_metrics:
                ch[wl_key] = wl.watch_or_edit(
                    Identity(), flag="metric", name=wl_key, log=True,
                )

        def _open_run():
            """Give the run its full hash when training was already started.

            `wl.start_training()` before `YOLO(...).train(...)` opens the run
            when nothing is registered yet but the hyperparameters, i.e. as
            `<hp>-00000000-00000000`. Everything is known now, and no step has
            run: carry on under the real hash, and forget the empty one."""
            manager = ledgers.get_checkpoint_manager()
            if manager == None or pause_controller.is_paused():  # noqa: E711 (ledger proxy)
                return
            manager.forget_unstarted_run(manager.current_exp_hash)
            manager.update_experiment_hash()
            manager.save_pending_changes()

        def _on_train_start(trainer):
            # The YOLO model itself, not the DDP / torch.compile wrapper.
            underlying = resolve_module(trainer.model)
            restorer = state["restorer"] = RunRestorer(
                trainer, ledgers.get_hyperparams().get('signals_cfg', {}))
            trainer.optimizer = wl.watch_or_edit(trainer.optimizer, flag="optimizer")
            embedding = _embedding_layer(underlying)
            trainer.model = wl.watch_or_edit(
                trainer.model, flag="model", forced_model_wrapping=True,
                **restorer.wrap_options(),
                **({"projection": {"layer": embedding}} if embedding is not None else {}),
            )
            # Validation runs on UL's EMA shadow, which `_setup_train` built
            # BEFORE this callback hooked the model -- so it carries no
            # projection hook, and no val sample would ever be placed.
            if getattr(trainer, "ema", None) is not None:
                mirror_projection(trainer.ema.ema)

            # Get signals configuration from ledger
            signals_cfg = ledgers.get_hyperparams().get('signals_cfg', {})
            restorer.install_signals()
            install_per_sample_val_signals(trainer.validator, signals_cfg)

            _register_channels()

            if int(trainer.model.get_age() or 0) > 0:
                # Wrapping auto-loaded this root's latest weights.
                restorer.mark_stale()
            _open_run()

            # Decorated function for evaluation mode using trainer hook init.
            @wl.eval_fn
            def _validate(loader):
                # Clean pause ctrl callbacks
                import copy
                raised_exc = None
                val_loader = trainer.validator.dataloader
                try:
                    restorer.sync()
                    trainer.validator.dataloader = loader
                    # validator(model=...) takes UL's *standalone* path, which
                    # wraps the model in AutoBackend and FUSES it in place
                    # (conv+bn -> conv with bias, bn deleted). Fusing the live
                    # EMA/model rewrites its state_dict keys, so the next
                    # trainer.ema.update(model) raises KeyError 'model.*.conv.bias'.
                    # Validate on a throwaway deep copy so the live EMA / training
                    # model are never mutated. (`restorer.inner` is the live model
                    # without the WL wrapper.)
                    src = trainer.ema.ema if trainer.ema else restorer.inner
                    eval_model = copy.deepcopy(src).eval()
                    trainer.validator(model=eval_model)
                except Exception as e:
                    raised_exc = e
                finally:
                    trainer.validator.dataloader = val_loader # Reset val loader
                    if state["validating"]:
                        # It failed inside a batch: UL runs no "batch end" then,
                        # and the lock stayed taken for the rest of the run.
                        _on_val_batch_end(trainer.validator)

                # Finally raise exc.
                if raised_exc is not None:
                    raise raised_exc

        def _on_train_batch_start(trainer):
            wl.guard_training_context.__enter__()
            state["restorer"].before_batch()    # a run may have been loaded meanwhile

        def _on_train_batch_end(trainer):
            ch = state["channels"]
            li = getattr(trainer, "loss_items", None)
            if li is not None and ch:
                train_loss_names = _register_train_channels()
                # UL >= 8.4.15x hands back a {name: 0-dim tensor} dict keyed
                # "box_loss"/"cls_loss"/...; older versions a flat tensor in
                # the same order. Take names when we have them, index when we
                # do not.
                if isinstance(li, dict):
                    values = [li.get(f"{n}_loss", li.get(n)) for n in train_loss_names]
                else:
                    values = [li[i:i+1] if i < li.numel() else None
                              for i in range(len(train_loss_names))]
                for n, v in zip(train_loss_names, values):
                    if v is not None:
                        ch[f"train/{n}"](v.detach().reshape(1))
            wl.guard_training_context.__exit__(None, None, None)

        def _on_val_batch_start(validator):
            wl.guard_testing_context.__enter__()
            state["validating"] = True

        def _on_val_batch_end(validator):
            state["validating"] = False
            wl.guard_testing_context.__exit__(None, None, None)

        def _on_val_end(validator):
            ch = state["channels"]
            md = getattr(validator, "metrics", None)
            rd = getattr(md, "results_dict", None) if md is not None else None
            if not rd or not ch:
                return
            for ul_key, wl_key in val_metrics:
                if ul_key in rd and wl_key in ch:
                    ch[wl_key](torch.tensor([float(rd[ul_key])]))

        self.add_callback("on_train_start", _on_train_start)
        self.add_callback("on_train_batch_start", _on_train_batch_start)
        self.add_callback("on_train_batch_end", _on_train_batch_end)
        self.add_callback("on_val_batch_start", _on_val_batch_start)
        self.add_callback("on_val_batch_end", _on_val_batch_end)
        self.add_callback("on_val_end", _on_val_end)

    def validate(self):
        # UL's metrics.process does np.concatenate([]) → ValueError when val
        # is fully discarded. WL's sampler subtracts deny-listed uids in __len__,
        # so loader len reflects the active set. ({}, 0.0) unpacks cleanly into
        # UL's `{**self.metrics, ...}` which (None, None) does not.
        if len(self.test_loader) == 0:
            print("[%s] val skipped: all val samples are discarded"
                  % type(self).__name__, flush=True)
            return {}, 0.0
        return super().validate()

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        dataset.__class__ = self._WL_DATASET_CLS
        is_train = (mode == "train")

        # Get data configuration from ledger
        data_cfg = ledgers.get_hyperparams()
        loader_name = "train_loader" if is_train else (data_cfg.get('data', {}).get('loader_name', 'val_loader') if not isinstance(data_cfg.get('data'), str) else 'val_loader')
        cfg = data_cfg.get('data', {}).get(loader_name, {}) if not isinstance(data_cfg.get('data'), str) else {}

        # Respect ledger-configured rect mode. Default False so val and train
        # share the same square letterbox geometry — UL otherwise hardcodes
        # rect=True for val, giving non-square per-batch padding that differs
        # from train.
        dataset.rect = cfg.get('rect', False)
        loader = wl.watch_or_edit(
            dataset,
            flag="data",
            loader_name=loader_name,
            batch_size=cfg.get('batch_size', batch_size),
            shuffle=is_train,
            num_workers=cfg.get('num_workers', 0),
            drop_last=cfg.get('drop_last', False),
            is_training=is_train,
            compute_hash=cfg.get('compute_hash', False),
            collate_fn=wl_ul_dict_collate,
            preload_labels=cfg.get('preload_labels', True),
            preload_metadata=cfg.get('preload_metadata', True),
        )

        # NOTE: no `reset` shim needed here. `loader` is a ledger Proxy whose
        # __getattr__ raises AttributeError for missing attrs;
        # DataLoaderInterface.reset() provides the real Ultralytics-compatible
        # implementation that the proxy forwards to.
        return loader


class WLAwareTrainer(_WLTrainerMixin, DetectionTrainer):
    """WL-aware YOLO **detection** trainer. Drop-in for `YOLO(...).train(trainer=...)`."""

    _WL_TASK = "detect"
    _WL_DATASET_CLS = WLAwareDataset


class WLAwareSegmentationTrainer(_WLTrainerMixin, SegmentationTrainer):
    """WL-aware YOLO **segmentation** trainer. Drop-in for `YOLO(...-seg.pt).train(trainer=...)`.

    See the module docstring: reuses the detection signal pack; masks train but
    are tracked at the bbox level for now.
    """

    _WL_TASK = "segment"
    _WL_DATASET_CLS = WLAwareSegmentationDataset
