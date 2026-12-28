"""Several Ultralytics runs under one root: loading another run while training,
and the Modeling tab on the live model.

Real `WLAwareTrainer` runs (CPU, untrained nano models from the bundled yaml, a
generated 6-image dataset, no download), driven from a callback of the training
loop through the RPCs the Studio calls. Each run is its own "process": the
ledger is cleared in between. Skipped when ultralytics is not installed.
"""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch as th

os.environ.setdefault("YOLO_OFFLINE", "true")
try:
    import ultralytics  # noqa: F401
    HAS_UL = True
except Exception:  # pragma: no cover - optional dependency
    HAS_UL = False

import weightslab as wl
import weightslab.proto.experiment_service_pb2 as pb2
from weightslab.backend import ledgers
from weightslab.components.global_monitoring import pause_controller
from weightslab.trainer.experiment_context import ExperimentContext
from weightslab.trainer.services.experiment_service import ExperimentService


class _Stop(Exception):
    """Ends a training loop from its callback."""


def _write_dataset(root: Path, names) -> str:
    """6 images (4 train, 2 val) of a bright box on noise, YOLO layout."""
    from PIL import Image
    rng = np.random.default_rng(0)
    for i in range(6):
        split = "train" if i < 4 else "val"
        for kind in ("images", "labels"):
            (root / kind / split).mkdir(parents=True, exist_ok=True)
        img = rng.integers(0, 80, (64, 64, 3), dtype=np.uint8)
        img[16:48, 12:44] = 230
        Image.fromarray(img).save(root / "images" / split / f"{i}.png")
        (root / "labels" / split / f"{i}.txt").write_text(f"{i % len(names)} 0.4375 0.5 0.5 0.5\n")
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
                    + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    return str(yaml)


@unittest.skipUnless(HAS_UL, "ultralytics is not installed")
class TestUltralyticsRuns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="wl-ul-"))
        cls.data = _write_dataset(cls.tmp / "three", ["a", "b", "c"])
        cls.data_two = _write_dataset(cls.tmp / "two", ["a", "b"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=self.tmp))
        self._new_process()

    def tearDown(self):
        self._new_process()

    @staticmethod
    def _new_process():
        manager = ledgers.get_checkpoint_manager()
        if manager != None:  # noqa: E711 (ledger proxy)
            manager.flush_logger_to_disk()
            logger = ledgers.get_logger()
            if logger is not None and hasattr(logger, "stop_background_flush"):
                logger.stop_background_flush()
        ledgers.clear_all()
        pause_controller.release()
        pause_controller._event.clear()
        # wl keeps the dataframe manager in a module global.
        import weightslab.src as src
        if hasattr(src, "DATAFRAME_M"):
            src.DATAFRAME_M = None

    # -- one training ----------------------------------------------------
    def _train(self, at, lr=0.01, model="yolo11n.yaml", data=None, start_first=False, **train_args):
        """Train until *at* (``{step: fn(trainer)}``) is exhausted. A step is
        the model's age, or the first batch after it; each fn runs in the
        training loop, between two batches, as an RPC does on a paused one."""
        from ultralytics import YOLO
        cfg = {
            "experiment_name": "ul", "root_log_dir": str(self.root), "device": "cpu", "lr": lr,
            "is_training": True, "experiment_dump_to_train_steps_ratio": 2,
            "checkpoint_manager": {"load_config": False},
            "data": {"train_loader": {"batch_size": 2}, "val_loader": {"batch_size": 2}},
        }
        wl.watch_or_edit(cfg, flag="hyperparameters", defaults=cfg)
        pending = dict(at)

        class Trainer(wl.WLAwareTrainer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.add_callback("on_train_start", self._go)
                self.add_callback("on_train_batch_end", self._step)

            @staticmethod
            def _go(_trainer):
                if not start_first:
                    wl.start_training()     # the Studio's Play button

            @staticmethod
            def _step(trainer):
                if int(trainer.model.get_age()) >= min(pending):
                    pending.pop(min(pending))(trainer)
                if not pending:
                    raise _Stop()

        if start_first:
            wl.start_training()
        args = dict(imgsz=64, epochs=50, batch=2, nbs=2, device="cpu", workers=0, plots=False,
                    amp=False, optimizer="SGD", lr0=lr, warmup_epochs=0, mosaic=0.0, erasing=0.0,
                    auto_augment=None, project=str(self.root), name="ul", exist_ok=True, verbose=False)
        with self.assertRaises(_Stop):
            YOLO(model).train(trainer=Trainer, data=data or self.data, **{**args, **train_args})
        return ledgers.get_checkpoint_manager().current_exp_hash

    @staticmethod
    def _service():
        ctx = ExperimentContext(exp_name=None)
        ctx.ensure_components()
        service = ExperimentService.__new__(ExperimentService)
        service._ctx = ctx
        service.data_service = None
        service._log_audit = lambda *a, **k: None
        return service

    def _restore(self, exp_hash):
        response = self._service().RestoreCheckpoint(
            pb2.RestoreCheckpointRequest(experiment_hash=exp_hash), None)
        return response.success, response.message

    @staticmethod
    def _saved_state(exp_hash):
        manager = ledgers.get_checkpoint_manager()
        name = manager._load_manifest()["experiments"][exp_hash]["latest_weight_checkpoint"]
        state = th.load(manager.models_dir / exp_hash[8:-8] / name, weights_only=False)["model_state_dict"]
        return {k: v for k, v in state.items() if isinstance(v, th.Tensor)}

    def _assert_live_weights(self, trainer, exp_hash):
        """The live model, and the EMA UL validates with, hold the run's weights."""
        saved = self._saved_state(exp_hash)
        for what, module in (("model", trainer.model), ("ema", trainer.ema.ema)):
            state = module.state_dict()
            different = [k for k, v in saved.items() if not th.equal(state[k].cpu(), v.cpu())]
            self.assertEqual(different, [], f"{what} does not hold the weights of {exp_hash}")

    # -- loading another run ----------------------------------------------
    def _restore_then_resume(self, first, second):
        """Run *first*, then in a new process *second*, loading *first* back
        in its middle and training on. Returns what was seen."""
        seen = {}
        run_a = self._train({2: lambda t: None}, **first)
        self._new_process()

        def load(trainer):
            seen["run_b"] = ledgers.get_checkpoint_manager().current_exp_hash
            wl.pause_training()
            seen["restored"] = self._restore(run_a)
            self.assertTrue(seen["restored"][0], seen["restored"][1])
            self._assert_live_weights(trainer, run_a)
            seen["before"] = {k: v.clone() for k, v in trainer.model.state_dict().items()
                              if isinstance(v, th.Tensor)}
            self.assertEqual(int(trainer.model.get_age()), 2)
            wl.start_training()

        def finish(trainer):
            seen["run"] = ledgers.get_checkpoint_manager().current_exp_hash
            after = trainer.model.state_dict()
            seen["moved"] = [k for k, v in seen["before"].items()
                             if v.dtype.is_floating_point and "running" not in k and not th.equal(v, after[k])]
            live = {id(p) for p in trainer.model.parameters()}
            seen["optimizer_live"] = all(id(p) in live for g in trainer.optimizer.param_groups for p in g["params"])
            seen["groups"] = [g.get("param_group") for g in trainer.optimizer.param_groups]
            logger = ledgers.get_logger()
            seen["last_step"] = {s: hi for s, _lo, hi in logger.run_signal_segments(seen["run"])}

        self._train({2: load, 5: finish}, **second)
        seen["run_a"] = run_a
        return seen

    def _assert_trains_on(self, seen):
        self.assertEqual(seen["run"], seen["run_a"])              # its own run goes on
        self.assertGreater(len(seen["moved"]), 100)                 # and really trains
        self.assertTrue(seen["optimizer_live"])
        self.assertEqual(sorted(seen["groups"]), ["bias", "bn", "weight"])
        for signal in ("train/box", "train/cls_per_sample", "train/box_per_sample"):
            self.assertGreater(seen["last_step"].get(signal, 0), 2, signal)

    def test_load_a_run_of_another_model_size(self):
        seen = self._restore_then_resume(
            dict(lr=0.01), dict(lr=0.02, model="yolo11s.yaml"))
        self.assertNotEqual(seen["run_a"][8:16], seen["run_b"][8:16])   # told apart
        self._assert_trains_on(seen)

    def test_load_a_run_with_more_classes(self):
        seen = self._restore_then_resume(
            dict(lr=0.01), dict(lr=0.02, data=self.data_two))
        self._assert_trains_on(seen)

    def test_load_a_run_of_another_family_trained_with_another_optimizer(self):
        # YOLO26: two heads, no DFL. Its SGD state must not break the AdamW here.
        seen = self._restore_then_resume(
            dict(lr=0.01, model="yolo26n.yaml"), dict(lr=0.002, optimizer="AdamW"))
        self._assert_trains_on(seen)

    def test_a_run_that_cannot_be_trained_here_loads_but_stays_paused(self):
        run_a = self._train({2: lambda t: None}, data=self.data_two)
        self._new_process()

        def check(trainer):
            run_b = ledgers.get_checkpoint_manager().current_exp_hash
            wl.pause_training()
            self.assertTrue(self._restore(run_a)[0])
            self._assert_live_weights(trainer, run_a)
            wl.start_training()
            self.assertTrue(pause_controller.is_paused())
            self.assertIn("fewer classes", pause_controller.held_reason())
            self.assertTrue(self._restore(run_b)[0])
            wl.start_training()
            self.assertFalse(pause_controller.is_paused())

        self._train({3: check}, lr=0.02)

    def test_a_failed_load_does_not_fail_the_next_ones(self):
        run_a = self._train({2: lambda t: None}, model="yolo11s.yaml")
        self._new_process()
        run_b = self._train({2: lambda t: None}, lr=0.02)
        self._new_process()

        def check(trainer):
            # A run saved before checkpoints said how to rebuild their model.
            manager = ledgers.get_checkpoint_manager()
            for path in manager.models_dir.glob(f"*/{run_a}_step_*.pt"):
                checkpoint = th.load(path, weights_only=False)
                checkpoint.pop("model_spec", None)
                th.save(checkpoint, path)
            wl.pause_training()
            ok, message = self._restore(run_a)
            self.assertFalse(ok)
            self.assertIn("another model", message)
            ok, message = self._restore(run_b)
            self.assertTrue(ok, message)
            self._assert_live_weights(trainer, run_b)

        self._train({4: check}, lr=0.03)

    def test_a_refused_load_leaves_the_training_as_it_was(self):
        # Refused after its weights were read: a file of another part is missing.
        run_a = self._train({2: lambda t: None}, model="yolo11s.yaml")
        self._new_process()

        def check(trainer):
            manager = ledgers.get_checkpoint_manager()
            (manager.hp_dir / run_a[:8] / f"{run_a[:8]}_config.yaml").unlink()
            wl.pause_training()
            ema = trainer.ema.ema
            before = {k: v.clone() for k, v in ema.state_dict().items() if isinstance(v, th.Tensor)}
            ok, message = self._restore(run_a)
            self.assertFalse(ok)
            self.assertIn("Nothing was changed", message)
            self.assertIs(trainer.ema.ema, ema)
            self.assertTrue(all(th.equal(v, before[k]) for k, v in ema.state_dict().items() if k in before))
            wl.start_training()

        self._train({2: check, 4: lambda t: None}, lr=0.02)

    def test_a_frozen_layer_does_not_follow_into_the_loaded_run(self):
        from weightslab.components import model_representation as mr
        manager = mr.ModelRepresentationManager()
        run_a = self._train({2: lambda t: None})
        self._new_process()

        def check(trainer):
            mr.edit_layer(ledgers.get_model(), "model.0.conv", "freeze", manager=manager)
            mr.edit_layer(ledgers.get_model(), "model.1.conv", "freeze", [0, 3], manager=manager)
            wl.pause_training()
            self.assertTrue(self._restore(run_a)[0])
            inner = mr.resolve_inner(trainer.model)
            self.assertTrue(inner.model[0].conv.weight.requires_grad)
            wl.start_training()

        self._train({3: check, 4: lambda t: self.assertEqual(
            mr._frozen_neurons(mr.resolve_inner(t.model).model[1].conv, False)[1], 0)}, lr=0.02)
        # No architecture file that could not be written, or half of one.
        self.assertEqual(list((self.root / "checkpoints" / "models").rglob("*.pkl*")), [])

    def test_run_started_before_the_model_exists_is_recorded(self):
        run = self._train({2: lambda t: None}, start_first=True)
        self.assertNotIn("00000000", run)
        experiments = ledgers.get_checkpoint_manager()._load_manifest()["experiments"]
        self.assertEqual(list(experiments), [run])     # and no empty <hp>0000000000000000 run
        self.assertEqual(experiments[run]["latest_weight_step"], 2)

    # -- Modeling ----------------------------------------------------------
    def _check_modeling(self, trainer):
        from weightslab.components import model_representation as mr
        manager = mr.ModelRepresentationManager()
        model = ledgers.get_model()
        loaders = ledgers.get_dataloaders(ledgers.list_dataloaders())
        before = {k: v.clone() for k, v in model.state_dict().items() if isinstance(v, th.Tensor)}
        arch = manager.architecture(model, loaders)
        # The graph comes from a real forward, not from the declaration order.
        self.assertTrue(arch["traced"], arch.get("trace_message"))
        layers = [n for n in arch["nodes"] if n["kind"] == "layer"]
        self.assertGreater(sum(1 for n in layers if n["executed"]), 0.8 * len(layers))
        self.assertTrue({"backbone", "neck", "head"} <= {n["role"] for n in arch["nodes"]})

        ids = [str(i) for i in loaders["train_loader"].tracked_dataset.unique_ids][:2]
        status = manager.start(model, loaders, ids, ["train_loader"] * 2)
        session = manager.wait(status["session_id"], timeout=120)
        self.assertEqual((session.state, session.done), ("done", 2), session.message)
        details = mr.layer_details(model, loaders, "model.0.conv", manager=manager)
        self.assertTrue(details["success"], details.get("message"))
        self.assertTrue(details["previews"])
        # Looking at the model changed nothing in it.
        after = model.state_dict()
        self.assertEqual([k for k, v in before.items() if not th.equal(v, after[k])], [])
        self.assertTrue(mr.resolve_inner(model).training)

    def test_modeling_on_the_live_model(self):
        for name in ("yolo11n.yaml", "yolo26n.yaml"):
            with self.subTest(model=name):
                self._train({1: lambda t: wl.pause_training() or self._check_modeling(t)}, model=name)
                self._new_process()
                self.root = Path(tempfile.mkdtemp(dir=self.tmp))

    # -- YOLO26 per-sample signals --------------------------------------------
    def test_per_sample_signals_of_a_two_headed_model(self):
        def check(_trainer):
            logger = ledgers.get_logger()
            run = ledgers.get_checkpoint_manager().current_exp_hash
            signals = {s for s, _lo, _hi in logger.run_signal_segments(run)}
            self.assertLessEqual({"train/box", "train/cls", "train/l1", "train/cls_per_sample",
                                  "train/box_per_sample"}, signals)
            self.assertNotIn("train/dfl_per_sample", signals)

        self._train({3: check}, model="yolo26n.yaml")


    def test_export_gives_boxes_in_pixels_of_the_files(self):
        """The studio's boxes are relative to the letterboxed training image."""
        from PIL import Image
        from weightslab.export.collect import collect_image_annotations
        root = self.tmp / "wide"
        data = _write_dataset(root, ["a", "b", "c"])
        for path in sorted((root / "images").rglob("*.png")):    # 120 x 64, not square
            Image.open(path).resize((120, 64)).save(path)

        def check(_trainer):
            images = collect_image_annotations()
            self.assertEqual(sorted(i.filename for i in images), [f"{i}.png" for i in range(6)])
            for image in images:
                self.assertEqual((image.width, image.height), (120, 64))
                (box,) = image.boxes            # 0.4375 0.5 0.5 0.5 in the label file
                for got, want in zip((box.x1, box.y1, box.x2, box.y2), (22.5, 16, 82.5, 48)):
                    self.assertAlmostEqual(got, want, delta=1.0)
                self.assertIn(box.label, ("a", "b", "c"))

        self._train({1: check}, data=data)


@unittest.skipUnless(HAS_UL, "ultralytics is not installed")
class TestModelStructure(unittest.TestCase):
    def test_structure_round_trip_is_small_and_exact(self):
        """The classification branch keeps its pretrained width when only the
        number of classes changes, which `model.yaml` does not say."""
        from ultralytics.nn.tasks import DetectionModel
        from weightslab.integrations.ultralytics.restore import pack_structure, unpack_structure
        model = DetectionModel("yolo11n.yaml", nc=2, verbose=False)
        model.names = {0: "cat", 1: "dog"}
        model.load(DetectionModel("yolo11n.yaml", nc=80, verbose=False), verbose=False)
        blob = pack_structure(model)
        self.assertLess(len(blob), 1_000_000)
        rebuilt = unpack_structure(blob)
        self.assertEqual({k: v.shape for k, v in rebuilt.state_dict().items()},
                         {k: v.shape for k, v in model.state_dict().items()})
        rebuilt.load_state_dict(model.state_dict())
        self.assertEqual(rebuilt.names, model.names)
        x = th.rand(1, 3, 64, 64)
        with th.no_grad():
            self.assertTrue(th.equal(rebuilt.eval()(x)[0], model.eval()(x)[0]))

    def test_modeling_sees_through_torch_wrappers(self):
        """DDP / DataParallel (UL's multi-GPU trainer) and torch.compile."""
        from ultralytics.nn.tasks import DetectionModel
        from weightslab.components import model_representation as mr
        model = DetectionModel("yolo11n.yaml", nc=2, verbose=False)
        wrappers = []
        for cls in (th.nn.parallel.DistributedDataParallel, th.nn.DataParallel):
            # Not built for real: that takes a process group, or GPUs.
            wrapper = object.__new__(cls)
            th.nn.Module.__init__(wrapper)
            wrapper.module = model
            wrappers.append(wrapper)
        if sys.version_info < (3, 14):      # not supported by torch there (yet)
            wrappers.append(th.compile(model))
        for wrapped in wrappers:
            self.assertIs(mr.resolve_inner(wrapped), model)
        batch = {"img": th.randint(0, 255, (1, 3, 64, 64), dtype=th.uint8), "cls": th.zeros(1, 1)}
        images = mr._inputs_from_batch(batch, model)
        self.assertLessEqual(float(images.max()), 1.0)
        trace = mr.trace_architecture(model, images)
        self.assertTrue(trace.traced, trace.message)
        self.assertIn("model.0.conv", trace.calls)

    def test_half_precision_model(self):
        from ultralytics.nn.tasks import DetectionModel
        from weightslab.components import model_representation as mr
        model = DetectionModel("yolo11n.yaml", nc=2, verbose=False).half()
        images = mr._inputs_from_batch({"img": th.zeros((1, 3, 64, 64), dtype=th.uint8)}, model)
        self.assertEqual(images.dtype, th.float16)


if __name__ == "__main__":
    unittest.main()
