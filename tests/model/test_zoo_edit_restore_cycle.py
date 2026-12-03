"""Edit, retrain and restore, on every model of the baseline zoo.

The Studio cycle the user goes through, end to end with a real
CheckpointManager: train run A, edit the architecture (prune / add neurons on
a random layer that can change, or freeze / perturb / reset one, through the
Modeling tab's ``edit_layer``: every edit must start a new run, noted with
what was edited),
resume and train run B, restore A, change a hyperparameter and train run C,
then restore B. Every restore must give back that run's architecture AND its
weights where it stopped -- never weights of another architecture -- and the
model must keep training afterwards.

The edits are random but seeded per model (``EDIT_SEED``), so a failure
names the model and replays the same edit.
"""
import inspect
import os
import random
import shutil
import tempfile
import unittest
from unittest import mock

import torch as th
import torch.nn as nn

from weightslab.backend import ledgers
from weightslab.backend.model_interface import ModelInterface
from weightslab.backend.optimizer_interface import OptimizerInterface
from weightslab.components import model_representation as mr
from weightslab.components.checkpoint_manager import CheckpointManager

try:  # own CI job (test-modeling): these sweeps alone outlast the main test job
    import pytest
    pytestmark = pytest.mark.modeling_sweep
except ImportError:  # unittest runs need no marker
    pass

try:
    from weightslab.examples.utils.baseline_models.pytorch import models as zoo
except Exception:  # pragma: no cover - example data, not a hard dependency
    zoo = None

# Constructor arguments needed / a trainer that loads COCO on forward.
SKIP = {"FlexibleCNNBlock", "Yolov11"}
SMALL = 64
EDIT_SEED = 1234
STEPS = 2


class _NoLock:
    def acquire(self, timeout=None):
        return True

    def release(self):
        pass


def setUpModule():
    global _lock_patch
    _lock_patch = mock.patch("weightslab.components.global_monitoring.weightslab_rlock", _NoLock())
    _lock_patch.start()


def tearDownModule():
    _lock_patch.stop()
    ledgers.clear_all()


def _sample(model: nn.Module) -> th.Tensor:
    """One batch of 2 the model accepts (token ids for a language model,
    spatially shrunk to SMALL px where the model allows)."""
    g = th.Generator().manual_seed(0)
    shape = tuple(model.input_shape)[1:]
    vocab = getattr(model, "vocab_size", None)
    if vocab:
        return th.randint(0, int(vocab), (2,) + shape, generator=g)
    if len(shape) >= 3 and max(shape[1:]) > SMALL:
        small = (shape[0],) + tuple(min(s, SMALL) for s in shape[1:])
        try:
            model.eval()
            with th.no_grad():
                model(th.randn((1,) + small))
            shape = small
        except Exception:
            pass
    return th.randn((2,) + shape, generator=g)


def _loss(out) -> th.Tensor:
    if isinstance(out, th.Tensor):
        return out.float().pow(2).mean() if out.is_floating_point() else th.zeros(())
    if isinstance(out, dict):
        out = list(out.values())
    if isinstance(out, (list, tuple)):
        parts = [_loss(v) for v in out]
        parts = [p for p in parts if p.requires_grad]
        return sum(parts) if parts else th.zeros(())
    return th.zeros(())


def discover():
    found = []
    for name, obj in vars(zoo).items():
        if not (inspect.isclass(obj) and issubclass(obj, nn.Module)):
            continue
        if obj.__module__ != zoo.__name__ or name in SKIP:
            continue
        try:
            model = obj()
        except Exception:
            continue
        if getattr(model, "input_shape", None):
            found.append((name, obj))
    only = os.environ.get("WL_ZOO_ONLY")   # debugging: a comma-separated subset
    if only:
        found = [row for row in found if row[0] in only.split(",")]
    return sorted(found, key=lambda row: row[0])


def _state(model) -> dict:
    """Parameters and buffers, detached copies (what a restore must give back)."""
    return {k: v.detach().clone() for k, v in model.state_dict().items() if isinstance(v, th.Tensor)}


@unittest.skipIf(zoo is None, "baseline model zoo unavailable")
class TestZooEditRestoreCycle(unittest.TestCase):
    def tearDown(self):
        ledgers.clear_all()

    def test_edit_retrain_restore_on_every_zoo_model(self):
        models = discover()
        if not os.environ.get("WL_ZOO_ONLY"):
            self.assertGreater(len(models), 20)
        for name, cls in models:
            with self.subTest(model=name):
                root = tempfile.mkdtemp(prefix=f"wl_cycle_{name}_")
                try:
                    self._cycle(name, cls, root)
                finally:
                    ledgers.clear_all()
                    shutil.rmtree(root, ignore_errors=True)

    def test_every_edit_op_starts_a_noted_run(self):
        """Each op of the Modeling tab, on NanoGPT and a CNN: a new run, noted."""
        models = dict(discover())
        for name in ("NanoGPT", "FashionCNN"):
            for op in ("freeze", "perturb", "reset", "prune", "add"):
                with self.subTest(model=name, op=op):
                    root = tempfile.mkdtemp(prefix=f"wl_op_{name}_{op}_")
                    try:
                        self._cycle(name, models[name], root, force_op=op)
                    finally:
                        ledgers.clear_all()
                        shutil.rmtree(root, ignore_errors=True)

    # -- one model ----------------------------------------------------------
    def _cycle(self, name, cls, root, force_op=None):
        th.manual_seed(0)
        rng = random.Random(f"{EDIT_SEED}-{name}")
        net = cls()
        x = _sample(net)
        ledgers.clear_all()
        hp = {"experiment_name": name, "optimizer": {"lr": 1e-3}}
        ledgers.register_hyperparams(hp)
        manager = CheckpointManager(root_log_dir=root, load_model=False, load_config=False, load_data=False)
        ledgers.register_checkpoint_manager(manager)
        model = ModelInterface(net, dummy_input=x[:1], compute_dependencies=True,
                               skip_previous_auto_load=True, log_model_signals=False)
        ledgers.register_model(model)
        OptimizerInterface(th.optim.Adam(model.parameters(), lr=1e-3))   # registers itself
        self.model = model

        # Run A
        hash_a = self._resume(manager)
        self._train(x)
        a_state = _state(ledgers.get_model())

        # A random edit, any of the Modeling tab's (the run is paused, as in the Studio)
        op, message = self._random_edit(name, rng, x, force_op)
        edited_shapes = {k: tuple(v.shape) for k, v in _state(ledgers.get_model()).items()}

        # Run B: the edited architecture
        hash_b = self._resume(manager)
        # Every edit starts a new run -- freeze / perturb / reset as add / prune --
        # whose note says what was edited.
        self.assertNotEqual(hash_b[8:-8], hash_a[8:-8], f"{name}: {op} did not start a new run")
        notes = manager._load_manifest()["experiments"][hash_b].get("notes") or ""
        self.assertIn(message, notes, f"{name}: run B's note does not list the {op}")
        self._train(x)
        b_state = _state(ledgers.get_model())
        self.assertEqual({k: tuple(v.shape) for k, v in b_state.items()}, edited_shapes)

        # Restore A: its architecture and its weights where it stopped
        self.assertTrue(manager.load_state(hash_a, load_logger=False, load_data=False),
                        f"{name}: restoring run A failed ({manager.error_loading_checkpoint})")
        self._assert_state(name, "A", a_state)
        self._train(x)   # trains after the restore (optimizer rebound)

        # Run C: a hyperparameter change on A's architecture
        ledgers.get_hyperparams()["optimizer"]["lr"] = 5e-4
        hash_c = self._resume(manager)
        self.assertNotIn(hash_c, (hash_a, hash_b), f"{name}: the HP change made no new run")
        # (its model hash differs from A's: it starts from A's restored step)
        self.assertEqual({k: tuple(v.shape) for k, v in _state(ledgers.get_model()).items()},
                         {k: tuple(v.shape) for k, v in a_state.items()},
                         f"{name}: run C should keep A's architecture")
        self._train(x)

        # Restore B: the edited architecture and its weights where it stopped
        self.assertTrue(manager.load_state(hash_b, load_logger=False, load_data=False),
                        f"{name}: restoring run B failed ({manager.error_loading_checkpoint})")
        self._assert_state(name, "B", b_state)
        self._train(x)

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _resume(manager) -> str:
        """What pressing Play does: compute the run, write pending changes."""
        manager.update_experiment_hash(first_time=True)
        manager.save_pending_changes()
        return manager.current_exp_hash

    def _train(self, x):
        model = ledgers.get_model()
        optimizer = ledgers.get_optimizer()
        model.train()
        before = [p.detach().clone() for p in model.parameters() if p.requires_grad]
        for _ in range(STEPS):
            optimizer.zero_grad()
            loss = _loss(model(x))
            if loss.requires_grad:
                loss.backward()
            optimizer.step()
            model.increase_age()
        after = [p.detach() for p in model.parameters() if p.requires_grad]
        self.assertTrue(any(not th.equal(a, b) for a, b in zip(before, after)),
                        "a training step after the restore changed no parameter (optimizer not rebound?)")

    def _random_edit(self, name, rng, x, force_op=None):
        model = ledgers.get_model()
        rep = mr.ModelRepresentationManager()
        loaders = {}
        nodes = mr_arch_nodes(rep, model, loaders)
        editable = [n for n in nodes if "perturb" in n.get("supported_ops", ())]
        self.assertTrue(editable, f"{name}: no layer can be edited")
        rng.shuffle(editable)
        for node in editable:
            ops = [o for o in ((force_op,) if force_op else ("add", "prune", "freeze", "perturb", "reset"))
                   if o in node.get("supported_ops", ())]
            if not ops:
                continue
            op = rng.choice(ops)
            n_out = int(node.get("output_neurons") or 2)
            count = rng.randint(1, 3)
            indices = sorted(rng.sample(range(max(1, n_out)), min(count, max(1, n_out - 1))))
            try:
                if op == "reset" and rng.random() < 0.5:
                    indices = []          # the whole layer
                result = mr.edit_layer(model, node["id"], op, neuron_indices=indices, count=count,
                                       manager=rep, ratio=0.5)
                return op, result["message"]
            except ValueError:
                continue   # this layer refuses this edit: try another one
        self.fail(f"{name}: no random edit applied")

    def _assert_state(self, name, run, expected):
        got = _state(ledgers.get_model())
        self.assertEqual({k: tuple(v.shape) for k, v in got.items()},
                         {k: tuple(v.shape) for k, v in expected.items()},
                         f"{name}: run {run} restored with another architecture")
        # Neuron usage counters (``*_dataset_tracker.*``) are not weights: the
        # Modeling tab's graph trace (one eval forward before the edit) adds to
        # them. Their shapes are checked above.
        differ = [k for k in expected if "_dataset_tracker." not in k
                  and not th.allclose(got[k].float(), expected[k].float())]
        self.assertFalse(differ, f"{name}: run {run} restored with other weights: {differ[:5]}")


def mr_arch_nodes(rep, model, loaders):
    arch = rep.architecture(model, loaders)
    return [n for n in arch["nodes"] if n["kind"] == "layer" and n.get("executed")]


if __name__ == "__main__":
    unittest.main()
