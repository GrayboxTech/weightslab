"""What a checkpoint restore must not break: the model and the optimizer when a
run does not fit them, the step in flight, and the runs only known by their
weight files."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch as th
import yaml
from torch import nn

import weightslab.proto.experiment_service_pb2 as pb2
from weightslab.backend import ledgers
from weightslab.backend.model_interface import ModelInterface
from weightslab.backend.optimizer_interface import OptimizerInterface
from weightslab.components.checkpoint_manager import CheckpointManager
from weightslab.components.global_monitoring import weightslab_rlock
from weightslab.trainer.services import experiment_service
from weightslab.trainer.services.experiment_service import ExperimentService


class _LedgerTest(unittest.TestCase):
    def setUp(self):
        ledgers.clear_all()
        self.addCleanup(ledgers.clear_all)
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class TestStateOfAnotherModel(_LedgerTest):
    def _model(self, hidden):
        ledgers.register_checkpoint_manager(CheckpointManager(root_log_dir=str(self.root)))
        net = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, hidden), nn.Linear(hidden, 2))
        return ModelInterface(net, skip_previous_auto_load=True)

    def test_weights_that_do_not_fit_change_nothing(self):
        # The first layer fits: torch alone copies it, then raises.
        other = self._model(8)
        other.current_step = 7
        model = self._model(16)
        before = {k: v.clone() for k, v in model.model.state_dict().items()}
        with self.assertRaisesRegex(RuntimeError, "size mismatch: 1.weight"):
            model.load_state_dict(other.state_dict())
        for name, value in model.model.state_dict().items():
            self.assertTrue(th.equal(value, before[name]), name)
        self.assertEqual(int(model.get_age()), 0)

    def test_state_of_another_optimizer_changes_nothing(self):
        layer = nn.Linear(3, 3)

        def stepped(cls, **kwargs):
            optimizer = cls(layer.parameters(), **kwargs)
            layer(th.ones(1, 3)).sum().backward()
            optimizer.step()
            return optimizer

        for live, saved in ((stepped(th.optim.AdamW, lr=0.5), stepped(th.optim.SGD, lr=0.1, momentum=0.9)),
                            (stepped(th.optim.SGD, lr=0.1, momentum=0.9), stepped(th.optim.AdamW, lr=0.5))):
            with self.subTest(live=type(live).__name__):
                wrapped = OptimizerInterface(live, register=False)
                before = live.state_dict()
                with self.assertRaisesRegex(ValueError, f"not the state of this {type(live).__name__}"):
                    wrapped.load_state_dict(saved.state_dict())
                self.assertEqual(live.state_dict()["param_groups"], before["param_groups"])
                wrapped.step()      # and it still steps

    def test_own_state_still_loads(self):
        layer = nn.Linear(3, 3)
        live = OptimizerInterface(th.optim.SGD(layer.parameters(), lr=0.1), register=False)
        live.load_state_dict(th.optim.SGD(layer.parameters(), lr=0.3).state_dict())
        self.assertEqual(live.get_lr(), [0.3])


class TestCheckpointManagerFiles(_LedgerTest):
    RUN = "a" * 8 + "b" * 8 + "c" * 8

    def test_runs_only_known_by_their_weights_are_listed(self):
        models = self.root / "checkpoints" / "models" / self.RUN[8:16]
        models.mkdir(parents=True)
        for step in (100, 200):
            th.save({"step": step, "model_state_dict": {}}, models / f"{self.RUN}_step_{step:06d}.pt")
        (models / "not_a_run_step_000001.pt").write_bytes(b"")
        manager = CheckpointManager(root_log_dir=str(self.root), load_model=False, load_data=False)
        runs = {r["hash"]: r for r in manager.list_runs()}
        self.assertEqual(list(runs), [self.RUN])
        self.assertEqual(runs[self.RUN]["latest_weight_step"], 200)
        self.assertIsNotNone(manager._locate_experiment(self.RUN))

    def test_an_architecture_that_cannot_be_saved_leaves_no_file(self):
        manager = CheckpointManager(root_log_dir=str(self.root))
        manager.current_exp_hash = self.RUN
        model = nn.Linear(4, 4)
        model.lock = threading.Lock()
        with patch("weightslab.components.checkpoint_manager.dill.dump",
                   side_effect=lambda _m, f: f.write(b"half") and (_ for _ in ()).throw(TypeError("cannot pickle"))):
            self.assertIsNone(manager.save_model_architecture(model))
        self.assertEqual(list(manager.models_dir.rglob("*architecture*")), [])

    def test_only_an_empty_run_without_a_model_is_forgotten(self):
        manager = CheckpointManager(root_log_dir=str(self.root))
        empty, trained = "a" * 8 + "0" * 16, "d" * 8 + "0" * 16
        manager._write_manifest({"experiments": {
            empty: {}, trained: {"latest_weight_checkpoint": "x.pt"}, self.RUN: {}}, "latest_hash": empty})
        for run in (empty, trained, self.RUN, None):
            manager.forget_unstarted_run(run)
        left = yaml.safe_load(manager.manifest_file.read_text())["experiments"]
        self.assertEqual(sorted(left), sorted([trained, self.RUN]))


class TestRestoreWaitsForTheStepInFlight(unittest.TestCase):
    def _service(self, manager):
        service = ExperimentService.__new__(ExperimentService)
        service._ctx = MagicMock(components={"checkpoint_manager": manager, "trainer": None, "hyperparams": {}})
        service.data_service = None
        service._log_audit = MagicMock()
        return service

    def test_the_lock_is_held_while_loading(self):
        manager = MagicMock()
        taken_by_others = []

        def load_state(*_args, **_kwargs):
            def attempt():
                got = weightslab_rlock.acquire(timeout=0.1)
                taken_by_others.append(got)
                if got:
                    weightslab_rlock.release()
            thread = threading.Thread(target=attempt)
            thread.start()
            thread.join()
            return True

        manager.load_state.side_effect = load_state
        response = self._service(manager).RestoreCheckpoint(
            pb2.RestoreCheckpointRequest(experiment_hash="a" * 24), None)
        self.assertTrue(response.success, response.message)
        self.assertEqual(taken_by_others, [False])
        self.assertTrue(weightslab_rlock.acquire(timeout=1))    # and given back
        weightslab_rlock.release()

    def test_a_step_that_does_not_end_is_reported(self):
        manager = MagicMock()
        with patch.object(experiment_service, "try_acquire_rlock", return_value=False):
            response = self._service(manager).RestoreCheckpoint(
                pb2.RestoreCheckpointRequest(experiment_hash="a" * 24), None)
        self.assertFalse(response.success)
        self.assertIn("try again", response.message)
        manager.load_state.assert_not_called()


if __name__ == "__main__":
    unittest.main()
