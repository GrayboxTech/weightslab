"""Experiments that wrap only some of hyperparameters, model and data.

The segment of an experiment hash whose component was never wrapped stays
"00000000" (a run without hyperparameters gets the hash of an empty config).
Such runs are recorded, listed, restored, resumed and merged like any other:
what was wrapped is saved and comes back, what was not is left alone, and a
file that should be there but is not is still a failure.

Everything goes through the services the Studio calls, on sessions wrapped with
the real ``wl.watch_or_edit``.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn
import yaml

import weightslab as wl
import weightslab.proto.experiment_service_pb2 as pb2
from weightslab.backend import ledgers
from weightslab.backend.logger import LoggerQueue
from weightslab.components.checkpoint_manager import CheckpointManager
from weightslab.components.experiment_hash import (
    UNWRAPPED_HASH, ExperimentHashGenerator, config_is_unwrapped, segment_is_unwrapped)
from weightslab.components.global_monitoring import guard_training_context, pause_controller
from weightslab.trainer.experiment_context import ExperimentContext
from weightslab.trainer.services.agent.agent import DataManipulationAgent
from weightslab.trainer.services.experiment_service import ExperimentService

ZERO = UNWRAPPED_HASH
EMPTY_HP = ExperimentHashGenerator()._hash_config({})
# Every way to wrap one or two of the three (h: hyperparameters, m: model, d: data)
PARTIAL = ("hm", "hd", "md", "h", "m", "d")


def end_session():
    """What the end of the process does: nothing goes on writing to its folder."""
    pause_controller.pause()
    lg = ledgers.get_logger()
    if lg != None:  # noqa: E711 -- an empty ledger Proxy equals None
        lg.stop_background_flush()
        lg.flush_to_disk()
        lg._conn.close()
    wl.clear_all()


class _Rpc:
    def is_active(self):
        return True

    def peer(self):
        return "test"


class _Points(torch.utils.data.Dataset):
    def __init__(self, n=16):
        self.x = torch.randn(n, 4, generator=torch.Generator().manual_seed(0))
        self.y = (self.x.sum(1) > 0).long()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], i, self.y[i]


class Session:
    """What one training script does: wrap *wraps*, train, and answer the Studio."""

    def __init__(self, root, wraps, lr=0.1, serve_first=False, **settings):
        end_session()
        self.root, self.wraps = Path(root), wraps
        self.context = ExperimentContext()
        torch.manual_seed(0)
        if 'h' in wraps:
            self.hp = wl.watch_or_edit(
                {"root_log_dir": str(root), "optimizer": {"lr": lr}, "experiment_dump_to_train_steps_ratio": 5,
                 **settings},
                flag="hyperparameters")
        if serve_first:
            # The Studio polls the hash and the resource monitor logs, before the
            # trainer has built its model and data
            assert self.manager.get_current_experiment_hash()
            wl.save_model_signals({"resource/cpu": 1.0}, step=0)
            wl.watch_or_edit(nn.CrossEntropyLoss(reduction="none"), flag="loss", signal_name="val/loss")(
                torch.zeros(2, 2), torch.zeros(2).long(), step=0)
        net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
        net.input_shape = (1, 4)
        self.model = wl.watch_or_edit(net, flag="model", device="cpu") if 'm' in wraps else net
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        if 'm' in wraps:
            self.optimizer = wl.watch_or_edit(self.optimizer, flag="optimizer")
        self.loader = (
            wl.watch_or_edit(_Points(), flag="data", loader_name="train_loader", batch_size=4, shuffle=False,
                             is_training=True)
            if 'd' in wraps else torch.utils.data.DataLoader(_Points(), batch_size=4))
        self.loss = wl.watch_or_edit(nn.CrossEntropyLoss(reduction="none"), flag="loss", signal_name="train/loss")
        self.service = ExperimentService(self.context)
        self.step = 0

    # -- the script -------------------------------------------------------
    def train(self, steps, resume=True, pass_step=True, pass_ids=None):
        """*steps* guarded steps, between a Play and a Pause of the Studio."""
        if resume:
            self.play()
        assert not pause_controller.is_paused(), "training did not resume"
        pass_ids = 'd' in self.wraps if pass_ids is None else pass_ids
        for _, (x, ids, y) in zip(range(steps), self._batches()):
            with guard_training_context:
                self.optimizer.zero_grad()
                logits = self.model(x)
                extra = {"batch_ids": ids} if pass_ids else {}
                if pass_step:   # what the docs ask for when no model is wrapped
                    extra["step"] = self.step
                self.loss(logits, y, preds=logits.argmax(1), **extra).mean().backward()
                self.optimizer.step()
                self.step += 1
        if resume:
            self.command(is_training=False)
        return self.hash

    def _batches(self):
        while True:
            yield from self.loader

    def change(self):
        """Make the next run another one, through something this script wraps."""
        if 'h' in self.wraps:
            self.hp["optimizer"]["lr"] = 0.05
        elif 'd' in self.wraps:
            self.discard(2)
        else:
            self.manager.record_model_edit("froze 1 layer")

    def discard(self, n, discarded=True):
        frame = self.frame()
        ids = [str(i) for i in sorted(frame.index.get_level_values(0))[:n]]
        self.context.ensure_components(force=True)
        self.service.data_service._slowUpdateInternals(force=True)
        response = self.service.data_service.EditDataSample(pb2.DataEditsRequest(
            stat_name="discarded", bool_value=discarded, type=pb2.EDIT_OVERRIDE, samples_ids=ids,
            sample_origins=["train_loader"] * n), _Rpc())
        assert response.success, response.message

    # -- the Studio -------------------------------------------------------
    def command(self, **hyper_parameters):
        self.context.ensure_components(force=True)
        return self.service.ExperimentCommand(pb2.TrainerCommand(
            hyper_parameter_change=pb2.HyperParameterCommand(
                hyper_parameters=pb2.HyperParameters(**hyper_parameters))), _Rpc())

    def play(self, **options):
        response = self.command(is_training=True, **options)
        assert response.success, response.message

    def restore(self, exp_hash, step=None):
        self.context.ensure_components(force=True)
        return self.service.RestoreCheckpoint(pb2.RestoreCheckpointRequest(
            experiment_hash=exp_hash if step is None else f"{exp_hash}@@weights_step={step}"), _Rpc())

    def save_weights(self):
        self.context.ensure_components(force=True)
        return self.service.ExperimentCommand(pb2.TrainerCommand(
            save_checkpoint_operation=pb2.SaveCheckpointOperation(save_optimizer=True)), _Rpc())

    def runs(self):
        self.context.ensure_components(force=True)
        response = self.service.ListExperimentRuns(pb2.ListExperimentRunsRequest(), _Rpc())
        return {run.experiment_hash: run for run in response.runs}

    # -- its state --------------------------------------------------------
    @property
    def manager(self):
        return ledgers.get_checkpoint_manager()

    @property
    def hash(self):
        return self.manager.current_exp_hash

    @staticmethod
    def frame():
        return ledgers.get_dataframe().get_df_view()

    def state(self):
        """Everything this script wraps, as plain values."""
        out = {}
        if 'h' in self.wraps:
            out['lr'] = float(self.hp.get()["optimizer"]["lr"])
        if 'm' in self.wraps:
            out['age'] = int(self.model.get_age())
            out['weights'] = round(sum(float(p.detach().sum()) for p in self.model.parameters()), 5)
        if 'd' in self.wraps:
            out['discarded'] = int(self.frame()["discarded"].astype(bool).sum())
        return out

    def manifest(self):
        return yaml.safe_load((self.root / "checkpoints" / "manifest.yaml").read_text())["experiments"]


class PartialWrappingTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="partial_wrapping_", ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        env = patch.dict(os.environ, {"WEIGHTSLAB_PROJECTION": "0"})
        env.start()
        self.addCleanup(env.stop)
        # No agent here: looking for its OpenCode server takes seconds per service
        agent = patch.object(DataManipulationAgent, "_setup_providers", lambda self, *a, **k: None)
        agent.start()
        self.addCleanup(agent.stop)
        self.addCleanup(end_session)

    def session(self, wraps, name="exp", **kwargs):
        root = self.tmp / name
        root.mkdir(exist_ok=True)
        # Where a script without hyperparameters saves (`weightslab start [DIR]` exports it)
        os.environ["WEIGHTSLAB_ROOT_LOG_DIR"] = str(root)
        return Session(root, wraps, **kwargs)

    def assertRestored(self, response):
        self.assertTrue(response.success, response.message)


class TestEveryCombination(PartialWrappingTestCase):
    """Two runs of a partly wrapped script, through what the runs popup offers."""

    def two_runs(self, wraps):
        """Run A and run B, both saved at their last step (A by leaving it)."""
        s = self.session(wraps, name=wraps)
        run_a = s.train(6)
        state_a = s.state()
        s.change()
        run_b = s.train(6)
        if 'm' in wraps:
            self.assertTrue(s.save_weights().success)
        return s, (run_a, state_a), (run_b, s.state())

    def test_hash_tells_what_was_wrapped(self):
        for wraps in PARTIAL:
            with self.subTest(wraps=wraps):
                exp_hash = self.session(wraps, name=wraps).train(1)
                self.assertEqual(len(exp_hash), 24)
                for component, letter, start in (('hp', 'h', 0), ('model', 'm', 8), ('data', 'd', 16)):
                    self.assertEqual(segment_is_unwrapped(component, exp_hash[start:start + 8]),
                                     letter not in wraps, f"{component} in {exp_hash}")

    def test_runs_are_listed_restored_and_resumed(self):
        for wraps in PARTIAL:
            with self.subTest(wraps=wraps):
                s, (run_a, state_a), (run_b, state_b) = self.two_runs(wraps)
                self.assertNotEqual(run_a, run_b)
                self.assertEqual(set(s.runs()), {run_a, run_b})

                self.assertRestored(s.restore(run_a))
                self.assertEqual((s.hash, s.state()), (run_a, state_a))
                self.assertRestored(s.restore(run_b))
                self.assertEqual((s.hash, s.state()), (run_b, state_b))
                # Again, when nothing at all differs any more
                self.assertRestored(s.restore(run_b))
                self.assertEqual(s.state(), state_b)

                # Restored where it stopped, a run goes on as itself
                self.assertRestored(s.restore(run_a))
                self.assertEqual(s.train(2), run_a)
                self.assertEqual(set(s.runs()), {run_a, run_b})

    def test_restore_at_a_step(self):
        for wraps in PARTIAL:
            with self.subTest(wraps=wraps):
                s, (run_a, state_a), _ = self.two_runs(wraps)
                response = s.restore(run_a, step=6)
                self.assertRestored(response)
                self.assertEqual((s.hash, s.state()), (run_a, state_a))
                # It does not claim to have loaded weights there are none of
                self.assertEqual("Weights restored" in response.message, 'm' in wraps, response.message)

    def test_a_new_process_finds_and_loads_the_runs(self):
        for wraps in PARTIAL:
            with self.subTest(wraps=wraps):
                _, (run_a, state_a), (run_b, state_b) = self.two_runs(wraps)

                s = self.session(wraps, name=wraps)
                self.assertEqual(set(s.runs()), {run_a, run_b}, "listed before training resumes")
                self.assertRestored(s.restore(run_a))
                self.assertEqual((s.hash, s.state()), (run_a, state_a))
                self.assertRestored(s.restore(run_b))
                self.assertEqual((s.hash, s.state()), (run_b, state_b))
                self.assertEqual(s.train(2), run_b, "resuming continues the run")

    def test_merge_split_and_notes(self):
        for wraps in PARTIAL:
            with self.subTest(wraps=wraps):
                s, (run_a, _), (run_b, _) = self.two_runs(wraps)
                merged = s.service.MergeExperimentRuns(
                    pb2.MergeExperimentRunsRequest(experiment_hashes=[run_a, run_b]), _Rpc())
                self.assertTrue(merged.success, merged.message)
                self.assertEqual(set(s.runs()), {run_b})
                split = s.service.SplitExperimentRun(pb2.SplitExperimentRunRequest(experiment_hash=run_b), _Rpc())
                self.assertTrue(split.success, split.message)
                self.assertTrue(s.service.SetExperimentRunNotes(
                    pb2.SetExperimentRunNotesRequest(experiment_hash=run_a, notes="first"), _Rpc()).success)
                self.assertEqual(s.runs()[run_a].notes, "first")


class TestRunsOfAnotherScript(PartialWrappingTestCase):
    """A run restored by a script that does not wrap the same things."""

    def test_run_without_hyperparameters_keeps_the_live_ones(self):
        first = self.session("md")
        run = first.train(6)
        first.save_weights()
        self.assertEqual(run[:8], EMPTY_HP)

        s = self.session("hmd", lr=0.3)   # starting on that folder used to empty them
        self.assertEqual(s.state()['lr'], 0.3)
        self.assertEqual(s.hp.get()["root_log_dir"], str(s.root))
        s.train(2)
        response = s.restore(run)
        self.assertRestored(response)
        self.assertIn("hyperparameters left as is (this run wrapped none)", response.message)
        self.assertEqual(s.state()['lr'], 0.3)
        self.assertEqual(s.state()['age'], 6)

    def test_run_without_a_model_never_gets_the_live_weights(self):
        first = self.session("hd")
        run_a = first.train(3)
        first.change()
        run_b = first.train(3)

        s = self.session("hmd", lr=0.3)
        own = s.train(4)
        before = s.state()
        for run in (run_a, run_b, run_a):
            response = s.restore(run)
            self.assertRestored(response)
            self.assertIn("model left as is (this run wrapped none)", response.message)
            self.assertEqual({k: s.state()[k] for k in ('age', 'weights')}, {k: before[k] for k in ('age', 'weights')})
        # Weights saved now are those of a run that has a model
        self.assertTrue(s.save_weights().success)
        self.assertNotEqual(s.hash[8:16], ZERO)
        s.train(2)
        self.assertFalse((s.root / "checkpoints" / "models" / ZERO).exists())
        for run in (run_a, run_b):
            self.assertIsNone(s.manifest()[run]['latest_weight_checkpoint'])
        self.assertRestored(s.restore(own))
        self.assertEqual(s.state(), before)

    def test_run_without_data_keeps_the_live_tags_and_discards(self):
        first = self.session("hm")
        run = first.train(6)
        first.save_weights()
        s = self.session("hmd", lr=0.3)
        s.discard(3)
        s.train(2)
        self.assertRestored(s.restore(run))
        self.assertEqual(s.state(), {'lr': 0.1, 'age': 6, 'weights': s.state()['weights'], 'discarded': 3})

    def test_what_the_session_does_not_wrap_starts_a_run_of_its_own(self):
        """Training on after restoring a run with a model (or data, or
        hyperparameters) in a script without must not add to that run."""
        full = self.session("hmd").train(6)
        for wraps, component in (("hd", "model"), ("hm", "data"), ("md", "hyperparameters")):
            with self.subTest(wraps=wraps):
                s = self.session(wraps)
                s.train(1)
                response = s.restore(full)
                self.assertRestored(response)
                self.assertIn(f"{component} left as is (this session wraps none)", response.message)
                self.assertEqual(s.hash, full)
                run = s.train(2)
                self.assertNotEqual(run, full)
                start = {'hyperparameters': 0, 'model': 8, 'data': 16}[component]
                name = {'hyperparameters': 'hp'}.get(component, component)
                self.assertTrue(segment_is_unwrapped(name, run[start:start + 8]), run)


class TestLoggedBeforeEverythingWasWrapped(PartialWrappingTestCase):
    """serve() first, model and data wrapped later: the hash asked for meanwhile
    is <hp>0000000000000000, which is no run."""

    def hashes_in_plots(self):
        return {h for by_hash in ledgers.get_logger().get_signal_history().values() for h in by_hash}

    def test_early_points_go_to_the_first_run(self):
        s = self.session("hmd", serve_first=True)
        early = s.hash
        self.assertEqual(early[8:], ZERO * 2)
        self.assertEqual(self.hashes_in_plots(), {early})
        run = s.train(3)
        self.assertEqual(self.hashes_in_plots(), {run})
        self.assertEqual(set(s.runs()), {run})
        self.assertRestored(s.restore(early))   # a Studio page still showing it
        self.assertEqual(s.hash, run)

    def test_weights_saved_before_the_first_play(self):
        s = self.session("hmd", serve_first=True)
        self.assertTrue(s.save_weights().success)
        self.assertFalse((s.root / "checkpoints" / "models" / ZERO).exists())
        self.assertIsNotNone(s.manifest()[s.hash]['latest_weight_checkpoint'])
        self.assertEqual(s.train(3), s.hash)

    def test_an_experiment_already_on_disk_with_such_a_hash(self):
        s = self.session("hmd")
        run = s.train(3)
        state = s.state()
        s.change()
        s.train(2)
        early = run[:8] + ZERO * 2
        ledgers.get_logger()._append_history_entry("resource/cpu", early, 0, 1.0)
        response = s.restore(early)
        self.assertRestored(response)
        self.assertIn(run, response.message)
        self.assertEqual((s.hash, s.state()), (run, state))

    def test_a_run_of_a_sibling_root_is_no_early_hash(self):
        """Its curves stay its own, although this root's manifest has no such run."""
        partial = "aaaaaaaa" + ZERO + "cccccccc"
        for name, exp_hash in (("a", partial), ("b", "aaaaaaaa" + "bbbbbbbb" + "cccccccc")):
            manager = CheckpointManager(root_log_dir=str(self.tmp / "sweep" / name))
            manager.current_exp_hash = exp_hash
            manager._create_exp_hash_directories(exp_hash)
        manager = CheckpointManager(root_log_dir=str(self.tmp / "sweep"))
        self.assertEqual(manager.root_log_dir.name, "b")
        lg = LoggerQueue(register=True)
        lg._append_history_entry("train/loss", partial, 0, 1.0)
        manager._adopt_early_history(partial, "aaaaaaaa" + "bbbbbbbb" + "cccccccc")
        self.assertIn(partial, self.hashes_in_plots())

    def test_a_hash_that_matches_no_run_is_a_failure(self):
        s = self.session("hmd")
        run = s.train(3)
        for unknown in ("deadbeef" + ZERO * 2, ZERO * 3, "deadbeef" * 3):
            response = s.restore(unknown)
            self.assertFalse(response.success)
            self.assertIn("not recorded", response.message)
            self.assertEqual(s.hash, run)


class TestBrokenRunsStillFail(PartialWrappingTestCase):
    """A component that was wrapped, but whose files are gone or damaged."""

    def files_of(self, s, component, run):
        checkpoints = s.root / "checkpoints"
        return {
            'hyperparameters': lambda: [checkpoints / "HP" / run[:8] / f"{run[:8]}_config.yaml"],
            'weights': lambda: list((checkpoints / "models" / run[8:16]).glob(f"{run}_step_*.pt")),
            'data': lambda: [checkpoints / "data" / run[16:] / f"{run[16:]}_data_snapshot.json"],
        }[component]()

    def test_missing_or_damaged_files(self):
        for component in ('hyperparameters', 'weights', 'data'):
            for damage in ('missing', 'damaged'):
                with self.subTest(component=component, damage=damage):
                    s = self.session("hmd", name=f"{component}-{damage}")
                    run_a = s.train(6)
                    s.change()
                    s.discard(2)
                    run_b = s.train(2)
                    files = self.files_of(s, component, run_a)
                    self.assertTrue(files)
                    for path in files:
                        path.unlink() if damage == 'missing' else path.write_bytes(b"{ broken")
                    before = s.state()

                    response = s.restore(run_a)
                    self.assertFalse(response.success, response.message)
                    self.assertIn(component, response.message)
                    self.assertEqual((s.hash, s.state()), (run_b, before), "a failed load changes nothing")
                    self.assertRestored(s.restore(run_b))

    def test_files_of_what_the_run_did_wrap_are_still_needed(self):
        """An unwrapped model must not hide that the settings are gone."""
        s = self.session("hd")
        run_a = s.train(2)
        s.change()
        run_b = s.train(2)
        self.files_of(s, 'hyperparameters', run_a)[0].unlink()
        response = s.restore(run_a)
        self.assertFalse(response.success)
        self.assertIn("hyperparameters: file not found", response.message)
        self.assertEqual(s.hash, run_b)

    def test_one_failure_does_not_make_the_next_load_fail(self):
        no_model = self.session("hd").train(2)
        s = self.session("hmd", lr=0.3)
        run = s.train(2)
        s.hp["optimizer"]["lr"] = 0.01
        s.train(1)
        # Weights that fit no model of this session: reported when they are applied
        path = self.files_of(s, 'weights', run)[-1]
        checkpoint = torch.load(path, weights_only=False)
        checkpoint['model_state_dict'] = {'other.weight': torch.zeros(3)}
        for path in self.files_of(s, 'weights', run):
            torch.save(checkpoint, path)
        self.assertFalse(s.restore(run).success)
        self.assertRestored(s.restore(no_model))


class TestSignalsWithoutModelOrData(PartialWrappingTestCase):
    def test_sample_ids_without_wrapped_data(self):
        """Used to stop the training: AttributeError, Proxy target not set."""
        s = self.session("hm")
        run = s.train(3, pass_ids=True)
        curve = ledgers.get_logger().get_signal_history(metric_names=["train/loss"])["train/loss"][run]
        self.assertEqual(sorted(curve), [0, 1, 2])
        wl.save_instance_signals({"iou": [0.5]}, batch_ids=["0"], batch_idx=[0])
        wl.save_group_signals({"pair": [0.5]}, group_ids=["g"])

    def test_steps_are_counted_when_no_model_gives_them(self):
        for wraps in ("hd", "h", "d"):
            with self.subTest(wraps=wraps):
                s = self.session(wraps, name=wraps)
                run = s.train(4, pass_step=False)
                ledgers.get_logger()._flush_current_step_buffer(add_to_queue=False)   # as the next step does
                curve = ledgers.get_logger().get_signal_history(metric_names=["train/loss"])["train/loss"][run]
                self.assertEqual(sorted(curve), [0, 1, 2, 3])

    def test_train_n_steps_without_a_model(self):
        s = self.session("hd")
        s.play(nb_steps=2)
        s.train(2, resume=False)
        self.assertFalse(pause_controller.is_paused())
        guard_training_context._maybe_pause_at_step()   # entering the third step
        self.assertTrue(pause_controller.is_paused())

    def test_no_model_is_said_plainly(self):
        s = self.session("hd")
        s.train(1)
        response = s.save_weights()
        self.assertFalse(response.success)
        self.assertIn("No model registered", response.message)
        from weightslab.components.evaluation_controller import eval_controller
        eval_controller.request_evaluation(split_name="train_loader", tags=[], use_full_set=True, max_steps=None)
        self.assertTrue(wl.run_pending_evaluation())
        self.assertIn("no model available", eval_controller.get_status()["error"])

    def test_the_agent_does_not_claim_weights_there_are_none_of(self):
        s = self.session("hd")
        run = s.train(1)
        answer = s.service.data_service._agent_load_weights(exp_hash=run)
        self.assertIn("could not load weights", answer)
        self.assertIn("loaded experiment state", s.service.data_service._agent_load_experiment(run))

    def test_listing_runs_before_anything_is_wrapped(self):
        end_session()
        service = ExperimentService(ExperimentContext())
        with self.assertNoLogs("weightslab.trainer.services.experiment_service", level="ERROR"):
            self.assertEqual(len(service.ListExperimentRuns(pb2.ListExperimentRunsRequest(), _Rpc()).runs), 0)


class TestHashes(PartialWrappingTestCase):
    def test_wrapped_hyperparameters_never_hash_as_unwrapped(self):
        generator = ExperimentHashGenerator()
        mixed = {"names": {0: "cat", "other": 1}}   # keys json can't sort
        looping = {"lr": 1}
        looping["self"] = looping
        for config in (mixed, looping):
            self.assertFalse(segment_is_unwrapped('hp', generator._hash_config(config)))
        self.assertEqual(generator._hash_config(mixed), generator._hash_config(dict(mixed)))
        self.assertNotEqual(generator._hash_config(mixed), generator._hash_config({"names": {0: "dog", "other": 1}}))

    def test_hashes_of_existing_runs_do_not_change(self):
        self.assertEqual(EMPTY_HP, "92eee20f")
        self.assertEqual(ExperimentHashGenerator()._hash_config({"lr": 0.1}), "829ac2f3")
        self.assertEqual(ExperimentHashGenerator().generate_hash(), ZERO * 3)

    def test_what_counts_as_unwrapped(self):
        self.assertTrue(config_is_unwrapped({}))
        self.assertTrue(config_is_unwrapped({"is_training": True, "pause_at_step": 0, "experiment_name": "a"}))
        self.assertFalse(config_is_unwrapped({"is_training": True, "lr": 0.1}))
        self.assertTrue(segment_is_unwrapped('model', ZERO))
        self.assertFalse(segment_is_unwrapped('model', EMPTY_HP))

    def test_a_pending_change_is_not_dropped_by_the_next_one(self):
        """A discard, then a setting, both before the next resume: both are saved."""
        manager = CheckpointManager(root_log_dir=str(self.tmp / "pending"))
        manager.update_experiment_hash(hp_snapshot={"lr": 1}, dfm_snapshot={"discarded": {"0": False}, "tags": {}})
        manager._has_pending_changes, manager._pending_components = False, set()
        manager.update_experiment_hash(hp_snapshot={"lr": 1}, dfm_snapshot={"discarded": {"0": True}, "tags": {}})
        manager.update_experiment_hash(hp_snapshot={"lr": 2}, dfm_snapshot={"discarded": {"0": True}, "tags": {}})
        self.assertEqual(manager.has_pending_changes(), (True, {"data", "hp"}))


if __name__ == "__main__":
    unittest.main()
