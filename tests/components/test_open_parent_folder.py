"""A session opened on the folder that holds several experiment folders.

    exp/a/checkpoints/...   exp/b/checkpoints/...   root_log_dir = exp

Every run of every folder is listed there, so all of them can be merged and
split, whichever folder they are in, and it stays so whatever is opened next:
the parent again, or one folder alone. The run that is opened comes with its
own per-sample state (last signal values, predictions), and showing a run of
another folder does not write that one's over it.

On real sessions, through the services the Studio calls (see
test_partial_wrapping).
"""
from unittest.mock import patch

import pandas as pd

import weightslab.proto.experiment_service_pb2 as pb2
from weightslab.backend import ledgers
from weightslab.components.checkpoint_manager import CheckpointManager
from weightslab.data.dataframe_manager import LedgeredDataFrameManager
from weightslab.data.h5_dataframe_store import H5DataFrameStore
from tests.components.test_partial_wrapping import PartialWrappingTestCase, Session, _Rpc, end_session

LOSS = "signals//train/loss"


class OpenParentFolderTestCase(PartialWrappingTestCase):
    settings = {}

    def setUp(self):
        super().setUp()
        self.exp = self.tmp / "exp"

    def open(self, folder=None, lr=0.1):
        return Session(self.exp / folder if folder else self.exp, "hmd", lr=lr, **self.settings)

    def close(self):
        """The end of a session, its per-sample state saved."""
        ledgers.get_dataframe().flush()
        end_session()

    def write(self, folder, *lrs, steps=5):
        """One training in *folder*: a run of *steps* steps per learning rate."""
        s, hashes = self.open(folder, lr=lrs[0]), []
        for lr in lrs:
            s.hp["optimizer"]["lr"] = lr
            hashes.append(s.train(steps))
        self.state_of = {**getattr(self, "state_of", {}), folder: self.sample_state()}
        self.close()
        return hashes

    @staticmethod
    def sample_state():
        """{sample id: (last loss, prediction)}"""
        ledgers.get_dataframe().flush()     # the last batches may still be queued
        frame = Session.frame()
        frame = frame[frame.index.get_level_values(1).astype(int) == 0]
        return {str(i): (round(float(v), 5), int(p)) for (i, _), v, p in
                zip(frame.index, frame[LOSS], frame["prediction"])}

    @staticmethod
    def merge(s, *hashes):
        s.context.ensure_components(force=True)
        return s.service.MergeExperimentRuns(pb2.MergeExperimentRunsRequest(experiment_hashes=hashes), _Rpc())

    @staticmethod
    def split(s, exp_hash):
        s.context.ensure_components(force=True)
        return s.service.SplitExperimentRun(pb2.SplitExperimentRunRequest(experiment_hash=exp_hash), _Rpc())

    @staticmethod
    def curves():
        """{run: [steps of its training loss]}, every logged point counted."""
        lg = ledgers.get_logger()
        lg.flush_to_disk()
        rows = lg._conn.execute("SELECT experiment_hash, step FROM signals WHERE metric_name = 'train/loss' "
                                "ORDER BY experiment_hash, step").fetchall()
        out = {}
        for h, step in rows:
            out.setdefault(h, []).append(step)
        return out

    @staticmethod
    def notes():
        return [n for (n,) in ledgers.get_logger()._conn.execute(
            "SELECT DISTINCT point_note FROM signals WHERE point_note <> ''").fetchall()]


class TestMergeRunsOfSeveralFolders(OpenParentFolderTestCase):
    def test_reopening_adds_only_the_points_it_lacks(self):
        self.write("a", 0.1)
        self.write("b", 0.2)
        self.open()
        curves = self.curves()
        self.assertEqual({len(steps) for steps in curves.values()}, {5})

        self.open()
        self.assertEqual(self.curves(), curves)

        a = self.open("a")              # trained on alone since
        a.hp["optimizer"]["lr"] = 0.3
        longer = a.train(5)
        end_session()
        self.open()
        self.assertEqual(self.curves(), {**curves, longer: list(range(5, 10))})

    def test_runs_of_a_folder_that_is_not_the_latest(self):
        a1, a2 = self.write("a", 0.1, 0.11)
        b1, b2 = self.write("b", 0.2, 0.21)
        s = self.open()
        self.assertEqual(s.hash, b2)
        self.assertEqual(s.manager.root_log_dir.name, "b")

        merged = self.merge(s, a1, a2)

        self.assertTrue(merged.success, merged.message)
        self.assertEqual(merged.merged_hash, a2)
        self.assertEqual(set(s.runs()), {a2, b1, b2})
        curves = self.curves()
        self.assertEqual(curves[a2], list(range(10)))
        self.assertNotIn(a1, curves)

        # The same from the parent again, and from its folder alone.
        s = self.open()
        self.assertEqual(set(s.runs()), {a2, b1, b2})
        self.assertEqual(self.curves(), curves)
        s = self.open("a")
        self.assertEqual(set(s.runs()), {a2})
        self.assertEqual(len(s.runs()[a2].merged_segments), 2)
        self.assertEqual(self.curves(), {a2: list(range(10))})
        self.assertEqual(len(self.notes()), 1)

        # Split there: apart in the parent too.
        self.assertTrue(self.split(s, a2).success)
        s = self.open()
        self.assertEqual(set(s.runs()), {a1, a2, b1, b2})
        self.assertEqual((self.curves()[a1], self.curves()[a2]), (list(range(5)), list(range(5, 10))))
        self.assertEqual(self.notes(), [])

    def test_split_from_the_parent_reaches_the_folder(self):
        a1, a2 = self.write("a", 0.1, 0.11)
        self.write("b", 0.2)
        self.assertTrue(self.merge(self.open("a"), a1, a2).success)
        s = self.open()
        self.assertEqual(self.curves()[a2], list(range(10)))

        self.assertTrue(self.split(s, a2).success)

        s = self.open("a")
        self.assertEqual(set(s.runs()), {a1, a2})
        self.assertEqual(self.curves(), {a1: list(range(5)), a2: list(range(5, 10))})
        self.assertEqual(self.notes(), [])

    def test_runs_of_different_folders(self):
        a1, _ = self.write("a", 0.1, 0.11)
        _, b2 = self.write("b", 0.2, 0.21)
        s = self.open()

        merged = self.merge(s, a1, b2)

        self.assertTrue(merged.success, merged.message)
        self.assertEqual(merged.merged_hash, b2)
        s = self.open()
        self.assertNotIn(a1, s.runs())
        self.assertEqual(self.curves()[b2], list(range(10)))
        # A step of the other folder's part loads that folder's weights.
        self.assertTrue(s.restore(b2, step=3).success)
        self.assertLess(int(s.model.get_age()), 5 + 1)
        self.assertEqual(s.hash, a1)

        # Alone, a folder still has its run...
        s = self.open("a")
        self.assertIn(a1, s.runs())
        self.assertEqual(self.curves()[a1], list(range(5)))
        # ... and can't split what the other one holds.
        refused = self.split(self.open("b"), b2)
        self.assertFalse(refused.success)
        self.assertIn("merged with runs of a,", refused.message)

        s = self.open()
        self.assertEqual(self.curves()[b2], list(range(10)))
        self.assertTrue(self.split(s, b2).success)
        self.assertIn(a1, s.runs())
        self.assertEqual((self.curves()[a1], self.curves()[b2]), (list(range(5)), list(range(5, 10))))

    def test_overlapping_and_unknown_runs_are_still_refused(self):
        a1, = self.write("a", 0.1)
        b1, = self.write("b", 0.2)
        s = self.open()
        self.assertIn("overlap", self.merge(s, a1, b1).message)
        self.assertIn("is not recorded under", self.merge(s, "0" * 24, b1).message)

    def test_a_manifest_that_cannot_be_written_changes_nothing(self):
        a1, _ = self.write("a", 0.1, 0.11)
        _, b2 = self.write("b", 0.2, 0.21)
        s = self.open()
        files = {f: (self.exp / f / "checkpoints" / "manifest.yaml") for f in "ab"}
        before, curves = {f: p.read_text() for f, p in files.items()}, self.curves()
        write, calls = CheckpointManager._write_manifest, []

        def fail_on_the_second(manager, manifest, root=None):
            calls.append(root)
            if len(calls) == 2:
                raise OSError("disk full")
            write(manager, manifest, root)

        with patch.object(CheckpointManager, "_write_manifest", fail_on_the_second):
            merged = self.merge(s, a1, b2)

        self.assertFalse(merged.success)
        self.assertIn("disk full", merged.message)
        self.assertEqual({f: p.read_text() for f, p in files.items()}, before)
        self.assertEqual(self.curves(), curves)


class TestNameRunsOfSeveralFolders(OpenParentFolderTestCase):
    def name(self, s, exp_hash, name, notes):
        s.context.ensure_components(force=True)
        renamed = s.service.RenameExperimentRun(pb2.RenameExperimentRunRequest(
            experiment_hash=exp_hash, new_name=name), _Rpc())
        noted = s.service.SetExperimentRunNotes(pb2.SetExperimentRunNotesRequest(
            experiment_hash=exp_hash, notes=notes), _Rpc())
        return renamed.success, noted.success

    def named(self, s):
        return {h: (run.experiment_name, run.notes) for h, run in s.runs().items()}

    def test_a_run_of_any_folder_can_be_renamed_and_noted(self):
        a1, = self.write("a", 0.1)
        b1, = self.write("b", 0.2)
        s = self.open()
        self.assertEqual(s.manager.root_log_dir.name, "b")
        before = self.named(s)

        self.assertEqual(self.name(s, a1, "baseline", "keep this one"), (True, True))
        self.assertEqual(self.name(s, "0" * 24, "x", "y"), (False, False))

        expected = {a1: ("baseline", "keep this one"), b1: before[b1]}
        self.assertEqual(self.named(s), expected)
        self.assertEqual(self.named(self.open()), expected)
        self.assertEqual(self.named(self.open("a")), {a1: expected[a1]})

    def test_renaming_the_loaded_run_of_another_folder_writes_only_there(self):
        a1, = self.write("a", 0.1)
        self.write("b", 0.2)
        s = self.open()
        self.assertTrue(s.restore(a1).success)
        saved = self.exp / "b" / "checkpoints"
        configs, manifest = sorted(saved.glob("HP/*")), (saved / "manifest.yaml").read_text()

        self.assertEqual(self.name(s, a1, "baseline", "loaded"), (True, True))

        self.assertEqual(self.named(s)[a1], ("baseline", "loaded"))
        self.assertEqual((sorted(saved.glob("HP/*")), (saved / "manifest.yaml").read_text()), (configs, manifest))

    @staticmethod
    def shown_name():
        """The Studio's "Experiment Name"."""
        return ledgers.get_hyperparams()["experiment_name"]

    def test_a_run_of_another_folder_trained_on_here_keeps_its_name_and_note(self):
        a1, = self.write("a", 0.1)
        self.write("b", 0.2)
        s = self.open()
        self.name(s, a1, "baseline", "keep this one")
        started = s.runs()[a1].created

        self.assertTrue(s.restore(a1).success)
        self.assertEqual(s.train(3), a1)

        self.assertEqual(self.named(s)[a1], ("baseline", "keep this one"))
        self.assertEqual(s.runs()[a1].created, started)
        self.close()
        self.assertEqual(self.named(self.open("b"))[a1], ("baseline", "keep this one"))

        # Both folders list it from now on, and say the same about it.
        self.name(self.open(), a1, "renamed", "and noted again")
        for folder in (None, "a", "b"):
            self.assertEqual(self.named(self.open(folder))[a1], ("renamed", "and noted again"), folder)

    def test_a_merged_run_of_another_folder_trained_on_here_can_be_split(self):
        a1, a2 = self.write("a", 0.1, 0.11)
        b1, = self.write("b", 0.2)
        s = self.open()
        self.assertTrue(self.merge(s, a1, a2).success)
        self.assertTrue(s.restore(a2).success)
        self.assertEqual(s.train(3), a2)
        self.assertEqual(len(s.runs()[a2].merged_segments), 2)
        self.close()

        s = self.open()
        self.assertEqual(set(s.runs()), {a2, b1})
        self.assertEqual(self.curves()[a2], list(range(13)))
        refused = self.split(self.open("b"), a2)
        self.assertIn("merged with runs of a,", refused.message)

        self.assertTrue(self.split(self.open(), a2).success)

        for folder, runs in ((None, {a1, a2, b1}), ("a", {a1, a2})):
            s = self.open(folder)
            self.assertEqual(set(s.runs()), runs, folder)
            self.assertEqual(len(s.runs()[a2].merged_segments), 0, folder)
            self.assertEqual(self.curves()[a1], list(range(5)), folder)
            self.assertEqual(self.curves()[a2][0], 5, folder)

    def test_a_merge_is_known_in_every_folder_listing_the_run(self):
        a1, a2 = self.write("a", 0.1, 0.11)
        self.write("b", 0.2)
        s = self.open()
        self.assertTrue(s.restore(a2).success)
        self.assertEqual(s.train(3), a2)

        self.assertTrue(self.merge(s, a1, a2).success)

        self.close()
        s = self.open("a")
        self.assertEqual(set(s.runs()), {a2})
        self.assertTrue(self.split(s, a2).success)
        self.assertEqual(set(s.runs()), {a1, a2})
        self.assertTrue({a1, a2} <= set(self.open().runs()))

    def test_the_loaded_run_is_shown_under_its_own_name(self):
        """Runs with the same hyperparameters share one saved configuration."""
        s = self.open("a")
        first = s.train(5)
        s.discard(2)
        second = s.train(5)
        self.assertEqual(first[:8], second[:8])
        self.name(s, second, "second", "")
        self.name(s, first, "first", "")

        for run, name in ((first, "first"), (second, "second")):
            self.assertTrue(s.restore(run).success)
            self.assertEqual(self.shown_name(), name)

    def test_a_script_started_again_names_its_new_runs_itself(self):
        kept = {"checkpoint_manager": {"load_config": False}}
        self.settings = {"experiment_name": "monday", **kept}
        monday, = self.write("a", 0.1)
        self.settings = {"experiment_name": "tuesday", **kept}

        s = self.open("a", lr=0.3)
        self.assertEqual(self.shown_name(), "tuesday")
        tuesday = s.train(5)

        names = {h: name for h, (name, _) in self.named(s).items()}
        self.assertEqual(names, {monday: "monday", tuesday: "tuesday"})


class TestSampleStateOfTheOpenedRun(OpenParentFolderTestCase):
    def saved(self, folder):
        """What the folder's own data store holds, read as another process would."""
        rows = H5DataFrameStore(self.exp / folder / "checkpoints" / "data" / "data.h5").load("train_loader")
        return {str(i): round(float(v), 5) for i, v in zip(rows["sample_id"], rows[LOSS])}

    def losses(self, folder):
        return {i: loss for i, (loss, _) in self.state_of[folder].items()}

    def test_the_opened_run_comes_with_its_signals_and_predictions(self):
        self.write("a", 0.1)
        self.write("b", 0.5)
        self.assertNotEqual(self.state_of["a"], self.state_of["b"])

        self.open()
        self.assertEqual(self.sample_state(), self.state_of["b"])
        self.assertEqual(sorted(p.parent.parent.parent.name for p in self.exp.rglob("data.h5")), ["a", "b"])

    def test_showing_a_run_of_another_folder_overwrites_nothing(self):
        self.write("a", 0.1)
        self.write("b", 0.5)
        s = self.open()
        a1 = next(h for h, run in s.runs().items() if not run.is_current)
        b1 = s.hash

        self.assertTrue(s.restore(a1).success)
        self.assertEqual(self.sample_state(), self.state_of["a"])
        self.assertEqual((self.saved("a"), self.saved("b")), (self.losses("a"), self.losses("b")))
        self.assertTrue(s.restore(b1).success)
        self.assertEqual(self.sample_state(), self.state_of["b"])

        # Ending there, the next session opens that run: its weights, and its
        # own per-sample state with them.
        self.assertTrue(s.restore(a1).success)
        self.close()
        s = self.open()
        self.assertEqual(s.hash, a1)
        self.assertEqual(self.sample_state(), self.state_of["a"])
        self.assertEqual((self.saved("a"), self.saved("b")), (self.losses("a"), self.losses("b")))
        self.assertTrue(s.restore(b1).success)
        self.assertEqual(self.sample_state(), self.state_of["b"])

    def test_what_is_trained_is_saved_again(self):
        self.write("a", 0.1)
        self.write("b", 0.5)
        s = self.open()
        s.train(4)
        trained = self.sample_state()
        self.assertNotEqual(trained, self.state_of["b"])
        self.close()
        s = self.open()
        self.assertEqual(self.sample_state(), trained)

        # Also from another folder's run: it goes on in the folder in use.
        a1 = next(h for h, run in s.runs().items() if h != s.hash and run.latest_weight_step == 5
                  and run.experiment_hash not in s.manager._load_manifest()["experiments"])
        self.assertTrue(s.restore(a1).success)
        s.train(4)
        trained = self.sample_state()
        self.assertEqual(self.saved("b"), {i: loss for i, (loss, _) in trained.items()})
        self.assertEqual(self.saved("a"), self.losses("a"))


class TestSampleStateWithTheScriptsOwnSettings(TestSampleStateOfTheOpenedRun):
    """The run's saved settings name its own folder; the script's, the parent."""
    settings = {"checkpoint_manager": {"load_config": False}}


class TestSnapshotBeforeEveryLoader(OpenParentFolderTestCase):
    def test_no_sample_is_created_without_its_split(self):
        """The first loader's snapshot covers the other splits too: their samples
        were created without an origin, and a Studio already open kept them so
        (GetDataSamples: "bad argument type for built-in operation")."""
        dfm = LedgeredDataFrameManager(enable_flushing_threads=False, enable_h5_persistence=False)

        def records(split, ids):
            return [{"sample_id": str(i), "origin": split, "target": i % 2, "discarded": False} for i in ids]

        snapshot = pd.DataFrame({"sample_id": [str(i) for i in range(6)], "annotation_id": 0,
                                 "discarded": [i in (1, 5) for i in range(6)]}
                                ).set_index(["sample_id", "annotation_id"])
        dfm.register_split("train_loader", records("train_loader", range(4)))
        self.assertEqual(dfm.apply_snapshot(snapshot), 4)
        self.assertEqual(set(dfm.get_df_view()["origin"]), {"train_loader"})
        self.assertEqual(len(dfm.get_df_view()), 4)

        dfm.register_split("val_loader", records("val_loader", range(4, 6)))
        self.assertEqual(dfm.apply_snapshot(snapshot), 6)
        frame = dfm.get_df_view()
        self.assertEqual(int(frame["origin"].isna().sum()), 0)
        self.assertEqual({i for (i, _), d in frame["discarded"].items() if d}, {"1", "5"})
