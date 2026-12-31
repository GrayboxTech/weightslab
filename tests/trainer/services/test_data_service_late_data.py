"""The Studio opened before the script has any data.

wl.serve() opens the page, and Ultralytics only builds its loaders inside
train(), a few seconds later. Until it knows of a sample, the page asks for the
number of samples and nothing else, so this request alone has to see them come:
the grid stayed empty for as long as the page was open.
"""
from unittest.mock import patch

import torch

import weightslab.proto.experiment_service_pb2 as pb2
from weightslab.backend.dataloader_interface import DataLoaderInterface
from weightslab.backend.ledgers import get_dataloader
from tests.components.test_partial_wrapping import PartialWrappingTestCase, Session, _Rpc, wl, _Points


class TestDataRegisteredAfterTheStudioOpened(PartialWrappingTestCase):
    def query(self, s, text=""):
        return s.service.data_service.ApplyDataQuery(
            pb2.DataQueryRequest(query=text, accumulate=False, is_natural_language=False), _Rpc())

    def register(self, name="train_loader"):
        wl.watch_or_edit(_Points(), flag="data", loader_name=name, batch_size=4, shuffle=False, is_training=True)

    def test_the_number_of_samples_follows(self):
        s = Session(self.tmp / "exp", "hm")
        self.assertEqual(self.query(s).number_of_all_samples, 0)
        self.register()
        self.assertEqual(self.query(s).number_of_all_samples, len(_Points()))

    def test_a_filter_matching_nothing_still_shows_nothing(self):
        s = Session(self.tmp / "exp", "hmd")
        self.assertEqual(self.query(s).number_of_all_samples, len(_Points()))
        self.assertEqual(self.query(s, "last_seen > 100000").number_of_all_samples, 0)
        self.assertEqual(self.query(s).number_of_all_samples, 0)


class _Images(torch.utils.data.Dataset):
    task_type = "classification"

    def __len__(self):
        return 6

    def __getitem__(self, i):
        return torch.full((3, 16, 16), i / 6), i, i % 2


class TestImagesOfDataRegisteredAfterTheStudioOpened(PartialWrappingTestCase):
    """The server looks the live loaders up every 5 seconds at most. The page saw
    the samples before that, and got them without their images; the thumbnails
    stayed blank, also after a reload: they were cached that way."""

    def setUp(self):
        super().setUp()
        self.s = Session(self.tmp / "exp", "hm")
        self.data = self.s.service.data_service

    def number_of_samples(self):
        return self.data.ApplyDataQuery(
            pb2.DataQueryRequest(query="", accumulate=False, is_natural_language=False), _Rpc()).number_of_all_samples

    def thumbnails(self):
        """The ids the grid gets a thumbnail for, and how many cells it shows."""
        records = self.data.GetDataSamples(pb2.DataSamplesRequest(
            start_index=0, records_cnt=6, include_raw_data=True, resize_width=64, resize_height=64), _Rpc()).data_records
        return [r.sample_id for r in records if any(st.name == "raw_data" for st in r.data_stats)], len(records)

    def register(self):
        return wl.watch_or_edit(_Images(), flag="data", loader_name="train_loader", batch_size=2, shuffle=False,
                                is_training=True)

    def test_the_thumbnails_come_with_the_samples(self):
        self.s.context.ensure_components(force=True)   # looked up just before the data
        self.register()
        self.assertEqual(self.number_of_samples(), 6)
        shown, cells = self.thumbnails()
        self.assertEqual((len(shown), cells), (6, 6))

    def test_a_loader_being_built_has_no_samples_yet(self):
        """Its samples are recorded before it can serve them."""
        seen = []
        original = DataLoaderInterface._load_checkpoint_data

        def while_being_built(loader):
            seen.append(self.number_of_samples())
            return original(loader)

        with patch.object(DataLoaderInterface, "_load_checkpoint_data", while_being_built):
            self.register()
        self.assertEqual(seen, [0])
        self.assertEqual(self.number_of_samples(), 6)

    def test_a_name_no_loader_ever_took_hides_nothing(self):
        """Asking the ledger for a loader is enough to leave a placeholder."""
        get_dataloader("test_loader")
        self.register()
        self.assertEqual(self.number_of_samples(), 6)

    def test_a_thumbnail_without_its_image_is_asked_again(self):
        self.register()
        self.assertEqual(self.number_of_samples(), 6)
        with patch.object(self.data, "_get_dataset", return_value=None):
            self.assertEqual(self.thumbnails()[0], [])
        self.assertEqual(len(self.thumbnails()[0]), 6)
