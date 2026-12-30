"""The Studio opened before the script has any data.

wl.serve() opens the page, and Ultralytics only builds its loaders inside
train(), a few seconds later. Until it knows of a sample, the page asks for the
number of samples and nothing else, so this request alone has to see them come:
the grid stayed empty for as long as the page was open.
"""
import weightslab.proto.experiment_service_pb2 as pb2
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
