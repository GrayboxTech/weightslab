""" Tests for model logic."""
import os
import shutil
import tempfile
import time
import warnings; warnings.filterwarnings("ignore")
import unittest
import torch as th
import torch.optim as opt

from os import path
from tqdm import trange
from unittest import mock
from torch.nn import functional as F

from torchvision import datasets as ds
from torchvision import transforms as T

from weightslab.components.tracking import TrackingMode
from weightslab.backend.model_interface import ModelInterface
from weightslab.examples.utils.baseline_models.pytorch.models import FashionCNN as CNN
from weightslab.modules.neuron_ops import ArchitectureNeuronsOpType


# Set Global Default Settings
th.manual_seed(42) # Set SEED
TMP_DIR = '/tmp/utests/'; os.makedirs('/tmp/utests/', exist_ok=True)


# @unittest.skip("Constraint detection and propagation tests are currently skipped due to ongoing refactor and potential changes in the underlying implementation. Will be re-enabled once the new system is in place more modeling.")
class NetworkWithOpsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # These models train long enough to be checkpointed. Not into
        # ./root_log_dir, the default: the next test session would resume them.
        root = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(root.cleanup)
        env = mock.patch.dict(os.environ, {"WEIGHTSLAB_ROOT_LOG_DIR": root.name})
        env.start()
        cls.addClassCleanup(env.stop)

    def setUp(self) -> None:
        print(f"\n--- Start {self._testMethodName} ---\n")
        self.stamp = time.time()
        transform = T.Compose([T.ToTensor()])
        self.test_dir = TMP_DIR
        os.makedirs(self.test_dir, exist_ok=True)
        self.model = CNN()
        self.dummy_network = ModelInterface(
            self.model,
            dummy_input=th.randn(self.model.input_shape),
            print_graph=False, skip_previous_auto_load=True,
            compute_dependencies=True
        )
        try:
            self.dataset_train = ds.MNIST(
                os.path.join(self.test_dir, "data"),
                train=True,
                transform=transform,
                download=True
            )
        except RuntimeError:
            shutil.rmtree(os.path.join(self.test_dir), ignore_errors=True)
            self.dataset_train = ds.MNIST(
                os.path.join(self.test_dir, "data"),
                train=True,
                transform=transform,
                download=True
            )

        self.train_sample1 = self.dataset_train[0]
        self.train_sample2 = self.dataset_train[1]
        self.tracked_input = th.stack(
            [self.train_sample1[0], self.train_sample2[0]])

        self.train_loader = th.utils.data.DataLoader(
            self.dataset_train, batch_size=8, shuffle=True)

        self.optimizer = opt.SGD(
            self.dummy_network.parameters(), lr=1e-3)

    def tearDown(self):
        """
        Runs AFTER every single test method (test_...).
        This is where you should place your final print('\n').
        """
        print(
            f"\n--- FINISHED: {self._testMethodName} in " +
            f"{time.time()-self.stamp}s ---\n")

    def _replicated_model(self):
        return ModelInterface(
            self.model,
            dummy_input=th.randn(self.model.input_shape),
            print_graph=False, skip_previous_auto_load=True, compute_dependencies=True
        )

    def _train_one_epoch(self, cutoff: int | None = None):
        corrects = 0
        for idx, (image, label) in enumerate(self.train_loader):
            if cutoff and cutoff <= idx:
                break
            self.dummy_network.train()
            self.optimizer.zero_grad()
            output = self.dummy_network(image)
            prediction = output.argmax(dim=1, keepdim=True)
            losses_batch = F.cross_entropy(output, label, reduction='none')
            loss = th.mean(losses_batch)
            loss.backward()
            self.optimizer.step()
            corrects += prediction.eq(label.view_as(prediction)).sum().item()
        return corrects

    def test_update_age_and_tracking_mode(self):
        self.dummy_network.maybe_update_age()
        self.assertEqual(self.dummy_network.get_age(), 0)
        self.dummy_network.set_tracking_mode(TrackingMode.TRAIN)
        self.dummy_network.maybe_update_age()

    def test_store_and_load(self):
        # Forward
        self.dummy_network.set_tracking_mode(TrackingMode.TRAIN)
        _ = self.dummy_network.forward(self.tracked_input)

        # Replicate model
        replicated_model = self._replicated_model()

        # Save
        state_dict_file_path = path.join(self.test_dir, 'mnist_model.txt')
        th.save(self.dummy_network.state_dict(), state_dict_file_path)

        # Load
        state_dict = th.load(state_dict_file_path, weights_only=False)
        replicated_model.load_state_dict(state_dict, strict=False)
        self.assertEqual(self.dummy_network, replicated_model)

    def test_store_and_load_different_architectures(self):
        # Create a dummy model
        replicated_model = self._replicated_model()
        self.dummy_network.set_tracking_mode(TrackingMode.TRAIN)
        _ = self.dummy_network.forward(self.tracked_input)
        self.assertNotEqual(self.dummy_network, replicated_model)

        # Operate
        self.dummy_network.operate(
            self.dummy_network.layers[0].get_module_id(),
            neuron_indices=2,
            op_type=ArchitectureNeuronsOpType.ADD
        )
        # The last layer is the model output (its classes cannot change):
        # prune the last hidden layer instead.
        hidden = next(
            layer.get_module_id() for layer in reversed(self.dummy_network.layers)
            if list(layer.parameters(recurse=False))
            and not self.dummy_network.neuron_edit_blocker(layer.get_module_id())
        )
        self.dummy_network.operate(
            hidden,
            neuron_indices=set([0, 1, 2]),
            op_type=ArchitectureNeuronsOpType.PRUNE
        )

        # Store
        state_dict_file_path = path.join(self.test_dir, 'mnist_model.txt')
        th.save(self.dummy_network.state_dict(), state_dict_file_path)
        state_dict = th.load(state_dict_file_path, weights_only=False)

        # Load
        replicated_model.load_state_dict(state_dict, strict=False)
        self.assertEqual(self.dummy_network, replicated_model)

    def test_train_add(self):
        # Set Tracker
        self.dummy_network.set_tracking_mode(TrackingMode.TRAIN)

        # Train for like 10 epochs
        for _ in trange(1, desc="Training.."):
            self._train_one_epoch(cutoff=10)

        # Operate on the first layer - ADD
        with self.dummy_network as model:
            model.operate(
                0,
                -1,
                op_type=ArchitectureNeuronsOpType.ADD
            )

        # Train for another 10 epochs - Basically check if training works after operation
        for _ in trange(1, desc="Training again.."):
            self._train_one_epoch(cutoff=10)

    def test_train_prune(self):
        # Set Tracker
        self.dummy_network.set_tracking_mode(TrackingMode.TRAIN)

        # Train for like 10 epochs
        for _ in trange(10, desc="Training.."):
            self._train_one_epoch(cutoff=20)

        # Operate on the first layer - PRUNE
        tracker = self.dummy_network.layers[0].train_dataset_tracker
        neurons_before = tracker.number_of_neurons

        to_remove_ids = set()
        for neuron_id in range(neurons_before):
            frq_curr = tracker.get_neuron_stats(neuron_id)
            if frq_curr < 1.0:
                to_remove_ids.add(neuron_id)

        # Ensure we actually prune something; default to pruning first neuron
        if not to_remove_ids:
            to_remove_ids.update({0})
        # A layer keeps at least one neuron.
        if len(to_remove_ids) >= int(neurons_before):
            to_remove_ids = set(sorted(to_remove_ids)[:-1])
        with self.dummy_network as model:
            model.operate(
                0,
                to_remove_ids,
                op_type=ArchitectureNeuronsOpType.PRUNE
            )

        # Confirm pruning changed the architecture (less neurons than before)
        neurons_after = self.dummy_network.layers[0].train_dataset_tracker.number_of_neurons
        self.assertNotEqual(neurons_before, neurons_after)

    def test_train_freeze(self):
        # Set Tracker
        self.dummy_network.set_tracking_mode(TrackingMode.TRAIN)

        # Train for like 5 epochs
        for _ in trange(5, desc="Training.."):
            self._train_one_epoch(cutoff=20)

        # Operate on the first layer - FREEZE
        to_freeze_ids = {-1, -3}
        with self.dummy_network as model:
            model.operate(
                0,
                to_freeze_ids,
                op_type=ArchitectureNeuronsOpType.FREEZE
            )

        # Get weights sum
        init_learnable_weights_sum_value = th.sum(
            self.dummy_network.layers[0].weight[
                th.tensor([0, 2])
            ]
        )
        init_frozen_weights_sum_value = th.sum(
            self.dummy_network.layers[0].weight[
                th.tensor(list(to_freeze_ids))
            ]
        )

        # Train for like 5 epochs again
        for _ in trange(5, desc="Training again.."):
            self._train_one_epoch(cutoff=20)

        # Get weights sum
        learnable_weights_sum_value = th.sum(
            self.dummy_network.layers[0].weight[
                th.tensor([0, 2])
            ]
        )
        frozen_weights_sum_value = th.sum(
            self.dummy_network.layers[0].weight[
                th.tensor(list(to_freeze_ids))
            ]
        )

        # Check if the model has been trained correctly and any updated?
        self.assertAlmostEqual(
            init_frozen_weights_sum_value.item(),
            frozen_weights_sum_value.item()
        )
        self.assertNotEqual(
            init_learnable_weights_sum_value,
            learnable_weights_sum_value
        )

    def test_train_reset(self):
        # Set Tracker
        self.dummy_network.set_tracking_mode(TrackingMode.TRAIN)

        # Get weights sum
        init_weights_sum_value = th.sum(
            self.dummy_network.layers[0].weight
        )

        # Train for like 10 epochs
        for _ in trange(10, desc="Training.."):
            self._train_one_epoch(cutoff=20)

        # Get weights sum
        weights_sum_value = th.sum(
            self.dummy_network.layers[0].weight
        )

        # Operate on the first layer - RESET
        to_freeze_ids = {-1, -3}
        with self.dummy_network as model:
            model.operate(
                0,
                to_freeze_ids,
                op_type=ArchitectureNeuronsOpType.RESET
            )

        after_reset_weights_sum_value = th.sum(
            self.dummy_network.layers[0].weight
        )

        # Train for like 5 epochs again
        for _ in trange(5, desc="Training again.."):
            self._train_one_epoch(cutoff=20)

        # Check that weights have been trained
        self.assertNotEqual(
            init_weights_sum_value.item(),
            weights_sum_value.item(),
        )

        # Check that weights have been reset
        self.assertNotEqual(
            weights_sum_value.item(),
            after_reset_weights_sum_value.item()
        )


if __name__ == '__main__':
    unittest.main()
