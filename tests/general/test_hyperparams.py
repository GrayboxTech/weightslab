import os
import tempfile
import threading
import time
import yaml
import unittest
from unittest.mock import patch

from weightslab.backend.ledgers import (
    GLOBAL_LEDGER, register_hyperparams, get_hyperparams, set_hyperparam,
    unwatch_hyperparams_file, watch_hyperparams_file)


class HyperparamsTests(unittest.TestCase):
    def setUp(self):
        # clear global ledger to ensure isolation between tests
        GLOBAL_LEDGER.clear()

    def test_register_and_get_hyperparams(self):
        params = {
            'a': 1,
            'b': {'c': 2, 'd': 3},
            'e': [4, 5]
        }
        register_hyperparams(params)
        loaded = get_hyperparams()
        self.assertEqual(loaded['a'], 1)
        self.assertEqual(loaded['b']['c'], 2)
        self.assertEqual(loaded['e'], [4, 5])

    def test_set_hyperparam_dot_path(self):
        params = {'x': {'y': {'z': 10}}}
        register_hyperparams(params, name='test_exp2')
        set_hyperparam(name='test_exp2', key_path='x.y.z', value=42)
        loaded = get_hyperparams(name='test_exp2')
        self.assertEqual(loaded['x']['y']['z'], 42)

    def test_reload_from_yaml(self):
        # Simulate YAML reload by writing a temp file and registering it
        td = tempfile.TemporaryDirectory()
        try:
            yaml_path = os.path.join(td.name, 'config.yaml')
            params = {'foo': 123, 'bar': {'baz': 456}}
            with open(yaml_path, 'w') as f:
                yaml.dump(params, f)
            with open(yaml_path, 'r') as f:
                loaded = yaml.safe_load(f)
            register_hyperparams(loaded)
            self.assertEqual(get_hyperparams()['foo'], 123)
            self.assertEqual(get_hyperparams()['bar']['baz'], 456)
        finally:
            td.cleanup()


class HyperparamsFileTests(unittest.TestCase):
    """A YAML config watched for changes."""

    NAME = 'watched'

    def setUp(self):
        GLOBAL_LEDGER.clear()
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.addCleanup(unwatch_hyperparams_file, self.NAME)
        self.path = os.path.join(td.name, 'config.yaml')

    def write(self, params, path=None):
        path = path or self.path
        with open(path, 'w', encoding='utf-8') as f:
            yaml.safe_dump(params, f)

    def watch(self, path=None):
        watch_hyperparams_file(path or self.path, poll_interval=0.02, name=self.NAME)
        return get_hyperparams(self.NAME)

    def wait_for(self, key, value):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if get_hyperparams(self.NAME).get(key) == value:
                return
            time.sleep(0.01)
        self.fail(f'{key} is {get_hyperparams(self.NAME).get(key)}, expected {value}')

    def test_the_file_is_loaded_when_the_call_returns(self):
        self.write({'lr': 0.1, 'data': {'batch_size': 16}})
        load, slow = yaml.safe_load, lambda f: (time.sleep(0.2), load(f))[1]
        with patch('weightslab.backend.ledgers.yaml.safe_load', side_effect=slow):
            hp = self.watch()
            self.assertEqual(hp['data']['batch_size'], 16)
            # A change made right after (UI, CLI or script) used to be
            # overwritten by the first load, still running in the background.
            set_hyperparam('data.batch_size', 32, name=self.NAME)
            time.sleep(0.5)
        self.assertEqual(hp['data']['batch_size'], 32)

    def test_a_later_edit_of_the_file_is_loaded(self):
        self.write({'lr': 0.1})
        hp = self.watch()
        self.write({'lr': 0.2})
        os.utime(self.path, (time.time() + 5,) * 2)  # coarse file clocks
        self.wait_for('lr', 0.2)
        self.assertEqual(hp['lr'], 0.2)

    def test_a_file_written_or_repaired_later_is_loaded(self):
        self.watch()
        with open(self.path, 'w', encoding='utf-8') as f:
            f.write('lr: [')
        time.sleep(0.1)
        self.write({'lr': 0.3})
        os.utime(self.path, (time.time() + 5,) * 2)
        self.wait_for('lr', 0.3)

    def test_a_replaced_watcher_writes_nothing_more(self):
        old, new = self.path, self.path + '.new'
        self.write({'lr': 0.1})
        self.write({'lr': 0.9}, new)
        self.watch(old)
        reading, go_on, load = threading.Event(), threading.Event(), yaml.safe_load

        def held(f):
            data = load(f)
            if f.name == old:
                reading.set()
                go_on.wait(10)
            return data

        with patch('weightslab.backend.ledgers.yaml.safe_load', side_effect=held):
            self.write({'lr': 0.2})
            os.utime(old, (time.time() + 5,) * 2)
            self.assertTrue(reading.wait(10))
            thread = GLOBAL_LEDGER._hp_watchers[self.NAME]['thread']
            self.watch(new)
            go_on.set()
            thread.join(10)
        self.assertEqual(get_hyperparams(self.NAME)['lr'], 0.9)


if __name__ == '__main__':
    unittest.main()
