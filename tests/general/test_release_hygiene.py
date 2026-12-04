"""What a pip user meets first, checked before it ships.

- No example config or notebook carries a path of the machine it was written on
  (3.0.0 shipped root_log_dir values pointing at a developer's folders).
- A new run's start-up auto-load does not log an ERROR for its own, not yet
  saved, experiment hash.
- The agent does not try to open a directory as its config file.
"""
import logging
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import weightslab

EXAMPLES = Path(weightslab.__file__).resolve().parent / "examples"

# An absolute path of a particular machine: a Windows drive path, a user home,
# or a temp dir name generated on one machine.
_MACHINE_PATH = re.compile(
    r"(?<![A-Za-z])[A-Za-z]:[\\/]+(Users|Documents and Settings)[\\/]"
    r"|/home/[^/\s\"']+/|/Users/[^/\s\"']+/"
    r"|[\\/]Temp[\\/]+tmp[a-z0-9_]{6,}",
    re.IGNORECASE,
)


class TestExamplesCarryNoMachinePaths(unittest.TestCase):

    def test_configs_and_notebooks(self):
        self.assertTrue(EXAMPLES.is_dir(), EXAMPLES)
        offenders = []
        for path in EXAMPLES.rglob("*"):
            if path.suffix.lower() not in {".yaml", ".yml", ".ipynb", ".py", ".json"}:
                continue
            if any(part in {"logs", "data", "__pycache__"} for part in path.relative_to(EXAMPLES).parts):
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for n, line in enumerate(text.splitlines(), 1):
                if _MACHINE_PATH.search(line):
                    offenders.append(f"{path.relative_to(EXAMPLES)}:{n}: {line.strip()[:120]}")
        self.assertEqual(offenders, [], "machine-specific paths in shipped examples:\n" + "\n".join(offenders))


class TestNewRunAutoLoadIsQuiet(unittest.TestCase):

    def test_own_unsaved_hash_is_not_an_error(self):
        from weightslab.components.checkpoint_manager import CheckpointManager

        with tempfile.TemporaryDirectory() as root:
            cm = CheckpointManager(root_log_dir=root)
            cm.current_exp_hash = "f" * 24
            log = logging.getLogger("weightslab.components.checkpoint_manager")
            with mock.patch.object(log, "error") as error:
                result = cm.load_checkpoint(exp_hash=cm.current_exp_hash, load_model=False,
                                            load_weights=False, load_config=False,
                                            load_data=False, force=True)
            error.assert_not_called()
            self.assertEqual(result["loaded_components"], set())

            # A hash nobody knows (a restore with a wrong id) is still an error.
            with mock.patch.object(log, "error") as error:
                cm.load_checkpoint(exp_hash="0" * 24, load_model=False, load_weights=False,
                                   load_config=False, load_data=False, force=True)
            error.assert_called_once()


class TestAgentConfigSkipsDirectories(unittest.TestCase):

    def test_directory_candidate_is_skipped_without_a_warning(self):
        from weightslab.trainer.services.agent import agent as agent_mod

        with tempfile.TemporaryDirectory() as d:
            Path(d, "agent_config.yaml").write_text(
                "agent:\n  opencode_url: http://127.0.0.1:4999\n", encoding="utf-8")
            agent = agent_mod.DataManipulationAgent.__new__(agent_mod.DataManipulationAgent)
            env = {k: v for k, v in os.environ.items() if k not in {"OPENCODE_URL", "OPENCODE_MODEL"}}
            env["AGENT_CONFIG_PATH"] = d  # the first candidate is this directory itself
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(agent_mod._LOGGER, "warning") as warning:
                agent._load_config()
            warning.assert_not_called()
            self.assertEqual(agent.opencode_url, "http://127.0.0.1:4999")
            self.assertEqual(Path(agent._config_source_path), Path(d, "agent_config.yaml"))


if __name__ == "__main__":
    unittest.main()
