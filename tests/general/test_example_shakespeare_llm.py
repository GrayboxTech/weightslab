"""The three LLM steps example (wl-shakespeare-llm) runs end to end.

Pre-training, SFT and RL each run a few steps on a tiny model and a small
play written here (no download), with no Studio: each must exit cleanly and
export its model, and each must start from the previous step's export.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml

EXAMPLE = os.path.join(os.path.dirname(__file__), "..", "..", "weightslab", "examples", "PyTorch",
                       "wl-shakespeare-llm")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

SPEECHES = [
    ("ROMEO", "But soft, what light through yonder window breaks?"),
    ("JULIET", "O Romeo, Romeo, wherefore art thou Romeo?"),
    ("ROMEO", "It is the east, and Juliet is the sun."),
    ("JULIET", "Deny thy father and refuse thy name."),
    ("MERCUTIO", "A plague o' both your houses!"),
    ("ROMEO", "He jests at scars that never felt a wound."),
]


def _play() -> str:
    return "\n\n".join(f"{who}:\n{line}" for who, line in SPEECHES * 40) + "\n"


class TestShakespeareLLMExample(unittest.TestCase):
    def test_three_steps_run_and_hand_over(self):
        work = tempfile.mkdtemp(prefix="wl_llm_example_")
        try:
            folder = os.path.join(work, "example")
            shutil.copytree(EXAMPLE, folder, ignore=shutil.ignore_patterns("logs", "__pycache__"))
            data = os.path.join(work, "data")
            os.makedirs(data)
            with open(os.path.join(data, "tinyshakespeare.txt"), "w", encoding="utf-8") as fh:
                fh.write(_play())

            cfg_path = os.path.join(folder, "config.yaml")
            with open(cfg_path, encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh)
            cfg.update(autostart=True, keep_serving=False, serving_grpc=False, tqdm_display=False,
                       export_every=2, data_root=data, device="cpu")
            cfg["model"].update(block_size=96, n_embd=32, n_head=2, n_layer=1)
            steps = cfg["steps"]
            steps["pretrain"].update(max_steps=3, eval_full_to_train_steps_ratio=2, sample_every=2)
            steps["pretrain"]["data"]["test_loader"]["stride"] = 512
            steps["sft"].update(max_steps=3, eval_full_to_train_steps_ratio=2, sample_every=2, top_speakers=3)
            steps["rl"].update(max_steps=2, sample_every=1, group_size=2, max_new=12)
            with open(cfg_path, "w", encoding="utf-8") as fh:
                yaml.safe_dump(cfg, fh, sort_keys=False)

            env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""),
                       WEIGHTSLAB_SERVE_UI="0", WL_NO_TELEMETRY="1", WEIGHTSLAB_LOG_LEVEL="WARNING",
                       WEIGHTSLAB_STATE_DIR=os.path.join(work, "state"))
            export = os.path.join(folder, "logs", "export")
            for script, exported in (("1_pretrain.py", "pretrain.pt"), ("2_sft.py", "sft.pt"),
                                     ("3_rl.py", "rl.pt")):
                with self.subTest(step=script):
                    run = subprocess.run([sys.executable, script], cwd=folder, env=env,
                                         capture_output=True, text=True, timeout=600)
                    self.assertEqual(run.returncode, 0, f"{script} failed:\n{run.stdout[-3000:]}\n{run.stderr[-3000:]}")
                    self.assertTrue(os.path.exists(os.path.join(export, exported)), f"{script}: no {exported}")
            self.assertIn("from step", run.stdout)          # RL started from SFT's export

            sys.path.insert(0, folder)
            try:
                import common
                model, stoi, itos, blob = common.import_model(os.path.join(export, "rl.pt"), "cpu")
                self.assertIn("<", stoi)                       # the SFT / RL markers are in the alphabet
                self.assertEqual(blob["step"], 2)
                self.assertEqual(common.reward("Thou art my lord, the king.\n", {"thou", "art", "my", "lord",
                                                                                 "the", "king"})[0], 1.0)
                self.assertEqual(common.reward("R, ?'>C3\n", {"r"})[0], 0.0)
            finally:
                sys.path.remove(folder)
                sys.modules.pop("common", None)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
