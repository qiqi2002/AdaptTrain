import json
import tempfile
import unittest
from pathlib import Path

from lora_filter.config import load_experiment_config


class ConfigTests(unittest.TestCase):
    def test_load_experiment_config_fills_defaults_and_preserves_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "experiment_name": "smoke",
                        "base_model": "Qwen/Qwen3-1.7B",
                        "output_dir": "outputs/smoke",
                        "train_file": "data/train.jsonl",
                        "eval_file": "data/eval.jsonl",
                        "mode": "lora_kept_full",
                    }
                ),
                encoding="utf-8",
            )

            cfg = load_experiment_config(config_path)

        self.assertEqual(cfg.experiment_name, "smoke")
        self.assertEqual(cfg.mode, "lora_kept_full")
        self.assertEqual(cfg.model.chat_template_mode, "qwen_non_thinking")
        self.assertEqual(cfg.lora.r, 16)
        self.assertEqual(cfg.training.max_seq_length, 2048)

    def test_load_experiment_config_rejects_unknown_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "experiment_name": "bad",
                        "base_model": "Qwen/Qwen3-1.7B",
                        "output_dir": "outputs/bad",
                        "train_file": "data/train.jsonl",
                        "mode": "not_a_mode",
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "Unknown experiment mode"):
                load_experiment_config(config_path)


if __name__ == "__main__":
    unittest.main()
