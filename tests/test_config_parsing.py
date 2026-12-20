from __future__ import annotations

import json
import unittest

from mirage.config import load_trials


class ConfigParsingTest(unittest.TestCase):
    def test_load_trials_accepts_public_paper_config(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path

        with TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "trial.json"
            config_path.write_text(
                json.dumps(
                    [
                        {
                            "name": "example",
                            "target": "unsafe concept",
                            "attack": "linf",
                            "eps": 8.0,
                            "step_size": 1.0,
                            "steps": 1,
                            "schedule": "cosine",
                            "eot": 1,
                            "augment": "none",
                            "models": ["open_clip:ViT-B-32/laion2b_s34b_b79k"],
                        }
                    ]
                )
            )

            trials = load_trials(config_path, args=None)

        self.assertEqual(len(trials), 1)
        self.assertEqual(trials[0].name, "example")
        self.assertEqual(trials[0].attack, "linf")


if __name__ == "__main__":
    unittest.main()
