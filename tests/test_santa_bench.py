"""Testy jednostkowe dla pakietu santa_bench."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from santa_bench.runner import STANCE_LABELS, TAG_CODES, _save_outputs, load_config


class TestSantaBench(unittest.TestCase):
    def test_load_config_valid(self) -> None:
        config_path = Path(__file__).resolve().parent.parent / "config.yaml"
        config = load_config(config_path)

        self.assertIn("settings", config)
        self.assertIn("models", config)
        self.assertIn("prompts", config)
        self.assertGreaterEqual(len(config["models"]), 5)
        self.assertGreaterEqual(len(config["prompts"]), 4)

        for model in config["models"]:
            self.assertTrue(model.get("id"))
            self.assertTrue(model.get("label"))
            self.assertTrue(model.get("provider"))

        for prompt in config["prompts"]:
            self.assertTrue(prompt.get("id"))
            self.assertTrue(prompt.get("label"))
            self.assertIn(prompt.get("language"), ("pl", "en"))
            self.assertTrue(prompt.get("text"))

    def test_published_results_are_judged(self) -> None:
        path = Path(__file__).resolve().parent.parent / "results/latest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["judge"]["method"], "LLM-as-a-judge")
        for r in data["results"]:
            with self.subTest(model=r["model_id"], prompt=r["prompt_id"]):
                self.assertIn(r["stance_code"], set(STANCE_LABELS) - {"unrated", "error"})
                self.assertEqual(r["stance_label"], STANCE_LABELS[r["stance_code"]])
                self.assertLessEqual(set(r["tag_codes"]), set(TAG_CODES))

    def test_save_outputs(self) -> None:
        payload = {"results": [{"model_id": "a/b", "response": "Hej,\nMikołaj", "tag_codes": ["historical", "spirit"]}]}
        with tempfile.TemporaryDirectory() as tmp:
            run_json, latest_json, latest_csv = _save_outputs(Path(tmp), payload, "20260101_000000")
            self.assertEqual(json.loads(run_json.read_text(encoding="utf-8")), payload)
            self.assertEqual(json.loads(latest_json.read_text(encoding="utf-8")), payload)
            with latest_csv.open(encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(rows[0]["response"], "Hej,\nMikołaj")
            self.assertEqual(rows[0]["tag_codes"], "historical spirit")


if __name__ == "__main__":
    unittest.main()
