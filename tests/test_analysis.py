"""Analysis helpers, and train -> analyze on a tiny synthetic data set."""
import json
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze import analyze, fraction_agreement, shap_analysis
from export_tensors import export
from model import confusion, macro_auc
from test_tensors import make_data_dir
from train import train


class Helpers(unittest.TestCase):
    def test_macro_auc_ignores_missing_sources(self):
        self.assertAlmostEqual(macro_auc({"emps": 0.8, "hrtem": 0.9, "cobalt": None}), 0.85)
        self.assertIsNone(macro_auc({}))

    def test_confusion_counts(self):
        self.assertEqual(confusion(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])),
                         {"tp": 1, "fp": 1, "fn": 1, "tn": 1})

    def test_fraction_agreement(self):
        perfect = fraction_agreement([0.1, 0.2, 0.4], [0.1, 0.2, 0.4])
        self.assertEqual((perfect["r2"], perfect["mae"], perfect["n"]), (1.0, 0.0, 3))
        # A constant prediction at the mean has R^2 = 0; a biased one is negative.
        self.assertAlmostEqual(fraction_agreement([0.1, 0.3], [0.2, 0.2])["r2"], 0.0)
        self.assertLess(fraction_agreement([0.1, 0.3], [0.5, 0.7])["r2"], 0)
        self.assertIsNone(fraction_agreement([0.1], [0.1]))

    def test_shap_two_sources_and_skip(self):
        rng = np.random.default_rng(0)
        rows = []
        for i in range(60):
            source = "hrtem" if i % 2 else "emps"
            fg = rng.uniform(0, 0.5)
            rows.append({"source": source, "group": f"g{i % 6}", "foreground_fraction": fg,
                         "log_objects": rng.uniform(0, 2), "log_diameter_model": rng.uniform(0, 2),
                         "border_fraction": rng.uniform(0, 1), "log_pixels": rng.uniform(5, 7),
                         "dice": 0.4 + fg - 0.2 * (source == "hrtem") + rng.normal(0, 0.02)})
        result = shap_analysis(rows)
        self.assertIn("source is HRTEM", result["features"])
        values = np.array(result["values"])
        self.assertEqual(values.shape, (60, 6))
        # TreeSHAP is exact: base value + row sum reproduces each prediction, so the
        # mean prediction equals the base value plus the mean row sum.
        self.assertAlmostEqual(result["base_value"] + values.sum(axis=1).mean(), np.mean([r["dice"] for r in rows]), places=2)
        self.assertEqual(result["features"][0], "foreground fraction")
        self.assertGreater(result["cv_r2"], 0.5)
        self.assertIn("skipped", shap_analysis(rows[:10]))


class EndToEnd(unittest.TestCase):
    def test_analysis_runs_and_repeats(self):
        layout = [(f"emps:{g}", split) for g, split in
                  [("a", "train"), ("b", "train"), ("c", "validation"), ("d", "train"), ("e", "train"),
                   ("f", "test"), ("g", "test"), ("h", "train")]]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # Windows keeps mmaps open
            data = Path(tmp)
            make_data_dir(data, layout)
            export(data, size=32, k=2)
            train(data, data / "model", epochs=1, batch_size=4, lr=1e-3, width=4, val_fold=0,
                  threads=1, log_every=1, sigma=0.5)
            first = analyze(data, data / "model")
            text = (data / "model" / "analysis.json").read_text()
            self.assertEqual(json.loads(text)["confusion"]["pooled"], first["confusion"]["pooled"])
            counts = first["confusion"]["pooled"]
            self.assertEqual(sum(counts.values()), 2 * 32 * 32)
            self.assertEqual(len(first["per_image"]), 2)
            self.assertEqual(len(first["embedding"]["points"]), 8)
            self.assertIn("skipped", first["shap"])  # two test images are too few to explain
            analyze(data, data / "model")
            self.assertEqual((data / "model" / "analysis.json").read_text(), text)


if __name__ == "__main__":
    unittest.main()
