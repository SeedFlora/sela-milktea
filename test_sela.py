"""Run the public CLI offline with a disposable, synthetic training set."""
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from dataset import ASPECTS, LABELS


ROOT = Path(__file__).resolve().parent


def synthetic_csv(path):
    # Two contrasting examples per aspect, with three unanimous annotations.
    examples = [
        ("Teh enak", "Teh hambar"),
        ("Harga murah", "Harga mahal"),
        ("Kasir ramah", "Kasir ketus"),
        ("Ruangan nyaman", "Ruangan pengap"),
        ("Parkir luas", "Parkir sempit"),
        ("Kemasan kuat", "Kemasan bocor"),
    ]
    fields = ["scope", *ASPECTS]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["review_id", "fase", "teks_ulasan_asli"] +
                        [f"{field}_{i}" for i in range(3) for field in fields])
        for j, texts in enumerate(examples):
            for text, label in zip(texts, ("POSITIF", "NEGATIF")):
                votes = ["TIDAK_DISEBUT"] * len(ASPECTS)
                votes[j] = label
                writer.writerow([f"example-{j}-{label}", "UTAMA", text] +
                                ["product_confirmed", *votes] * 3)


class TestSelaCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT, prefix="test-sela-")
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.models = self.work / "models"
        self.env = dict(os.environ, SELA_MODELS=str(self.models),
                        HF_HOME=str(self.work / "hf"), HF_HUB_OFFLINE="1",
                        PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
                        TEMP=tmp.name, TMP=tmp.name, TMPDIR=tmp.name)

    def cli(self, *args, success=True):
        result = subprocess.run(
            [sys.executable, str(ROOT / "sela.py"), *args], cwd=ROOT,
            env=self.env, capture_output=True, encoding="utf-8", timeout=90,
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertNotIn("Traceback (most recent call last)", result.stderr)
        return result.stdout

    def check_predictions(self, result):
        predictions = result["predictions"]
        self.assertIsInstance(predictions, dict)
        self.assertEqual(set(predictions), set(ASPECTS))
        for label in predictions.values():
            self.assertIn(label, LABELS)

    def test_list(self):
        codes = re.findall(r"\bM\d{2}\b", self.cli("list"))
        self.assertEqual(set(codes), {f"M{i:02d}" for i in range(1, 12)})

    def test_demo_without_checkpoint(self):
        result = json.loads(self.cli("demo"))
        self.assertEqual(result["kind"], "demo")
        self.check_predictions(result)

    def test_train_and_predict(self):
        path = self.work / "synthetic data.csv"
        synthetic_csv(path)
        self.cli("train", "M02", "--csv", str(path))
        for name in ("index.txt", "model.joblib"):
            self.assertGreater((self.models / "M02" / name).stat().st_size, 0)
        result = json.loads(self.cli("predict", "M02", "Teh enak"))
        self.assertTrue(result["model"].startswith("M02"))
        self.check_predictions(result)
        self.cli("predict", "M02", "   ", success=False)

    def test_invalid_model(self):
        self.cli("predict", "M12", "Teh enak", success=False)

    def test_missing_checkpoint(self):
        self.cli("predict", "M02", "Teh enak", success=False)


if __name__ == "__main__":
    unittest.main()
