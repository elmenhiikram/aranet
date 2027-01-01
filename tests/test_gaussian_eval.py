import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from aranet.eval.benchmarks import EXPECTED, build_manifest, pixels_digest, sigmas
from aranet.eval.gaussian import evaluate, noisy_image, restore
from aranet.eval.report import summarize


class Identity(torch.nn.Module):
    def forward(self, x, level):
        return x + level * 0


class GaussianTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.train = self.root / "training.json"
        self.train.write_text('{"sources": []}', encoding="utf-8")
        self.output = self.root / "manifest.json"
        rng = np.random.default_rng(41)
        for key in EXPECTED:
            (self.root / key).mkdir()
            self.pixels = rng.integers(0, 256, size=(31, 113, 3), dtype=np.uint8)
            Image.fromarray(self.pixels).save(self.root / key / "one.png")

    def test_incomplete_corpus(self):
        with self.assertRaisesRegex(ValueError, "expected 12"):
            build_manifest(self.root, self.train, self.output)

    def test_overlap(self):
        self.train.write_text(json.dumps({"sources": [{"sha256": pixels_digest(self.pixels)}]}))
        with (
            patch.dict(EXPECTED, dict.fromkeys(EXPECTED, 1)),
            self.assertRaisesRegex(ValueError, "overlap"),
        ):
            build_manifest(self.root, self.train, self.output)

    def test_all_pairs(self):
        with patch.dict(EXPECTED, dict.fromkeys(EXPECTED, 1)):
            build_manifest(self.root, self.train, self.output)
            initial = self.output.read_bytes()
            build_manifest(self.root, self.train, self.output)
            self.assertEqual(initial, self.output.read_bytes())
        entries = json.loads(initial)["images"]
        results = list(evaluate(Identity(), entries, self.root, self.root, "cpu"))
        self.assertEqual(len(results), 14)
        self.assertEqual(len(list(summarize(results))), 14)
        self.assertEqual(
            {(r["dataset"], r["sigma"]) for r in results},
            {(k, s) for k in EXPECTED for s in sigmas(k)},
        )
        for row in results:
            self.assertEqual(row["psnr"], row["noisy_psnr"])
            self.assertEqual(row["ssim"], row["noisy_ssim"])
        self.assertEqual(len(list(self.root.glob("*.png"))), 14)

    def test_noise_map_and_repeatability(self):
        class Map(torch.nn.Module):
            def forward(self, x, level):
                return level.expand_as(x)

        for shape in ((32, 33), (31, 32, 3)):
            clean = np.zeros(shape, dtype=np.float32)
            a = noisy_image(clean, 50, 10)
            np.testing.assert_array_equal(a, noisy_image(clean, 50, 10))
            self.assertFalse(np.array_equal(a, noisy_image(clean, 50, 11)))
            self.assertLess(a.min(), 0)
            np.testing.assert_allclose(restore(Map(), a, 50, "cpu"), 50 / 255)
