import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from aranet.config import Config
from aranet.data.dataset import Patches, augment, loader
from aranet.data.noise import add_awgn
from aranet.data.prepare import SOURCES, prepare, tiles


def corpus(folder):
    root = folder / "inputs"
    for i, path in enumerate(
        ["eval/example", "bsd/val/a", *[name + "/train/main" for name in SOURCES]]
    ):
        target = root / (path + ".png")
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (481, 321), (50 * i, 0, 100)).save(target)
    for source, dest in [("eval/example", "test_copy"), ("bsd/val/a", "val_copy")]:
        (root / f"bsd/train/{dest}.png").write_bytes((root / f"{source}.png").read_bytes())
    (root / "bsd/train/corrupt.png").write_bytes(b"broken")
    Image.new("RGB", (18, 500)).save(root / "bsd/train/small.png")
    prepare(root, folder / "tiles")
    return folder / "tiles/manifest.json"


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.manifest = corpus(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_sources_and_separation(self):
        data = json.loads(self.manifest.read_text())
        self.assertEqual(len(data["sources"]), 5)
        self.assertEqual(len(data["excluded"]), 4)
        self.assertEqual(len({s["sha256"] for s in data["sources"]}), 5)
        self.assertTrue(all(data["counts"][name]["train"] == 1 for name in SOURCES))
        self.assertEqual(data["tiles"][0]["pad_bottom"], 159)
        self.assertIn("duplicate of eval", [e["reason"] for e in data["excluded"]])

    def test_benchmark_images_cannot_select_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            corpus(root)
            inputs = root / "inputs"
            original = inputs / "eval/example.png"
            (inputs / "bsd/val/renamed.png").write_bytes(original.read_bytes())
            data = prepare(inputs, root / "audited")
            self.assertEqual(data["counts"]["bsd"]["val"], 1)
            self.assertIn(
                {"path": "bsd/val/renamed.png", "reason": "duplicate of eval"},
                data["excluded"],
            )

    def test_tiles_crop_remainder_and_reflect(self):
        coords = [(x, y) for x, y, _ in tiles(np.ones((970, 961, 3)))]
        self.assertEqual(coords, [(0, 0), (480, 0), (0, 480), (480, 480)])
        pixels = np.arange(40 * 42 * 3).reshape(40, 42, 3)
        _, _, tile = next(tiles(pixels))
        self.assertEqual(tile.shape, (480, 480, 3))
        np.testing.assert_array_equal(tile[40, 42], pixels[38, 40])

    def test_patch_and_epoch_reproducibility(self):
        cfg = Config(batch_size=2)
        a, b, c = [next(iter(loader(self.manifest, "train", cfg, e))) for e in (0, 0, 1)]
        self.assertEqual(a[0].shape, (2, 3, 30, 30))
        self.assertEqual(a[1].shape, (2, 1, 30, 30))
        for first, second in zip(a, b):
            self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(a[0], c[0]))
        self.assertEqual(Patches(self.manifest, "val", 1, 42)[0][0].shape, (1, 30, 30))

    def test_worker_independence(self):
        a = loader(self.manifest, "train", Config(workers=0, batch_size=4), 0)
        b = loader(self.manifest, "train", Config(workers=1, batch_size=4), 0)
        for first, second in zip(next(iter(a)), next(iter(b))):
            self.assertTrue(torch.equal(first, second))

    def test_transforms(self):
        x = torch.arange(9).reshape(1, 3, 3)
        torch.testing.assert_close(augment(x, True, False, 0), x.flip(2))
        torch.testing.assert_close(augment(x, False, True, 0), x.flip(1))
        torch.testing.assert_close(augment(x, False, False, 1), x.rot90(1, (1, 2)))

    def test_awgn(self):
        clean = torch.zeros(3, 256, 256)
        rng = torch.Generator().manual_seed(19)
        zero, level = add_awgn(clean, 0, generator=rng)
        self.assertTrue(torch.equal(clean, zero))
        self.assertEqual(level.count_nonzero(), 0)
        noisy, level = add_awgn(clean, 50, generator=rng)
        self.assertEqual(level.shape, (1, 256, 256))
        torch.testing.assert_close(level, torch.full_like(level, 50 / 255))
        self.assertAlmostEqual(noisy.mean().item(), 0, delta=0.002)
        self.assertAlmostEqual(noisy.var().item(), (50 / 255) ** 2, delta=0.0006)
        self.assertLess(noisy.min().item(), 0)
        sigmas = torch.tensor(
            [add_awgn(clean[:, :1, :1], generator=rng)[1].item() * 255 for _ in range(1500)]
        )
        self.assertTrue(((sigmas >= 0) & (sigmas <= 75)).all())
        self.assertAlmostEqual(sigmas.mean().item(), 37.5, delta=2.0)
