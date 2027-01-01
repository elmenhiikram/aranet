import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import torch

from aranet.eval.restoration import aggregate, cases, numbered_kernel


class RestorationCaseTests(unittest.TestCase):
    def test_levin_orientation_and_one_based_index(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "kernels").mkdir()
            kernel = np.arange(9).reshape(3, 3)
            with h5py.File(root / "kernels/Levin09.mat", "w") as f:
                indices = f.create_dataset("kernels", (2, 1), dtype=h5py.ref_dtype)
                indices[1, 0] = f.create_dataset("second", data=kernel.T).ref
            actual = numbered_kernel(root, "levin", 2, "cpu")
            torch.testing.assert_close(actual, torch.tensor(kernel, dtype=torch.float32))

    def test_case_counts_and_sweep(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = json.loads(Path("configs/restoration.json").read_text())
            for dataset, n in [("Set12", 12), ("BSD68", 68), ("testsets/set3c", 3)]:
                target = root / dataset
                target.mkdir(parents=True)
                for i in range(n):
                    (target / f"{i:03d}.png").touch()
            jobs = list(cases(root, root, cfg, None))
            self.assertEqual(len(set(jobs)), 1002)
            self.assertEqual(Counter(j[0] for j in jobs), {"table3": 3, "table4": 3, "grid": 996})
            self.assertEqual([j[6] for j in jobs[:6]], [6, 4, 3, 2, 4, 8])
            self.assertEqual(len(list(cases(root, root, cfg, 1))), 42)
            (root / "BSD68" / "000.png").unlink()
            with self.assertRaisesRegex(ValueError, "BSD68"):
                list(cases(root, root, cfg, None))

    def test_summary_does_not_pool_degradations(self):
        rows = [
            {
                "task": "grid",
                "dataset": "BSD68",
                "scale": s,
                "kernel": "gaussian",
                "kernel_value": 2.0,
                "variance": 0.01,
                "initial_psnr": 17.0,
                "initial_ssim": 0.4,
                "psnr": score,
                "ssim": 0.5,
            }
            for s, score in [(2, 21), (2, 23), (3, 18)]
        ]
        summary = list(aggregate(rows))
        self.assertEqual(
            [(r["scale"], r["count"], r["psnr"]) for r in summary], [(2, 2, 22), (3, 1, 18)]
        )
