import unittest

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from aranet.eval.metrics import psnr, ssim


class MetricTests(unittest.TestCase):
    def test_identity(self):
        x = np.random.default_rng(42).random((17, 21, 3))
        self.assertEqual(psnr(x, x), float("inf"))
        self.assertAlmostEqual(ssim(x, x), 1.0, places=12)

    def test_known_error(self):
        x = np.zeros((13, 17))
        y = x + 0.1
        self.assertAlmostEqual(psnr(x, y), 20.0)
        self.assertAlmostEqual(ssim(x, y), 0.0001 / 0.0101)

    def test_reference(self):
        rng = np.random.default_rng(17)
        for shape in ((21, 23), (32, 34, 3), (11, 12, 1)):
            x = rng.random(shape)
            y = (x + rng.normal(0, 0.1, size=shape)).clip(0, 1)
            expected = structural_similarity(
                x,
                y,
                data_range=1,
                gaussian_weights=True,
                sigma=1.5,
                win_size=11,
                use_sample_covariance=False,
                channel_axis=None if x.ndim == 2 else -1,
            )
            self.assertAlmostEqual(ssim(x, y), expected, places=11)
            self.assertAlmostEqual(
                psnr(x, y), peak_signal_noise_ratio(x, y, data_range=1), places=11
            )

    def test_invalid_inputs(self):
        x = np.zeros((15, 15))
        for bad in (x + 2, x + np.nan, x[:-1]):
            for metric in (psnr, ssim):
                with self.assertRaises(ValueError):
                    metric(x, bad)
        with self.assertRaises(ValueError):
            ssim(x[:10], x[:10])
