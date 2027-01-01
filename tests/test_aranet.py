import itertools
import unittest

import torch
from torch import nn

from aranet import ARANet


class ARANetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)

    def test_forward_backward_and_ablations(self):
        for channels, size, csa, fsa in itertools.product(
            (1, 3), ((30, 30), (31, 27)), (False, True), (False, True)
        ):
            with self.subTest(channels=channels, size=size, csa=csa, fsa=fsa):
                model = ARANet(channels, (4, 8, 16, 32), (1, 1, 1, 1), use_csa=csa, use_fsa=fsa)
                self.assertEqual(isinstance(model.csa, nn.Identity), not csa)
                self.assertEqual(isinstance(model.fsa, nn.Identity), not fsa)
                image = torch.rand(2, channels, *size, requires_grad=True)
                noise = torch.full((2, 1, *size), 25 / 255, requires_grad=True)
                out = model(image, noise)
                self.assertEqual(out.shape, image.shape)
                self.assertEqual(out.dtype, image.dtype)
                self.assertTrue(torch.isfinite(out).all())
                out.abs().mean().backward()
                for tensor in (image, noise, *model.parameters()):
                    self.assertIsNotNone(tensor.grad)
                    self.assertTrue(torch.isfinite(tensor.grad).all())
                self.assertGreater(noise.grad.abs().sum().item(), 0)

    def test_input_errors(self):
        model = ARANet(3, (4, 8), (1, 1))
        image = torch.randn(1, 3, 8, 8)
        with self.assertRaisesRegex(ValueError, "noise_map"):
            model(image, torch.randn_like(image))
        with self.assertRaisesRegex(ValueError, "image"):
            model(image[:, :1], image[:, :1])
        with self.assertRaises(TypeError):
            model(image, image[:, :1].double())

    def test_noise_conditioning_and_state_restoration(self):
        args = {"image_channels": 1, "widths": (4, 8), "depths": (1, 1)}
        model = ARANet(**args).eval()
        restored = ARANet(**args).eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        x = torch.rand(2, 1, 13, 12)
        sigma = torch.full_like(x, 75 / 255)
        with torch.no_grad():
            ref = model(x, sigma)
            self.assertFalse(torch.allclose(ref, model(x, torch.zeros_like(x))))
            torch.testing.assert_close(ref, restored(x, sigma))

    def test_default_networks(self):
        for channels in (1, 3):
            with self.subTest(channels=channels):
                model = ARANet(image_channels=channels)
                x = torch.rand(1, channels, 30, 30, requires_grad=True)
                output = model(x, torch.full_like(x[:, :1], 25 / 255))
                self.assertEqual(output.shape, x.shape)
                self.assertTrue(torch.isfinite(output).all())
                output.abs().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
