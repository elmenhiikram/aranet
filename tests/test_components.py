import unittest

import torch
from torch import nn

from aranet.models.blocks import GroupedResidualBlock
from aranet.models.csa import CSA
from aranet.models.decoder import Decoder
from aranet.models.encoder import Encoder
from aranet.models.fsa import FSA
from aranet.models.layers import DepthwiseSeparableConv


class ComponentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def check_backward(self, module, x, expected):
        x.requires_grad_()
        y = module(x)
        self.assertEqual(y.shape, expected)
        self.assertFalse(y.is_complex())
        self.assertTrue(torch.isfinite(y).all())
        y.square().mean().backward()
        for tensor in (x, *module.parameters()):
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())

    def test_depthwise_and_pointwise(self):
        layer = DepthwiseSeparableConv(4, 6, kernel_size=5, stride=2, padding=1)
        self.assertEqual(layer[0].groups, 4)
        self.assertEqual(layer[1].kernel_size, (1, 1))
        self.check_backward(layer, torch.randn(2, 4, 13, 15), (2, 6, 6, 7))

    def test_residual_projection_and_identity(self):
        for width in (4, 8):
            block = GroupedResidualBlock(4, width, groups=2)
            self.assertEqual(block.branch[0][1].groups, 2)
            self.assertIsInstance(block.skip, nn.Identity if width == 4 else nn.Conv2d)
            self.check_backward(block, torch.randn(2, 4, 7, 9), (2, width, 7, 9))
            nn.init.zeros_(block.branch[-1][-1].weight)
            nn.init.zeros_(block.branch[-1][-1].bias)
            x = torch.randn(1, 4, 7, 9)
            torch.testing.assert_close(block(x), block.skip(x))

    def test_invalid_groups_and_stages(self):
        for args in [(4, 6, 0), (5, 6, 2), (4, 7, 2)]:
            with self.assertRaisesRegex(ValueError, "groups"):
                GroupedResidualBlock(*args)
        for widths, depths in [((4, 8), (1,)), ((4, 7), (1, 1)), ((4, 8), (0, 1))]:
            with self.assertRaises(ValueError):
                Encoder(4, widths, depths, 2)

    def test_encoder_decoder_scales_and_skip_gradients(self):
        config = ((4, 8, 16, 32), (1, 2, 1, 1), 2)
        encoder = Encoder(4, *config)
        decoder = Decoder(3, *config)
        for h, w in [(31, 29), (32, 40)]:
            x = torch.randn(2, 4, h, w, requires_grad=True)
            latent, skips = encoder(x)
            self.assertEqual(len(skips), 3)
            for level, feature in enumerate([*skips, latent]):
                scale = 2**level
                self.assertEqual(
                    feature.shape,
                    (2, config[0][level], (h + scale - 1) // scale, (w + scale - 1) // scale),
                )
                feature.retain_grad()
            result = decoder(latent, skips)
            self.assertEqual(result.shape, (2, 3, h, w))
            result.square().mean().backward()
            for tensor in [x, *skips, latent, *decoder.parameters()]:
                self.assertTrue(torch.isfinite(tensor.grad).all())
                self.assertGreater(tensor.grad.abs().sum().item(), 0)

    def test_csa_spatial_kernel_and_gradients(self):
        csa = CSA()
        self.assertEqual(csa.spatial.kernel_size, (7, 7))
        self.check_backward(csa, torch.randn(2, 8, 5, 7), (2, 8, 5, 7))

    def test_fsa_shapes_and_gradients(self):
        for h, w in [(5, 7), (6, 8), (5, 8)]:
            x = torch.randn(2, 8, h, w)
            self.check_backward(FSA(8), x, x.shape)
        self.check_backward(FSA(8), torch.zeros(1, 8, 3, 3), (1, 8, 3, 3))

    def test_fsa_phase_preserving_round_trip(self):
        fsa = FSA(4)
        for p in fsa.parameters():
            nn.init.zeros_(p)
        x = torch.randn(2, 4, 5, 8)
        torch.testing.assert_close(fsa(x), x + 0.25 * x)

    def test_fsa_preserves_frequency_resolution(self):
        fsa = FSA(4)
        shapes = []
        hook = fsa.frequency.register_forward_pre_hook(lambda module, args: shapes.append(args[0].shape))
        fsa(torch.randn(2, 4, 5, 8))
        hook.remove()
        self.assertEqual(shapes, [torch.Size((2, 4, 5, 8))])
