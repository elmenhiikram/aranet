import math
import unittest

import torch

from aranet.restoration.deblur import CircularBlur
from aranet.restoration.hqs import Schedule, hqs
from aranet.restoration.operators import Identity, degrade
from aranet.restoration.sr import BackProjection
from aranet.restoration.sr_operator import BlurDecimate, gaussian_kernel


class Operators(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)
        self.kernel = torch.tensor([[0, 1, 2], [2, 5, 3], [0, 1, 4]], dtype=torch.float64)
        self.x = torch.randn(2, 3, 12, 18, dtype=torch.float64)

    def check_adjoint(self, op):
        hx = op.forward(self.x)
        y = torch.randn_like(hx)
        torch.testing.assert_close(
            (hx * y).sum(), (self.x * op.adjoint(y)).sum(), rtol=1e-11, atol=1e-11
        )

    def test_identity_and_blur_adjoint(self):
        self.check_adjoint(Identity())
        self.check_adjoint(CircularBlur(self.kernel, (12, 18)))

    def test_centered_impulse_and_circular_edge(self):
        delta = torch.zeros_like(self.kernel)
        delta[1, 1] = 1
        exact = CircularBlur(delta, (12, 18))
        torch.testing.assert_close(exact.forward(self.x), self.x)
        source = torch.zeros_like(self.x)
        source[0, 0, 0, 0] = 1
        out = CircularBlur(self.kernel, (12, 18)).forward(source)
        torch.testing.assert_close(out[0, 0, -1, 0], self.kernel[0, 1] / self.kernel.sum())
        torch.testing.assert_close(out[0, 0, 0, -1], self.kernel[1, 0] / self.kernel.sum())

    def test_fft_matches_independent_dense_solve(self):
        h, w = 5, 6
        n = h * w
        matrix = torch.zeros(n, n, dtype=torch.float64)
        for i in range(h):
            for j in range(w):
                for u in range(3):
                    for v in range(3):
                        source = ((i + 1 - u) % h) * w + (j + 1 - v) % w
                        matrix[i * w + j, source] += self.kernel[u, v] / self.kernel.sum()
        op = CircularBlur(self.kernel, (h, w))
        y, z = torch.randn(2, n, dtype=torch.float64)
        for mu in (0.03, 1.0):
            expected = torch.linalg.solve(
                matrix.T @ matrix + mu * torch.eye(n, dtype=y.dtype), matrix.T @ y + mu * z
            )
            actual = op.solve(y.view(1, 1, h, w), z.view(1, 1, h, w), mu)
            torch.testing.assert_close(actual.flatten(), expected, atol=1e-11, rtol=1e-11)

    def test_invalid_inputs(self):
        for kernel in [self.kernel[:2], self.kernel * 0, -self.kernel, self.kernel * math.nan]:
            with self.assertRaises(ValueError):
                CircularBlur(kernel, (12, 18))
        op = CircularBlur(self.kernel, (12, 18))
        for invalid in [self.x[0], self.x.float(), self.x[:, :, :-1]]:
            with self.assertRaises(ValueError):
                op.forward(invalid)
        for mu in [0, -1, math.nan]:
            with self.assertRaises(ValueError):
                op.solve(self.x, self.x, mu)

    def test_adjoint_both_scales_and_phases(self):
        for s in (2, 3):
            for phase in [(0, 0), (s - 1, 1)]:
                op = BlurDecimate(self.kernel, (12, 18), s, phase)
                self.check_adjoint(op)
                self.assertEqual(op.forward(self.x).shape, (2, 3, 12 // s, 18 // s))

    def test_invalid_sampling(self):
        for size, scale, phase in [
            ((11, 18), 2, (0, 0)),
            ((12, 18), 4, (0, 0)),
            ((12, 18), 3, (3, 0)),
        ]:
            with self.assertRaises(ValueError):
                BlurDecimate(self.kernel, size, scale, phase)
        op = BlurDecimate(self.kernel, (12, 18), 2)
        with self.assertRaises(ValueError):
            op.adjoint(self.x)

    def test_degradation_reproducible(self):
        op = BlurDecimate(self.kernel, (12, 18), 3)
        self.assertTrue(torch.equal(degrade(op, self.x, 0.1, 17), degrade(op, self.x, 0.1, 17)))
        self.assertFalse(torch.equal(degrade(op, self.x, 0.1, 17), degrade(op, self.x, 0.1, 18)))
        torch.testing.assert_close(degrade(op, self.x, 0, 42), op.forward(self.x))

    def test_super_resolution_residual_and_shape(self):
        for s in (2, 3):
            kernel = gaussian_kernel(1.0, dtype=torch.float64)
            op = BlurDecimate(kernel, (12, 18), s)
            y = op.forward(self.x)
            solver = BackProjection(op, steps=6)
            initial = solver.initial(y)
            out, _ = hqs(y, initial, solver.solve, lambda x, level: x)
            self.assertEqual(out.shape, self.x.shape)
            self.assertLess((op.forward(out) - y).norm(), (op.forward(initial) - y).norm())

    def test_invalid_solver_settings(self):
        op = BlurDecimate(self.kernel, (12, 18), 2)
        for kwargs in [{"steps": 0}, {"step_size": 2}, {"step_size": -1}, {"tolerance": -1}]:
            with self.assertRaises(ValueError):
                BackProjection(op, **kwargs)


class HQSTests(unittest.TestCase):
    def test_update_order_and_noise_conditioning(self):
        y = torch.ones(2, 3, 9, 11)
        seen = []

        def solve(obs, z, mu):
            self.assertIs(obs, y)
            seen.append(("data", mu, z.mean().item()))
            return z + 1

        def prior(x, level):
            self.assertEqual(level.shape, (2, 1, 9, 11))
            self.assertEqual(level.max(), level.min())
            seen.append(("prior", round(level.mean().item(), 4), x.mean().item()))
            return x * 2

        result, trace = hqs(y, torch.zeros_like(y), solve, prior, Schedule(2, 1, 4, 0.04))
        self.assertEqual(
            seen, [("data", 1, 0), ("prior", 0.2, 1), ("data", 4, 2), ("prior", 0.1, 3)]
        )
        self.assertEqual(len(trace), 2)
        torch.testing.assert_close(result, torch.full_like(y, 6))

    def test_invalid_schedule(self):
        for kwargs in [
            {"iterations": 0},
            {"iterations": 1.5},
            {"mu_start": 0},
            {"mu_end": 0.01},
            {"regularization": -1},
            {"regularization": math.inf},
        ]:
            with self.assertRaises(ValueError):
                Schedule(**kwargs)

    def test_nonfinite_or_misshapen_prior(self):
        x = torch.zeros(1, 1, 4, 5)
        with self.assertRaises(FloatingPointError):
            hqs(x, x, Identity().solve, lambda x, s: x + math.nan)
        with self.assertRaises(ValueError):
            hqs(x, x, Identity().solve, lambda x, s: x[..., 1:])
