"""Known terminal fields and the unresolved clean-model endpoint are distinct."""
import math
import unittest

import torch

from Src.v6 import generate


class LinearField(torch.nn.Module):
    def forward(self, z, t, eeg):
        # X_hat = z + (1-t) * v, v=z. dz/dt=z has solution exp(t) * z0.
        return z + (1 - t[:, None]) * z


class Oracle(torch.nn.Module):
    def forward(self, z, t, eeg):
        if not (t < 1).all():
            raise AssertionError("No clean-to-velocity quotient at t=1")
        return eeg[:, 0]


class HeunTests(unittest.TestCase):
    def setUp(self):
        self.z = torch.ones(2, 3)
        self.eeg = torch.zeros(2, 1, 3)

    def test_known_endpoint_exponential_ode(self):
        endpoint = lambda z, eeg: z
        estimate = generate(LinearField().eval(), self.eeg, self.z, terminal_velocity=endpoint)
        # 100 Heun steps have error about 4.5e-5. A final Euler step misses this bound.
        self.assertLess(abs(estimate[0, 0].item() - math.e), 6e-5)

    def test_heun_second_order_convergence(self):
        errors = []
        for steps in (10, 20, 40):
            y = generate(LinearField().eval(), self.eeg, self.z, steps=steps,
                         terminal_velocity=lambda z, eeg: z)
            errors.append(abs(y[0, 0].item() - math.e))
        for a, b in zip(errors, errors[1:]):
            self.assertTrue(3.6 < a/b < 4.2, errors)

    def test_time_linear_ode_including_last_corrector(self):
        times = []

        class Ramp(torch.nn.Module):
            def forward(self, z, t, eeg):
                times.append(t[0].item())
                return z + ((1 - t) * t)[:, None]

        def terminal(z, eeg):
            times.append(1.)
            return torch.ones_like(z)

        # dz/dt = t, z(0) = 1, z(1) = 1.5 exactly for the trapezoid rule.
        y = generate(Ramp().eval(), self.eeg, self.z, terminal_velocity=terminal)
        torch.testing.assert_close(y, self.z + .5)
        self.assertEqual(len(times), 200)
        self.assertEqual(times[-1], 1.)
        self.assertAlmostEqual(times[-2], .99)

    def test_learned_path_unclipped_oracle(self):
        y = generate(Oracle().eval(), self.eeg, self.z)
        torch.testing.assert_close(y, torch.zeros_like(y))
        torch.testing.assert_close(y, generate(Oracle().eval(), self.eeg, self.z))

    def test_unavailable_endpoint_preserves_documented_hybrid(self):
        model = LinearField().eval()
        y = generate(model, self.eeg, self.z, steps=2)
        # First step factor 1.625, final Euler factor 1.5.
        torch.testing.assert_close(y, self.z * 2.4375)

    def test_interior_uses_exact_denominator_after_point_95(self):
        class Tail(torch.nn.Module):
            def forward(self, z, t, eeg):
                return z + (t[:, None] > .985).float() * (1 - t[:, None])

        # Only the corrector at .99 and the final predictor contribute.
        y = generate(Tail().eval(), self.eeg, self.z, terminal_velocity=lambda z, e: z*0)
        torch.testing.assert_close(y, self.z + .01)

    def test_nonfinite_terminal_velocity_rejected(self):
        with self.assertRaises(FloatingPointError):
            generate(Oracle().eval(), self.eeg, self.z,
                     terminal_velocity=lambda z, e: z * float("nan"))
