"""Existing independent paths, CPU-only. No historical checkpoint is opened."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from Scripts import run_corrected_pilot, run_extended_pilot, test_v3, test_v4, test_v5
from Src.inference import generate_audio
from Src.objectives import neurosonic_loss


class Echo(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(1.))

    def forward(self, z, t, eeg):
        return self.gain * eeg[:, 0]


class PilotClips:
    pairs = np.array([[5, 0, 12], [5, 1, 13]])

    def __getitem__(self, i):
        wave = torch.full((1024,), .125 * (1 + i))
        return 2 * wave[None], wave


class LegacyRegression(unittest.TestCase):
    def test_v1_base_waveform_loss_and_endpoint(self):
        model = Echo()
        x = torch.tensor([[1., 2.]])
        loss = neurosonic_loss(model, (x + 1)[:, None], x,
                               noise=torch.zeros_like(x), t=torch.tensor([.5]))
        self.assertEqual(loss.item(), 4.)
        y = generate_audio(model, x[:, None], audio_length=2, initial_noise=torch.zeros_like(x))
        self.assertTrue(model.training)
        torch.testing.assert_close(y, x)

    def check_pilot(self, pilot):
        previous = pilot.DEVICE
        try:
            pilot.DEVICE = "cpu"
            with tempfile.TemporaryDirectory() as folder:
                summary = pilot.evaluate(Echo(), PilotClips(), [0, 1], 2., [10042],
                                         Path(folder), "cpu")["summary"]
            self.assertEqual(summary["matched"]["sc"], 0.)
            self.assertEqual(summary["matched"]["rms_ratio"], 1.)
            self.assertGreater(summary["shuffled"]["sc"], 0.)
        finally:
            pilot.DEVICE = previous

    def test_v2_corrected_pilot_scale(self):
        self.check_pilot(run_corrected_pilot)

    def test_v2_extended_pilot_scale(self):
        self.check_pilot(run_extended_pilot)

    def test_v3_existing_cpu_suite(self):
        test_v3.main()

    def test_v4_existing_cpu_suite(self):
        test_v4.main()

    def test_v5_existing_cpu_suite(self):
        test_v5.main()
