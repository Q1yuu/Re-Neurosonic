"""Signal and embedding checks use the actual shared metric implementations."""
import math
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import torch

from Src.metrics import (frechet_distance, log_spectral_distance as lsd,
                         magnitude_spectrogram, spectral_convergence as sc)
from Src.perceptual_metrics import VGGishEvaluator, compute_dnsmos


def signals():
    t = torch.arange(64000, dtype=torch.float64) / 16000
    tone = (0.1 * torch.sin(2 * math.pi * 500 * t)).float()
    other = (0.1 * torch.sin(2 * math.pi * 1500 * t)).float()
    return torch.stack([tone, tone, torch.zeros_like(tone), 2 * tone, other])


class SignalMetrics(unittest.TestCase):
    def test_identical_and_silent_clips(self):
        x = signals()
        for metric in (lsd, sc):
            torch.testing.assert_close(metric(x, x), torch.zeros(len(x)))

    def test_silence_asymmetric(self):
        tone, _, silence, *_ = signals().unsqueeze(1)
        self.assertEqual(sc(silence, tone).item(), 1.)
        for metric in (sc, lsd):
            value = metric(tone, silence)
            self.assertTrue(value.isfinite().all() and value.item() > 0)

    def test_gain_on_broadband_signal(self):
        x = torch.randn(2, 4096, generator=torch.Generator().manual_seed(1))
        gain = torch.tensor([[2.], [.5]])
        torch.testing.assert_close(lsd(x * gain, x), torch.full((2,), 6.020600))
        torch.testing.assert_close(sc(x * gain, x), torch.tensor([1., .5]))

    def test_sinusoids_have_expected_bins_and_nonzero_distance(self):
        x = signals()[[0, 4]]
        peaks = magnitude_spectrogram(x)[:, :, 5].argmax(dim=1)
        self.assertEqual(peaks.tolist(), [32, 96])
        self.assertGreater(lsd(x[:1], x[1:]).item(), 0)
        self.assertGreater(sc(x[:1], x[1:]).item(), 1)

    def test_frechet_known_translation_and_singular_covariance(self):
        x = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
        self.assertAlmostEqual(frechet_distance(x, x), 0.)
        self.assertAlmostEqual(frechet_distance(x, x + torch.tensor([3., 4.])), 25.)
        silent = torch.zeros_like(x)
        self.assertEqual(frechet_distance(silent, silent), 0.)


def require_local(packages, paths):
    missing = [p for p in packages if find_spec(p) is None]
    missing.extend(str(p) for p in paths if not p.is_file())
    if missing:
        raise unittest.SkipTest("Unavailable locally: " + ", ".join(missing))


def require_dnsmos():
    cache = Path.home() / ".torchmetrics/DNSMOS/DNSMOS"
    require_local(["torchmetrics", "onnxruntime", "librosa", "requests"],
                  [cache / "sig_bak_ovr.onnx", cache / "model_v8.onnx"])


def cpu_vggish():
    hub = Path(torch.hub.get_dir())
    require_local(["frechet_audio_distance"],
                  [hub / "harritaylor_torchvggish_master/hubconf.py",
                   hub / "checkpoints/vggish-10086976.pth",
                   hub / "checkpoints/vggish_pca_params-970ea276.pth"])
    evaluator = VGGishEvaluator()
    # The FAD dependency auto-selects MPS on macOS. Run all forwards on CPU.
    encoder = evaluator.encoder
    encoder.model.to("cpu")
    encoder.device = encoder.model.device = torch.device("cpu")
    return evaluator


class PerceptualBackends(unittest.TestCase):
    def test_real_dnsmos(self):
        require_dnsmos()
        scores = compute_dnsmos(signals())
        self.assertEqual(set(scores), {"p808", "sig", "bak", "ovrl"})
        for metric, values in scores.items():
            self.assertEqual(values.shape, (5,))
            self.assertTrue(values.isfinite().all())
            torch.testing.assert_close(values[0], values[1])
            self.assertGreater(values.std().item(), 0.)
            print(metric, values.tolist())

    def test_real_vggish(self):
        evaluator = cpu_vggish()
        features = [evaluator.extract_embeddings(x[None]) for x in signals()]
        self.assertTrue(all(f.shape == (4, 128) for f in features))
        distances = [frechet_distance(features[0], f) for f in features[1:]]
        print("VGGish FAD vs duplicate, silence, double gain, 1500 Hz", distances)
        self.assertAlmostEqual(distances[0], 0., places=5)
        self.assertTrue(all(math.isfinite(d) and d > 0 for d in distances[1:]))
        self.assertAlmostEqual(frechet_distance(features[2], features[2]), 0.)

    def test_paired_evaluation_real_backends_and_gt(self):
        from Src.v6_evaluation import score, save_report
        from Src.evaluate import evaluate_model

        require_dnsmos()

        class Echo(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gain = torch.nn.Parameter(torch.tensor(1.))

            def forward(self, z, t, eeg):
                return eeg[:, 0] * self.gain

        ref = signals()[[0, 4]]
        pred = signals()[[3, 4]]
        dataset = torch.utils.data.TensorDataset(pred[:, None], ref)
        result = evaluate_model(Echo(), dataset, device="cpu", num_steps=100, seed=42)
        report = score(result, [(6, 0, 0), (6, 1, 1)], cpu_vggish())
        self.assertAlmostEqual(report["clip_statistics"]["sc"]["mean"], .5)
        self.assertAlmostEqual(report["clip_statistics"]["sc"]["std"], 2**-.5)
        self.assertGreater(report["metrics"]["fad"], 0.)
        self.assertEqual(report["embedding_counts"], {"generated": 8, "reference": 8})
        expected_gt = compute_dnsmos(ref)
        for k in ("sig", "bak", "ovrl"):
            self.assertAlmostEqual(report["gt_dnsmos"][k]["mean"], expected_gt[k].mean().item())
        self.assertNotEqual(report["metrics"]["sig"], report["gt_dnsmos"]["sig"]["mean"])
        self.assertEqual(report["records"][1]["audio_id"], 1)
        self.assertIsNone(report["summary"]["quality"]["fad"]["std"])
        self.assertIsNone(report["summary"]["accepted"])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "evaluation"
            save_report(report, folder)
            self.assertEqual(json.loads((folder / "report.json").read_text()), report)
            control = json.loads((folder / "reference_dnsmos.json").read_text())
            self.assertEqual(control["gt_dnsmos"], report["gt_dnsmos"])
            with self.assertRaises(FileExistsError):
                save_report(report, folder)
