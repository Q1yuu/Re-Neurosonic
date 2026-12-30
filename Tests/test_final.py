"""V8 paper-specific tests. V7 reference parity remains an independent test module."""

import copy
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from Src.final import FinalFlow, audio_gain, build_model, load_final, restore_reference
from Src.final_evaluation import TARGETS, acceptance, backend_info, cpu_encoder, eval_model, score
from Src.final_training import directory, load_state, preflight, save_latest, train
from Src.v7_data import transform
from Src.v7_flow import Flow
from Src.v7_model import RMS
from Src.v7_training import Averages, optimizer_for, schedule, train_update

CPU = torch.device("cpu")


def small(audio=1024):
    c = load_final()
    c["experiment_name"] = "v8-test"
    c["model"].update(
        channels=2,
        eeg_length=16,
        frame=4,
        hop=4,
        width=16,
        depth=4,
        heads=2,
        audio_length=audio,
        patch=128 if audio == 1024 else 1024,
    )
    c["dropout"].update(first=1, stop=3)
    c["training"].update(
        batch_size=4,
        micro_batch_size=2,
        learning_rate=0.0001,
        epochs=2,
        warmup_updates=0,
        validation_epochs=1,
        checkpoint_epochs=1,
    )
    c["solver"]["steps"] = 2
    return c


class Fixture(torch.utils.data.TensorDataset):
    def __init__(self, subjects, n=4, length=1024):
        g = torch.Generator().manual_seed(subjects[0])
        self.subject_ids = subjects
        self.pairs = np.array([[subjects[0], i, i] for i in range(n)])
        values = [torch.randn(n, 2, 16, generator=g), torch.randn(n, length, generator=g) * 0.1]
        if subjects == [6]:
            values.append(torch.ones(n))
        super().__init__(*values)


class FinalArchitecture(unittest.TestCase):
    def test_frozen_configuration(self):
        c = load_final()
        t = c["training"]
        self.assertEqual((t["epochs"], t["batch_size"], t["micro_batch_size"]), (400, 32, 4))
        self.assertEqual(t["learning_rate"], 5e-5 * 32 / 256)
        self.assertEqual(t["ema_decays"], [0.9999, 0.9996])
        self.assertEqual((c["solver"]["steps"], c["flow"]["noise_scale"]), (100, 1))
        self.assertEqual(
            [c["dataset"][k + "_subjects"] for k in ("train", "val", "test")],
            [[1, 2, 3, 4], [5], [6]],
        )
        self.assertFalse(c["evaluation"]["protocol_matched"])

    def test_manifest_and_middle_dropout(self):
        with torch.device("meta"):
            net = build_model(load_final())
        s = net.model.spec
        self.assertEqual(
            (s.depth, s.width, s.inner, s.heads, s.frame, s.patch, s.eeg_tokens, s.audio_tokens),
            (16, 1024, 2730, 16, 80, 256, 50, 250),
        )
        self.assertEqual(sum(p.numel() for p in net.parameters()), 312800832)
        self.assertEqual(len(net.state_dict()), 243)
        for i, b in enumerate(net.model.blocks):
            self.assertIsInstance(b.norm1, nn.LayerNorm)
            self.assertIsInstance(b.norm2, nn.LayerNorm)
            self.assertIsInstance(b.attn.q_norm, RMS)
            self.assertIsInstance(b.attn.k_norm, RMS)
            p = 0.1 if 4 <= i < 12 else 0.0
            self.assertEqual((b.attn.attn_drop.p, b.attn.proj_drop.p, b.mlp.drop.p), (p, p, p))
        self.assertIsInstance(net.model.final_layer.norm_final, RMS)

    def test_train_eval_dropout_and_centering(self):
        torch.manual_seed(15)
        model = build_model(small()).model
        x = torch.ones(1000)
        for i, block in enumerate(model.blocks):
            for drop in (block.attn.attn_drop, block.attn.proj_drop, block.mlp.drop):
                self.assertEqual(bool((drop.train()(x) == 0).any()), i in (1, 2))
                self.assertTrue(torch.equal(x, drop.eval()(x)))
            self.assertEqual(block.norm1(torch.ones(2, 16)).count_nonzero().item(), 0)

    def test_transform_and_inverse(self):
        d = load_final()["dataset"]
        raw = torch.stack((torch.zeros(4000), torch.linspace(-1, 1, 4000)))
        for peak in (0.0, 0.001, 0.75, 2.0):
            x = torch.linspace(-peak, peak, 64000)
            eeg, y = transform(raw, x, d)
            self.assertTrue(eeg[0].eq(0).all())
            self.assertAlmostEqual(eeg[1].std(correction=0).item(), 1.0, places=6)
            gain = audio_gain(x, d)
            self.assertLessEqual(gain.item(), 20.0)
            self.assertAlmostEqual(y.abs().max().item(), min(0.95, 20 * peak), places=6)
            torch.testing.assert_close(restore_reference(y, gain), x)
        with self.assertRaises(ValueError):
            restore_reference(x, torch.tensor(0.0))


class FinalFlowTests(unittest.TestCase):
    def setUp(self):
        self.flow = FinalFlow(**load_final()["flow"])

    def test_draws_and_unit_gaussian(self):
        torch.manual_seed(17)
        times = self.flow.times(4096, CPU)
        torch.manual_seed(17)
        sigma = (-2.5 + torch.randn(4096)).exp()
        torch.testing.assert_close(times, (sigma / (1 + sigma)).clamp_max(0.98))
        net = build_model(small())
        _, d = self.flow.loss(net, torch.randn(4, 2, 16), torch.zeros(4, 1024), details=True)
        self.assertAlmostEqual(d["start"].std().item(), 1, delta=0.06)
        with self.assertRaises(ValueError):
            FinalFlow(0.3, "lognormal", -2.5, 1, 0.02)

    def test_exact_interior_loss_and_gradient(self):
        class Clean(nn.Module):
            def __init__(self):
                super().__init__()
                self.p = nn.Parameter(torch.tensor([[0.1, 0.2], [0.15, 0.05]]))

            def forward(self, z, eeg, t):
                return self.p

        net = Clean()
        x = torch.tensor([[0.5, 0.6], [0.4, -0.3]])
        n = torch.tensor([[1.0, -0.75], [-0.3, 0.9]])
        times = torch.tensor([0.0, 0.99])
        loss, d = self.flow.loss(net, x, x, times=times, noise=n, details=True)
        torch.testing.assert_close(d["start"], n)
        torch.testing.assert_close(d["target"], x - n)
        torch.testing.assert_close(d["state"], times[:, None] * x + (1 - times[:, None]) * n)
        expected = (net.p - x).abs() / (1 - times[:, None])
        torch.testing.assert_close(loss, expected.mean())
        loss.backward()
        torch.testing.assert_close(net.p.grad, (net.p - x).sign() / 4 / (1 - times[:, None]))
        with self.assertRaises(ValueError):
            self.flow.loss(net, x, x, times=torch.ones(2))
        self.assertTrue(self.flow.velocity(x, n, torch.ones(2)).isfinite().all())
        self.assertFalse(
            torch.allclose(d["velocity"], Flow.velocity(self.flow, net.p, d["state"], times))
        )

    def test_heun_100_intervals_and_endpoint(self):
        class ConstantClean(nn.Module):
            model = SimpleNamespace(spec=SimpleNamespace(audio_length=2))

            def forward(self, z, eeg, t):
                return eeg

        net = ConstantClean().eval()
        n = torch.tensor([[1.0, -0.5]])
        target = torch.tensor([[0.3, 0.4]])
        trace = []
        wave = self.flow.generate(
            net, target, n, trace=lambda x, t: trace.append((x.clone(), float(t[0])))
        )
        self.assertEqual(len(trace), 201)
        self.assertEqual(trace[-2][1], 1.0)
        self.assertTrue(torch.equal(wave, target))
        for x, t in trace[:-1:2]:
            torch.testing.assert_close(x, (1 - t) * n + t * target, atol=2e-6, rtol=1e-5)
        self.assertTrue(all(x.isfinite().all() for x, _ in trace))
        with self.assertRaises(ValueError):
            self.flow.generate(net, target, n, steps=0)

    def test_analytical_heun_corrector_and_target_free_input(self):
        class Field(FinalFlow):
            def velocity(self, prediction, state, times):
                return times[:, None].expand_as(state)

        class Identity(nn.Module):
            model = SimpleNamespace(spec=SimpleNamespace(audio_length=8))

            def forward(self, z, eeg, t):
                return z

        n = torch.randn(2, 8)
        result = Field(**load_final()["flow"]).generate(Identity().eval(), torch.zeros(2, 3), n)
        torch.testing.assert_close(result, n + 0.5)


class FinalPipeline(unittest.TestCase):
    def test_preflight_blocks_missing_data_and_resume_without_writes(self):
        c = load_final()
        with tempfile.TemporaryDirectory() as tmp:
            c["dataset"]["data_root"] = tmp
            folder = Path(tmp) / "unused"
            p = preflight(c, folder, CPU, True)
            self.assertFalse(p["ready"])
            self.assertEqual(p["updates"], 270000)
            self.assertIn("Missing V8 resume files", p["problems"])
            self.assertEqual(len(p["missing"]), 7)
            self.assertFalse(folder.exists())

    def test_scheduler_adamw_and_ema(self):
        t = load_final()["training"]
        self.assertEqual(schedule(t, 0, 270000), 0)
        self.assertEqual(schedule(t, 3375, 270000), 6.25e-6)
        self.assertAlmostEqual(schedule(t, 270000, 270000), 0)
        self.assertLess(schedule(t, 140000, 270000), t["learning_rate"])
        model = nn.Linear(1, 1)
        opt = optimizer_for(model, t)
        self.assertIsInstance(opt, torch.optim.AdamW)
        self.assertEqual(opt.param_groups[0]["betas"], (0.9, 0.95))
        ema = Averages(model, t["ema_decays"])
        orig = model.weight.detach().clone()
        with torch.no_grad():
            model.weight.add_(1)
        ema.update(model)
        for r, state in zip(t["ema_decays"], ema.states):
            torch.testing.assert_close(state["weight"], orig + 1 - r)

    def test_accumulation_matches_one_batch(self):
        class Fixed(FinalFlow):
            def loss(self, net, eeg, audio):
                return super().loss(
                    net,
                    eeg,
                    audio,
                    times=torch.full((len(eeg),), 0.25),
                    noise=torch.ones_like(audio),
                )

        c = small()
        c["model"].update(attention_dropout=0.0, projection_dropout=0.0)
        c["dropout"]["feed_forward"] = 0.0
        a = build_model(c)
        b = copy.deepcopy(a)
        batch = Fixture([1]).tensors
        for net, micro in ((a, 2), (b, 4)):
            opts = dict(c["training"], micro_batch_size=micro)
            ema = Averages(net, opts["ema_decays"])
            train_update(
                net, Fixed(**c["flow"]), optimizer_for(net, opts), ema, batch, opts, 0, 2, CPU
            )
        for x, y in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(x.grad, y.grad, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(x, y, atol=2e-6, rtol=1e-5)

    def test_interruption_exact_replay_and_retention(self):
        c = small()
        a, b = Fixture([1, 2, 3, 4], 8), Fixture([5])
        with tempfile.TemporaryDirectory() as tmp:
            one, two = Path(tmp) / "one", Path(tmp) / "two"
            train(c, a, b, one, CPU)
            train(c, a, b, two, CPU, until_epoch=1)
            first = load_state(two, c)
            with patch("Src.final_training.torch.save", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    save_latest(two, first)
            self.assertEqual(load_state(two, c)["epoch"], 1)
            self.assertFalse(list(two.glob(".v8-*")))
            with self.assertRaises(ValueError):
                load_state(two, c, complete=True)
            train(c, a, b, two, CPU, resume=True)
            u, v = [load_state(p, c, complete=True) for p in (one, two)]
            self.assertEqual(u["step"], 4)
            for track in ("model", "model_ema1", "model_ema2"):
                for key in u[track]:
                    self.assertTrue(torch.equal(u[track][key], v[track][key]))
            for i, values in u["optimizer"]["state"].items():
                for name, tensor in values.items():
                    self.assertTrue(torch.equal(tensor, v["optimizer"]["state"][i][name]))
            self.assertEqual(
                u["history"][-1]["validation_ema1_l1"], v["history"][-1]["validation_ema1_l1"]
            )
            self.assertEqual(len(list(two.glob("*.pt"))), 1)
            self.assertEqual(len(list(two.glob("updates-*.jsonl"))), 2)
            with self.assertRaises(ValueError):
                eval_model(two, c)
            with self.assertRaises(ValueError):
                train(c, a, b, two, CPU, resume=True)
            with self.assertRaises(FileExistsError):
                train(c, a, b, one, CPU)
            with self.assertRaises(ValueError):
                load_state(one, load_final())
            with self.assertRaises(ValueError):
                directory(c, "../earlier")

    def test_real_backends_after_tiny_synthetic_training(self):
        try:
            info = backend_info()
        except FileNotFoundError as exc:
            self.skipTest(str(exc))
        self.assertEqual(len(info["weights"]), 4)
        c = small(64000)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "smoke"
            train(c, Fixture([1, 2, 3, 4], 4, 64000), Fixture([5], 2, 64000), folder, CPU)
            state = load_state(folder, c, complete=True)
            net = build_model(c)
            net.load_state_dict(state["model_ema1"])
            report = score(net.eval(), Fixture([6], 2, 64000), c, CPU, cpu_encoder())
            self.assertEqual(report["frames_per_side"], 8)
            self.assertEqual(len(report["psd"]["hz"]), 513)
            self.assertTrue(all(math.isfinite(report["metrics"][k]) for k in TARGETS))
            self.assertEqual(len(report["records"]), 2)
            self.assertEqual(report["clip_statistics"]["gt_sig"]["n"], 2)
            self.assertEqual(acceptance(report, load_final())["status"], "BLOCKED")

    def test_acceptance_two_sided_inclusive_and_protocol_gated(self):
        from decimal import Decimal

        for factor, passed in (
            ("0.95", True),
            ("1.05", True),
            ("0.9499999", False),
            ("1.0500001", False),
        ):
            metrics = {k: float(Decimal(str(v)) * Decimal(factor)) for k, v in TARGETS.items()}
            result = acceptance(dict(metrics=metrics, protocol_matched=True), load_final())
            self.assertEqual(result["numeric_only_all_within_5pct"], passed)
            self.assertIsNone(result["accepted"])
            self.assertEqual(result["status"], "BLOCKED")
        with self.assertRaises(ValueError):
            acceptance(dict(metrics={}), load_final())


if __name__ == "__main__":
    unittest.main()
