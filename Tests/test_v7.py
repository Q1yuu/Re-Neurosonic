"""V7 mathematical and bounded CPU integration checks. No release assets needed."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from Scripts.run_v7 import approved_overfit, destination
from Src.v7_data import CineV7, load_config, transform
from Src.v7_flow import Flow
from Src.v7_model import Architecture, NeuroSonicV7, RMS, affine
from Src.v7_release import load_release
from Src.v7_training import (
    Averages,
    load_experiment,
    optimizer_for,
    promotion,
    recipes,
    run_candidate,
    schedule,
    separation,
    train_update,
)


def small():
    return Architecture(
        channels=2,
        eeg_length=16,
        frame=4,
        hop=4,
        audio_length=1024,
        patch=128,
        width=16,
        depth=4,
        heads=2,
    )


class ModelTests(unittest.TestCase):
    def test_cine_shape_manifest(self):
        with torch.device("meta"):
            net = NeuroSonicV7(Architecture(**load_config()["model"]))
        self.assertEqual(sum(p.numel() for p in net.parameters()), 312800832)
        self.assertEqual(len(net.state_dict()), 243)
        s = net.model.spec
        self.assertEqual((s.eeg_tokens, s.audio_tokens, s.inner), (50, 250, 2730))
        self.assertNotIn("model.audio_pos_idx", net.state_dict())
        for b in net.model.blocks:
            self.assertEqual(b.mlp.w12.weight.shape, (5460, 1024))
            self.assertEqual(b.attn.q_norm.weight.shape, (64,))

    def test_contiguous_frames_and_padding(self):
        model = NeuroSonicV7(small()).model
        eeg = torch.arange(48.0).reshape(1, 3, 16)
        frames = model.eeg_patches(eeg)
        self.assertEqual(frames.shape, (1, 4, 8))
        self.assertEqual(frames[0, 1].tolist(), [4, 5, 6, 7, 20, 21, 22, 23])
        short = model.eeg_patches(eeg[:, :, :13])
        self.assertEqual(short[0, -1].tolist(), [12, 0, 0, 0, 28, 0, 0, 0])
        with self.assertRaises(ValueError):
            model.eeg_patches(eeg[:, :1])

    def test_audio_crop_pad_and_partial_patch(self):
        model = NeuroSonicV7(replace(small(), audio_length=257)).model
        x = torch.arange(300.0)[None]
        patches = model.audio_patches(x)
        self.assertEqual(patches.shape, (1, 3, 128))
        self.assertTrue(torch.equal(patches.flatten(1)[:, :257], x[:, :257]))
        self.assertFalse(patches.flatten(1)[:, 257:].any())
        self.assertFalse(model.audio_patches(x[:, :10]).flatten(1)[:, 10:].any())
        self.assertEqual(model(x, torch.zeros(1, 2, 16), torch.ones(1)).shape, (1, 257))

    def test_fresh_identity_and_zero_output(self):
        net = NeuroSonicV7(small())
        x = torch.randn(2, 12, 16)
        c = torch.randn(2, 16)
        for block in net.model.blocks:
            self.assertTrue(torch.equal(block(x, c), x))
        self.assertFalse(net(torch.randn(2, 1024), torch.randn(2, 2, 16), torch.rand(2)).any())
        self.assertTrue(net.model.eeg_pos.requires_grad)
        self.assertGreater(net.model.audio_pos.weight.std().item(), 0.0)

    def test_rms_and_residual_modulation(self):
        x = torch.tensor([[[3.0, 4.0]]])
        torch.testing.assert_close(RMS(2)(x), x / (12.5 + 1e-6) ** 0.5, atol=1e-6, rtol=1e-6)
        self.assertEqual(
            affine(x, torch.tensor([[2.0, 3.0]]), torch.tensor([[1.0, 2.0]])).tolist(),
            [[[8.0, 15.0]]],
        )

    def test_selective_dropout(self):
        model = NeuroSonicV7(replace(small(), attention_dropout=0.1, projection_dropout=0.2)).model
        for i, b in enumerate(model.blocks):
            self.assertEqual(b.attn.attn_drop.p, 0.1 if i in (1, 2) else 0)
            self.assertEqual(b.mlp.drop.p, 0.2 if i in (1, 2) else 0)
            self.assertEqual(b.attn.proj_drop.p, b.mlp.drop.p)

    def test_release_digest_rejects_foreign_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pth"
            path.write_bytes(b"unknown release")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_release(path)


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.flow = Flow(**load_config()["flow"])
        self.net = NeuroSonicV7(small())
        self.x = torch.randn(3, 1024)
        self.eeg = torch.randn(3, 2, 16)
        self.z = torch.randn_like(self.x)

    def test_interpolation_and_coordinate_mean(self):
        t = torch.tensor([0.0, 0.25, 0.5])
        for scale in (0.3, 1.0):
            flow = replace(self.flow, noise_scale=scale)
            loss, d = flow.loss(self.net, self.eeg, self.x, times=t, noise=self.z, details=True)
            start = self.z * scale
            self.assertTrue(torch.equal(d["target"], self.x - start))
            self.assertTrue(
                torch.equal(d["state"], t[:, None] * self.x + (1.0 - t[:, None]) * start)
            )
            expected = (-d["state"] / (1.0 - t[:, None]) - (self.x - start)).abs()
            self.assertTrue(torch.equal(loss, expected.mean()))
            torch.testing.assert_close(loss * 1024, expected.sum(1).mean(), atol=1e-5, rtol=1e-6)

    def test_boundary_and_finite_gradients(self):
        t = torch.tensor([0.98, 0.99999994, 1.0])
        loss, d = self.flow.loss(self.net, self.eeg, self.x, times=t, noise=self.z, details=True)
        expected = -d["state"] / 0.02
        self.assertTrue(torch.equal(d["velocity"], expected))
        loss.backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in self.net.parameters()))

    def test_invalid_times_and_floor(self):
        for t in [-0.1, 1.1, float("nan")]:
            with self.assertRaises(ValueError):
                self.flow.loss(self.net, self.eeg, self.x, times=torch.full((3,), t))
        for eps in [0, 1, -1, float("nan")]:
            with self.assertRaises(ValueError):
                replace(self.flow, t_eps=eps)

    def test_laws_and_clamp(self):
        for mode in ("lognormal", "sigmoid", "uniform"):
            f = replace(self.flow, time_distribution=mode)
            torch.manual_seed(42)
            drawn = f.times(4096, "cpu")
            self.assertTrue(((drawn >= 0) & (drawn <= 0.98)).all())
            torch.manual_seed(42)
            expected = (
                torch.rand(4096) * 0.98
                if mode == "uniform"
                else (torch.randn(4096) - 2.5).sigmoid().clamp_max(0.98)
            )
            torch.testing.assert_close(drawn, expected, atol=1e-7, rtol=1e-6)
        extreme = replace(self.flow, p_mean=1000.0).times(2, "cpu")
        self.assertTrue(torch.equal(extreme, torch.full_like(extreme, 0.98)))

    def test_grid_and_endpoint(self):
        times, states = [], []

        def trace(x, t):
            times.append(t[0].item())
            states.append(x)

        out = self.flow.generate(self.net.eval(), self.eeg, self.z, trace=trace)
        grid = torch.linspace(0, 1, 100).tolist()
        self.assertEqual(times, [x for p in zip(grid, grid[1:]) for x in p] + [1.0])
        self.assertTrue(torch.equal(states[0], self.z * 0.3))
        self.assertFalse(out.any())
        self.assertTrue(states[-1].isfinite().all())

    def test_two_node_analytic_heun(self):
        # With a zero head the two field calls are -z0 and 0. The final state is z0/2.
        states = []
        out = self.flow.generate(
            self.net.eval(), self.eeg, self.z, nodes=2, trace=lambda x, t: states.append(x)
        )
        self.assertTrue(torch.equal(states[2], states[0] / 2))
        self.assertFalse(out.any())
        with self.assertRaises(ValueError):
            self.flow.generate(self.net, self.eeg, self.z, nodes=1)
        with self.assertRaises(ValueError):
            self.flow.generate(self.net.train(), self.eeg, self.z)


class InputTests(unittest.TestCase):
    def setUp(self):
        self.d = load_config()["dataset"]

    def test_clip_channel_and_gain(self):
        e = torch.tensor([[1.0, 3.0], [2.0, 2.0]])
        x = torch.tensor([0.0, -0.5])
        a, b = transform(e, x, self.d)
        self.assertEqual(a.tolist(), [[-1.0, 1.0], [0.0, 0.0]])
        self.assertTrue(torch.equal(b, torch.tensor([0.0, -0.95])))
        self.assertTrue(torch.equal(transform(e, x * 0.001, self.d)[1], x * 0.001 * 20))
        self.assertFalse(transform(e, x * 0, self.d)[1].any())

    def test_explicit_training_stats_and_raw(self):
        e, x = torch.randn(2, 16), torch.randn(1024)
        d = dict(self.d, normalization="train_channel", audio_normalization="none")
        with self.assertRaises(ValueError):
            transform(e, x, d)
        a, b = transform(e, x, d, (torch.zeros(2, 1), torch.ones(2, 1)))
        self.assertTrue(torch.equal(a, e) and torch.equal(b, x))
        raw = dict(d, normalization="none", audio_normalization="rms", audio_target=0.1)
        a, b = transform(e, x, raw)
        self.assertTrue(torch.equal(a, e))
        self.assertAlmostEqual(float(b.square().mean().sqrt()), 0.1, places=6)

    def test_scope_and_output_guards(self):
        with self.assertRaises(ValueError):
            CineV7(self.d, [6])
        c = load_config()
        with self.assertRaises(ValueError):
            destination(c, "../cinebrain_full")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "drift.json"
            c["dataset"]["val_subjects"] = [6]
            path.write_text(json.dumps(c))
            with self.assertRaises(ValueError):
                load_config(path)


class Fixture(torch.utils.data.TensorDataset):
    """Reduced synthetic data for exercising I/O and update scheduling only."""

    def __init__(self, subject):
        super().__init__(torch.randn(4, 2, 16), torch.randn(4, 1024))
        self.subject_ids = [subject]
        self.pairs = np.asarray([(subject, i, i) for i in range(4)])


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.c = load_config()
        self.c["model"] = asdict(small())
        self.c["solver"]["nodes"] = 3
        self.c["training"].update(batch_size=2, micro_batch_size=1)
        self.c["overfit"].update(updates=2, eval_every=1)
        self.c["pilot"].update(updates=2, eval_every=1, validation_pairs=2)
        self.opt = self.c["training"]

    def test_decay_groups_and_schedule(self):
        net = NeuroSonicV7(small())
        opts = dict(self.opt, weight_decay=0.01, warmup_updates=2)
        optimizer = optimizer_for(net, opts)
        self.assertEqual(optimizer.defaults["betas"], (0.9, 0.95))
        self.assertEqual([g["weight_decay"] for g in optimizer.param_groups], [0.0, 0.01])
        self.assertTrue(all(p.ndim == 1 for p in optimizer.param_groups[0]["params"]))
        self.assertEqual(schedule(opts, 0, 10), 0.0)
        self.assertEqual(schedule(opts, 2, 10), opts["learning_rate"])
        self.assertAlmostEqual(
            schedule(opts, 6, 10), 0.5 * (opts["learning_rate"] + opts["min_lr"])
        )
        self.assertEqual(schedule(opts, 10, 10), opts["min_lr"])

    def test_ema_both_branches_and_restoration(self):
        net = NeuroSonicV7(small())
        averages = Averages(net, self.opt["ema_decays"])
        p = net.model.final_layer.linear.bias
        with torch.no_grad():
            p.fill_(1.0)
        averages.update(net)
        for i, rate in enumerate(self.opt["ema_decays"], 1):
            with averages.sampling(net, i):
                self.assertTrue(torch.equal(p, torch.full_like(p, 1 - rate)))
            self.assertTrue(torch.equal(p, torch.ones_like(p)))

    def test_nonfinite_stops_before_update(self):
        net = NeuroSonicV7(small())
        optimizer = optimizer_for(net, self.opt)
        ema = Averages(net, self.opt["ema_decays"])
        with self.assertRaises(FloatingPointError):
            train_update(
                net,
                Flow(**self.c["flow"]),
                optimizer,
                ema,
                (torch.ones(1, 2, 16), torch.full((1, 1024), float("nan"))),
                self.opt,
                0,
                2,
                torch.device("cpu"),
            )
        self.assertFalse(optimizer.state)

    def test_synthetic_overfit_and_strict_checkpoint(self):
        data = Fixture(1)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "fresh"
            args = self.c, "overfit", "fresh", data, data, folder, torch.device("cpu")
            run = run_candidate(*args)
            self.assertEqual([r["step"] for r in run["history"]], [0, 1, 2])
            self.assertTrue(all(a != b for a, b in zip(run["evaluation_ids"], run["shuffled_ids"])))
            lines = (folder / "updates.jsonl").read_text().splitlines()
            self.assertGreater(json.loads(lines[0])["grad_norm"], 0.0)
            saved = folder / "step_0002.pt"
            for branch in ("model", "model_ema1", "model_ema2"):
                net, flow, step = load_experiment(saved, branch, self.c)
                self.assertEqual(step, 2)
                y = flow.generate(net, data[0][0][None], torch.randn(1, 1024), nodes=3)
                self.assertTrue(y.isfinite().all())
            with self.assertRaises(FileExistsError):
                run_candidate(*args)
            with self.assertRaises(ValueError):
                load_experiment(saved, "unknown", self.c)

    def test_pilot_common_ids_updates_and_noise(self):
        train, val = Fixture(1), Fixture(5)
        with tempfile.TemporaryDirectory() as tmp:
            runs = [
                run_candidate(c, "pilot", name, train, val, Path(tmp) / name, torch.device("cpu"))
                for name, c in recipes(self.c, "pilot")
            ]
            self.assertEqual(len(runs), 3)
            for run in runs:
                self.assertEqual(run["evaluation_ids"], runs[0]["evaluation_ids"])
                self.assertEqual(run["updates"], 2)
                self.assertEqual(run["history"][0], runs[0]["history"][0])
                self.assertEqual(run["weights"], "model_ema1")
            promotion(runs)
            runs[0]["updates"] = 1
            with self.assertRaises(ValueError):
                promotion(runs)

    def test_promotion_and_tie(self):
        def entry(step, value):
            return dict(
                step=step,
                matched=dict(mean=dict(lsd=value, sc=value)),
                shuffled=dict(mean=dict(lsd=3.0, sc=3.0)),
            )

        history = [entry(0, 3.0), entry(1, 2.0), entry(2, 1.0)]
        self.assertTrue(separation(history))
        a = dict(candidate="x", history=history, evaluation_ids=[[5, 0, 0]], updates=2)
        b = dict(a, candidate="y")
        self.assertIsNone(promotion([a, b]))
        b["history"] = [entry(i, 4.0) for i in range(3)]
        self.assertEqual(promotion([a, b]), "x")
        self.assertFalse(separation(b["history"]))
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "report.json"
            file.write_text(json.dumps(dict(stage="pilot")))
            with self.assertRaises(ValueError):
                approved_overfit(file, self.c)

    def test_budget_and_factor_guards(self):
        self.c["overfit"]["pairs"] = 3
        with self.assertRaises(ValueError):
            recipes(self.c, "overfit")
        self.c["pilot"]["updates"] = 400 * 675
        with self.assertRaises(ValueError):
            recipes(self.c, "pilot")
        self.c["pilot"]["updates"] = 2
        self.c["pilot"]["candidates"][1]["flow"] = {"p_mean": 4.0}
        with self.assertRaises(ValueError):
            recipes(self.c, "pilot")
