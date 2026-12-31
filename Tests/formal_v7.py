"""Run in a separate process with NEUROSONIC_FORMAL_ROUTE=v7."""

import argparse
import ast
import io
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from Src import final_handoff as h
from Src.final import build_model, FinalFlow, load_final
from Src.final_evaluation import acceptance, cpu_encoder, score
from Src.final_route import EXTRA, grid, ROUTE, KIND
from Src.final_training import FORMAT, directory
from Src.v7_flow import Flow
from Src.v7_model import RMS
from Src.v7_training import schedule
from Tests import test_final as suite


class Frozen(unittest.TestCase):
    def test_approved_diff(self):
        self.assertEqual(ROUTE, "v7")
        v8 = Path("Configs/cinebrain_final.json")
        self.assertEqual(
            h.digest(v8), "6bb9ef8864d32d05c8522b16e35a91fba3a2b24dbd37fac5d3616387d5d5a7ab"
        )
        c = h.load(v8)
        c.update(
            experiment_name="cinebrain_v7_formal",
            version=7,
            output_root="outputs/cinebrain_v7/formal",
            residual_norm="rms_norm",
        )
        c["model"].update(attention_dropout=0.0, projection_dropout=0.0)
        c["dropout"]["feed_forward"] = 0.0
        c["flow"]["noise_scale"] = 0.3
        del c["solver"]["steps"]
        c["solver"]["nodes"] = 100
        self.assertEqual(load_final(), c)
        self.assertEqual(FORMAT, "cinebrain-final-v7")
        self.assertEqual(KIND, "v7-formal-evaluation")
        self.assertEqual(str(directory(c, "fresh")), "outputs/cinebrain_v7/formal/fresh")
        self.assertIs(FinalFlow, Flow)
        t = c["training"]
        self.assertEqual(t["batch_size"] / t["micro_batch_size"], 8)
        self.assertEqual(
            [schedule(t, i, 270000) for i in (0, 3375, 270000)], [0.0, 5e-5 * 32 / 256, 0.0]
        )
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaises(ValueError):
                load_final()

    def test_effective_network(self):
        with torch.device("meta"):
            net = build_model(load_final())
        self.assertEqual(sum(p.numel() for p in net.parameters()), 312800832)
        self.assertEqual(len(net.model.blocks), 16)
        for b in net.model.blocks:
            for n in (b.norm1, b.norm2, b.attn.q_norm, b.attn.k_norm):
                self.assertIsInstance(n, RMS)
                self.assertTrue(n.weight.requires_grad)
        self.assertTrue(all(m.p == 0 for m in net.modules() if isinstance(m, nn.Dropout)))

    def test_permit_and_inventory(self):
        now = time.time()
        p = h.issue(
            dict(status="RUNNING", locked=False, id="testPod", cost=1, stop_at=now + 600),
            "offline",
            "train",
            "a" * 40,
            1,
        )
        self.assertEqual(p["route"], "v7")
        with self.assertRaises(ValueError):
            h.check_permit(
                dict(p, route="v8"), "offline", "train", "testPod", "a" * 40, time.time()
            )
        ev = "test_" + p["id"]
        required = h.required(ev, "0" * 64)
        self.assertTrue(all(f"evaluation/{ev}/{name}" in required for name in EXTRA))
        for mode in ("train", "resume", "finish"):
            result = subprocess.run(
                ["bash", "Scripts/runpod_final.sh", "v7", mode, "offline"], capture_output=True
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"permit", result.stderr)

    def test_resume(self):
        suite.FinalPipeline(
            "test_interruption_exact_replay_and_retention"
        ).test_interruption_exact_replay_and_retention()

    def test_real_scorers_and_exact_inputs(self):
        c = suite.small(64000)
        c["solver"] = dict(method="heun", nodes=3)
        data = suite.Fixture([6], 2, 64000)
        net = build_model(c).eval()
        streams = {name: io.BytesIO() for name in EXTRA}
        samples = io.BytesIO()
        report = score(net, data, c, suite.CPU, cpu_encoder(), samples=samples, archive=streams)
        self.assertEqual(acceptance(report, load_final())["status"], "BLOCKED")
        eeg, reference, _ = data.tensors
        noise = torch.randn((2, 64000), generator=torch.Generator().manual_seed(0))
        for key, tensor in (("reference", reference), ("eeg", eeg), ("unit_noise", noise)):
            self.assertEqual(
                streams[key + ".f32"].getvalue(), tensor.numpy().astype("<f4").tobytes()
            )
        self.assertEqual(len(samples.getvalue()), 2 * 64000 * 4)
        self.assertEqual(samples.getvalue(), streams["warmup.f32"].getvalue())
        for name in ("reference.f16", "generated.f16"):
            self.assertEqual(len(streams[name].getvalue()), 2 * 4 * 128 * 2)
        self.assertTrue(all(np.isfinite(report["metrics"][k]) for k in suite.TARGETS))


@unittest.skipUnless(os.environ.get("NEUROSONIC_REF"), "Clean pinned reference required")
class Pinned(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ref = Path(os.environ["NEUROSONIC_REF"]).resolve()
        cls.c = load_final()

        def git(*args):
            return subprocess.check_output(["git", "-C", ref, *args], text=True).strip()

        if git("rev-parse", "HEAD") != cls.c["reference"] or git("status", "--porcelain"):
            raise RuntimeError("Expected clean pinned source")
        parser = next(
            n
            for n in ast.parse((ref / "train.py").read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == "get_args_parser"
        )
        scope = dict(argparse=argparse, os=os)
        exec(compile(ast.Module([parser], []), "train.py", "exec"), scope)
        args = scope["get_args_parser"]().parse_args([])
        args.audio_len, args.eeg_channels, args.eeg_time = 64000, 64, 4000
        args.eeg_frame_len = args.eeg_hop = 80
        sys.path.insert(0, str(ref))
        try:
            from neurosonic.flow_matching import NeuroSonicFlow

            if (
                Path(sys.modules["neurosonic.flow_matching"].__file__).resolve()
                != ref / "neurosonic/flow_matching.py"
            ):
                raise RuntimeError("Unexpected reference import")
            with torch.device("meta"):
                cls.ref = NeuroSonicFlow(args)
        finally:
            sys.path.pop(0)
        cls.ours = FinalFlow(**cls.c["flow"])

    def test_exact_draws_and_cap(self):
        r = self.ref
        self.assertEqual(
            (r.t_dist, r.P_mean, r.P_std, r.t_eps, r.noise_scale), ("lognormal", -2.5, 1, 0.02, 0.3)
        )
        torch.manual_seed(0)
        expected = r.sample_t(65536, "cpu")
        torch.manual_seed(0)
        actual = self.ours.times(65536, "cpu")
        self.assertTrue(torch.equal(actual, expected))
        torch.manual_seed(0)
        u = torch.randn(65536) - 2.5
        sigma = u.exp()
        self.assertTrue(torch.equal(actual, (sigma / (1 + sigma)).clamp_max(0.98)))
        differing = int((actual != u.sigmoid().clamp_max(0.98)).sum())
        print(
            "65536 reference draws, maximum error",
            float((actual - expected).abs().max()),
            "sigmoid FP32 differences",
            differing,
        )
        # Force rare finite upper-tail samples through both implementations.
        with patch("torch.randn", return_value=torch.tensor([-8.0, 0.0, 6.0, 7.0, 12.0])):
            t = self.ours.times(5, "cpu")
            self.assertTrue(torch.equal(t, r.sample_t(5, "cpu")))
            self.assertTrue(t[-2:].eq(0.98).all() and t[-3] < 0.98)

    def test_reference_loss_and_solver_with_common_field(self):
        class Field(nn.Module):
            audio_len = 16

            def forward(self, x, eeg, t):
                return x * 0.25 + eeg * t[:, None]

        r = self.ref
        self.assertEqual(
            (r.method, r.steps, r.cfg_scale, r.cond_drop_prob), ("heun", 100, 1.0, 0.0)
        )
        r.model = Field()
        net = nn.Module()
        net.model = Field()
        net.model.spec = argparse.Namespace(audio_length=16)
        net.forward = net.model.forward
        net.eval()
        eeg = torch.linspace(-1.0, 1.0, 32).view(2, 16)
        audio = eeg.square()
        torch.manual_seed(0)
        loss = r(audio, eeg)
        torch.manual_seed(0)
        self.assertTrue(torch.equal(loss, self.ours.loss(net, eeg, audio)))
        torch.manual_seed(0)
        expected = r.generate(eeg)
        torch.manual_seed(0)
        noise = torch.randn_like(audio)
        calls = []
        result = self.ours.generate(
            net, eeg, noise, **grid(self.c), trace=lambda x, t: calls.append((x, t))
        )
        self.assertEqual(len(calls), 199)
        self.assertTrue(torch.equal(calls[0][0], noise * 0.3))
        self.assertTrue(torch.equal(result, expected))
        print("199 calls, maximum solver error", float((result - expected).abs().max()))
