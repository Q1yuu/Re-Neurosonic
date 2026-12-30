"""Optional, real CPU parity suite against Stage 02 assets. See V7_PARITY_RESULTS."""

import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest

import torch

from Src.dataset import CineBrainDataset
from Src.v7_model import Architecture, NeuroSonicV7
from Src.v7_flow import Flow
from Src.v7_release import load_release, ELEMENTS, TENSORS
from Src.v7_training import optimizer_for, schedule, Averages

PIN = "f71445d55a9614e24372013ae4f7d165281c5e18"
CONFIG = Path("Configs/cinebrain_v7.json")
# Gates in Notes/V7_PARITY_RESULTS.md, fixed before testing.
EXACT = (0.0, 0.0)
FORWARD = (1e-5, 1e-5)
LOSS = (1e-7, 1e-6)
GRAD = (1e-6, 1e-5)
SOLVER = (1e-5, 1e-5)


def official(ref, checkpoint):
    def git(*args):
        return subprocess.check_output(["git", "-C", ref, *args], text=True).strip()

    if git("rev-parse", "HEAD") != PIN or git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("Expected a clean pinned checkout")
    # The CLI imports unreleased data modules. Only its self-contained parser is needed.
    parser = next(
        n
        for n in ast.parse((ref / "train.py").read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "get_args_parser"
    )
    namespace = dict(argparse=argparse, os=os)
    exec(compile(ast.Module([parser], []), "train.py", "exec"), namespace)
    args = namespace["get_args_parser"]().parse_args([])
    args.audio_len, args.eeg_channels, args.eeg_time = 64000, 64, 4000
    args.eeg_frame_len = args.eeg_hop = 80
    sys.path.insert(0, str(ref))
    try:
        from neurosonic import NeuroSonicFlow, NeuroSonicTransformer

        if Path(sys.modules["neurosonic"].__file__).resolve().parent != ref / "neurosonic":
            raise RuntimeError("Unpinned reference import")
        with torch.device("meta"):
            net = NeuroSonicFlow(args)
    finally:
        sys.path.pop(0)
    # The V7 importer has verified the digest and restricted globals before this read.
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["model"]
    net.load_state_dict(state, strict=True, assign=True)
    net.model.audio_pos_idx = torch.arange(net.model.audio_tokens)
    return net.eval(), NeuroSonicTransformer, args


class Errors:
    def __init__(self, tolerance):
        self.atol, self.rtol = tolerance
        self.maximum = [0.0, 0.0]
        self.count = 0

    @torch.no_grad()
    def compare(self, value, ref, name):
        if value.shape != ref.shape or value.dtype != ref.dtype:
            raise AssertionError(f"{name} shape/dtype mismatch")
        diff = (value - ref).abs()
        size = ref.abs()
        absolute = diff.max().item()
        relative = (diff / size.clamp_min(1e-8)).max().item()
        if not (diff <= self.atol + self.rtol * size).all() or not ref.isfinite().all():
            raise AssertionError(f"{name} max abs {absolute}, max rel {relative}")
        self.maximum = [max(a, b) for a, b in zip(self.maximum, (absolute, relative))]
        self.count += 1

    def report(self, label):
        if not self.count:
            raise AssertionError("No comparisons")
        print(label, self.count, "max_abs max_rel", *self.maximum, flush=True)


def activations(model, z, eeg, t):
    tensors, handles = {}, []

    def capture(key):
        def keep(module, inputs, output):
            tensors[key] = output

        return keep

    def before(key):
        def keep(module, inputs):
            tensors[key] = inputs[0]

        return keep

    for name, module in model.named_modules():
        if name in ("eeg_mlp", "audio_embed", "t_embedder", "final_layer") or (
            name.startswith("blocks.")
            and (name.count(".") == 1 or name.endswith((".attn", ".mlp", ".norm1", ".norm2")))
        ):
            handles.append(module.register_forward_hook(capture(name)))
    for layer, name in [
        (model.eeg_mlp, "eeg_frames"),
        (model.audio_embed, "audio_frames"),
        (model.blocks[0], "joint"),
        (model.final_layer, "suffix"),
    ]:
        handles.append(layer.register_forward_pre_hook(before(name)))
    try:
        tensors["wave"] = model(z, eeg, t)
    finally:
        for h in handles:
            h.remove()
    return tensors


class ReferenceParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.getenv("NEUROSONIC_REF") or not os.getenv("NEUROSONIC_CINE"):
            raise unittest.SkipTest("Supply NEUROSONIC_REF and NEUROSONIC_CINE for real parity")
        ref = Path(os.environ["NEUROSONIC_REF"]).resolve()
        checkpoint = Path(os.environ["NEUROSONIC_CINE"])
        cls.cfg = json.loads(CONFIG.read_text())
        cls.flow = Flow(**cls.cfg["flow"])
        cls.ours = load_release(checkpoint)
        cls.ref, cls.reference_type, cls.args = official(ref, checkpoint)
        data = CineBrainDataset(cls.cfg["dataset"]["data_root"], [1])
        if data.pairs[0].tolist() != [1, 0, 0]:
            raise AssertionError("Wrong real verification pair")
        cls.eeg, cls.audio = [x.unsqueeze(0) for x in data[0]]
        cls.noise = torch.randn(cls.audio.shape, generator=torch.Generator().manual_seed(42))

    def test_checkpoint_and_all_shapes(self):
        self.assertEqual(self.ours.model.spec, Architecture(**self.cfg["model"]))
        self.assertEqual(sum(p.numel() for p in self.ours.parameters()), ELEMENTS)
        got, expected = self.ours.state_dict(), self.ref.state_dict()
        self.assertEqual(len(got), TENSORS)
        self.assertEqual(got.keys(), expected.keys())
        for key, tensor in got.items():
            self.assertEqual(tensor.shape, expected[key].shape, key)
            self.assertEqual(tensor.dtype, expected[key].dtype, key)
            self.assertTrue(torch.equal(tensor, expected[key]), key)

    @torch.no_grad()
    def test_forward(self):
        hidden, wave, patches = Errors(FORWARD), Errors(FORWARD), Errors(EXACT)
        for scalar in (0.0, 0.5, 0.99, 1.0):
            t = torch.tensor([scalar])
            z = self.audio * scalar + (1 - scalar) * (self.noise * self.ref.noise_scale)
            ref = activations(self.ref.model, z, self.eeg, t)
            got = activations(self.ours.model, z, self.eeg, t)
            self.assertEqual(got.keys(), ref.keys())
            self.assertEqual(len(got), 89)
            for key in got:
                bucket = patches if key.endswith("_frames") else wave if key == "wave" else hidden
                bucket.compare(got[key], ref[key], key)
            for key, shape in {
                "eeg_frames": (1, 50, 5120),
                "audio_frames": (1, 250, 256),
                "joint": (1, 300, 1024),
                "suffix": (1, 250, 1024),
                "final_layer": (1, 250, 256),
                "wave": (1, 64000),
            }.items():
                self.assertEqual(got[key].shape, shape)
        patches.report("patches")
        hidden.report("activations")
        wave.report("clean")

    def test_fresh_initialization(self):
        torch.manual_seed(42)
        original = self.reference_type(
            audio_len=64,
            audio_patch_len=8,
            eeg_channels=2,
            eeg_time=16,
            eeg_frame_len=4,
            eeg_hop=4,
            hidden_size=16,
            depth=4,
            num_heads=2,
        )
        torch.manual_seed(42)
        ours = NeuroSonicV7(
            Architecture(
                channels=2,
                eeg_length=16,
                frame=4,
                hop=4,
                audio_length=64,
                patch=8,
                width=16,
                depth=4,
                heads=2,
            )
        )
        errors = Errors(EXACT)
        for k, value in original.state_dict().items():
            errors.compare(ours.model.state_dict()[k], value, k)
        errors.report("fresh initialization")

    def test_sampler_branches_and_clamped_velocity(self):
        from dataclasses import replace
        from neurosonic import NeuroSonicFlow

        with torch.device("meta"):
            reference = NeuroSonicFlow(self.args)
        for law in ("lognormal", "uniform", "sigmoid"):
            reference.t_dist = law
            torch.manual_seed(42)
            expected = reference.sample_t(4096, "cpu")
            torch.manual_seed(42)
            drawn = replace(self.flow, time_distribution=law).times(4096, "cpu")
            self.assertTrue(torch.equal(drawn, expected))
        z = self.noise * self.ref.noise_scale
        errors = Errors(FORWARD)
        with torch.no_grad():
            for scalar in (0.98, 0.99999994, 1.0):
                t = torch.tensor([scalar])
                expected = self.ref._predict_v_cfg(z, self.eeg, t)
                y = self.ours(z, self.eeg, t)
                errors.compare(self.flow.velocity(y, z, t), expected, str(scalar))
        errors.report("late velocity")

    def test_reference_optimizer_schedule_and_dual_ema(self):
        from neurosonic import NeuroSonicFlow
        from neurosonic.utils import lr_sched, misc

        with torch.device("meta"):
            reference = NeuroSonicFlow(self.args)
        torch.manual_seed(42)
        reference.model = self.reference_type(
            audio_len=64,
            audio_patch_len=8,
            eeg_channels=2,
            eeg_time=16,
            eeg_frame_len=4,
            eeg_hop=4,
            hidden_size=16,
            depth=4,
            num_heads=2,
        )
        torch.manual_seed(42)
        ours = NeuroSonicV7(
            Architecture(
                channels=2,
                eeg_length=16,
                frame=4,
                hop=4,
                audio_length=64,
                patch=8,
                width=16,
                depth=4,
                heads=2,
            )
        )
        opts = self.cfg["training"]
        reference.ema_params1 = [p.detach().clone() for p in reference.parameters()]
        reference.ema_params2 = [p.detach().clone() for p in reference.parameters()]
        avg = Averages(ours, opts["ema_decays"])
        optimizer = optimizer_for(ours, opts)
        groups = misc.add_weight_decay(reference, opts["weight_decay"])
        reference_opt = torch.optim.AdamW(groups, lr=opts["learning_rate"], betas=(0.9, 0.95))
        args = argparse.Namespace(
            lr=opts["learning_rate"],
            epochs=1,
            warmup_epochs=0,
            min_lr=opts["min_lr"],
            lr_schedule="cosine",
        )
        for step in (0, 1, 225, 450, 674, 675):
            self.assertEqual(
                schedule(opts, step, 675),
                lr_sched.adjust_learning_rate(reference_opt, step / 675, args),
            )
        lr_sched.adjust_learning_rate(reference_opt, 0, args)
        params = dict(reference.named_parameters())
        for name, p in ours.named_parameters():
            params[name].grad = torch.randn_like(p)
            p.grad = params[name].grad.clone()
        optimizer.step()
        reference_opt.step()
        avg.update(ours)
        reference.update_ema()
        errors = Errors(EXACT)
        for i, (name, p) in enumerate(ours.named_parameters()):
            errors.compare(p, params[name], name)
            for k in ("exp_avg", "exp_avg_sq"):
                errors.compare(optimizer.state[p][k], reference_opt.state[params[name]][k], k)
            errors.compare(avg.states[0][name], reference.ema_params1[i], name)
            errors.compare(avg.states[1][name], reference.ema_params2[i], name)
        errors.report("parameter, moments and EMA")

    def test_loss_and_all_gradients(self):
        seen = {}

        def watch(mod, inputs):
            seen["state"], _, seen["times"] = inputs

        handle = self.ref.model.register_forward_pre_hook(watch)
        try:
            torch.manual_seed(42)
            ref_loss = self.ref(self.audio, self.eeg)
            torch.manual_seed(42)
            ours_loss, values = self.flow.loss(self.ours, self.eeg, self.audio, details=True)
            for name in seen:
                self.assertTrue(torch.equal(values[name], seen[name]))
            self.assertTrue(torch.equal(values["target"], self.audio - values["start"]))
            mean = (values["velocity"] - values["target"]).abs().mean()
            self.assertTrue(torch.equal(mean, ours_loss))
            loss = Errors(LOSS)
            loss.compare(ours_loss, ref_loss, "loss")
            loss.report("objective")
            print("loss values", ref_loss.item(), ours_loss.item(), "time", seen["times"].item())
            ref_loss.backward()
            ours_loss.backward()
            errors = Errors(GRAD)
            original = dict(self.ref.named_parameters())
            compared = 0
            for name, p in self.ours.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertIsNotNone(original[name].grad, name)
                errors.compare(p.grad, original[name].grad, name)
                compared += p.numel()
            self.assertEqual((errors.count, compared), (TENSORS, ELEMENTS))
            errors.report("gradients")
        finally:
            handle.remove()
            self.ref.zero_grad(set_to_none=True)
            self.ours.zero_grad(set_to_none=True)

    @torch.no_grad()
    def test_solver_on_real_eeg(self):
        trace = []
        start = time.perf_counter()

        def keep(module, inputs, output):
            trace.append((inputs[0].clone(), inputs[2].clone(), output.clone()))
            if len(trace) % 50 == 0:
                print(
                    "official calls", len(trace), "seconds", round(time.perf_counter() - start, 2)
                )

        handle = self.ref.model.register_forward_hook(keep)
        try:
            ref = self.ref.generate(self.eeg, x_init=self.noise * self.ref.noise_scale)
        finally:
            handle.remove()
        self.assertEqual(len(trace), 199)
        self.assertEqual([float(t) for _, t, _ in trace[-2:]], [1.0, 1.0])
        states, clean, final = Errors(SOLVER), Errors(SOLVER), Errors(SOLVER)

        def compare(module, inputs, output):
            i = states.count
            state, time_value, prediction = trace[i]
            self.assertTrue(torch.equal(time_value, inputs[2]))
            if i == 0:
                self.assertTrue(torch.equal(state, inputs[0]))
            states.compare(inputs[0], state, f"state {i}")
            clean.compare(output, prediction, f"prediction {i}")
            if i == 198:
                final.compare(output, prediction, "terminal")

        handle = self.ours.model.register_forward_hook(compare)
        try:
            got = self.flow.generate(
                self.ours, self.eeg, self.noise, nodes=self.cfg["solver"]["nodes"]
            )
        finally:
            handle.remove()
        self.assertEqual(states.count, len(trace))
        final.compare(got, ref, "waveform")
        states.report("solver inputs")
        clean.report("solver predictions")
        final.report("terminal and returned waveform")
        print(
            "result rms",
            got.square().mean().sqrt().item(),
            "peak",
            got.abs().max().item(),
            "seconds",
            round(time.perf_counter() - start, 2),
        )
