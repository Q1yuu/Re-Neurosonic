"""Frozen CineBrain routes. Paper-specific choices are isolated from the V7 parity path."""

import hashlib
import json

import numpy as np
import torch
from torch import nn

from .dataset import CineBrainDataset
from .final_route import CONFIG, CONFIG_SHA256, EXPERIMENT, OUTPUT, REFERENCE, ROUTE
from .v7_data import check_index, transform
from .v7_flow import Flow
from .v7_model import Architecture, NeuroSonicV7


def load_final():
    payload = CONFIG.read_bytes()
    if hashlib.sha256(payload).hexdigest() != CONFIG_SHA256:
        raise ValueError("Frozen configuration was modified")
    c = json.loads(payload)
    if (c["experiment_name"], c["output_root"], f"v{c['version']}") != (EXPERIMENT, OUTPUT, ROUTE):
        raise ValueError("Inconsistent formal route")
    return c


def build_model(c):
    spec = Architecture(**c["model"])
    norm = "rms_norm" if REFERENCE else "layer_norm"
    if c["residual_norm"] != norm or c["dropout"] != dict(
        first=spec.depth // 4, stop=3 * (spec.depth // 4), feed_forward=spec.projection_dropout
    ):
        raise ValueError("Inconsistent residual or dropout policy")
    net = NeuroSonicV7(spec)
    if REFERENCE:
        return net
    # Eqs. 7–8 explicitly center residual streams. Preserve the learned scale,
    # adaptive shift, Q/K RMSNorm (Eq. 10), decoder and state-dict shapes.
    for block in net.model.blocks:
        block.norm1 = nn.LayerNorm(spec.width, eps=1e-6, bias=False)
        block.norm2 = nn.LayerNorm(spec.width, eps=1e-6, bias=False)
    return net


class PaperFlow(Flow):
    """Unit prior, exact Eq. 11 in the open interval, finite endpoint extension."""

    def __post_init__(self):
        super().__post_init__()
        if self.noise_scale != 1.0 or not 0 < self.t_eps < 1:
            raise ValueError("V8 requires a standard Gaussian prior and an interior training cap")

    def velocity(self, prediction, state, times):
        dt = 1.0 - times.float()
        divisor = torch.where(dt == 0, self.t_eps, dt)
        return (prediction.float() - state.float()) / divisor[:, None]

    def loss(self, net, eeg, audio, *, times=None, noise=None, details=False):
        if times is not None and (not times.isfinite().all() or (times >= 1).any()):
            raise ValueError("Training times must be finite and below one")
        return super().loss(net, eeg, audio, times=times, noise=noise, details=details)

    @torch.no_grad()
    def generate(self, net, eeg, noise, *, steps=100, trace=None):
        if type(steps) is not int or steps < 1:
            raise ValueError("Expected positive interval count")
        return super().generate(net, eeg, noise, nodes=steps + 1, trace=trace)


FinalFlow = Flow if REFERENCE else PaperFlow


def audio_gain(audio, d):
    level = audio.abs().amax(dim=-1)
    return (d["audio_target"] / level.clamp_min(d["audio_eps"])).clamp_max(d["audio_max_gain"])


def restore_reference(normalized, gain):
    """Invert a known source gain only. A generated waveform has no observed source gain."""
    if gain.shape != normalized.shape[:-1] or not gain.isfinite().all() or (gain <= 0).any():
        raise ValueError("Expected one finite positive gain per waveform")
    return normalized / gain[..., None]


class FinalDataset(CineBrainDataset):
    def __init__(self, d, split):
        self.d = d
        self.split = split
        if split not in ("train", "val", "test"):
            raise ValueError("Invalid split")
        groups = [d[k + "_subjects"] for k in ("train", "val", "test")]
        if groups != [[1, 2, 3, 4], [5], [6]] or (d["normalization"], d["audio_normalization"]) != (
            "clip_channel",
            "peak",
        ):
            raise ValueError("Unapproved partition or normalization")
        subjects = d[split + "_subjects"]
        index = check_index(d)
        super().__init__(d["data_root"], subjects)
        if not np.array_equal(self.pairs, index[np.isin(index[:, 0], subjects)]):
            raise ValueError("Unexpected ordering or split")

    def __getitem__(self, index):
        eeg, audio = super().__getitem__(index)
        x, y = transform(eeg, audio, self.d)
        if self.split == "test":
            gain = audio_gain(audio, self.d)
            return x, y, gain
        return x, y
