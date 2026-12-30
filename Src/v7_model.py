"""Standalone V7 network. Names implement the public Cine state-dict interface.

See Notes/V7_CHANGE_LOG.md for the pinned reference and decision history.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Architecture:
    channels: int = 64
    eeg_length: int = 4000
    frame: int = 80
    hop: int = 80
    audio_length: int = 64000
    patch: int = 256
    width: int = 1024
    depth: int = 16
    heads: int = 16
    mlp_ratio: int = 4
    time_dim: int = 256
    attention_dropout: float = 0.0
    projection_dropout: float = 0.0

    def __post_init__(self):
        sizes = (
            self.channels,
            self.eeg_length,
            self.frame,
            self.hop,
            self.audio_length,
            self.patch,
            self.width,
            self.depth,
            self.heads,
            self.mlp_ratio,
            self.time_dim,
        )
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Positive integer dimensions required")
        if self.width % self.heads or self.time_dim % 2 or not self.inner:
            raise ValueError("Invalid head, time or intermediate width")
        if not self.eeg_tokens or self.eeg_tokens * self.frame > self.eeg_length:
            raise ValueError("Contiguous EEG frames must fit")
        if any(not 0 <= p < 1 for p in (self.attention_dropout, self.projection_dropout)):
            raise ValueError("Invalid dropout")

    @property
    def eeg_tokens(self):
        return self.eeg_length // self.hop

    @property
    def audio_tokens(self):
        return math.ceil(self.audio_length / self.patch)

    @property
    def inner(self):
        return self.width * self.mlp_ratio * 2 // 3


class RMS(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        work = x.float()
        inverse = torch.rsqrt(work.square().mean(-1, keepdim=True) + 1e-6)
        return ((work * inverse) * self.weight).to(x.dtype)


class Clock(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.half = spec.time_dim // 2
        self.mlp = nn.Sequential(
            nn.Linear(spec.time_dim, spec.width), nn.SiLU(), nn.Linear(spec.width, spec.width)
        )

    def forward(self, t):
        index = torch.arange(self.half, device=t.device, dtype=torch.float32)
        phase = t.float()[:, None] * (-math.log(10000) * index / self.half).exp()
        return self.mlp(torch.cat([phase.cos(), phase.sin()], dim=1))


class JointAttention(nn.Module):
    def __init__(self, spec, middle):
        super().__init__()
        d = spec.width
        self.heads = spec.heads
        self.size = d // spec.heads
        self.q_norm = RMS(self.size)
        self.k_norm = RMS(self.size)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.attn_drop = nn.Dropout(spec.attention_dropout if middle else 0.0)
        self.proj_drop = nn.Dropout(spec.projection_dropout if middle else 0.0)

    def forward(self, x):
        b, n, d = x.shape
        parts = self.qkv(x).reshape(b, n, 3, self.heads, self.size).unbind(2)
        q, k, v = (part.transpose(1, 2) for part in parts)
        q, k = self.q_norm(q), self.k_norm(k)
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = torch.matmul(q.float(), k.float().transpose(-1, -2))
            scores = scores * (1 / math.sqrt(self.size))
        mixed = self.attn_drop(scores.softmax(-1)) @ v
        return self.proj_drop(self.proj(mixed.transpose(1, 2).reshape(b, n, d)))


class SwiGLU(nn.Module):
    def __init__(self, spec, middle):
        super().__init__()
        self.w12 = nn.Linear(spec.width, 2 * spec.inner)
        self.w3 = nn.Linear(spec.inner, spec.width)
        self.drop = nn.Dropout(spec.projection_dropout if middle else 0.0)

    def forward(self, x):
        gate, value = self.w12(x).chunk(2, -1)
        return self.w3(self.drop(F.silu(gate) * value))


def modulation(width, chunks):
    return nn.Sequential(nn.SiLU(), nn.Linear(width, chunks * width))


def affine(x, shift, scale):
    return (scale[:, None] + 1) * x + shift[:, None]


class Block(nn.Module):
    def __init__(self, spec, index):
        super().__init__()
        middle = spec.depth // 4 <= index < 3 * (spec.depth // 4)
        self.norm1 = RMS(spec.width)
        self.attn = JointAttention(spec, middle)
        self.norm2 = RMS(spec.width)
        self.mlp = SwiGLU(spec, middle)
        self.adaLN_modulation = modulation(spec.width, 6)

    def forward(self, x, clock):
        a, b, g, c, d, h = self.adaLN_modulation(clock).chunk(6, -1)
        attended = self.attn(affine(self.norm1(x), a, b))
        x = x + g[:, None] * attended
        return x + h[:, None] * self.mlp(affine(self.norm2(x), c, d))


class Decoder(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.norm_final = RMS(spec.width)
        self.linear = nn.Linear(spec.width, spec.patch)
        self.adaLN_modulation = modulation(spec.width, 2)

    def forward(self, audio, clock):
        shift, scale = self.adaLN_modulation(clock).chunk(2, -1)
        return self.linear(affine(self.norm_final(audio), shift, scale))


def fit_length(x, length):
    if x.size(-1) < length:
        return F.pad(x, (0, length - x.size(-1)))
    return x[..., :length]


class Backbone(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        d = spec.width
        self.t_embedder = Clock(spec)
        self.eeg_mlp = nn.Sequential(
            nn.Linear(spec.channels * spec.frame, 1024), nn.GELU(), nn.Linear(1024, d)
        )
        self.eeg_type = nn.Parameter(torch.empty(1, 1, d))
        self.eeg_pos = nn.Parameter(torch.empty(1, spec.eeg_tokens, d))
        self.audio_embed = nn.Linear(spec.patch, d)
        self.audio_type = nn.Parameter(torch.empty(1, 1, d))
        self.audio_pos = nn.Embedding(spec.audio_tokens, d)
        self.register_buffer("audio_pos_idx", torch.arange(spec.audio_tokens), persistent=False)
        self.blocks = nn.ModuleList(Block(spec, i) for i in range(spec.depth))
        self.final_layer = Decoder(spec)
        self.initialize()

    @torch.no_grad()
    def initialize(self):
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                layer.bias.zero_()
        for tensor in (
            self.t_embedder.mlp[0].weight,
            self.t_embedder.mlp[2].weight,
            self.eeg_type,
            self.eeg_pos,
            self.audio_type,
            self.audio_pos.weight,
        ):
            tensor.normal_(std=0.02)
        for layer in [*self.blocks, self.final_layer]:
            for p in layer.adaLN_modulation.parameters():
                p.zero_()
        for p in self.final_layer.linear.parameters():
            p.zero_()

    def eeg_patches(self, eeg):
        s = self.spec
        if eeg.ndim != 3 or eeg.size(1) < s.channels:
            raise ValueError("Missing EEG channels")
        # Hop determines the count only. Frames themselves are contiguous.
        signal = fit_length(eeg[:, : s.channels], s.eeg_length)
        frames = signal[..., : s.eeg_tokens * s.frame].unflatten(-1, (s.eeg_tokens, s.frame))
        return frames.transpose(1, 2).flatten(2)

    def audio_patches(self, audio):
        s = self.spec
        if audio.ndim != 2:
            raise ValueError("Expected batched mono waveforms")
        signal = fit_length(audio, s.audio_length)
        return fit_length(signal, s.patch * s.audio_tokens).unflatten(1, (s.audio_tokens, s.patch))

    def forward(self, audio, eeg, t):
        if t.shape != (len(audio),) or len(audio) != len(eeg):
            raise ValueError("Require one time and EEG per waveform")
        clock = self.t_embedder(t)
        brain = self.eeg_mlp(self.eeg_patches(eeg)) + self.eeg_type + self.eeg_pos
        sound = self.audio_embed(self.audio_patches(audio))
        sound = sound + self.audio_pos(self.audio_pos_idx)[None] + self.audio_type
        joint = torch.cat([brain, sound], dim=1)
        for block in self.blocks:
            joint = block(joint, clock)
        patches = self.final_layer(joint[:, self.spec.eeg_tokens :], clock)
        return patches.flatten(1)[:, : self.spec.audio_length]


class NeuroSonicV7(nn.Module):
    """Predict clean audio. Flow and optimizer state are intentionally external."""

    def __init__(self, spec=Architecture()):
        super().__init__()
        self.model = Backbone(spec)

    def forward(self, z, eeg, t):
        return self.model(z, eeg, t)
