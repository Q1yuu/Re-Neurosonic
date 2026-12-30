"""V7 conditional flow and fixed-grid sampler. Noise arguments are unit draws."""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Flow:
    noise_scale: float
    time_distribution: str
    p_mean: float
    p_std: float
    t_eps: float

    def __post_init__(self):
        if not all(map(math.isfinite, (self.noise_scale, self.p_mean, self.p_std, self.t_eps))):
            raise ValueError("Nonfinite flow parameter")
        if (
            not torch.finfo(torch.float32).tiny <= self.t_eps < 1
            or self.noise_scale <= 0
            or self.p_std < 0
        ):
            raise ValueError("Invalid prior, standard deviation or denominator floor")
        if self.time_distribution not in {"lognormal", "uniform", "sigmoid"}:
            raise ValueError("Unknown time law")

    def times(self, count, device):
        bound = 1.0 - self.t_eps
        if self.time_distribution == "uniform":
            return torch.rand(count, device=device) * bound
        logits = torch.randn(count, device=device) * self.p_std + self.p_mean
        if self.time_distribution == "sigmoid":
            times = logits.sigmoid()
        else:
            sigma = logits.exp()
            # Preserve the reference arithmetic, including its rounding in FP32.
            times = torch.where(sigma.isinf(), 1.0, sigma / (1.0 + sigma))
        return times.clamp(0.0, bound)

    def velocity(self, prediction, state, times):
        divisor = (1.0 - times.float()).clamp_min(self.t_eps)
        return (prediction - state) / divisor[:, None]

    def loss(self, net, eeg, audio, *, times=None, noise=None, details=False):
        if audio.ndim != 2 or len(audio) != len(eeg):
            raise ValueError("Expected paired waveforms and EEG")
        if times is None:
            times = self.times(len(audio), audio.device)
        elif times.shape != (len(audio),) or not ((times >= 0) & (times <= 1)).all():
            raise ValueError("Times must be finite and in [0,1]")
        if noise is None:
            noise = torch.randn_like(audio)
        if noise.shape != audio.shape:
            raise ValueError("Noise and target shapes differ")
        start = noise * self.noise_scale
        t = times.float()[:, None]
        state = t * audio + (1.0 - t) * start
        pred = net(state, eeg, times)
        target = audio - start
        velocity = self.velocity(pred, state, times)
        loss = F.l1_loss(velocity, target, reduction="mean")
        if details:
            return loss, dict(
                state=state,
                times=times,
                start=start,
                prediction=pred,
                target=target,
                velocity=velocity,
            )
        return loss

    @torch.no_grad()
    def generate(self, net, eeg, noise, *, nodes=100, trace=None):
        """Start at zero time. No ground truth is accepted. Trace receives each model input."""
        if net.training or type(nodes) is not int or nodes < 2:
            raise ValueError("Require eval mode and at least two grid nodes")
        if noise.shape != (len(eeg), net.model.spec.audio_length) or noise.device != eeg.device:
            raise ValueError("Expected a full waveform of noise per EEG on the same device")
        state = noise.float() * self.noise_scale
        grid = torch.linspace(0.0, 1.0, nodes, device=eeg.device, dtype=torch.float32)

        def evaluate(x, time, terminal=False):
            batch_t = time.expand(len(eeg))
            if trace is not None:
                trace(x, batch_t)
            clean = net(x, eeg, batch_t)
            return clean if terminal else self.velocity(clean, x, batch_t)

        for left, right in zip(grid[:-1], grid[1:]):
            dt = right - left
            first = evaluate(state, left)
            second = evaluate(state + dt * first, right)
            state = state + dt * (0.5 * (first + second))
        result = evaluate(state, grid[-1], terminal=True)
        if not result.isfinite().all():
            raise FloatingPointError("Nonfinite terminal waveform")
        return result
