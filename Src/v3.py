"""Reference-guided NeuroSonic objective and integration; independent of legacy paths."""
import math
import torch
from .flow_matching import broadcast_time, interpolate


def sample_time(batch_size, device=None, generator=None, mu=-0.8, sigma=0.8):
    if not math.isfinite(mu) or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError('Invalid logit-normal parameters')
    return (torch.randn(batch_size, device=device, generator=generator,
                        dtype=torch.float32) * sigma + mu).sigmoid()


def velocity(clean, state, t, floor=0.05):
    if not 0 < floor <= 1 or clean.shape != state.shape:
        raise ValueError('Invalid velocity inputs')
    d = (1.0 - broadcast_time(t.float(), state)).clamp_min(floor)
    return (clean.float() - state.float()) / d


def objective(model, eeg, audio, *, noise=None, t=None, mu=-0.8, sigma=0.8, floor=0.05):
    audio = audio.float()
    if noise is None:
        noise = torch.randn_like(audio)
    if t is None:
        t = sample_time(len(audio), device=audio.device, mu=mu, sigma=sigma)
    state = interpolate(noise.float(), audio, t.float())
    clean = model(state, t, eeg)
    # Equivalent to L1 difference between the two clipped velocities.
    # Cancel state algebraically to avoid subtracting nearly equal velocities.
    if clean.shape != audio.shape:
        raise ValueError('Clean prediction shape mismatch')
    return ((clean.float() - audio).abs() /
            (1.0 - broadcast_time(t.float(), audio)).clamp_min(floor)).mean()


@torch.no_grad()
def generate(model, eeg, noise, *, steps=100, floor=0.05):
    """Heun on a linear grid; Euler on the last interval, with the same floor.

    Final Euler is NOT a direct clean prediction when floor > dt.
    No target waveform is available to the solver. Returns scaled audio.
    """
    if steps < 1 or not 0 < floor <= 1 or model.training:
        raise ValueError('Invalid inference setup; call model.eval()')
    if noise.ndim != 2 or eeg.shape[0] != noise.shape[0]:
        raise ValueError('Invalid input shape')
    z = noise.float().clone()
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((len(z),), i * dt, device=z.device, dtype=torch.float32)
        v1 = velocity(model(z, t, eeg), z, t, floor)
        provisional = z + dt * v1
        if i == steps - 1:
            z = provisional
        else:
            t2 = torch.full_like(t, (i + 1) * dt)
            v2 = velocity(model(provisional, t2, eeg), provisional, t2, floor)
            z = z + dt * (v1 + v2) / 2
    return z
