"""Independent V5 adaptation. Not an exact reproduction of Eq. 11 alone."""
import math
import torch
from torch import nn
from .v4_model import NeuroSonicV4
from .v3 import sample_time as logit_normal, velocity
from .flow_matching import broadcast_time, interpolate


class NeuroSonicV5(NeuroSonicV4):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        d = self.hidden_dim
        # Keep EEG normalization; preserve the acoustic patch amplitude explicitly
        # by retaining its original affine projection rather than patchwise LN.
        self.tokenizer.audio_encoder = self.tokenizer.audio_encoder[0]
        # Authors' MICCAI rebuttal describes an MLP acoustic decoder.
        self.audio_head = nn.Sequential(nn.Linear(d, d), nn.GELU(),
                                        nn.Linear(d, self.audio_patch_size))


def sample_time(batch_size, device=None, generator=None, mu=-.8, sigma=.8,
                uniform_fraction=.5):
    if not 0 <= uniform_fraction <= 1:
        raise ValueError('Invalid uniform fraction')
    t = logit_normal(batch_size, device=device, generator=generator, mu=mu, sigma=sigma)
    u = torch.rand(batch_size, device=device, generator=generator)
    mix = torch.rand(batch_size, device=device, generator=generator) < uniform_fraction
    return torch.where(mix, u, t).clamp(max=.999)


def spectral_penalty(pred, target, sizes=(512,1024)):
    """Per-example multi-resolution magnitude objective; stable for quiet clips.
    STFT scaled by sqrt(n_fft); log1p rather than epsilon-sensitive raw log.
    Floor is on magnitude RMS in scaled-waveform units. Not an eval metric.
    """
    pred, target = pred.float(), target.float()
    total = 0.
    for n in sizes:
        if n > pred.shape[-1]:
            raise ValueError('FFT exceeds waveform length')
        win = torch.hann_window(n, device=pred.device, dtype=pred.dtype)
        def mag(a):
            return torch.stft(a, n, hop_length=n//4, win_length=n, window=win,
                              center=True, return_complex=True).abs() / math.sqrt(n)
        p, r = mag(pred), mag(target)
        delta = (p-r).flatten(1)
        ref = r.flatten(1)
        # vector_norm has a defined zero subgradient (unlike bare sqrt at zero).
        sc = torch.linalg.vector_norm(delta,dim=1) / torch.linalg.vector_norm(ref,dim=1).clamp_min(.05*math.sqrt(ref.shape[1]))
        logmag = (torch.log1p(p)-torch.log1p(r)).abs().flatten(1).mean(1)
        total = total + sc + logmag
    return total / len(sizes)


def objective(model, eeg, audio, *, noise=None, t=None, mu=-.8, sigma=.8,
              floor=.05, uniform_fraction=.5, spectral_weight=.15,
              condition_dropout=.1, fft_sizes=(512,1024)):
    audio = audio.float()
    if noise is None: noise = torch.randn_like(audio)
    if t is None:
        t = sample_time(len(audio),device=audio.device,mu=mu,sigma=sigma,
                        uniform_fraction=uniform_fraction)
    if model.training and condition_dropout:
        keep = (torch.rand(len(eeg),device=eeg.device) >= condition_dropout)
        eeg = eeg * keep[:,None,None]
    z = interpolate(noise.float(),audio,t.float())
    pred = model(z,t,eeg).float()
    if pred.shape != audio.shape: raise ValueError('Audio shape mismatch')
    base = ((pred-audio).abs()/(1-broadcast_time(t.float(),audio)).clamp_min(floor)).mean()
    if not spectral_weight:
        return base
    # Encourage realistic magnitude especially at noisy states. No reference
    # is supplied to generation, and test waveforms never enter training.
    spec = (spectral_penalty(pred,audio,fft_sizes)*(1-t.float())).mean()
    return base + spectral_weight * spec


@torch.no_grad()
def generate(model,eeg,noise,*,steps=100,floor=.05,guidance=1.):
    if model.training or steps<1 or not 0<floor<=1 or guidance<0:
        raise ValueError('Invalid inference settings')
    z=noise.float().clone(); dt=1./steps
    null=torch.zeros_like(eeg) if guidance!=1. else None
    def vf(state,t):
        clean=model(state,t,eeg).float()
        if null is not None:
            uncond=model(state,t,null).float()
            clean=uncond+guidance*(clean-uncond)
        return velocity(clean,state,t,floor)
    for i in range(steps):
        t=torch.full((len(z),),i*dt,device=z.device,dtype=torch.float32)
        v=vf(z,t); provisional=z+dt*v
        if i==steps-1:
            z=provisional
        else:
            t2=torch.full_like(t,(i+1)*dt)
            z=z+dt*(v+vf(provisional,t2))/2
    return z
