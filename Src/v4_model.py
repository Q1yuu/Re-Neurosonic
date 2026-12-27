"""V4 independent adaptation; no modification of V3 classes or checkpoints."""
import torch
from torch import nn
from .neurosonic import NeuroSonic


class NeuroSonicV4(NeuroSonic):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        d = self.hidden_dim
        # Normalize projection before adding modality and position information.
        # Sequential modules keep the existing tokenizer forward unchanged.
        for name in ('eeg_encoder', 'audio_encoder'):
            projection = getattr(self.tokenizer, name)
            setattr(self.tokenizer, name, nn.Sequential(projection, nn.LayerNorm(d, eps=1e-6)))
        with torch.no_grad():
            nn.init.normal_(self.tokenizer.eeg_modality, std=0.02)
            nn.init.normal_(self.tokenizer.audio_modality, std=0.02)
            for block in self.blocks:
                layer = block.time_modulation[-1]
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
                # Existing modulation is gamma*x+beta, not (1+gamma)*x+beta.
                layer.bias[:d].fill_(1)
                layer.bias[3*d:4*d].fill_(1)


def make_scheduler(optimizer, epochs, warmup, min_lr):
    if not 0 < warmup < epochs:
        raise ValueError('Invalid warmup')
    peak = optimizer.param_groups[0]['lr']
    if not 0 <= min_lr <= peak:
        raise ValueError('Invalid minimum LR')
    import math
    def multiplier(completed):
        if completed < warmup:
            return (completed + 1) / warmup
        progress = min(1., (completed-warmup)/(epochs-warmup))
        return min_lr/peak + (1-min_lr/peak)*0.5*(1+math.cos(math.pi*progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
