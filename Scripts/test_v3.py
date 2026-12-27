"""CPU-only mathematical and tiny-network regression checks for V3."""
import math
import torch
from torch.utils.data import TensorDataset, DataLoader
from Src.v3 import sample_time, velocity, objective, generate
from Src.flow_matching import interpolate
from Src.neurosonic import NeuroSonic
from Src.ema import ModelEMA
from Src.config import TrainingConfig
from Src.train import precision_context


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    t=sample_time(100000,generator=torch.Generator().manual_seed(42))
    assert ((t>0)&(t<1)).all()
    assert abs(t.logit().mean().item()+.8)<.015
    assert abs(t.logit().std().item()-.8)<.015
    x=torch.randn(3,8); n=torch.randn_like(x); t=torch.tensor([.1,.95,.999]); z=interpolate(n,x,t)
    pred=x+.1
    explicit=(velocity(pred,z,t)-velocity(x,z,t)).abs().mean()
    expected=(.1/(1-t).clamp_min(.05)).mean()
    assert torch.allclose(explicit,expected,atol=1e-5)
    assert torch.isfinite(velocity(x,z,torch.ones(3))).all()
    class Oracle(torch.nn.Module):
        def forward(self,z,t,eeg): return eeg[:,0,:]
    oracle=Oracle().eval(); eeg=x[:,None,:]
    assert objective(oracle,eeg,x,noise=n,t=t).item()==0
    # With a clipped velocity, last Euler is not a direct prediction.
    # Constant target permits an analytical single-step check.
    assert torch.allclose(generate(oracle,eeg,n,steps=1),x,atol=1e-6)
    y=generate(oracle,eeg,n,steps=100)
    assert torch.isfinite(y).all() and (y-x).abs().mean()<(n-x).abs().mean()*.05
    model=NeuroSonic(eeg_channels=2,eeg_patch_size=4,audio_patch_size=8,hidden_dim=32,num_heads=4,num_blocks=2,frequency_dim=16,max_eeg_tokens=4,max_audio_tokens=4,dropout_start=0,dropout_end=0)
    eeg=torch.randn(4,2,16); x=torch.randn(4,32)
    ema=ModelEMA(model); opt=torch.optim.AdamW(model.parameters(),lr=3e-5)
    loss=objective(model,eeg,x); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step(); ema.update(model)
    pred=generate(ema.model,eeg,torch.randn_like(x),steps=8)
    assert pred.shape==x.shape and torch.isfinite(pred).all()
    print('PASS: logit-normal parameters, clipped velocity, equivalent L1, endpoint, tiny NeuroSonic backward/EMA/generation')


if __name__=='__main__': main()
