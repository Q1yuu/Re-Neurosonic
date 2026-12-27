import io
import torch
from Src.v5 import NeuroSonicV5, objective, sample_time, spectral_penalty, generate
from Src.v3 import generate as v3_generate
from Src.ema import ModelEMA
from Src.v4_model import make_scheduler
from Scripts.run_v5 import selection_score, flow_args, evaluate
from Src.config import ExperimentConfig
from types import SimpleNamespace
from pathlib import Path
import tempfile
import numpy as np


def main():
    torch.set_num_threads(1); torch.manual_seed(42)
    kwargs=dict(eeg_channels=2,eeg_patch_size=4,audio_patch_size=32,hidden_dim=32,num_heads=4,num_blocks=2,frequency_dim=16,max_eeg_tokens=8,max_audio_tokens=8,dropout_start=0,dropout_end=0)
    model=NeuroSonicV5(**kwargs)
    assert isinstance(model.tokenizer.audio_encoder,torch.nn.Linear)
    assert isinstance(model.audio_head,torch.nn.Sequential)
    t=sample_time(100000,generator=torch.Generator().manual_seed(1))
    assert t.min()>=0 and t.max()<=.999 and .02 < (t<.05).float().mean()<.04 and .02<(t>.95).float().mean()<.03
    eeg=torch.randn(4,2,32); audio=torch.randn(4,256); noise=torch.randn_like(audio); times=torch.tensor([0.,.2,.5,.99])
    # Silence and exact reconstruction must not produce NaN gradients.
    p=torch.zeros_like(audio,requires_grad=True)
    sp=spectral_penalty(p,torch.zeros_like(p),(32,64)); assert torch.equal(sp,torch.zeros_like(sp)); sp.mean().backward(); assert torch.isfinite(p.grad).all()
    assert torch.allclose(spectral_penalty(audio,audio,(32,64)),torch.zeros(4))
    model.eval()
    pred=model((1-times[:,None])*noise+times[:,None]*audio,times,eeg)
    pure=objective(model,eeg,audio,noise=noise,t=times,spectral_weight=0)
    assert torch.allclose(pure,((pred-audio).abs()/(1-times[:,None]).clamp_min(.05)).mean())
    model.train(); opt=torch.optim.AdamW(model.parameters(),lr=5e-5,betas=(.9,.95)); scheduler=make_scheduler(opt,400,5,1e-6); ema=ModelEMA(model)
    for _ in range(5):
        opt.zero_grad(); loss=objective(model,eeg,audio,fft_sizes=(32,64)); loss.backward(); assert torch.isfinite(loss); assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None); opt.step(); ema.update(model); scheduler.step()
    buf=io.BytesIO(); torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict()),buf); buf.seek(0); state=torch.load(buf,weights_only=True)
    m2=NeuroSonicV5(**kwargs); m2.load_state_dict(state['model']); e2=ModelEMA(m2); e2.load_state_dict(state['ema']); o2=torch.optim.AdamW(m2.parameters(),lr=5e-5,betas=(.9,.95)); s2=make_scheduler(o2,400,5,1e-6); o2.load_state_dict(state['optimizer']); s2.load_state_dict(state['scheduler'])
    a=generate(ema.model,eeg,noise,steps=5); b=generate(e2.model,eeg,noise,steps=5); assert torch.equal(a,b) and torch.equal(a,v3_generate(ema.model,eeg,noise,steps=5))
    assert torch.isfinite(generate(e2.model,eeg,noise,steps=5,guidance=2.)).all()
    assert torch.allclose(generate(e2.model,eeg,noise,steps=5,guidance=0.),generate(e2.model,torch.zeros_like(eeg),noise,steps=5))
    assert selection_score({'sc':.672,'lsd':14.952})==1
    c=ExperimentConfig.load(Path(__file__).resolve().parents[1]/'Configs/cinebrain_v5.json')
    assert c.experiment_name=='cinebrain_v5' and c.training.epochs==400
    class Tiny(torch.utils.data.Dataset):
        def __init__(self):
            self.pairs=np.array([[1,i,i] for i in range(4)])
            self.eeg=torch.randn(4,2,32); self.audio=torch.randn(4,1024)
        def __len__(self): return 4
        def __getitem__(self,i): return self.eeg[i],self.audio[i]
    m3=NeuroSonicV5(**dict(kwargs,audio_patch_size=128)).eval()
    with tempfile.TemporaryDirectory() as tmp:
        report,waves=evaluate(m3,Tiny(),[0,1,2,3],SimpleNamespace(inference=SimpleNamespace(num_steps=2)),dict(evaluation_seed=42,evaluation_batch_size=2,denominator_floor=.05),1.,torch.device('cpu'),Path(tmp),conditions=('matched','shuffled'),save_audio=False,retain_audio=True,guidance=1.5)
        assert len(report['records'])==8 and waves['matched'][0].shape==(4,1024) and (Path(tmp)/'report.json').exists()
    print('PASS: decoder, amplitude path, mixed sampling, spectral gradients, L1, CFG, EMA, scheduler, checkpoint roundtrip, selection')

if __name__=='__main__': main()
