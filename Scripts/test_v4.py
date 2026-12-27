import io
import torch
from Src.v4_model import NeuroSonicV4, make_scheduler
from Src.v3 import objective, generate
from Src.ema import ModelEMA

def main():
    torch.set_num_threads(1); torch.manual_seed(42)
    kwargs=dict(eeg_channels=2,eeg_patch_size=4,audio_patch_size=8,hidden_dim=32,num_heads=4,num_blocks=2,frequency_dim=16,max_eeg_tokens=4,max_audio_tokens=4,dropout_start=0,dropout_end=0)
    m=NeuroSonicV4(**kwargs); x=torch.randn(4,8,32); t=torch.randn(4,32)
    for block in m.blocks:
        assert torch.equal(block(x,t),x)
        a,b,c,d,e,f=block.time_modulation(t).chunk(6,-1)
        assert torch.all(a==1) and torch.all(d==1) and all(torch.count_nonzero(v)==0 for v in (b,c,e,f))
    assert not torch.equal(m.tokenizer.eeg_modality,m.tokenizer.audio_modality)
    eeg=torch.randn(4,2,16); audio=torch.randn(4,32)
    opt=torch.optim.AdamW(m.parameters(),lr=3e-5,betas=(.9,.95)); sched=make_scheduler(opt,400,5,1e-6); ema=ModelEMA(m)
    assert abs(opt.param_groups[0]['lr']-6e-6)<1e-10
    for _ in range(5):
        opt.zero_grad(); loss=objective(m,eeg,audio); assert torch.isfinite(loss); loss.backward(); opt.step(); ema.update(m); sched.step()
    assert abs(opt.param_groups[0]['lr']-3e-5)<1e-10
    buf=io.BytesIO(); torch.save((m.state_dict(),ema.state_dict(),opt.state_dict(),sched.state_dict()),buf); buf.seek(0)
    ms,es,os,ss=torch.load(buf,weights_only=True); m2=NeuroSonicV4(**kwargs); m2.load_state_dict(ms); em2=ModelEMA(m2); em2.load_state_dict(es); o2=torch.optim.AdamW(m2.parameters(),lr=3e-5,betas=(.9,.95)); s2=make_scheduler(o2,400,5,1e-6); o2.load_state_dict(os); s2.load_state_dict(ss)
    assert o2.param_groups[0]['lr']==opt.param_groups[0]['lr']; sched.step(); s2.step(); assert o2.param_groups[0]['lr']==opt.param_groups[0]['lr']
    noise=torch.randn_like(audio); p=generate(ema.model,eeg,noise,steps=8); q=generate(em2.model,eeg,noise,steps=8); assert torch.isfinite(p).all() and torch.equal(p,q)
    print('PASS: identity gates, modality initialization, training, EMA, generation, warmup and checkpoint roundtrip')
if __name__=='__main__': main()
