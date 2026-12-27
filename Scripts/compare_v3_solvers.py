"""Inference-only comparison; place in Scripts/ and run from repository root."""
import argparse
import json
import time
from dataclasses import asdict
from functools import partial

import torch
from Src.v3 import generate as original_generate


@torch.no_grad()
def generate_variant(model, eeg, noise, *, steps=100, floor=0.05, mode):
    if mode == 'clipped':
        return original_generate(model, eeg, noise, steps=steps, floor=floor)
    if mode not in ('unclipped', 'clipped_direct') or steps < 1 or model.training:
        raise ValueError('Invalid solver setup')
    z = noise.float().clone()
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((len(z),), i*dt, device=z.device, dtype=torch.float32)
        clean = model(z, t, eeg).float()
        # Avoid evaluating velocity at t=1. For the exact field, the last
        # Euler step equals the clean prediction algebraically.
        if i == steps - 1:
            return clean
        d1 = 1-i*dt
        d2 = 1-(i+1)*dt
        if mode == 'clipped_direct':
            d1, d2 = max(d1, floor), max(d2, floor)
        v1 = (clean-z)/d1
        provisional = z+dt*v1
        t2 = torch.full_like(t, (i+1)*dt)
        v2 = (model(provisional,t2,eeg).float()-provisional)/d2
        z = z+dt*(v1+v2)/2
    raise AssertionError('Unreachable')


def self_test():
    class Oracle(torch.nn.Module):
        def forward(self, z, t, eeg):
            return torch.ones_like(z)*0.7
    m=Oracle().eval()
    n=torch.randn(2,32, generator=torch.Generator().manual_seed(42))
    e=torch.zeros(2,1,1)
    for mode in ('unclipped','clipped_direct'):
        result=generate_variant(m,e,n,mode=mode)
        torch.testing.assert_close(result,torch.full_like(n,0.7))
    result=generate_variant(m,e,n,mode='clipped')
    assert torch.isfinite(result).all()
    print('PASS: oracle endpoint and finite control',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--device',default='cuda')
    p.add_argument('--checkpoint',choices=['latest','best_generation','both'],default='both')
    p.add_argument('--max-samples',type=int,default=16)
    a=p.parse_args()
    self_test()
    if a.self_test: return
    # Reuse the actual V3 evaluation routine, including its fixed seeds,
    # distinct stimulus selection, audio scaling, and exact metrics.
    from Scripts import run_v3 as r
    c,v,source,scale,provenance=r.setup(r.ROOT/'Configs/cinebrain_v3.json')
    device=r.resolve_device(a.device)
    r.seed_everything(c.training.seed)
    mean,std=r.load_eeg_statistics(source.output_dir/'normalization.npz',c.dataset.train_subjects,c.dataset.revision)
    ds=r.CineBrainDataset(c.dataset.data_root,c.dataset.val_subjects,mean,std)
    if not 2<=a.max_samples<=len(ds): p.error('Invalid sample count')
    indices=r.choose_indices(ds,a.max_samples,v['evaluation_seed'])
    out=c.output_dir/'solver_comparison'/str(time.time_ns())
    out.mkdir(parents=True,exist_ok=False)
    results=[]
    names=['latest','best_generation'] if a.checkpoint=='both' else [a.checkpoint]
    model=r.NeuroSonic(**asdict(c.model)).to(device).eval()
    for name in names:
        cp=c.output_dir/'checkpoints'/f'{name}.pt'
        state=torch.load(cp,map_location='cpu',weights_only=False)
        if state['provenance']!=provenance: raise ValueError('Checkpoint protocol mismatch')
        epoch=state['epoch']
        model.load_state_dict(state['ema']['model']); del state
        for mode in ('clipped','unclipped','clipped_direct'):
            print(f'\nCHECKPOINT {name} epoch={epoch} SOLVER {mode}',flush=True)
            previous=r.generate
            try:
                r.generate=partial(generate_variant,mode=mode)
                report,_=r.evaluate(model,ds,indices,c,v,scale,device,out/f'{name}_epoch_{epoch:04d}'/mode)
            finally:
                r.generate=previous
            results.append(dict(checkpoint=name,epoch=epoch,solver=mode,summary=report['summary']))
            (out/'summary.json').write_text(json.dumps(results,indent=2))
    print('\nFINAL SUMMARY',flush=True)
    print(json.dumps(results,indent=2),flush=True)
    print('Saved:',out,flush=True)

if __name__=='__main__': main()
