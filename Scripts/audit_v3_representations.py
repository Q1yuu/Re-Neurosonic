"""Read-only V3 audit: fixed acoustic state, swap EEG, inspect layer signals."""
import argparse, json, time
from dataclasses import asdict
import torch
from Src.neurosonic import NeuroSonic


def rms(x):
    return float(x.float().square().mean().sqrt())


def rel(a,b):
    return rms(a-b)/max(rms(a),1e-12)


@torch.no_grad()
def inspect(model, eeg, audio, noise, tval):
    t=torch.full((len(eeg),),tval,device=eeg.device)
    z=(1-tval)*noise+tval*audio
    ne=eeg.shape[-1]//model.eeg_patch_size
    other=eeg.roll(1,0)
    # Batch matched and shuffled with identical acoustic state.
    zz=torch.cat((z,z)); ee=torch.cat((eeg,other)); tt=torch.cat((t,t))
    b=len(eeg); tok=model.tokenizer; enc={}; layers=[]; hooks=[]
    def capture(name):
        def hook(m,args,out): enc[name]=rms(out[:b])
        return hook
    hooks.append(tok.eeg_encoder.register_forward_hook(capture('eeg_projection_rms')))
    hooks.append(tok.audio_encoder.register_forward_hook(capture('audio_projection_rms')))
    try: x=tok(ee,zz)
    finally:
        for h in hooks: h.remove()
    enc.update(eeg_token_rms=rms(x[:b,:ne]),audio_token_rms=rms(x[:b,ne:]),
               eeg_modality_rms=rms(tok.eeg_modality),audio_modality_rms=rms(tok.audio_modality),
               modality_difference_rms=rms(tok.eeg_modality-tok.audio_modality))
    te=model.time_embedding(tt)
    for i,block in enumerate(model.blocks):
        mod=block.time_modulation(te)
        sa,sha,ga,sm,shm,gm=mod.chunk(6,dim=-1)
        # Capture the actual attention input and branch outputs, without
        # changing the production forward path or disabling SDPA.
        cache={}
        def pre(m,args): cache['attn_input']=args[0]
        def att(m,args,out): cache['attn']=out
        def mlp(m,args,out): cache['mlp']=out
        hs=[block.attention.register_forward_pre_hook(pre),block.attention.register_forward_hook(att),block.mlp.register_forward_hook(mlp)]
        before=x
        try: x=block(x,te)
        finally:
            for h in hs: h.remove()
        a=block.attention; u=cache['attn_input'][:b]
        q=a.q_norm(a.split_heads(a.q_proj(u))); k=a.k_norm(a.split_heads(a.k_proj(u)))
        weights=((q.float()@k.float().transpose(-2,-1))*a.scale).softmax(-1)
        cross=weights[:,:,ne:,:ne].sum(-1)
        layers.append(dict(layer=i+1,attention_to_eeg=float(cross.mean()),
            uniform_attention_fraction=ne/x.shape[1],scale_attention_rms=rms(sa[:b]),
            shift_attention_rms=rms(sha[:b]),gate_attention_rms=rms(ga[:b]),
            scale_mlp_rms=rms(sm[:b]),shift_mlp_rms=rms(shm[:b]),gate_mlp_rms=rms(gm[:b]),
            attention_residual_rms=rms((ga[:,None,:]*cache['attn'])[:b,ne:]),
            mlp_residual_rms=rms((gm[:,None,:]*cache['mlp'])[:b,ne:]),
            audio_token_rms=rms(x[:b,ne:]),audio_token_relative_eeg_effect=rel(x[:b,ne:],x[b:,ne:]),
            audio_block_update_rms=rms((x-before)[:b,ne:])))
    pred=model.audio_head(x[:,ne:]).reshape(2*b,-1)
    # Verify manual traversal against unmodified model forward.
    torch.testing.assert_close(pred,model(zz,tt,ee),rtol=1e-4,atol=1e-5)
    m,s=pred[:b],pred[b:]; mm=float((m-audio).abs().mean()); ss=float((s-audio).abs().mean())
    return dict(t=tval,encoder=enc,layers=layers,matched_mae=mm,shuffled_mae=ss,
        matched_advantage_pct=100*(ss-mm)/max(ss,1e-12),output_relative_eeg_effect=rel(m,s),
        output_eeg_effect_rms=rms(m-s),prediction_rms=rms(m),target_rms=rms(audio),
        silence_mae=float(audio.abs().mean()))


def self_test():
    torch.manual_seed(42); torch.set_num_threads(1)
    m=NeuroSonic(eeg_channels=2,eeg_patch_size=4,audio_patch_size=8,hidden_dim=32,num_heads=4,num_blocks=2,frequency_dim=16,max_eeg_tokens=4,max_audio_tokens=4,dropout_start=0,dropout_end=0).eval()
    e=torch.randn(3,2,16); a=torch.randn(3,32); n=torch.randn_like(a)
    result=inspect(m,e,a,n,.25)
    assert len(result['layers'])==2 and result['output_relative_eeg_effect']>0
    assert all(0<=l['attention_to_eeg']<=1 for l in result['layers'])
    print('PASS: hooks, attention, EEG swap, manual-forward equivalence',flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--device',default='cuda'); p.add_argument('--samples',type=int,default=8); args=p.parse_args()
    if args.self_test: self_test(); return
    from Scripts import run_v3 as r
    c,v,source,scale,provenance=r.setup(r.ROOT/'Configs/cinebrain_v3.json'); device=r.resolve_device(args.device)
    r.seed_everything(c.training.seed)
    mean,std=r.load_eeg_statistics(source.output_dir/'normalization.npz',c.dataset.train_subjects,c.dataset.revision)
    ds=r.CineBrainDataset(c.dataset.data_root,c.dataset.val_subjects,mean,std)
    if not 2<=args.samples<=16: p.error('samples must be 2–16')
    indices=r.choose_indices(ds,args.samples,v['evaluation_seed']); samples=[ds[i] for i in indices]
    e=torch.stack([s[0] for s in samples]).to(device); a=torch.stack([s[1] for s in samples]).to(device)*scale
    n=torch.randn(a.shape,generator=torch.Generator().manual_seed(v['evaluation_seed'])).to(device)
    model=r.NeuroSonic(**asdict(c.model)).to(device).eval()
    out=c.output_dir/'representation_audit'/str(time.time_ns()); out.mkdir(parents=True)
    report=[]
    for name in ('best_generation','latest'):
        state=torch.load(c.output_dir/'checkpoints'/f'{name}.pt',map_location='cpu',weights_only=False)
        if state['provenance']!=provenance: raise ValueError('Checkpoint protocol mismatch')
        epoch=state['epoch']; model.load_state_dict(state['ema']['model']); del state
        for t in (0.,.25,.5,.9,.99):
            row=inspect(model,e,a,n,t); row.update(checkpoint=name,epoch=epoch); report.append(row)
            print(json.dumps(dict(epoch=epoch,t=t,encoder=row['encoder'],matched_mae=row['matched_mae'],shuffled_mae=row['shuffled_mae'],advantage_pct=row['matched_advantage_pct'],output_relative_eeg_effect=row['output_relative_eeg_effect'],prediction_rms=row['prediction_rms'],target_rms=row['target_rms'],silence_mae=row['silence_mae'],attention_to_eeg=[round(l['attention_to_eeg'],4) for l in row['layers']],audio_token_eeg_effect=[round(l['audio_token_relative_eeg_effect'],6) for l in row['layers']],attention_gate_rms=[round(l['gate_attention_rms'],4) for l in row['layers']])),flush=True)
            (out/'report.json').write_text(json.dumps(dict(indices=indices,scale=scale,records=report),indent=2))
    print('Saved:',out/'report.json',flush=True)

if __name__=='__main__': main()
