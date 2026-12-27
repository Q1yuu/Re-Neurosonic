"""Full-data V5 training, bounded stop/resume, and validation/test generation.
Run from repository root: python -m Scripts.run_v5 --until-epoch 20
"""
import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from Src.config import ExperimentConfig
from Src.dataset import CineBrainDataset
from Src.ema import ModelEMA
from Src.metrics import log_spectral_distance, spectral_convergence
from Src.v5 import NeuroSonicV5
from Src.v4_model import make_scheduler
from Src.preprocessing import load_eeg_statistics
from Src.runtime import seed_everything, resolve_device, collect_runtime_info, save_json
from Src.train import precision_context
from Src.v5 import objective, sample_time, generate

ROOT = Path(__file__).resolve().parent.parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_save(state, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def setup(path):
    raw = json.loads(path.read_text())
    c = ExperimentConfig.load(path)
    v = raw['v5']
    if c.experiment_name != 'cinebrain_v5' or v['source_experiment'] != 'cinebrain_full':
        raise ValueError('V5 requires independent output and the verified source dataset')
    if v['endpoint'] != 'euler_clipped' or v['loss_reduction'] != 'mean' or v['time_distribution'] != 'mixed_logit_uniform':
        raise ValueError('Unsupported V5 protocol')
    if c.training.micro_batch_size != c.training.batch_size:
        raise ValueError('V5 uses one full batch per optimizer step')
    if not (0 < v['denominator_floor'] <= 1 and v['time_sigma'] > 0 and 0 <= v['uniform_fraction'] <= 1 and 0 <= v['condition_dropout'] < 1 and v['spectral_weight'] >= 0):
        raise ValueError('Invalid V5 flow parameters')
    source = ExperimentConfig.load(ROOT/'Configs/cinebrain_full.json')
    if asdict(source.dataset) != asdict(c.dataset):
        raise ValueError('Source dataset settings differ from V5')
    stats_file = source.output_dir/'audio_statistics.json'
    stats = json.loads(stats_file.read_text())
    scale = float(stats['audio_scale'])
    if (stats['revision'] != c.dataset.revision or
        sorted(stats['train_subjects']) != sorted(c.dataset.train_subjects) or
        stats['training_pairs'] != 21600 or not math.isfinite(scale) or scale <= 0 or
        not math.isclose(scale, v['expected_audio_scale'], rel_tol=1e-8) or
        not math.isclose(scale * float(stats['audio_rms']), 1.0, rel_tol=1e-8)):
        raise ValueError('Audio statistics mismatch')
    provenance = dict(config=raw, audio_scale=scale, audio_statistics_sha256=digest(stats_file),
                      normalization_sha256=digest(source.output_dir/'normalization.npz'),
                      dataset_report_sha256=digest(source.output_dir/'dataset_report_full.json'))
    return c, v, source, scale, provenance


def flow_args(v):
    return dict(mu=v['time_mu'], sigma=v['time_sigma'], floor=v['denominator_floor'], uniform_fraction=v['uniform_fraction'], spectral_weight=v['spectral_weight'], condition_dropout=v['condition_dropout'], fft_sizes=tuple(v['fft_sizes']))


def train_epoch(model, ema, loader, opt, c, v, scale, device, global_step, limit=None):
    model.train()
    total, count, clipped = 0., 0, 0
    start = time.perf_counter()
    for i, (eeg, audio) in enumerate(loader):
        eeg = eeg.to(device, non_blocking=True)
        audio = audio.to(device, non_blocking=True) * scale
        opt.zero_grad(set_to_none=True)
        with precision_context(device, c.training):
            loss = objective(model, eeg, audio, **flow_args(v))
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c.training.max_grad_norm,
                                              error_if_nonfinite=True)
        clipped += int(norm.item() > c.training.max_grad_norm)
        opt.step()
        ema.update(model)
        global_step += 1
        total += loss.item() * len(eeg)
        count += len(eeg)
        if global_step % c.training.log_interval == 0 or limit is not None:
            print(f'Step {global_step} | loss={loss.item():.6f} | grad={norm.item():.3f} | '
                  f'{count/max(time.perf_counter()-start,1e-8):.1f} samples/s', flush=True)
        if limit is not None and i + 1 >= limit:
            break
    if not count:
        raise RuntimeError('Empty training loader')
    return total/count, global_step, clipped


@torch.no_grad()
def validate(model, loader, c, v, scale, device):
    model.eval()
    rng = torch.Generator().manual_seed(c.training.seed + 1000)
    total, count = 0., 0
    for eeg, audio in loader:
        noise = torch.randn(audio.shape, generator=rng).to(device)
        t = sample_time(len(audio), generator=rng, mu=v['time_mu'], sigma=v['time_sigma'], uniform_fraction=v['uniform_fraction']).to(device)
        eeg, audio = eeg.to(device), audio.to(device) * scale
        with precision_context(device, c.training):
            loss = objective(model, eeg, audio, noise=noise, t=t, **flow_args(v))
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite validation loss')
        total += loss.item() * len(eeg)
        count += len(eeg)
    return total/count


def choose_indices(dataset, n, seed):
    seen, indices = set(), []
    for i in np.random.default_rng(seed).permutation(len(dataset)):
        aid = int(dataset.pairs[i][2])
        if aid not in seen:
            indices.append(int(i)); seen.add(aid)
        if len(indices) == n:
            return indices
    raise ValueError('Insufficient distinct stimuli')


@torch.no_grad()
def evaluate(model, dataset, indices, c, v, scale, device, folder, conditions=('matched','shuffled'),
             save_audio=True, steps=None, retain_audio=False, guidance=1.):
    model.eval()
    folder.mkdir(parents=True, exist_ok=True)
    steps = steps or c.inference.num_steps
    records, waveforms = [], {}
    for condition in conditions:
        # Identical independent per-example noise across conditions and epochs.
        rng = torch.Generator().manual_seed(v['evaluation_seed'])
        predictions, references = [], []
        for start in range(0, len(indices), v['evaluation_batch_size']):
            batch = indices[start:start+v['evaluation_batch_size']]
            samples = [dataset[i] for i in batch]
            ref = torch.stack([s[1] for s in samples]).to(device)
            if condition == 'matched':
                eeg = torch.stack([s[0] for s in samples]).to(device)
            elif condition == 'shuffled':
                other = [indices[(start+j-1)%len(indices)] for j in range(len(batch))]
                if any(dataset.pairs[i][2] == dataset.pairs[k][2] for i,k in zip(batch,other)):
                    raise ValueError('Shuffled stimuli must differ')
                eeg = torch.stack([dataset[i][0] for i in other]).to(device)
            else:
                raise ValueError('Unknown condition')
            noise = torch.randn(ref.shape, generator=rng).to(device)
            if device.type == 'cuda': torch.cuda.synchronize(device)
            started = time.perf_counter()
            # FP32 solver and network for consistency with the old evaluation.
            pred = generate(model, eeg, noise, steps=steps, floor=v['denominator_floor'], guidance=guidance) / scale
            if device.type == 'cuda': torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            if not torch.isfinite(pred).all(): raise RuntimeError('Nonfinite generated audio')
            lsd = log_spectral_distance(pred, ref)
            sc = spectral_convergence(pred, ref)
            mae = (pred-ref).abs().mean(-1)
            ratio = pred.square().mean(-1).sqrt()/ref.square().mean(-1).sqrt().clamp_min(1e-12)
            for j, i in enumerate(batch):
                records.append(dict(condition=condition,index=i,audio_id=int(dataset.pairs[i][2]),
                                    lsd=float(lsd[j]),sc=float(sc[j]),mae=float(mae[j]),
                                    rms_ratio=float(ratio[j]),inference_seconds=elapsed/len(batch)))
                if save_audio and start+j < 16:
                    sf.write(folder/f'{condition}_{i}.wav',pred[j].cpu().numpy(),16000,subtype='FLOAT')
                    if condition == 'matched':
                        sf.write(folder/f'reference_{i}.wav',ref[j].cpu().numpy(),16000,subtype='FLOAT')
            if retain_audio:
                predictions.append(pred.cpu()); references.append(ref.cpu())
            if (start//v['evaluation_batch_size']+1)%25==0:
                print(f'{condition}: {start+len(batch)}/{len(indices)}',flush=True)
        if retain_audio: waveforms[condition]=(torch.cat(references),torch.cat(predictions))
    summary = {cond: {k:float(np.mean([r[k] for r in records if r['condition']==cond]))
                      for k in ('lsd','sc','mae','rms_ratio','inference_seconds')} for cond in conditions}
    report = dict(summary=summary, records=records, steps=steps, seed=v['evaluation_seed'], guidance=guidance)
    save_json(report,folder/'report.json')
    print(json.dumps(summary,indent=2),flush=True)
    return report,waveforms


def selection_score(metrics):
    # Minimize the worst relative violation of the two spectral thresholds.
    return max(metrics['sc']/.672, metrics['lsd']/14.952)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=ROOT/'Configs/cinebrain_v5.json')
    p.add_argument('--device',default='cuda')
    p.add_argument('--until-epoch',type=int,default=20,help='Pause at this epoch, without changing 400-epoch cosine schedule')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--smoke',action='store_true',help='One actual training update and short inference; no saved weights')
    p.add_argument('--evaluate',choices=['val','test'])
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--max-samples',type=int,default=None)
    p.add_argument('--guidance',type=float,default=1.)
    p.add_argument('--perceptual',action='store_true',help='Optional FAD and DNSMOS dependencies required')
    args=p.parse_args()
    c,v,source,scale,provenance=setup(args.config)
    device=resolve_device(args.device)
    seed_everything(c.training.seed)
    out=c.output_dir
    latest=out/'checkpoints/latest.pt'
    if args.smoke and (args.resume or args.evaluate): p.error('Smoke is separate')
    if args.max_samples is not None and args.max_samples<2: p.error('Need at least two samples')
    if not args.evaluate and not args.smoke and not 1<=args.until_epoch<=c.training.epochs: p.error('Invalid stop epoch')
    print(f'V5 | device={device} | audio scale={scale:.8f} | schedule={c.training.epochs} epochs',flush=True)
    if args.evaluate:
        subjects=c.dataset.val_subjects if args.evaluate=='val' else c.dataset.test_subjects
        mean,std=load_eeg_statistics(source.output_dir/'normalization.npz',c.dataset.train_subjects,c.dataset.revision)
        ds=CineBrainDataset(c.dataset.data_root,subjects,mean,std)
        cp=args.checkpoint or out/'checkpoints/best_generation.pt'
        state=torch.load(cp,map_location='cpu',weights_only=False)
        if state['provenance']!=provenance: raise ValueError('Checkpoint protocol mismatch')
        model=NeuroSonicV5(**asdict(c.model)).to(device)
        model.load_state_dict(state['ema']['model']); epoch=state['epoch']; del state
        indices=choose_indices(ds,min(args.max_samples or len(ds),len(ds)),v['evaluation_seed'])
        folder=out/'evaluation'/f'{args.evaluate}_epoch_{epoch:04d}_{time.time_ns()}'
        report,waves=evaluate(model,ds,indices,c,v,scale,device,folder,conditions=('matched',),retain_audio=args.perceptual,guidance=args.guidance)
        if args.perceptual:
            from Src.perceptual_metrics import VGGishEvaluator,compute_dnsmos,summarize_dnsmos
            ref,pred=waves['matched']
            report['fad']=VGGishEvaluator().score(ref,pred)
            report['dnsmos']=summarize_dnsmos(compute_dnsmos(pred))
            save_json(report,folder/'report.json')
            print(json.dumps({'fad':report['fad'],'dnsmos':report['dnsmos']},indent=2),flush=True)
        print('Saved:',folder/'report.json',flush=True)
        return
    if not args.smoke:
        if args.resume and not latest.is_file(): raise FileNotFoundError(latest)
        if not args.resume and latest.exists(): raise FileExistsError('V5 exists; use --resume')
    from Scripts.run_training import build_datasets
    train,val=build_datasets(source)
    if len(train)!=21600 or len(val)!=5400: raise ValueError('Unexpected dataset size')
    print(f'Train={len(train)} Validation={len(val)}',flush=True)
    model=NeuroSonicV5(**asdict(c.model)).to(device)
    ema=ModelEMA(model,c.training.ema_decay)
    opt=torch.optim.AdamW(model.parameters(),lr=c.training.learning_rate,weight_decay=c.training.weight_decay,betas=(0.9, v['adam_beta2']),foreach=False)
    scheduler=make_scheduler(opt,c.training.epochs,v['warmup_epochs'],c.training.min_learning_rate)
    loader_rng=torch.Generator().manual_seed(c.training.seed)
    common=dict(batch_size=c.training.batch_size,num_workers=c.training.num_workers,pin_memory=device.type=='cuda')
    tl=DataLoader(train,shuffle=True,generator=loader_rng,**common)
    vl=DataLoader(val,shuffle=False,generator=torch.Generator().manual_seed(c.training.seed+1),**common)
    indices=choose_indices(val,v['evaluation_samples'],v['evaluation_seed'])
    start_epoch,global_step,history,best=0,0,[],float('inf')
    if args.resume:
        state=torch.load(latest,map_location='cpu',weights_only=False)
        if state['provenance']!=provenance: raise ValueError('Resume configuration/statistics mismatch')
        model.load_state_dict(state['model']); ema.load_state_dict(state['ema']); opt.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        start_epoch,global_step,history,best=state['epoch'],state['global_step'],state['history'],state['best_score']
        torch.set_rng_state(state['torch_rng']); loader_rng.set_state(state['loader_rng']); random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        if device.type=='cuda': torch.cuda.set_rng_state_all(state['cuda_rng'])
        del state
    if args.smoke:
        train_epoch(model,ema,tl,opt,c,v,scale,device,0,limit=1)
        eeg,audio=val[indices[0]]
        pred=generate(ema.model,eeg.unsqueeze(0).to(device),torch.randn(1,audio.numel(),device=device),steps=4,floor=v['denominator_floor'])/scale
        if not torch.isfinite(pred).all(): raise RuntimeError('Smoke inference failed')
        print('GPU smoke passed; no checkpoint written',flush=True)
        return
    if start_epoch>=args.until_epoch: raise ValueError('Stop epoch must exceed saved epoch')
    out.mkdir(parents=True,exist_ok=True)
    save_json(provenance,out/'protocol.json'); save_json(collect_runtime_info(device),out/'runtime_info.json')
    for epoch in range(start_epoch+1,args.until_epoch+1):
        lr=opt.param_groups[0]['lr']
        loss,global_step,clipped=train_epoch(model,ema,tl,opt,c,v,scale,device,global_step)
        val_loss=validate(ema.model,vl,c,v,scale,device)
        scheduler.step()
        record=dict(epoch=epoch,train_loss=loss,val_loss=val_loss,lr=lr,clipped_updates=clipped,global_step=global_step)
        print(json.dumps(record),flush=True)
        if epoch in v['evaluation_epochs'] or epoch==args.until_epoch:
            report,_=evaluate(ema.model,val,indices,c,v,scale,device,out/'validation'/f'epoch_{epoch:04d}')
            record['generation']=report['summary']
            score=selection_score(report['summary']['matched'])
            if score<best:
                best=score
                atomic_save(dict(ema=ema.state_dict(),epoch=epoch,provenance=provenance),out/'checkpoints/best_generation.pt')
        history.append(record)
        atomic_save(dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,global_step=global_step,history=history,best_score=best,provenance=provenance,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,loader_rng=loader_rng.get_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state()),latest)
        save_json(history,out/'history.json')
        print(f'Checkpoint committed: epoch {epoch}',flush=True)
    print(f'Paused/completed at epoch {args.until_epoch}; resume with --resume --until-epoch N',flush=True)


if __name__=='__main__':
    main()
