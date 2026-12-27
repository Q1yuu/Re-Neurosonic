"""Independent corrected pilot; run from project root with python -m Scripts.run_corrected_pilot."""
import argparse
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import soundfile as sf
from torch.utils.data import DataLoader, Subset
from Src.config import ExperimentConfig
from Src.neurosonic import NeuroSonic
from Src.objectives import neurosonic_loss
from Src.train import precision_context
from Src.ema import ModelEMA
from Src.inference import generate_audio
from Src.metrics import log_spectral_distance, spectral_convergence
from Scripts.run_training import build_datasets

ROOT = Path(__file__).resolve().parent.parent
DEVICE = 'cuda'


def save_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def audio_statistics(dataset, config, path):
    counts = Counter(int(row[2]) for row in dataset.pairs)
    reps = {}
    for i, row in enumerate(dataset.pairs):
        reps.setdefault(int(row[2]), i)
    ss, n = 0.0, 0
    for j, (aid, count) in enumerate(counts.items(), 1):
        _, audio = dataset[reps[aid]]
        a = audio.numpy().astype(np.float64)
        if not np.isfinite(a).all():
            raise ValueError(f'Nonfinite audio: {aid}')
        ss += float(np.square(a).sum()) * count
        n += a.size * count
        if j % 500 == 0:
            print(f'Audio statistics: {j}/{len(counts)}', flush=True)
    rms = math.sqrt(ss / n)
    if not math.isfinite(rms) or rms <= 0:
        raise ValueError('Invalid audio RMS')
    report = dict(audio_rms=rms, audio_scale=1/rms, training_pairs=len(dataset),
                  unique_audio_ids=len(counts), train_subjects=list(config.dataset.train_subjects),
                  revision=config.dataset.revision)
    save_json(path, report)
    return report


def unique_examples(dataset, indices, n, rng):
    result, ids = [], set()
    for i in rng.permutation(indices):
        aid = int(dataset.pairs[int(i)][2])
        if aid not in ids:
            result.append(int(i)); ids.add(aid)
        if len(result) == n:
            return result
    raise ValueError('Not enough distinct stimuli for evaluation')


@torch.no_grad()
def evaluate(model, dataset, indices, scale, seeds, output, tag):
    model.eval()
    samples = [dataset[i] for i in indices]
    eeg = torch.stack([p[0] for p in samples]).to(DEVICE)
    ref = torch.stack([p[1] for p in samples]).to(DEVICE)
    records = []
    for seed in seeds:
        noise = torch.randn((1, ref.shape[-1]), generator=torch.Generator().manual_seed(seed)).to(DEVICE)
        noise = noise.repeat(len(indices), 1)
        for condition, cond in [('matched', eeg), ('shuffled', eeg.roll(1, 0))]:
            chunks = []
            for i in range(0, len(indices), 4):
                chunks.append(generate_audio(model, cond[i:i+4], audio_length=ref.shape[-1],
                                             num_steps=100, initial_noise=noise[i:i+4]).float()/scale)
            pred = torch.cat(chunks)
            if not torch.isfinite(pred).all():
                raise RuntimeError('Nonfinite generated audio')
            lsd = log_spectral_distance(pred, ref).reshape(-1)
            sc = spectral_convergence(pred, ref).reshape(-1)
            mae = (pred-ref).abs().mean(-1)
            rr = ref.square().mean(-1).sqrt()
            pr = pred.square().mean(-1).sqrt()
            for i, idx in enumerate(indices):
                records.append(dict(seed=seed, condition=condition, audio_id=int(dataset.pairs[idx][2]),
                                    lsd=float(lsd[i]), sc=float(sc[i]), mae=float(mae[i]),
                                    rms_ratio=float(pr[i]/rr[i].clamp_min(1e-12))))
                if seed == seeds[0]:
                    sf.write(str(output/f'{tag}_{condition}_{i}.wav'), pred[i].cpu().numpy(), 16000, subtype='FLOAT')
                    if condition == 'matched':
                        sf.write(str(output/f'{tag}_reference_{i}.wav'), ref[i].cpu().numpy(), 16000, subtype='FLOAT')
    summary = {c: {k: float(np.mean([r[k] for r in records if r['condition']==c]))
                   for k in ('lsd','sc','mae','rms_ratio')} for c in ('matched','shuffled')}
    print(tag, json.dumps(summary), flush=True)
    return dict(summary=summary, samples=records)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=400)
    p.add_argument('--train-samples', type=int, default=1024)
    p.add_argument('--val-samples', type=int, default=256)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--eval-interval', type=int, default=20)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--warm-start', type=Path, default=ROOT/'outputs/cinebrain_corrected_pilot_1798240295864861409')
    p.add_argument('--resume', type=Path)
    p.add_argument('--checkpoint-interval', type=int, default=10)
    p.add_argument('--clip-grad', type=float, default=1.0)
    args = p.parse_args()
    if min(args.epochs,args.train_samples,args.val_samples,args.eval_interval) < 1 or args.lr <= 0 or args.workers < 0:
        p.error('Invalid arguments')
    if not args.prepare_only and not torch.cuda.is_available():
        raise RuntimeError('CUDA required for pilot training')
    seed = 42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    config = ExperimentConfig.load(ROOT/'Configs/cinebrain_full.json')
    # Reuse original verified dataset metadata and EEG normalization, read only.
    train, val = build_datasets(config)
    if args.checkpoint_interval < 1 or not math.isfinite(args.clip_grad) or args.clip_grad <= 0:
        p.error('Invalid checkpoint interval or clipping threshold')
    source = args.resume.parent if args.resume else args.warm_start
    previous = json.loads((source/'pilot_config.json').read_text())
    stats = previous['audio_statistics']
    if stats['revision'] != config.dataset.revision or sorted(stats['train_subjects']) != sorted(config.dataset.train_subjects) or stats['training_pairs'] != len(train):
        raise ValueError('Dataset metadata mismatch')
    scale = float(stats['audio_scale'])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid audio scale')
    ti, vi = previous['train_indices'], previous['val_indices']
    groups = {k: (train if k == 'train' else val, v) for k,v in previous['evaluation_indices'].items()}
    out = source if args.resume else ROOT/'outputs'/f'cinebrain_extended_pilot_{time.time_ns()}'
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    print('Output directory:', out, flush=True)
    print('Audio RMS:', stats['audio_rms'], 'Scale:', scale, flush=True)
    if args.prepare_only:
        return
    settings = dict(previous)
    settings.update(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}, max_grad_norm=args.clip_grad, warm_start_source=str(source))
    if args.resume:
        for k in ('lr','clip_grad','workers'):
            if previous['args'][k] != getattr(args,k):
                raise ValueError(f'Resume setting mismatch: {k}')
    save_json(out/'pilot_config.json',settings)
    save_json(out/'audio_statistics.json',stats)
    loader_args = dict(batch_size=32,num_workers=args.workers,pin_memory=True,
                       persistent_workers=args.workers>0)
    tl = DataLoader(Subset(train,ti),shuffle=True,generator=torch.Generator().manual_seed(seed),**loader_args)
    vl = DataLoader(Subset(val,vi),shuffle=False,**loader_args)
    torch.manual_seed(seed)
    model = NeuroSonic(**asdict(config.model)).to(DEVICE)
    ema = ModelEMA(model,decay=config.training.ema_decay)
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=config.training.weight_decay,foreach=False)
    state = torch.load(args.resume or source/'best_generation.pt',map_location='cpu',weights_only=False)
    if state['model_config'] != asdict(config.model) or state['audio_scale'] != scale:
        raise ValueError('Checkpoint model or scale mismatch')
    model.load_state_dict(state['model'])
    ema.load_state_dict(state['ema'])
    start_epoch = state['epoch']
    history = state.get('history', []) if args.resume else []
    best = state.get('best', float('inf')) if args.resume else float('inf')
    if args.resume:
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        tl.generator.set_state(state['loader_rng'])
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
    del state
    if start_epoch >= args.epochs:
        raise ValueError('Target epoch must exceed checkpoint epoch')
    print('Starting from epoch',start_epoch,'with', 'restored' if args.resume else 'fresh', 'optimizer',flush=True)
    def checkpoint(epoch):
        dest=out/'latest.pt'; tmp=out/'latest.tmp'
        torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),model_config=asdict(config.model),epoch=epoch,audio_scale=scale,history=history,best=best,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),loader_rng=tl.generator.get_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state()),tmp)
        tmp.replace(dest)
    for epoch in range(start_epoch+1,args.epochs+1):
        model.train(); total=0.; count=0; clipped=0
        for eeg,audio in tl:
            eeg=eeg.to(DEVICE); audio=audio.to(DEVICE)*scale
            opt.zero_grad(set_to_none=True)
            with precision_context(DEVICE,config.training):
                loss=neurosonic_loss(model,eeg,audio,time_eps=config.training.time_eps)/audio.shape[-1]
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),args.clip_grad,error_if_nonfinite=True)
            clipped += int(norm.item()>args.clip_grad)
            opt.step(); ema.update(model)
            total+=loss.item()*len(eeg); count+=len(eeg)
        ema.model.eval(); vt=0.; vn=0
        vg=torch.Generator().manual_seed(1042)
        with torch.no_grad():
            for eeg,audio in vl:
                noise=torch.randn(audio.shape,generator=vg).to(DEVICE)
                t=torch.rand(len(eeg),generator=vg).to(DEVICE)*(1-config.training.time_eps)
                eeg=eeg.to(DEVICE); audio=audio.to(DEVICE)*scale
                with precision_context(DEVICE,config.training):
                    loss=neurosonic_loss(ema.model,eeg,audio,noise=noise,t=t)/audio.shape[-1]
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite validation loss')
                vt+=loss.item()*len(eeg); vn+=len(eeg)
        record=dict(epoch=epoch,train_loss=total/count,val_loss=vt/vn,clipped_updates=clipped)
        print(json.dumps(record),flush=True)
        if epoch==1 or epoch%args.eval_interval==0 or epoch==args.epochs:
            folder=out/f'epoch_{epoch:04d}'; folder.mkdir(exist_ok=True)
            seeds=[10042,10043] if epoch==args.epochs else [10042]
            record['generation']={}
            for weight_name, net in [('raw',model),('ema',ema.model)]:
                # Track both weights on train/val; additional stimulus strata at final epoch.
                for group,(ds,idx) in groups.items():
                    if group not in ('train','val') and epoch!=args.epochs: continue
                    record['generation'][f'{weight_name}_{group}']=evaluate(net,ds,idx,scale,seeds,folder,f'{weight_name}_{group}')
            score=record['generation']['ema_val']['summary']['matched']['sc']
            if score<best:
                best=score
                torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),model_config=asdict(config.model),
                                epoch=epoch,audio_scale=scale),out/'best_generation.pt')
        history.append(record)
        save_json(out/'report.json',history)
        if epoch % args.checkpoint_interval == 0 or epoch == args.epochs:
            checkpoint(epoch)
    torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),model_config=asdict(config.model),
                    epoch=args.epochs,audio_scale=scale),out/'final_model.pt')
    print('Pilot completed. Review validation generation before full training:',out,flush=True)


if __name__=='__main__':
    main()
