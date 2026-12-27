"""Finish the existing NeuroSonic V5 run, then evaluate held-out subject 6.
Place in Scripts/ and run from the repository root in a separate tmux session.
Independent V5 run, with validation-only checkpoint and guidance selection.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs/cinebrain_v5'
MODULES = {'Scripts.run_v5'}
TARGETS = {'lsd': (14.24, 'lower'), 'sc': (.64, 'lower'),
           'fad': (39.06, 'lower'), 'sig': (1.95, 'higher'),
           'bak': (1.64, 'higher'), 'ovrl': (1.44, 'higher')}


def save_json(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def running_v5():
    found = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            args = (path / 'cmdline').read_bytes().decode(errors='replace').split('\0')
        except OSError:
            continue
        if args and 'python' in Path(args[0]).name and any(
                a == '-m' and b in MODULES for a, b in zip(args, args[1:])):
            found.append(int(path.name))
    return found


def last_epoch():
    path = OUT / 'history.json'
    if not path.is_file() or not (OUT / 'checkpoints/latest.pt').is_file():
        raise RuntimeError('No committed V5 history/checkpoint found')
    return int(json.loads(path.read_text())[-1]['epoch'])


def call(args, env=None):
    print('RUN:', ' '.join(args), flush=True)
    return subprocess.run([sys.executable, '-u', *args], cwd=ROOT, env=env).returncode


def generate(folder):
    import numpy as np
    import torch
    from dataclasses import asdict
    from Scripts import run_v5 as r
    c, v, source, scale, provenance = r.setup(ROOT / 'Configs/cinebrain_v5.json')
    device = r.resolve_device('cuda')
    r.seed_everything(c.training.seed)
    mean, std = r.load_eeg_statistics(source.output_dir / 'normalization.npz',
                                       c.dataset.train_subjects, c.dataset.revision)
    ds = r.CineBrainDataset(c.dataset.data_root, c.dataset.test_subjects, mean, std)
    if len(ds) != 5400:
        raise ValueError(f'Expected 5400 held-out pairs, got {len(ds)}')
    # Choose between the best scheduled checkpoint and last checkpoint on VAL only.
    # No test metrics or test audio are used to select the model or guidance.
    val = r.CineBrainDataset(c.dataset.data_root, c.dataset.val_subjects, mean, std)
    val_indices = r.choose_indices(val, 128, v['evaluation_seed'])
    model = r.NeuroSonicV5(**asdict(c.model)).to(device)
    candidates = []
    seen = set()
    for cp in [c.output_dir/'checkpoints/best_generation.pt', c.output_dir/'checkpoints/latest.pt']:
        state = torch.load(cp,map_location='cpu',weights_only=False)
        if state['provenance'] != provenance: raise ValueError('Checkpoint protocol mismatch')
        epoch = int(state['epoch'])
        if epoch in seen:
            del state
            continue
        seen.add(epoch)
        model.load_state_dict(state['ema']['model']); del state
        for guidance in (1.,1.5,2.):
            report,_ = r.evaluate(model,val,val_indices,c,v,scale,device,
                         folder/'validation_selection'/f'epoch_{epoch:04d}_guide_{guidance}',
                         conditions=('matched',), save_audio=False, guidance=guidance)
            metrics = report['summary']['matched']
            candidates.append(dict(checkpoint=str(cp),epoch=epoch,guidance=guidance,
                                   metrics=metrics,score=r.selection_score(metrics)))
            save_json(candidates,folder/'validation_candidates.json')
    choice=min(candidates,key=lambda x:x['score'])
    cp=Path(choice['checkpoint']); guidance=choice['guidance']; epoch=choice['epoch']
    state=torch.load(cp,map_location='cpu',weights_only=False)
    model.load_state_dict(state['ema']['model']); del state
    save_json(dict(checkpoint=str(cp),epoch=epoch,subjects=list(c.dataset.test_subjects),
                   selection='128 validation clips: minimum max(SC/.672,LSD/14.952)',
                   validation_metrics=choice['metrics'],guidance=guidance,samples=len(ds)),folder/'selection.json')
    print('VALIDATION CHOICE:',json.dumps(choice),flush=True)
    indices=r.choose_indices(ds,len(ds),v['evaluation_seed'])
    report,waves=r.evaluate(model,ds,indices,c,v,scale,device,folder,
                             conditions=('matched',),retain_audio=True,guidance=guidance)
    ref,pred=waves['matched']
    # Retain the exact generated audio so a metric failure need not repeat inference.
    for name, tensor in [('reference', ref), ('generated', pred)]:
        p = folder / (name + '.npy')
        tmp = folder / (name + '.tmp.npy')
        np.save(tmp, tensor.numpy())
        tmp.replace(p)
    print('Held-out waveform generation finished:', folder, flush=True)


def load_waves(folder, name):
    import numpy as np
    import torch
    return torch.from_numpy(np.load(folder / (name + '.npy'), mmap_mode='c'))


def fad(folder):
    import numpy as np
    import torch
    from Src.perceptual_metrics import VGGishEvaluator
    from Src.metrics import frechet_distance
    torch.set_num_threads(2)
    encoder = VGGishEvaluator()
    embeddings = []
    for name in ['reference', 'generated']:
        wave = load_waves(folder, name)
        parts = []
        for start in range(0, len(wave), 16):
            end = min(start+16, len(wave))
            parts.append(encoder.extract_embeddings(wave[start:end]))
            if start == 0 or end == len(wave) or (start//16+1)%20 == 0:
                print(f'FAD {name}: {end}/{len(wave)}', flush=True)
        embeddings.append(np.concatenate(parts, axis=0))
    value = frechet_distance(*embeddings)
    save_json({'fad': value, 'reference_embeddings': len(embeddings[0]),
               'generated_embeddings': len(embeddings[1])}, folder / 'fad.json')
    print('FAD:', value, flush=True)


def dnsmos(folder):
    import torch
    from Src.perceptual_metrics import compute_dnsmos, summarize_dnsmos
    torch.set_num_threads(2)
    wave = load_waves(folder, 'generated')
    collected = {}
    for start in range(0, len(wave), 32):
        end = min(start+32, len(wave))
        result = compute_dnsmos(wave[start:end])
        for k, v in result.items():
            collected.setdefault(k, []).append(v)
        if start == 0 or end == len(wave) or (start//32+1)%10 == 0:
            print(f'DNSMOS: {end}/{len(wave)}', flush=True)
    value = summarize_dnsmos({k: torch.cat(v) for k,v in collected.items()})
    save_json({'dnsmos': value}, folder / 'dnsmos.json')
    print('DNSMOS:', json.dumps(value), flush=True)


def build_summary(folder, status):
    import math
    def read(name):
        p = folder / name
        return json.loads(p.read_text()) if p.is_file() else {}
    report = read('report.json')
    values = dict(report.get('summary', {}).get('matched', {}))
    values.update({k:v for k,v in read('fad.json').items() if k=='fad'})
    for k,v in read('dnsmos.json').get('dnsmos', {}).items():
        values[k] = v['mean']
    comparisons = {}
    for k,(paper,direction) in TARGETS.items():
        value = values.get(k)
        limit = paper*(1.05 if direction=='lower' else .95)
        if value is not None and not math.isfinite(value):
            value = None
        comparisons[k] = {'value':value, 'paper':paper, 'direction':direction,
                          'acceptance_limit':limit,
                          'meets_directional_5pct_limit': None if value is None else
                          (value <= limit if direction=='lower' else value >= limit)}
    summary = {'training_epoch':last_epoch(), 'evaluation':read('selection.json'),
               'phase_exit_codes':status, 'metrics':values, 'comparison':comparisons,
               'all_numeric_limits_met':all(x['meets_directional_5pct_limit'] is True for x in comparisons.values()),
               'caveat':'V5 is an adapted method, not exact reproduction. Original split, metric settings, and repeat aggregation not fully verified. No test-set checkpoint selection.'}
    save_json(summary, folder/'final_summary.json')
    save_json(summary, OUT/'final_summary.json')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['generate','fad','dnsmos'])
    p.add_argument('--folder', type=Path)
    args = p.parse_args()
    if args.phase:
        if args.folder is None:
            p.error('--folder required with --phase')
        {'generate':generate,'fad':fad,'dnsmos':dnsmos}[args.phase](args.folder)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'finish_v5.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = running_v5()
        if active:
            print('Existing V5 process found; will continue automatically after it exits:', active, flush=True)
            while running_v5():
                time.sleep(15)
        exists = (OUT/'checkpoints/latest.pt').is_file()
        if exists:
            epoch = last_epoch()
        else:
            epoch = 0
            code = call(['-m','Scripts.run_v5','--smoke'])
            if code: raise SystemExit(f'V5 smoke failed: {code}')
        if epoch < 400:
            print(f'Training from committed epoch {epoch} to 400.', flush=True)
            cmd=['-m','Scripts.run_v5','--until-epoch','400']
            if exists: cmd.append('--resume')
            code = call(cmd)
            if code:
                raise SystemExit(f'Training returned exit code {code}; inspect log. Checkpoints retained.')
        if last_epoch()!=400:
            raise RuntimeError('Training has not committed epoch 400')
        folder = OUT/'final_evaluation'/str(time.time_ns())
        folder.mkdir(parents=True, exist_ok=False)
        status = {}
        status['generate'] = call(['-m','Scripts.finish_v5','--phase','generate','--folder',str(folder)])
        if status['generate'] == 0:
            build_summary(folder,status)
            # Run independently: a failure in one metric must not suppress the other.
            env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                       OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2', LOKY_MAX_CPU_COUNT='2')
            for phase in ['fad','dnsmos']:
                status[phase] = call(['-m','Scripts.finish_v5','--phase',phase,'--folder',str(folder)],env=env)
                build_summary(folder,status)
        summary = build_summary(folder,status)
        print('FINAL SUMMARY:', json.dumps(summary,indent=2), flush=True)
        print('Saved:',folder/'final_summary.json',flush=True)
        if any(code!=0 for code in status.values()):
            raise SystemExit(1)


if __name__ == '__main__':
    main()
