"""CPU-only diagnostic, not a NeuroSonic training or test-set evaluation.
Run from repo root: python -u -m Scripts.audit_eeg_audio_alignment
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='4'
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly, hilbert
from scipy.linalg import solve


def features(eeg, audio):
    # 50 Hz envelope and EEG; remove per-window DC. No cross-window filtering.
    e=resample_poly(eeg,1,20,axis=-1).T.astype(np.float32)
    a=resample_poly(np.abs(hilbert(audio)),1,320).astype(np.float32)
    a=np.maximum(a,0)**0.6
    a-=a.mean(); a/=max(float(a.std()),1e-8)
    return e,a


def design(e,a):
    # Predict stimulus at time i from neural response at i+0..300 ms.
    # Keep a 200 ms boundary guard on both sides in addition to lag span.
    i=np.arange(10,175)
    return np.concatenate([e[:,i+lag,:] for lag in range(16)],axis=-1),a[:,i]


def fit(x,y):
    x=x.reshape(-1,x.shape[-1]).astype(np.float64); y=y.ravel().astype(np.float64)
    mu=x.mean(0); sd=x.std(0).clip(1e-12); x=(x-mu)/sd
    ym=y.mean(); gram=x.T@x; gram.flat[::len(mu)+1]+=0.1*len(y)
    w=solve(gram,x.T@(y-ym),assume_a='pos')
    return mu,sd,w,ym


def predict(model,x):
    mu,sd,w,ym=model
    return ((x-mu)/sd)@w+ym


def unit(x):
    x=x-x.mean(-1,keepdims=True)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def score(pred,y,seed=42):
    p=unit(pred); q=unit(y); sim=p@q.T; n=len(p)
    obs=float(np.diag(sim).mean()); rng=np.random.default_rng(seed)
    # Random circular trial shifts guarantee no self-pairs. Descriptive null,
    # not a formal p-value (neighboring movie segments may be dependent).
    null=np.array([sim[np.arange(n),(np.arange(n)+k)%n].mean() for k in range(1,n)])
    ranks=(sim>np.diag(sim)[:,None]).sum(1)+1
    return dict(matched_r=obs,shuffled_r=float(null.mean()),delta_r=obs-float(null.mean()),
                shuffled_95pct=float(np.quantile(null,.95)),top1=float((ranks==1).mean()),chance_top1=1/n,n_trials=n)


def self_test():
    rng=np.random.default_rng(42); a=rng.normal(size=(36,200)); e=rng.normal(size=(36,200,3))*.1
    e[:,5:,0]+=a[:,:-5]; x,y=design(e,a); m=fit(x[:24],y[:24]); s=score(predict(m,x[24:]),y[24:]); assert s['matched_r']>.9 and s['delta_r']>.7,s
    ee,aa=features(rng.normal(size=(64,4000)),rng.normal(size=64000)); assert ee.shape==(200,64) and aa.shape==(200,)
    print('PASS: resampling, known 100 ms lag, held-out ridge, matched/shuffled scoring')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--samples',type=int,default=384); args=p.parse_args()
    if args.self_test: self_test(); return
    if args.samples<100: p.error('use at least 100 samples')
    from Src.dataset import CineBrainDataset
    root=Path(__file__).resolve().parent.parent
    cfg=json.loads((root/'Configs/cinebrain_full.json').read_text()); data=root/cfg['dataset']['data_root']
    # Use training subjects 1,2 and validation subject 5, never final test subject 6.
    subjects=(1,2,5); ds=CineBrainDataset(data,subjects)
    lookup={s:{int(a):i for i,(ss,e,a) in enumerate(ds.pairs) if ss==s} for s in subjects}
    common=np.array(sorted(set.intersection(*(set(v) for v in lookup.values()))))
    # Block split by audio index; avoid adjacent stimulus windows crossing split.
    rng=np.random.default_rng(42); blocks=rng.permutation(np.unique(common//25)); cut=int(.7*len(blocks))
    trainblocks=blocks[:cut]; testblocks=blocks[cut:]; tr=common[np.isin(common//25,trainblocks)]; te=common[np.isin(common//25,testblocks)]
    # Guard one stimulus on each side of a block boundary.
    tr=tr[(tr%25>0)&(tr%25<24)]; te=te[(te%25>0)&(te%25<24)]
    nt=min(int(.7*args.samples),len(tr)); nv=min(args.samples-nt,len(te))
    if nv<20: raise ValueError('Too few common held-out stimuli')
    ids=np.concatenate([np.sort(rng.choice(tr,nt,replace=False)),np.sort(rng.choice(te,nv,replace=False))]); assert not set(ids[:nt])&set(ids[nt:])
    print(f'Common stimuli={len(common)}, train={nt}, held-out={nv}; subjects={subjects}',flush=True)
    out=root/'outputs/cinebrain_v3/data_signal_audit'/str(time.time_ns()); out.mkdir(parents=True)
    models={}; tests={}; records=[]
    for s in subjects:
        es=[]; aa=[]
        for j,a in enumerate(ids):
            e,w=ds[lookup[s][int(a)]]; f,g=features(e.numpy(),w.numpy()); es.append(f); aa.append(g)
            if (j+1)%64==0: print(f'Subject {s}: loaded {j+1}/{len(ids)}',flush=True)
        x,y=design(np.stack(es),np.stack(aa)); models[s]=fit(x[:nt],y[:nt]); tests[s]=(x[nt:],y[nt:]); del x,y,es,aa
    for source in subjects:
        for target in subjects:
            x,y=tests[target]; row=dict(train_subject=source,heldout_subject=target,**score(predict(models[source],x),y)); records.append(row); print(json.dumps(row),flush=True)
    report=dict(subjects=subjects,train_audio_ids=ids[:nt].tolist(),heldout_audio_ids=ids[nt:].tolist(),sample_rate=50,lag_ms=list(range(0,301,20)),ridge_relative_penalty=.1,records=records,limitations='Exploratory envelope decoding; block index proxy for movie grouping; no proof of exact alignment or waveform decoding; no test subject used.')
    (out/'report.json').write_text(json.dumps(report,indent=2)); print('Saved:',out/'report.json',flush=True)

if __name__=='__main__': main()
