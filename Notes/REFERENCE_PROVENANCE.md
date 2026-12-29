# NeuroSonic Stage 02 reference provenance

**2026-12-29 · CineBrain only · audit/neurosonic-official-stage02**

This audit starts at `63dd3dcdb510f0b8d5e0c54e21c32901c87e1bdf`, the paper-only child of `8809336297310c7782743a0308eccdcd518220ae`. The comparison used a separate reference checkout and a temporary CPU probe. No reference code or weights were copied into a training path. No result, dataset, acceptance rule or earlier note was replaced.

## Authority and revision chain

| Source | Pinned observation | Evidentiary limit |
|---|---|---|
| [NeuroSonic v1](https://arxiv.org/html/2606.24087v1) | arXiv 2606.24087v1, §§2.1–3.3, Tables 1–2 | Paper requirements remain distinct from implementation details. |
| [Project](https://y-research-sbu.github.io/NeuroSonic/) | Same title and paper. [Page source](https://github.com/Y-Research-SBU/NeuroSonic/blob/f71445d55a9614e24372013ae4f7d165281c5e18/docs/index.html#L497-L504) links the authors’ GitHub repository. | Demo examples do not identify the evaluation folds. |
| [Official GitHub tree](https://github.com/Y-Research-SBU/NeuroSonic/tree/f71445d55a9614e24372013ae4f7d165281c5e18) | `HEAD → main`, `f71445d55a9614e24372013ae4f7d165281c5e18`, tree `3a635b6be47bce445ec86119ed7e1f7da725606c`, 2026-10-07 10:41:51 −04:00, “Update citation section in README.md”. Only main was advertised, no tags. | [README lines 25–35](https://github.com/Y-Research-SBU/NeuroSonic/blob/f71445d55a9614e24372013ae4f7d165281c5e18/README.md#L25-L35) and [142–146](https://github.com/Y-Research-SBU/NeuroSonic/blob/f71445d55a9614e24372013ae4f7d165281c5e18/README.md#L142-L146) link the paper, project, model and separate dataset. MIT at root. Third-party components have separate terms. |
| [Official model tree](https://huggingface.co/Y-Research-Group/NeuroSonic/tree/4a5d269c66fda5f76ac4268b38f339c52f769529) | HF **model** `Y-Research-Group/NeuroSonic` revision `4a5d269c66fda5f76ac4268b38f339c52f769529`, 2026-06-27 03:11:49 UTC. [Card](https://huggingface.co/Y-Research-Group/NeuroSonic/blob/4a5d269c66fda5f76ac4268b38f339c52f769529/README.md) references the same arXiv record. [Cine upload](https://huggingface.co/Y-Research-Group/NeuroSonic/commit/c63fb0052f50c6b09c126abc3d07c46f17987c58) on June 24. | Four entries, two checkpoints, card and attributes. No Cine arguments sidecar. Only the Cine artifact was fetched. |
| [Existing CineBrain data manifest](https://huggingface.co/api/datasets/Y-Research-Group/NeuroSonic/revision/ba1498dab4e4c3e18d10b7ee6e957f4dcdfc4e6a?blobs=true) | HF **dataset** with the same namespace, revision `ba1498dab4e4c3e18d10b7ee6e957f4dcdfc4e6a` from `Configs/cinebrain_v6.json:40-61`. `eeg_audio_paired/all_subjects_pairs.npz`, 25,838 bytes, local SHA-256 `23724de44a3a087c17dff06a0c8837d3350c3a8804a054fb4eb67fc4419d29c4` equals the LFS digest. | Confirms the inspected index. Does not identify the index revision, preprocessing or split used to produce the checkpoint. No new dataset samples fetched. |

The data repository was created on 2026-09-30 and its pinned revision dates to 2026-10-01, after the June model upload. Identical public files would still need a training-data provenance record. The GitHub tip postdates the model release. The only Python-changing commit in the 20-commit main history was [56565be](https://github.com/Y-Research-SBU/NeuroSonic/commit/56565bef14d9b4aeaaf1c46b7b35472678a497bd) on June 17. Python and shell files have no diff from there to the pin. No recorded training commit binds these weights to this code. Public cross-links and file hashes verify source identity and integrity within these repositories. They provide no independent attestation of the training run.

## Safe weight inspection

[Checkpoint](https://huggingface.co/Y-Research-Group/NeuroSonic/blob/4a5d269c66fda5f76ac4268b38f339c52f769529/neurosonic_cine/checkpoint-last.pth) · [model metadata](https://huggingface.co/api/models/Y-Research-Group/NeuroSonic/revision/4a5d269c66fda5f76ac4268b38f339c52f769529?blobs=true)

- `neurosonic_cine/checkpoint-last.pth`, Git pointer blob `f184982867c6fa86e9600ec4b347300236ba9639`, **1,251,296,737 bytes**. Published LFS SHA-256 and independently computed digest both equal `d2a9f95909914cf39ada8704033bcb711097b409c1817016d3b213c0a3522b60`.
- ZIP inspection without extraction found 247 entries. `Cine_checkpoint_model_only/data.pkl` yielded 9,553 disassembled instructions. The only GLOBAL targets were `collections.OrderedDict`, `torch.FloatStorage` and `torch._utils._rebuild_tensor_v2`. PyTorch's unsafe-global scan returned an empty list. Static scanning alone does not guarantee safety.
- Restricted loading used CPU, `weights_only=True` and memory mapping. No pickle execution via unrestricted loading, added globals, remote model code loader or official training entry. Only `model` is present. Its 243 FP32 tensors contain **312,800,832** elements. Module metadata contains only `version` before assignment. No training args, optimizer, epoch, split, seed, scheduler, preprocessing, metrics or `model_ema1/2`. Whether these tensors were exported from raw or averaged weights is unknown.
- Official `neurosonic/utils/misc.py:255-278` ordinarily saves more fields. `train.py:547-566` loads unrestricted objects and requires both EMA dictionaries. This path was inspected statically and excluded. `checkpoint-last.pth` alone establishes neither epoch nor selection policy.
- V6’s own `Scripts/run_evaluation.py:42-66` requires `model_config` and `ema.model` and uses unrestricted loading for local files. It was never given the release. The exact tested architecture, shape constraints and explicit nulls are in [the configuration comparison](OFFICIAL_CONFIG_COMPARISON.json). The [audit](OFFICIAL_CODE_ALIGNMENT.md) separates strict state loading, partial numerical agreement and protocol blockers.

## Reproduce the checks

Run from the Stage 02 repository root with the existing neurosonic environment active. The following creates a fresh temporary directory outside the repository. It retrieves the pinned **code and model only**. The reference worktree must remain clean. Review third-party source before running it. Local requirements are the existing subject 1 and WAV archives, index, and VGGish and DNSMOS caches from [Stage 01](V6_VERIFICATION_RESULTS.md). Keep the printed directory for subsequent commands.

~~~sh
set -eu
D=$(mktemp -d)
echo "$D"
git -c core.hooksPath=/dev/null clone --no-checkout https://github.com/Y-Research-SBU/NeuroSonic.git "$D/ref"
git -C "$D/ref" -c core.hooksPath=/dev/null checkout --detach f71445d55a9614e24372013ae4f7d165281c5e18
git -C "$D/ref" show -s --format='%H %T %cI %s'
git -C "$D/ref" log --oneline HEAD -- '*.py'
git -C "$D/ref" diff --exit-code 56565be HEAD -- '*.py' '*.sh'
git -C "$D/ref" ls-tree -r --name-only HEAD neurosonic
git -C "$D/ref" log HEAD -- neurosonic/datasets
git -C "$D/ref" grep -inE 'dnsmos|spectral.convergence|log.spectral|(^|[^[:alnum:]_])(lsd|fad|sc)([^[:alnum:]_]|$)' HEAD -- train.py neurosonic || true
curl -fsSL 'https://huggingface.co/Y-Research-Group/NeuroSonic/resolve/4a5d269c66fda5f76ac4268b38f339c52f769529/neurosonic_cine/checkpoint-last.pth' -o "$D/checkpoint-last.pth"
printf '%s  %s\n' 'd2a9f95909914cf39ada8704033bcb711097b409c1817016d3b213c0a3522b60' "$D/checkpoint-last.pth" | shasum -a 256 -c -
~~~

**R** prints the pinned code for a finding. Replace `D02` with any matrix ID, or use `all` to check every cited range. The paths are relative to the two Git trees, never the temporary download layout.

~~~sh
python -B - "$D" D02 <<'PY'
import json, subprocess, sys
from pathlib import Path
db = json.loads(Path("Notes/OFFICIAL_CONFIG_COMPARISON.json").read_text())
chosen = [r for r in db["findings"] if sys.argv[2] in ("all",r["id"])]
assert chosen
for r in chosen:
    for side,tree,rev in [("v6",".",db["sources"]["v6"]),
                          ("official",sys.argv[1]+"/ref",db["sources"]["github_commit"])]:
        for src in r[side+"_lines"]:
            path,span = src.split(":")
            a,b = map(int,span.split("-"))
            rows = subprocess.check_output(["git","-C",tree,"show",rev+":"+path],text=True).splitlines()
            assert 1 <= a <= b <= len(rows), (r["id"],side,src)
            if sys.argv[2] != "all":
                print(r["id"],side,src)
                for n in range(a,b+1):
                    print(n,rows[n-1])
print(len(chosen),"findings checked")
PY
~~~

**U** runs the unchanged CPU suite. **P** runs the comparison below once and emits the D, K, A, I, F, S, T and M observations referenced in the audit. The probe checks the pinned revision and SHA before loading. It selects only reviewed parser and split definitions, two bundled metric classes, a distance function and the engine's reduction statements. It imports the actual model and flow modules. This bypasses unavailable loader imports and the full evaluation harness. No mock supplies model, feature or loss outputs.

~~~sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export HTTPS_PROXY=http://127.0.0.1:1 HTTP_PROXY=http://127.0.0.1:1
python -B -m unittest discover -s Tests -p 'test_*.py' -v
awk '/^~~~python$/{p=1;next} /^~~~$/{p=0} p' Notes/REFERENCE_PROVENANCE.md > "$D/probe.py"
python -B - "$D" < "$D/probe.py"
~~~

Python 3.12.14, torch 2.16.0, NumPy 1.26.4, SciPy 1.17.1, SoundFile 0.14.0, frechet-audio-distance 0.3.4, TorchMetrics 1.9.0, ONNX Runtime 1.32.0. The recorded runs used `/opt/anaconda3/envs/neurosonic/bin/python` with the CPU settings above. The VGGish helper places both model and inputs on CPU for forwards. Network retrieval was separate from testing. The archive remains outside Git. Random seeds, the reduced network and altered test head are diagnostic fixtures only.

<details>
<summary>Executable CPU comparison P</summary>

~~~python
import argparse, ast, hashlib, json, os, pickletools, subprocess, sys, zipfile
from typing import Iterable, List, Sequence, Tuple, Union, Optional
from types import SimpleNamespace
from pathlib import Path
from abc import ABC, abstractmethod
import numpy as np
import torch, scipy.linalg, soundfile
from torch import nn

base = Path(sys.argv[1]).resolve()
ref, file = base / "ref", base / "checkpoint-last.pth"
def git(*args):
    return subprocess.check_output(["git", "-C", ref, *args], text=True).strip()
assert git("rev-parse", "HEAD") == "f71445d55a9614e24372013ae4f7d165281c5e18"
assert not git("status", "--porcelain", "--untracked-files=all")
def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
assert sha(file) == "d2a9f95909914cf39ada8704033bcb711097b409c1817016d3b213c0a3522b60"
with zipfile.ZipFile(file) as z:
    ops = list(pickletools.genops(z.read("Cine_checkpoint_model_only/data.pkl")))
    print("ZIP, opcodes, globals", len(z.namelist()), len(ops),
          sorted({a for o,a,_ in ops if o.name == "GLOBAL"}))
assert torch.serialization.get_unsafe_globals_in_checkpoint(file) == []
obj = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
assert set(obj) == {"model"}
sd = obj["model"]
print("K metadata fields",sorted({k for row in getattr(sd,"_metadata",{}).values() for k in row}))
assert all(v.dtype == torch.float32 for v in sd.values())
assert not any(key in obj for key in ("args","model_ema1","model_ema2","epoch","optimizer"))
print("K", list(obj), len(sd), sum(v.numel() for v in sd.values()))
sys.path.insert(0, str(ref))
from neurosonic import NeuroSonicFlow, NeuroSonicTransformer
from neurosonic.utils import lr_sched, misc
try:
    from neurosonic.datasets.paired_index import EEGAudioPairedDataset
except ModuleNotFoundError as err:
    print("D import",err)
from Src.neurosonic import NeuroSonic
from Src.tokenization import patchify_eeg, patchify_audio
from Src.transformer import MultiHeadSelfAttention
from Src.embeddings import TimeEmbedding
from Src.dataset import CineBrainDataset
from Src.objectives import neurosonic_loss
from Src.flow_matching import sample_time
from Src.v6 import generate
from Src.ema import ModelEMA
from Src.metrics import frechet_distance, log_spectral_distance, spectral_convergence
from Tests.test_v6_metrics import cpu_vggish

def definitions(path, names):
    # Only reviewed definitions, bypass missing imports, CLI and module side effects.
    tree = ast.parse((ref / path).read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and n.name in names]
    assert len(tree.body) == len(names)
    exec(compile(tree, path, "exec"), globals())
definitions("train.py", ["get_args_parser", "_unique_ints", "_split_subjects",
                         "_indices_for_subjects_paired_index"])
args = get_args_parser().parse_args([])
print("CLI defaults",json.dumps(vars(args),sort_keys=True))
cfg = json.loads(Path("Configs/cinebrain_v6.json").read_text())
torch.manual_seed(42)
torch.set_num_threads(1)
torch.set_grad_enabled(False)
def delta(a,b):
    return float((a-b).abs().max())
def stats(y):
    assert y.isfinite().all()
    return [list(y.shape), float(y.mean()), float(y.square().mean().sqrt())]
with torch.device("meta"):
    v = NeuroSonic(**cfg["model"])
    defaults = NeuroSonicFlow(args)
    # L factory plus the transformer's own temporal defaults, tested as a hypothesis.
    cine = argparse.Namespace(**vars(args))
    cine.audio_len, cine.eeg_channels, cine.eeg_time = 64000, 64, 4000
    cine.eeg_frame_len = cine.eeg_hop = 80
    flow = NeuroSonicFlow(cine)
for label, net in [("V6",v), ("CLI",defaults), ("Cine-compatible",flow)]:
    keys = net.state_dict()
    bad = sorted(k for k in keys.keys() & sd.keys() if keys[k].shape != sd[k].shape)
    print("K",label,len(keys),sum(p.numel() for p in net.parameters()),
          "missing",len(keys.keys()-sd.keys()), "extra",len(sd.keys()-keys.keys()),bad)
    try:
        net.load_state_dict(sd, strict=True, assign=True)
    except RuntimeError as err:
        assert net is not flow and "state_dict" in str(err)
        print(label,"strict rejection",str(err).splitlines()[0])
    else:
        assert net is flow
stripped = {k.removeprefix("model."):v for k,v in sd.items()}
common = stripped.keys() & v.state_dict().keys()
print("K common after stripping",len(common),sorted(common)[:4])
assert len(flow.model.blocks)==16
for n,block in enumerate(flow.model.blocks):
    assert block.attn.num_heads == 16 and block.mlp.w3.in_features == 2730
    assert block.attn.attn_drop.p == block.mlp.ffn_dropout.p == 0
    assert v.blocks[n].attention.attn_dropout.p == (.1 if 4<=n<12 else 0)
for k in ["model.eeg_mlp.0.weight","model.eeg_pos","model.audio_embed.weight",
          "model.audio_pos.weight","model.blocks.0.mlp.w12.weight","model.final_layer.linear.weight"]:
    print("K",k,list(sd[k].shape))
model = flow.eval().model
model.audio_pos_idx = torch.arange(model.audio_tokens)  # nonpersistent meta buffer
assert all(t.device.type == "cpu" for t in [*model.parameters(), *model.buffers()])

root = Path(cfg["dataset"]["data_root"])
index = root/"eeg_audio_paired/all_subjects_pairs.npz"
assert sha(index) == "23724de44a3a087c17dff06a0c8837d3350c3a8804a054fb4eb67fc4419d29c4"
with np.load(index, allow_pickle=False) as db:
    s,i,j = [db[k].astype(np.int64) for k in ["subject_id","eeg_idx","audio_idx"]]
assert np.array_equal(j, i + 2700*((i>=2700) & np.isin(s,[3,4,5])))
assert len(set(zip(s,i))) == len(s) == 32400
print("D",np.unique(s,return_counts=True),_split_subjects(
    s,val_ratio=args.val_ratio,test_ratio=args.test_ratio,seed=args.split_seed))
for key in ["train_subjects","val_subjects","test_subjects"]:
    ids = cfg["dataset"][key]
    ix = _indices_for_subjects_paired_index(SimpleNamespace(subject_id=s), ids)
    assert ix == np.flatnonzero(np.isin(s,ids)).tolist()
    print(key,len(ix))
print("overlap",len(set(j[s<=4]) & set(j[s==6])))
data = CineBrainDataset(root, [1])
assert np.array_equal(data.pairs,np.stack([s,i,j],1)[s==1])
e,x = (a.unsqueeze(0) for a in data[0])
import io
raw = np.load(io.BytesIO(data.eeg_readers[1].read("sub-0001_EEG_merged/0.npy")),allow_pickle=False)
print("D EEG first 64",raw.shape,np.array_equal(raw[:64].astype("float32"),e[0].numpy()))
print("D raw",data.pairs[0], stats(e),stats(x),float(x.abs().max()))
patches = {}
def capture(name):
    def hook(m, inputs):
        patches[name] = inputs[0].clone()
    return hook
hooks = [layer.register_forward_pre_hook(capture(k)) for k,layer in
         [("E",model.eeg_mlp[0]),("A",model.audio_embed)]]
model._encode_eeg(e)
model._encode_audio(x)
for h in hooks:
    h.remove()
for k,a,b in [("E",patchify_eeg(e,80),patchify_eeg(e,40)),
              ("A",patchify_audio(x,256),patchify_audio(x,640))]:
    print("patch",k,list(a.shape),list(b.shape),delta(patches[k],a))
    assert torch.equal(patches[k],a)

# Compatible real submodules with the released weights.
att = model.blocks[0].attn
other = MultiHeadSelfAttention().eval()
for n,l in enumerate([other.q_proj,other.k_proj,other.v_proj]):
    l.load_state_dict({k:t.chunk(3,0)[n] for k,t in att.qkv.state_dict().items()})
for dst,src in [(other.q_norm,att.q_norm),(other.k_norm,att.k_norm),(other.out_proj,att.proj)]:
    dst.load_state_dict(src.state_dict())
u = torch.randn(1,17,1024)
print("A attention", delta(att(u), other(u)))
ts = torch.tensor([0.,.25,.5,.99,1.])
for scale in [1000.,1.]:
    tm = TimeEmbedding(time_scale=scale).eval()
    tm.mlp.load_state_dict(model.t_embedder.mlp.state_dict())
    print("A time",scale,delta(model.t_embedder(ts),tm(ts)))

# Controlled full-graph substitution. Only compatible V6 parts are substituted.
class PackedAdapter(nn.Module):
    def forward(self,x,rope=None):
        assert rope is None
        return other(x)
class Order(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
    def forward(self,z,t,eeg):
        return self.net(z,eeg,t)
torch.manual_seed(42)
t = flow.sample_t(1,"cpu")
eps = torch.randn_like(x)*flow.noise_scale
seen = {}
def watch(m,inputs,out):
    seen.update(z=inputs[0], t=inputs[2], pred=out)
h = model.register_forward_hook(watch)
torch.manual_seed(42)
lo = flow(x,e)
h.remove()
lv,d = neurosonic_loss(Order(model).eval(), e,x,noise=eps,t=t,return_details=True)
print("F",float(t.item()),stats(seen["pred"]),float(lo),float(lv),float(lv/lo))
for k,l in [("t","t"),("z","zt"),("pred","x_pred")]:
    print(k,delta(seen[k],d[l]))
    assert torch.equal(seen[k],d[l])
assert torch.equal(d["v_target"],x-eps)
torch.testing.assert_close(lv/x.shape[1], lo)
original_tm = model.t_embedder
model.t_embedder = tm  # final test scale of 1
model.blocks[0].attn = PackedAdapter()
hybrid = model(d["zt"],e,t)
print("A hybrid",stats(hybrid),delta(hybrid,seen["pred"]))
model.t_embedder = original_tm
model.blocks[0].attn = att
torch.manual_seed(42)
to = flow.sample_t(4096,"cpu")
torch.manual_seed(42)
tv = sample_time(4096,time_eps=.001)
print("F mean times",float(to.mean()),float(tv.mean()))

# Real reduced Transformer, seed and nonzero head for solver sensitivity only.
torch.manual_seed(42)
small = NeuroSonicTransformer(audio_len=64,audio_patch_len=8,eeg_channels=2,
    eeg_time=16,eeg_frame_len=4,eeg_hop=4,hidden_size=16,depth=1,num_heads=2)
flow.model = small.eval()
c,z = torch.randn(1,2,16),torch.randn(1,64)
print("I initial head",stats(small(z,c,torch.tensor([.5]))))
nn.init.xavier_uniform_(small.final_layer.linear.weight)
trace = []
h = small.register_forward_pre_hook(lambda m,a:trace.append(float(a[2][0])))
yo = flow.generate(c,x_init=z.clone())
print("S official",len(trace),trace[:2],trace[-3:],stats(yo))
trace.clear()
yv = generate(Order(small).eval(),c,z.clone())
print("S V6",len(trace),trace[:2],trace[-3:],stats(yv),delta(yv,yo))
h.remove()
# Exercise the two real EMA methods on identical, controlled changes.
flow.ema_params1 = [p.clone() for p in flow.parameters()]
flow.ema_params2 = [p.clone() for p in flow.parameters()]
avg = ModelEMA(small)
next(small.parameters()).add_(1)
flow.update_ema()
avg.update(small)
print("T EMA lags from new",*[delta(next(small.parameters()),p)
    for p in (next(avg.model.parameters()),flow.ema_params1[0],flow.ema_params2[0])])
opt = torch.optim.AdamW(misc.add_weight_decay(small,args.weight_decay),
                       lr=args.blr*args.batch_size/256, betas=(.9,.95))
args.lr = opt.param_groups[0]["lr"]
print("T single rank", [lr_sched.adjust_learning_rate(opt,q,args) for q in [0,.5,5,200,400]])
vc = cfg["training"]
vopt = torch.optim.AdamW(small.parameters(),lr=vc["learning_rate"],weight_decay=vc["weight_decay"])
vsched = torch.optim.lr_scheduler.CosineAnnealingLR(vopt,T_max=vc["epochs"],eta_min=vc["min_learning_rate"])
print("T V6 betas",vopt.defaults["betas"],"initial",vsched.get_last_lr())
print("T batches",*[len(torch.utils.data.BatchSampler(range(21600),32,drop)) for drop in [True,False]])
print("M partial batch",sum(len(b) for b in torch.utils.data.BatchSampler(range(6),4,False)
                            if b[0]<5),"counted for 5 saved in 4+2 example")

# Compare helpers on the very same waveform arrays, bypass file conversion.
kad = "third_party/kadtk/kadtk/"
definitions(kad+"model_loader.py", ["ModelLoader","VGGishModel"])
definitions(kad+"fad.py", ["calc_frechet_distance"])
ours = cpu_vggish()
theirs = VGGishModel()
theirs.load_model()
assert theirs.device.type == "cpu"
a,b = x, x*.5
wav = io.BytesIO(data.audio_reader.read("pcm16k_wav/000000.wav"))
print("D KAD WAV",np.max(np.abs(theirs.load_wav(wav)-x[0].numpy())))
print("M local LSD SC",float(log_spectral_distance(b,a)),float(spectral_convergence(b,a)))
# Run exact reduction statements only. No generation, files or CUDA.
eng = ref/"neurosonic/engine.py"
sampled_audio,audio_gt = b,a
sum_l1 = sum_mse = count = 0
exec("\n".join(line.strip() for line in eng.read_text().splitlines()[144:149]))
print("M waveform MSE L1",sum_mse/count,sum_l1/count)
va,vb = [ours.extract_embeddings(w) for w in (a,b)]
oa,ob = [theirs.get_embedding(w[0].numpy()) for w in (a,b)]
print("M",va.shape,va.dtype,oa.shape,oa.dtype,
      max(np.abs(p-q).max() for p,q in [(va,oa),(vb,ob)]),
      all(np.array_equal(p.astype(np.float16),q) for p,q in [(va,oa),(vb,ob)]))
def dist(p,q):
    return float(calc_frechet_distance(p,q,(None,None),"cpu"))
print("M FAD original, common features, separate",frechet_distance(va,vb),dist(va,vb),dist(oa,ob))
print("M identity",frechet_distance(va,va),dist(oa,oa))
w = np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
print("M translation",frechet_distance(w,w+[3,4]),dist(w,w+[3,4]))

~~~

</details>
