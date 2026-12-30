# V7 targeted diagnostics · Pilot 01

**Archived V7 procedure.** V8 supersedes this diagnostic stage. No further pilot or checkpoint comparison is required. This file preserves the commands associated with the [record analysis](V7_PILOT01_ANALYSIS.md).

## What the probes hold fixed

- Read [the original 36 hashes](../Results/cinebrain_v7/pilot_01/SHA256SUMS) and verify the supplied archive or the live `outputs/cinebrain_v7/pilot_01/` files. Read the three `step_0675.pt` files from `outputs/cinebrain_v7/pilot_01_retained_weights/{cli,unit,uniform}/`. Check byte counts, compact format, embedded config, step, FP32 states and strict branch loading. Record their SHA-256 values. Pilot 01 did not supply independent original checkpoint hashes. A successful format check alone cannot prove weight identity.
- Compare the pinned Cine release, CLI raw and EMA1, Unit raw and EMA1, Uniform raw and EMA1. One network is resident at a time. Use restricted CPU checkpoint loading, evaluation mode and `torch.autograd.grad` for selected parameters. No optimizer, backward accumulation into parameter gradients, EMA update, weight save or checkpoint overwrite. The release loader checks SHA-256 `d2a9f95909914cf39ada8704033bcb711097b409c1817016d3b213c0a3522b60`.
- Take the first four positions of the existing 32 validation pairs for the inexpensive screen. The targets have audio IDs 7242, 1127, 2166 and 5851. For each, pair subject 5 with a training subject using the same stimulus. Choose the least represented eligible subject, breaking ties by ascending ID. These four training subjects are 3, 1, 2 and 4 in order. Assert equal transformed waveforms across splits. This measures transfer across subjects for shared stimuli. The release's own training split is unknown. Subject 6 is excluded.
- Use the unchanged loader. Check population channel standardization with floor 1e−6 and peak audio gain `min(20, 0.95 / max(peak, 1e−8))` against the raw samples. Record raw/normalized scales, gains, floor counts, input hashes and IDs. Draw all 32 × 64,000 standard normal samples once using a private CPU generator, seed 42. Index those draws by the original pilot positions. Reuse across splits, conditions, weights and precisions. Rotate EEG one place within the selected set and separately replace the normalized EEG with zeros. Both interventions leave target and noise fixed.
- The primary scale is 0.3 for **every** network so the actual input states coincide. This is a controlled probe for Unit. Its original scale remains 1. `--scale 1` uses common unit scale for all. `--scale native` uses the saved scales for the pilot and 0.3 for the release as a diagnostic convention. Native-scale results answer a different question because the starting amplitudes then differ. No config is rewritten.
- `--mode fixed` uses exactly `0, .05, .1, .25, .5, .75, .9, .95, .99` once each, with no training-law sampling. At every point, check the actual [flow implementation](../Src/v7_flow.py#L43) against an independent computation of the start, mixture, clamped denominator, velocity target and mean L1. Record clean MAE, velocity MAE, zero-clean-predictor velocity MAE, output RMS, recovery and peak. Target audio deliberately enters the fixed state at positive times. The 0.99 row probes the denominator floor outside training support. Report it separately.
- The same objective supplies diagnostic gradient norms for all three EEG conditions. Microbatch contributions are weighted by clip count and summed before taking norms. `eeg_first_weight` and `decoder_weight` reproduce the pilot's layer choices. `eeg_mlp` and `decoder` cover the entire EEG MLP and final layer respectively. The diagnostic batch and fixed times differ from the training batches. Compare within this diagnostic.
- `--mode generate` uses the unchanged 100-node solver. Its only variable inputs are EEG and the initial draw. The trace checks the actual scaled initial state at zero time and the 199 predictions. Scoring follows generation. The target replacement test also verifies that the scorer cannot alter the generated tensor. No target mixtures are passed to inference. An EEG-independent predictor can score well at high fixed times. Check low times and target-free generation before inferring EEG use.
- `--precision both` uses FP32 and BF16 autocast on identical inputs and verifies the decoder output dtype. Retain FP32 weights, assess errors in FP32, and report waveform differences directly. CPU autocast does not establish CUDA behavior. Keep recording hashes, implementation revision, device and precision with results.

## CPU commands

Run in Bash from the existing local environment. The commands below use a fresh output directory and the available local checkpoint and reference checkout. They perform no paid execution.

~~~bash
set -euo pipefail
cd /Users/chenqiyu/Desktop/Research/Re-Neurosonic
export PATH="/opt/anaconda3/envs/neurosonic/bin:$PATH"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export NEUROSONIC_PILOT_RECORDS="$HOME/Downloads/v7_pilot01_records.tar.gz"
export NEUROSONIC_CINE=/private/tmp/neurosonic-stage02.lFlipJ/checkpoint-last.pth
export NEUROSONIC_REF=/private/tmp/neurosonic-stage02.lFlipJ/ref
out=$(mktemp -d /private/tmp/v7-pilot01-XXXXXXXX)
echo "$out"
python -B -m Scripts.analyze_v7_pilot --records "$NEUROSONIC_PILOT_RECORDS" \
  --train-null --out "$out/analysis"
python -B -m unittest discover -s Tests -p 'test_*.py' -v
~~~

The analyzer uses the local pairing index. The independent silence replay and training expectation use the shared audio TAR and require no EEG files. If only the pairing index is available, omit `--train-null` and add `--without-audio`. The full reference tests need the existing pinned checkout described in [reference provenance](REFERENCE_PROVENANCE.md). Temporary directories can expire.

Local release controls use the first two validation positions whose stimuli also exist for subject 1. They exercise real training-split EEG only. They cannot validate any pilot branch.

~~~bash
local_control=(python -B -u -m Scripts.diagnose_v7 --device cpu --local-official
               --records "$NEUROSONIC_PILOT_RECORDS" --pairs 2)
"${local_control[@]}" --mode fixed --precision both --bf16-forward-only --out "$out/fixed"
"${local_control[@]}" --mode generate --precision fp32 --out "$out/generate"
~~~

The slow CPU BF16 backward was run separately for the matched zero-time input. To repeat it, use the same environment.

~~~bash
python -B - <<'PY'
from pathlib import Path
import os, json, torch
from Scripts.analyze_v7_pilot import read_records, verify_inputs
from Src.v7_diagnostics import prepare, probe
from Src.v7_release import load_release
from Src.v7_flow import Flow
torch.set_num_threads(4)
plans,ids=verify_inputs(read_records(Path(os.environ["NEUROSONIC_PILOT_RECORDS"])))
cfg=plans["cli"]
batches,info=prepare(cfg,ids,2,local=True)
net=load_release(os.environ["NEUROSONIC_CINE"])
stats,_=probe(net,Flow(**cfg["flow"]),batches["subject1_control"],0.0,True,True,4,100)
assert all(p.grad is None for p in net.parameters())
print(json.dumps(dict(time=0.,condition="matched",unit_noise_sha256=info["unit_noise_sha256"],**stats),allow_nan=False,indent=2))
PY
~~~

## RunPod commands

Use the Pilot 01 training environment with Python 3.11 or newer. The diagnostic scripts do not start training. Only the operator should invoke the CUDA commands. If transferring via Git, publish the local diagnostic commit first from the **development machine**.

~~~bash
git push origin feature/neurosonic-reference-aligned-v7
~~~

On RunPod, install the revision by fast-forward only. The first block verifies the original reports and data on CPU. Use the same Bash session for subsequent blocks.

~~~bash
set -euo pipefail
cd /workspace/Re-Neurosonic
test "$(git branch --show-current)" = feature/neurosonic-reference-aligned-v7
git pull --ff-only origin feature/neurosonic-reference-aligned-v7
out=$(mktemp -d /workspace/Re-Neurosonic/outputs/cinebrain_v7/diagnosis_01.XXXXXXXX)
echo "$out"
git rev-parse HEAD | tee "$out/revision.txt"
git status --short > "$out/worktree.txt"
python -B -m Scripts.analyze_v7_pilot --train-null --out "$out/records"
for arm in cli unit uniform
do
  test -s "outputs/cinebrain_v7/pilot_01_retained_weights/$arm/step_0675.pt"
done
~~~

If the pinned release is already present, set `NEUROSONIC_CINE` to its exact path. Otherwise the following block downloads only the pinned model export to a fresh temporary directory. The revision and checksum come from the repository's [existing provenance](REFERENCE_PROVENANCE.md). It requires about 1.17 GiB temporary space.

~~~bash
if [[ -z "${NEUROSONIC_CINE:-}" ]]; then
  control=$(mktemp -d /tmp/v7-release-XXXXXXXX)
  export NEUROSONIC_CINE="$control/checkpoint-last.pth"
  curl -fsSL 'https://huggingface.co/Y-Research-Group/NeuroSonic/resolve/4a5d269c66fda5f76ac4268b38f339c52f769529/neurosonic_cine/checkpoint-last.pth' \
    -o "$NEUROSONIC_CINE"
fi
printf '%s  %s\n' d2a9f95909914cf39ada8704033bcb711097b409c1817016d3b213c0a3522b60 "$NEUROSONIC_CINE" | sha256sum -c -
~~~

**First experiment.** Run the common-scale screen. Four examples per split fit one pilot microbatch. The seven networks × two splits × nine times × three conditions × two precisions produce 756 condition rows. There are zero optimizer updates.

~~~bash
probe=(python -B -u -m Scripts.diagnose_v7 --device cuda
       --records outputs/cinebrain_v7/pilot_01
       --retained outputs/cinebrain_v7/pilot_01_retained_weights)
"${probe[@]}" --mode fixed --pairs 4 --precision both --scale 0.3 \
  --out "$out/fixed4" 2>&1 | tee "$out/fixed4.log"
cat "$out/fixed4/complete.json"
head -n 7 "$out/fixed4/comparison.csv"
~~~

If the release is genuinely unavailable, explicitly add `--pilot-only` to run the six retained states. Record the missing positive control. A checksum mismatch must be resolved before using that release.

**Conditional follow-ups.** Choose the smallest relevant check. Do not automatically run the entire list.

- If scale appears responsible for Unit's behavior, repeat the same comparison with `--scale 1`. Compare each model to itself across the two interventions.
- If a split gap or a low-time advantage looks real on four stimuli, confirm on the 32 existing validation IDs and their matched training stimuli. Use the same preset without changing the model or candidate parameters.
- If the issue appears confined to generation or checkpoint identity, use the native-scale BF16 replay. Compare the same per-clip matched outputs against step 675 and examine the EEG ablations. Prefix rotation changes the first shuffled clip, so the replay check excludes that clip unless all 32 are selected. Measured differences are recorded without inventing a tolerance.

~~~bash
"${probe[@]}" --mode fixed --pairs 4 --precision both --scale 1 --out "$out/unit_scale"
~~~

~~~bash
"${probe[@]}" --mode fixed --pairs 32 --precision both --scale 0.3 --out "$out/fixed32"
~~~

~~~bash
"${probe[@]}" --mode generate --pairs 4 --precision bf16 --scale native \
  --out "$out/replay4" 2>&1 | tee "$out/replay4.log"
~~~

### Reading results

For CPU execution on a machine with the retained weights and datasets, substitute `--device cpu` in the `probe` array. Use `--bf16-forward-only` to omit expensive BF16 backpropagation while retaining FP32 gradients. Keep each `--out` path new. Read `complete.json` before treating a directory as complete. `manifest.json` records paths, hashes, IDs, input checks and precision. Each network has its own JSONL with per-clip values, perturbation and precision differences and, where applicable, replay drift. `comparison.csv` contains one aggregate row per condition.

Positive error `*_minus_matched` favors the real pairing. A positive error `*_minus_train` is a validation disadvantage on the same target audio. `output_change_vs_matched` and `output_change_vs_fp32` are mean per-clip RMS waveform differences. Large output changes without a positive paired advantage indicate sensitivity without demonstrated utility. Use separate rows for each time. Avoid pooling the 0.99 stress point or comparing sampled training losses across time laws.

| Observation under matched controls | Interpretation and minimum action |
|---|---|
| The release shows no early-time EEG effect either | Check checkpoint provenance, transforms, stimulus pairing, noise and precision before attributing the result to optimization. |
| Pilot branches are near the zero-predictor loss and insensitive to EEG even on training examples | Poor conditional fitting is plausible. Confirm on 32 pairs before considering any additional training. |
| Stable low-time advantage on training examples but little on validation | Investigate transfer across subjects. Check per-clip consistency and shared-stimulus alignment. |
| Good high-time denoising persists with zero EEG and early-time matched advantage is absent | The audio state may explain the gain. Inspect the native generation replay. |
| FP32 or raw weights preserve an effect that disappears under BF16 or EMA1 | Isolate the affected precision or smoothing path. Keep EMA1 promotion unchanged. |

These are diagnostic interpretations. They do not create new promotion thresholds. No subject-6 tuning, optimizer steps or matched-protocol acceptance decision is part of the procedure.
