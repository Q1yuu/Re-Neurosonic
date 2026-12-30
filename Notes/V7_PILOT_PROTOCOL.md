# V7 pilot after Controlled Overfit 02

**Prepared locally · 2026-12-30.** No pilot or paid GPU job has run in this preparation. The operator reports that `overfit_02` passed after 200 optimizer updates with `overfit_separation=true` and 75.68% RMS recovery at update 200. The original files reside on RunPod. Local CPU tests verify the gate on fixtures only. Verify those files on the pod before starting any updates.

| Operator-reported update | Matched SC | Shuffled SC |
|---:|---:|---:|
| 100 | 0.916329 | 0.950331 |
| 200 | 0.950336 | 1.021501 |

## Space before execution

| Location | Required free space for this pilot | Retention |
|---|---:|---|
| Persistent `/workspace` | **64 MiB** allowance for the three candidates' histories, configs, reports and logs | No pilot weight files on this volume. Existing usage of approximately 177 GiB is operator-reported. |
| Separate temporary `/tmp` | **7.039 GiB** minimum for three files including serialization margins. Allow **8 GiB** free. | One inference-only `step_0675.pt` per candidate under `/tmp/neurosonic-v7-pilot/pilot_01/{cli,unit,uniform}/` |
| Previous pilot policy | 9 full files × approximately 5.9 GiB = **53.1 GiB** | Future persistent growth avoided, with no cleanup of earlier runs |

Each export holds 312,800,832 FP32 parameters twice, raw and configured EMA, or 2,502,406,656 tensor bytes. Three payloads total about 6.99 GiB. Preflight adds 16 MiB per file and checks 7,557,551,616 free bytes on a writable, separate filesystem. It checks space again before each export. These are planning allowances, not reservations. Verify pod quotas and mounts. Container files can disappear on stop or restart. A pod volume is also lost on termination. See [RunPod storage types](https://docs.runpod.io/pods/storage/types). Copy and verify any needed final weights on durable storage before stopping the pod. Copying all three adds approximately 7 GiB there.

If temporary space is insufficient or shares the log filesystem, default execution stops. Choose a separate temporary mount via `--checkpoint-root`. An explicit `--allow-metrics-only` permits a run with no exports when temporary storage is unavailable. Use the same flags for preflight and execution. No fallback writes checkpoints into the persistent log directory. An occupied destination blocks reuse. See the [read-only inventory and proposed cleanup manifest](V7_CHECKPOINT_CLEANUP_MANIFEST.md) before considering any removal.

## Exact RunPod commands

Use the updated `feature/neurosonic-reference-aligned-v7` checkout and the existing training environment. If using Git for transfer, publish the local commit from the development machine with `git push origin feature/neurosonic-reference-aligned-v7`. Run the blocks below in the **same Bash session on RunPod**. The first block only updates the checkout by fast-forward. Skip it if the prepared revision is already installed. Preserve any pod-specific files or changes if Git reports a conflict.

~~~bash
set -euo pipefail
cd /workspace/Re-Neurosonic
test "$(git branch --show-current)" = feature/neurosonic-reference-aligned-v7
git pull --ff-only origin feature/neurosonic-reference-aligned-v7
~~~

### 1. Validate the actual report and available storage without training

~~~bash
set -euo pipefail
cd /workspace/Re-Neurosonic
report=/workspace/Re-Neurosonic/outputs/cinebrain_v7/overfit_02/fresh/report.json
config=/workspace/Re-Neurosonic/outputs/cinebrain_v7/overfit_02/fresh/config.json
test -s "$report" && test -s "$config"
df -h /workspace /tmp
records=$(mktemp -d /workspace/v7-pilot-01-XXXXXXXX)
echo "$records"
git rev-parse HEAD | tee "$records/revision.txt"
git status --short > "$records/worktree.txt"
sha256sum "$config" "$report" > "$records/overfit_02.sha256"
pilot=(python -B -u -m Scripts.pilot_v7 --name pilot_01 --device cuda
       --overfit-report "$report" --checkpoint-root /tmp/neurosonic-v7-pilot)
"${pilot[@]}" | tee "$records/preflight.json"
python - "$records/preflight.json" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    p = json.load(stream)
gate = p["overfit"]
if not p["ready"] or not gate or not gate["verified"] or gate["updates"] != 200:
    raise SystemExit("Stop and resolve preflight issues")
ids = p["validation_ids"]
if len(ids) != 32 or {row[0] for row in ids} != {5}:
    raise SystemExit("Unexpected validation cohort")
observed = [(r["step"], round(r["matched_sc"], 6), round(r["shuffled_sc"], 6))
            for r in gate["final_checks"]]
if observed != [(100, 0.916329, 0.950331), (200, 0.950336, 1.021501)]:
    raise SystemExit("Check the source report against the supplied overfit_02 record")
print("Verified overfit_02 and pilot inputs", p["storage"]["checkpoint_policy"])
PY
~~~

Review the printed values and storage policy. The six-decimal comparison identifies the supplied experiment. The program independently verifies the full-precision gate. A missing or inconsistent report must be resolved at its source. Do not edit the report, loosen the gate or rerun the 40-update template as a substitute.

### 2. Only after the checks pass, start the bounded pilot

~~~bash
test "$(git rev-parse HEAD)" = "$(cat "$records/revision.txt")"
sha256sum --check "$records/overfit_02.sha256"
test ! -e "$records/console.log"
"${pilot[@]}" --execute 2>&1 | tee "$records/console.log"
cat outputs/cinebrain_v7/pilot_01/decision.json
cat outputs/cinebrain_v7/pilot_01/raw_rankings.json
~~~

Execution repeats the report, data and storage checks before training, then checks CUDA and BF16 availability. Preflight alone makes no GPU-memory guarantee. An existing run or temporary destination requires a new name. There is no automatic resume, cleanup, promotion to full training or test evaluation.

## Verification and unchanged selection

- The tracked `Configs/cinebrain_v7.json` preserves the original 40-update template. With `--overfit-report` and no explicit `--config` the CLI imports only the recorded `overfit` plan from the sibling `config.json`. `approved_overfit` compares the entire resulting configuration against the saved file. An explicit config must match in full. The pilot requires a fresh raw 200-update run, matching seed, distinct subject-1 pairs, completed schedule, recorded separation and recomputed strict separation. Both matched mean LSD and SC must beat initialization and same-step shuffled scores at the last two evaluations. Rounded SC and the parent decision alone cannot satisfy this condition.
- Each candidate starts fresh with seed 42. Subjects 1–4 supply training data. Exactly 32 ordered subject-5 triplets come from the pinned index and seeded permutation. Subject 6 is excluded. `cli` retains noise scale 0.3 and the lognormal time law. `unit` changes only scale to 1. `uniform` changes only time sampling to uniform on [0, 0.98). See [parameter sources](V7_PARAMETER_REGISTRY.md). All other candidate settings remain unchanged.
- Each candidate runs 675 updates, batch 32, microbatch 4. Evaluate **both** configured `model_ema1` (0.9999) and raw `model` at 0, 225, 450 and 675. Each evaluation reuses EEG, target audio and identical initial draws for both branches. Shuffling rotates EEG one place while keeping target and noise fixed. The same unit draws across candidates retain the intended candidate-specific scaling. Dual evaluation roughly doubles generation work relative to the old EMA-only schedule.
- **Promotion uses only the configured EMA.** At 450 and 675 require strict separation and strictly lower matched means on both LSD and SC than each other candidate. A tie, disagreement or missing qualifying candidate gives no winner. Raw rankings have no vote. The configured EMA retains about 93.5% of its initial coefficient at update 675. Weak EMA separation can be inconclusive.
- Under `outputs/cinebrain_v7/pilot_01/` keep `preflight.json` with input hashes, validation IDs and storage, `decision.json` with `accepted=null` and `raw_rankings.json` with separate ascending matched LSD, SC and MAE ranks at each step. Equal errors share a rank. Each candidate keeps `config.json`, `updates.jsonl`, `generation_NNNN.json` (EMA), `generation_raw_NNNN.json` and `report.json` containing `history` (EMA), `raw_history`, pair IDs and final export metadata. Matched and shuffled measurements include per-clip and mean LSD, SC, MAE, generated and target RMS, RMS ratio and peak. Ratio is generated RMS divided by target RMS per clip. Silent targets get null and are excluded from its mean.
- Only the final compact export is written for each candidate. It excludes the optimizer, unused EMA, scheduler and RNG states. The intermediate metrics suffice to recompute the decision. Regenerating the 225 or 450 waveforms would require replaying training. A partial cohort produces no decision.
- Formal acceptance remains **symmetric ±5% relative error under the matched paper evaluation protocol**. Neither an overfit pass nor a pilot winner establishes reproduction.

## Files and local verification

| Changed files | Purpose |
|---|---|
| `Scripts/run_v7.py` | Saved-plan verification, report hashes, storage and validation preflight, separate diagnostic rankings |
| `Src/v7_training.py`, `Src/v7_evaluation.py` | Paired evaluation, RMS ratios, final-only pilot saving and compatible inference loading |
| `Src/v7_pilot.py` | Disk checks, compact export and raw rankings |
| `Scripts/v7_checkpoint_inventory.py` | Read-only retention proposal and optional SHA-256 comparisons |
| `Tests/test_v7_pilot.py` | Gate, storage, inventory, branch isolation and CPU reload regression tests |
| `Notes/V7_PILOT_PROTOCOL.md`, `Notes/V7_CHECKPOINT_CLEANUP_MANIFEST.md` | Execution instructions, storage estimates and retention evidence |

CPU regression command with the existing local reference checkout and checkpoint environment variables `NEUROSONIC_REF` and `NEUROSONIC_CINE` set as in [the parity record](V7_PARITY_RESULTS.md) follows.

~~~bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  python -B -m unittest discover -s Tests -p 'test_*.py' -v
~~~

**70 passed, 0 failures, 0 errors, 0 skipped.** This includes 33 legacy and V6 tests, 23 existing V7 tests, seven reference checks and seven new pilot tests. The first run had one error rejecting a wrong-stage report before its sibling config was available. Correcting validation order fixed it. The reduced CPU pilot test used two updates, identical tensors and both reloaded weight branches. The real local preview found the 32 validation IDs but lacked EEG archives 2–5, a separate temporary filesystem and the genuine pod report. No inference about pilot performance follows from these tests.
