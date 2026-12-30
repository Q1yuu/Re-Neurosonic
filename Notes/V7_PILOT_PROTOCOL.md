# V7 pilot after Controlled Overfit 02

**The supplied experiment passed the original overfit gate.** Local CPU verification used the actual `config.json` and `report.json` from `v7_overfit02_records.tar.gz`. The pilot has not run. Its RunPod preflight must still confirm the on-pod files, data and available storage.

| Update | Matched LSD | Shuffled LSD | Matched SC | Shuffled SC | Matched RMS recovery |
|---:|---:|---:|---:|---:|---:|
| 0 | 128.127926 | 128.127926 | 1.000000 | 1.000000 | 0.00% |
| 100 | 13.746655 | 13.845808 | 0.916329 | 0.950331 | 61.32% |
| 200 | 13.890901 | 14.034602 | 0.950336 | 1.021501 | 75.68% |

The archive SHA-256 is `b1eddf408a68944cb2d32feb0d67e02bfa40175a415967fb228836f9faa588a7`. [The retained evidence](../Results/cinebrain_v7/overfit_02/) includes byte-identical copies of the two gate inputs and the SHA-256 values of all six files in `fresh/`.

- The launch and saved configurations agree. Only the overfit budget and cadence differ from the tracked template. All 200 logged optimizer updates are sequential and finite. The maximum absolute difference from the computed learning-rate schedule was 1.36 × 10⁻²⁰.
- The pinned index and seed 42 reproduce the four subject-1 pairs in order, with IDs 4542, 1127, 2166 and 3151. The recorded shuffle rotates them one place.
- The evaluations at 0, 100 and 200 agree with the corresponding generation files and their per-clip means. The console log confirms separation. This verifies the recorded calculations without regenerating audio from the original weights.

## Space before execution

| Location | Required free space for this pilot | Retention |
|---|---:|---|
| Persistent `/workspace` | **64 MiB** allowance for the three candidates' histories, configs, reports and logs | No pilot weight files on this volume. The operator reports 153 GiB used after cleanup. |
| Separate temporary `/tmp` | **7.039 GiB** minimum for three files including serialization margins. Allow **8 GiB** free. | One inference-only `step_0675.pt` per candidate under `/tmp/neurosonic-v7-pilot/pilot_01/{cli,unit,uniform}/` |
| Previous pilot policy | 9 full files × approximately 5.9 GiB = **53.1 GiB** | Future persistent growth avoided, with no cleanup of earlier runs |

Each export holds 312,800,832 FP32 parameters twice, raw and configured EMA, or 2,502,406,656 tensor bytes. Three payloads total about 6.99 GiB. Preflight adds 16 MiB per file and checks 7,557,551,616 free bytes on a writable, separate filesystem. It checks space again before each export. These are planning allowances, not reservations. Verify pod quotas and mounts. Container files can disappear on stop or restart. A pod volume is also lost on termination. See [RunPod storage types](https://docs.runpod.io/pods/storage/types). Copy and verify any needed final weights on durable storage before stopping the pod. Copying all three adds approximately 7 GiB there.

Default execution stops if temporary space is insufficient, if the two paths share a filesystem, or if a run destination is occupied. The lower-level Python CLI supports `--checkpoint-root` for another temporary mount and an explicit `--allow-metrics-only` fallback. The RunPod launcher below requests all three final exports. No additional cleanup is planned.

## Exact RunPod commands

If transferring via Git, first publish both local pilot commits from the development checkout.

~~~bash
git push origin feature/neurosonic-reference-aligned-v7
~~~

On RunPod, activate the same environment used for `overfit_02`. Update the existing branch and run preflight only. If Git reports a conflict, preserve the pod-specific files and stop before launching.

~~~bash
set -euo pipefail
cd /workspace/Re-Neurosonic
test "$(git branch --show-current)" = feature/neurosonic-reference-aligned-v7
git pull --ff-only origin feature/neurosonic-reference-aligned-v7
git rev-parse HEAD
bash Scripts/runpod_pilot_v7.sh
~~~

Check that all six hashes pass, `overfit.verified` and `ready` are true, `missing` is empty, `checkpoint_count` is 3 and the launcher prints `Preflight passed`. The following separate command repeats those checks and requests the bounded pilot.

~~~bash
cd /workspace/Re-Neurosonic
bash Scripts/runpod_pilot_v7.sh --execute
~~~

The [launcher](../Scripts/runpod_pilot_v7.sh) checks `outputs/cinebrain_v7/overfit_02/fresh/` against the attached records on each invocation. It calls `Scripts.pilot_v7` with `--name pilot_01 --device cuda --overfit-report outputs/cinebrain_v7/overfit_02/fresh/report.json --checkpoint-root /tmp/neurosonic-v7-pilot`. It only appends `--execute` for the explicit launch. The run creates a new `outputs/cinebrain_v7/pilot_01_logs.XXXXXXXX/` directory for revision, worktree status, command, preflight and console output. Preflight checks available data and storage. Execution also checks CUDA and BF16 support. Neither guarantees GPU memory capacity. An incomplete attempt cannot overwrite an existing run.

## Verification and unchanged selection

- The tracked `Configs/cinebrain_v7.json` preserves the original 40-update template. With `--overfit-report` and no explicit `--config` the CLI imports only the recorded `overfit` plan from the sibling `config.json`. `approved_overfit` compares the entire resulting configuration against the saved file. An explicit config must match in full. The pilot requires a fresh raw 200-update run, matching seed, distinct subject-1 pairs, completed schedule, recorded separation and recomputed strict separation. Both matched mean LSD and SC must beat initialization and same-step shuffled scores at the last two evaluations. Rounded SC and the parent decision alone cannot satisfy this condition.
- Each candidate starts fresh with seed 42. Subjects 1–4 supply training data. Exactly 32 ordered subject-5 triplets come from the pinned index and seeded permutation. Subject 6 is excluded. `cli` retains noise scale 0.3 and the lognormal time law. `unit` changes only scale to 1. `uniform` changes only time sampling to uniform on [0, 0.98). See [parameter sources](V7_PARAMETER_REGISTRY.md). All other candidate settings remain unchanged.
- Each candidate runs 675 updates, batch 32, microbatch 4. Evaluate **both** configured `model_ema1` (0.9999) and raw `model` at 0, 225, 450 and 675. Each evaluation reuses EEG, target audio and identical initial draws for both branches. Shuffling rotates EEG one place while keeping target and noise fixed. The same unit draws across candidates retain the intended candidate-specific scaling. Dual evaluation roughly doubles generation work relative to the old EMA-only schedule.
- **Promotion uses only the configured EMA.** At 450 and 675 require strict separation and strictly lower matched means on both LSD and SC than each other candidate. A tie, disagreement or missing qualifying candidate gives no winner. Raw rankings have no vote. The configured EMA retains about 93.5% of its initial coefficient at update 675. Weak EMA separation can be inconclusive.
- Under `outputs/cinebrain_v7/pilot_01/` keep `preflight.json` with input hashes, validation IDs and storage, `decision.json` with `accepted=null` and `raw_rankings.json` with separate ascending matched LSD, SC and MAE ranks at each step. Equal errors share a rank. Each candidate keeps `config.json`, `updates.jsonl`, `generation_NNNN.json` (EMA), `generation_raw_NNNN.json` and `report.json` containing `history` (EMA), `raw_history`, pair IDs and final export metadata. Matched and shuffled measurements include per-clip and mean LSD, SC, MAE, generated and target RMS, RMS ratio and peak. `mean.rms_ratio` averages generated RMS divided by target RMS per clip. A silent target gets null and is excluded from that mean. `mean.rms_recovery` divides the mean generated RMS by the mean target RMS, returning null for a zero denominator. Multiply either by 100 for percentages. At update 200 the two matched values are 74.76% and 75.68% respectively. Both are diagnostic.
- Only the final compact export is written for each candidate. It excludes the optimizer, unused EMA, scheduler and RNG states. The intermediate metrics suffice to recompute the decision. Regenerating the 225 or 450 waveforms would require replaying training. A partial cohort produces no decision.
- Formal acceptance remains **symmetric ±5% relative error under the matched paper evaluation protocol**. Neither an overfit pass nor a pilot winner establishes reproduction.

## Files and local verification

| Changed files | Purpose |
|---|---|
| `Scripts/runpod_pilot_v7.sh`, `Results/cinebrain_v7/overfit_02/` | Verify the live pod files against the archive, preserve command and log provenance |
| `Scripts/run_v7.py` | Saved-plan verification, report hashes, storage and validation preflight, separate diagnostic rankings |
| `Src/v7_training.py`, `Src/v7_evaluation.py` | Paired evaluation, RMS ratios, final-only pilot saving and compatible inference loading |
| `Src/v7_pilot.py` | Disk checks, compact export and raw rankings |
| `Scripts/v7_checkpoint_inventory.py` | Read-only retention proposal and optional SHA-256 comparisons |
| `Tests/test_v7_pilot.py` | Genuine gate inputs, RMS aggregation, storage, inventory, branch isolation and CPU reload tests |
| `Notes/V7_PILOT_PROTOCOL.md`, `Notes/V7_CHECKPOINT_CLEANUP_MANIFEST.md` | Execution instructions, storage estimates and retention evidence |

**CPU regression result on 2026-12-30 — 73 passed, 0 failures, 0 errors, 0 skipped in 165.368 seconds.** The run covered 33 legacy and V6 tests, 23 original V7 tests, 10 pilot tests and seven reference checks. The 10 pilot tests also passed independently. Ruff and Bash syntax checks passed.

For the same coverage, set `NEUROSONIC_REF` and `NEUROSONIC_CINE` to the pinned local reference checkout and checkpoint as in [the parity record](V7_PARITY_RESULTS.md), then run the CPU suite.

~~~bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  python -B -m unittest discover -s Tests -p 'test_*.py' -v
~~~

A reduced synthetic CPU run exercised two updates, matching EEG, audio and unit noise across both branches, final-only export and reloading both sets of weights. The launcher accepted all six checksums from the original archive and rejected an altered report in a separate test copy. Local preflight confirmed 32 distinct subject-5 IDs and correctly blocked local execution because EEG archives 2–5 are missing and temporary storage shares the persistent filesystem. No paid GPU job or training on real data was performed for this verification.
