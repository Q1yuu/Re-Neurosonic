# V7 checkpoint retention and proposed cleanup

**Closed · 2026-12-30.** The operator reports 153 GiB of persistent storage in use after removing only the overfit_01 checkpoints at steps 10, 20 and 30 and V1 epoch_0390. All other checkpoints and experiment records were retained. No additional cleanup is requested or needed for this pilot.

The original 177 GiB estimate and the local review below predate that cleanup. The local inventory found **0 bytes of confirmed duplicate savings**. The remaining proposal is historical and authorizes no action.

## Retain for replay and provenance

Keep all source and Git history, configs, original commands, logs, histories, metric files, reports, selection records, audio, predictions, sample indices, preprocessing statistics, dataset revisions, reference exports and provenance. A stored score suffices to recheck a comparison. Generating the output again also requires the exact evaluated state, inputs, code, numerical environment and sampling procedure.

| Scope | Protected files or evidence | Reason |
|---|---|---|
| All versions | Every checkpoint actually used by an evaluation, including override paths in logs, plus selected, best, final, latest and sole recovery files | Reproduce the reported comparisons and retain recovery capability. Preserve a complete run if the mapping is ambiguous. |
| V1–V3 | Evaluation-specific paths, `best.pt`, `best_generation.pt`, `final_model.pt` and `latest.pt` where present | The V2 pilot saves and reuses the generation best. `Scripts/run_v3.py:219` defaults to that name but allows an override. A default alone cannot identify an evaluated file. |
| V4 | `outputs/cinebrain_v4/checkpoints/best_generation.pt`, epoch 5, and `latest.pt` | `Results/independent_reproduction/v4_summary.json` identifies the selected weights. `Scripts/finish_v4.py:46` also checks the recovery file. |
| V5 | `outputs/cinebrain_v5/checkpoints/best_generation.pt`, epoch 1, and `latest.pt` | `Results/independent_reproduction/v5_summary.json` identifies the selected weights. Both snapshots are inputs to the validation comparison in `Scripts/finish_v5.py:76`. |
| V6 | `outputs/cinebrain_v6/checkpoints/best.pt` if present, plus any recorded alternatives and recovery file | `Scripts/run_v6.py:77` selects this file for EMA evaluation. Presence on RunPod is unverified. |
| V7 controlled runs | `outputs/cinebrain_v7/overfit_02/fresh/step_0100.pt` and `step_0200.pt` if present, plus all other recorded evaluation steps across runs | Preserve the raw states used to regenerate the two reported comparisons. Keep the full last state for recovery. Earlier gate arithmetic uses `config.json` and `report.json`, including step 0. Keep all `generation_*.json`, `updates.jsonl` and parent `decision.json` too. |
| New V7 pilot | Each temporary `step_0675.pt` while final replay is wanted, plus every persistent record | Retains raw and configured EMA for final inference. A temporary copy expires with the container. Metrics at 225 and 450 remain available for selection and inspection, but the pilot cannot reload those intermediate states or resume from the compact export. |

## Read-only RunPod inventory

Run in Bash with the updated checkout, preferably while no process is writing checkpoints. This command writes a new proposal outside the scanned trees. It never loads model objects. Hashing reads files in chunks when sizes coincide and can be I/O intensive. Omit `--hash-duplicates` for an initial size-only listing.

~~~bash
set -euo pipefail
cd /workspace/Re-Neurosonic
inventory_dir=$(mktemp -d /workspace/v7-retention-XXXXXXXX)
git rev-parse HEAD > "$inventory_dir/revision.txt"
df -h /workspace /tmp
python -B -m Scripts.v7_checkpoint_inventory --hash-duplicates > "$inventory_dir/manifest.json"
python - "$inventory_dir/manifest.json" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    report = json.load(stream)
print(sys.argv[1])
print({k: v for k, v in report.items() if k != "files"})
for r in report["files"]:
    if r["status"] != "KEEP" or "identical_to" in r:
        print(r["status"], r["bytes"], r["path"], r.get("identical_to", ""), r["reason"])
PY
~~~

The scan covers regular `.pt`, `.pth`, `.ckpt` and `.safetensors` files under `checkpoints/`, `outputs/` and `Results/`. Paths outside these trees, symlinks, external manifests, free-text notes and logs require manual review. JSON and JSONL path references, V7 generation steps, report histories and recorded `checkpoint_epoch` values protect files. Epoch matching across runs intentionally overprotects some snapshots. Unreadable JSON or JSONL blocks all proposals. Review the inventory alongside the original experiment records before considering any change.

| Classification | Decision pending owner review | Estimated reclaimable amount |
|---|---|---|
| `KEEP` | Retain referenced, selected, recovery, unclassified, and otherwise protected files. Keep referenced aliases even if bytes match. | 0 |
| `REVIEW_DUPLICATE` | Same size and SHA-256 as the named retained file, unreferenced numbered copy with one hard link. Recheck every path dependency first. | `duplicate_logical_bytes`, about 5.9 GiB per full V7 copy if present |
| `REVIEW_INTERMEDIATE` | No evaluation link found in the scanned records. Require proof that the state was never needed for replay, selection, restart or provenance. Different serialized bytes alone cannot establish different model weights. | `unproven_intermediate_bytes` is an upper bound for single-link files, excluded from confirmed savings |

Logical file sizes can overstate physical savings on shared, deduplicated or snapshot-backed storage. Do not add hypothetical conversions to duplicate savings. If later approved, a raw-only inference archive for an older raw-evaluated V7 step could omit optimizer moments and unused EMAs. For example, 5.9 GiB minus about 1.17 GiB of raw FP32 weights would save approximately **4.73 GiB** per eligible file. This would lose restart state and EMA replay. Require separately verified tensor equality, evaluation replay, retained provenance and explicit owner approval before replacing anything. No conversion is implemented here.

## Measured local proposal

The local scan with hashing covered 20 files, including four prediction or audio tensors. There were zero parse warnings, zero byte-identical checkpoint copies and five review-only debug snapshots. All others are protected. The following list is specific to the local checkout and makes no claim about remote storage.

| `REVIEW_INTERMEDIATE` path | Logical bytes |
|---|---:|
| `checkpoints/cinebrain_debug/epoch_0005.pt` | 7,192,648 |
| `checkpoints/debug/epoch_0001.pt` | 3,181,320 |
| `checkpoints/debug/epoch_0002.pt` | 3,181,384 |
| `checkpoints/optimization_debug/epoch_0002.pt` | 3,181,512 |
| `outputs/cinebrain_debug/checkpoints/epoch_0002.pt` | 7,192,520 |
| **Unverified ceiling** | **23,929,384 (22.82 MiB)** |

The [pilot storage policy](V7_PILOT_PROTOCOL.md) avoids about **53.1 GiB of future persistent checkpoint writes** relative to nine 5.9 GiB snapshots. This is avoided growth. No storage was reclaimed.
