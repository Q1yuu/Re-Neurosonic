# Historical V8 execution and handoff

**Current V7 instructions are in [V7_FORMAL.md](V7_FORMAL.md).** The configuration block below records the earlier V8 release. Use the shared Controller with the published pin for each route.

**No run is launched by preflight.** This checkout can supervise the frozen [V8 configuration](../Configs/cinebrain_final.json) from `7d2e1b0`. It preserves V7 separately. The [action report](FINAL_REPRODUCTION_CHANGE_LOG.md) gives the scientific and operational limits. The six-metric, inclusive symmetric ±5% rule still requires independently matched paper scoring.

## 1. Confirm the route

**V7 formal training is blocked.** No final configuration or training command is present. The only recovered configuration explicitly describes bounded experiments. `bash Scripts/runpod_final.sh v7` returns 2. Do not run a new pilot, promote an arm, borrow V8 settings or initialize from the public export. Supply the actual approved freeze, training budget, selection rule and evaluation binding to unlock a separate formal route. These are independent V7 CPU verification commands on the development machine.

~~~bash
cd /Users/chenqiyu/Desktop/Research/Re-Neurosonic
export PATH="/opt/anaconda3/envs/neurosonic/bin:$PATH"
export NEUROSONIC_PILOT_RECORDS="$HOME/Downloads/v7_pilot01_records.tar.gz"
export NEUROSONIC_REF=/private/tmp/neurosonic-stage02.lFlipJ/ref
export NEUROSONIC_CINE=/private/tmp/neurosonic-stage02.lFlipJ/checkpoint-last.pth
CUDA_VISIBLE_DEVICES="" python -B -m unittest Tests.test_v7_reference Tests.test_v7_diagnostics -v
CUDA_VISIBLE_DEVICES="" python -B -m Scripts.analyze_v7_pilot --records "$NEUROSONIC_PILOT_RECORDS" --out "outputs/cinebrain_v7/replay_$(date +%s)"
~~~

The temporary reference paths are local to this verification. Use [pinned provenance](REFERENCE_PROVENANCE.md) if they expire. No paid V7 command is authorized by this guide.

## 2. Prepare V8 on an existing Pod

On the controller, use Python 3.11+, SSH and rsync. Publish the local commit only when ready to share it with the project remote. Define `HOST` as the configured direct SSH alias with noninteractive access, `POD` as its exact provider ID, and `RUN` as a new simple name. Keep the same variables in this shell throughout. The read-only RunPod key belongs in the external controller's secret environment as `RUNPOD_API_KEY`. Never paste it into the permit, command line, logs or Pod. The commands use the [RunPod v2 Get a Pod endpoint](https://docs.runpod.io/api-reference-v2/pods/get-a-pod) only.

~~~bash
set -euo pipefail
cd /Users/chenqiyu/Desktop/Research/Re-Neurosonic
git push -u origin feature/neurosonic-final-reproduction-v8
read -r -p "Existing Pod SSH alias: " HOST
read -r -p "Existing Pod ID: " POD
RUN=formal_01
CONTROL="$HOME/NeuroSonic-handoff"
mkdir -p "$CONTROL"
python3 -B -m Scripts.final_control provider "$POD"
~~~

On the Pod use the existing training environment, Python 3.11+, CUDA BF16 PyTorch with `torch.nn.utils.get_total_norm`, matching TorchAudio, `requirements-eval.txt` (includes training dependencies), rsync and nvidia-smi. Use one persistent mounted `/workspace` for the checkout, archives and outputs. Verify the mount in the provider console too. A mount check alone cannot attest to durability. Preserve conflicting local changes if Git refuses to fast-forward.

~~~bash
set -euo pipefail
cd /workspace/Re-Neurosonic
git fetch origin feature/neurosonic-final-reproduction-v8
git switch feature/neurosonic-final-reproduction-v8
git pull --ff-only origin feature/neurosonic-final-reproduction-v8
git rev-parse HEAD
git status --short
df -h /workspace
command -v rsync
test -n "${RUNPOD_POD_ID:-}"
CUDA_VISIBLE_DEVICES="" python -B -m Scripts.evaluate_final --check-backends
bash Scripts/runpod_final.sh preflight formal_01
~~~

If caches are missing, the separate, explicit `CUDA_VISIBLE_DEVICES="" python -B -m Scripts.evaluate_final --prepare-backends` command permits library downloads. Then recheck. Preflight performs no training or result writes. It checks CUDA, storage, imports, WAV and ONNX support, scorer weight hashes, architecture, paired index, audio and **all six EEG archives**. The supervisor repeats checks before execution. Require `ready=true` and matching local and remote Git revisions. Missing subjects, backend failures or wrong hashes block execution. Preflight cannot establish peak VRAM.

### Persistent inventory

Run from the controller. This reads the already mounted volume without staging a second copy on it. Duplicate candidates are matched by SHA-256. Large equal-sized archives may take time. No removal action is implemented. Do not run while the volume is changing. Inspect warnings, cache paths, symlinks and the provider's allocated quota separately. Hidden credential directories, Git objects and links are excluded. Include any out-of-tree official release path via another `--include` if applicable.

~~~bash
ssh "$HOST" 'cd /workspace/Re-Neurosonic && python -B -m Scripts.v7_checkpoint_inventory --volume --root /workspace --include "${TORCH_HOME:-$HOME/.cache/torch}/hub" --include "$HOME/.torchmetrics/DNSMOS" --hash-duplicates' > "$CONTROL/inventory-$(date +%s).json"
~~~

The full snapshot contains raw and two EMA branches and two AdamW moments. One copy uses approximately 5.83 GiB plus metadata. Replacement briefly holds two. Normalized predictions take 1,382,400,000 bytes (1.287 GiB). The persistent export indexes files in place. Allow **15 GiB free for fresh execution**, 9 GiB for resume and 4 GiB for evaluation recovery, plus absent archives or caches. Additional attempts can leave partial files. Measure again before each launch. No V7 quota is inferred from pilot checkpoints.

## 3. Explicitly authorize one invocation

Only after a successful preflight, confirm the existing Pod's rate and manually configured provider stop time. The controller requires an unlocked RUNNING Pod, a future `stopAt`, and a positive finite per-invocation compute cap. The full remaining scheduled compute window must fit the cap at `cost` USD/hour. This fallback bounds exposure even if the supervisor fails. It operates independently of export and may interrupt a run, so leave ample headroom for export and retrieval. Storage, network, prior idle time and rate changes are excluded. The supervisor never schedules, starts, stops or terminates a Pod.

On the external controller, set the action once and issue the explicit permit. The permit is a trusted local approval record tied to the Pod, run, revision, mode and time window. Protect it like any operator instruction. It is not cryptographically authenticated. Recheck the provider if the rate or schedule changes. Use a fresh permit and budget approval for each invocation.

~~~bash
MODE=train
read -r -p "Approved compute cap in USD for this invocation: " CAP
PERMIT="$CONTROL/$RUN-$MODE-$(date +%s).json"
python3 -B -m Scripts.final_control permit "$POD" "$MODE" "$RUN" --approve-usd "$CAP" --out "$PERMIT"
REMOTE_PERMIT="/workspace/$(basename "$PERMIT")"
scp "$PERMIT" "$HOST:$REMOTE_PERMIT"
printf 'On the Pod run: bash Scripts/runpod_final.sh %s %s %s\n' "$MODE" "$RUN" "$REMOTE_PERMIT"
~~~

Run the printed command **once** from `/workspace/Re-Neurosonic` in a persistent terminal with the Pod environment active. Alternatively, from that same controller shell, if the remote noninteractive login already resolves the correct Python and Pod ID, this equivalent command uses tmux on the Pod.

~~~bash
ssh "$HOST" "cd /workspace/Re-Neurosonic && tmux new-session -d -s '$RUN-$MODE' 'bash Scripts/runpod_final.sh $MODE $RUN $REMOTE_PERMIT'"
~~~

Only the explicit `train` invocation starts fresh. The worker trains 400 epochs, validates corrupted-input EMA1 velocity L1 on all of subject 5 every 40 epochs, and evaluates epoch 400 EMA1 once on subject 6. The validation RMS ratio measures the predicted clean state given a corrupted target. It does not establish free-generation quality. Measured generation RMS, MAE, zero counts and the six quality metrics come from the separate final evaluation. Output warnings below 1% RMS recovery or at zero EEG gradient are advisory, including at initialization. They never select checkpoints or stop training.

## 4. Monitor, retrieve and verify

On the Pod, after startup, inspect the run.

~~~bash
cd /workspace/Re-Neurosonic
dir=outputs/cinebrain_final/formal_01
cat "$dir/status.json"
tail -n 2 "$dir"/telemetry-*.jsonl "$dir"/updates-*.jsonl
find "$dir" -maxdepth 1 -name 'alerts-*.jsonl' -exec tail -n 4 {} \;
tail -n 6 "$dir"/console-*.log
~~~

Status is refreshed about every 30 seconds. Training reports examples/second and optimizer updates/second. Evaluation reports clips/second. ETA and remaining compute cost are phase-specific, based on live observations since the phase's first sample. Monitor disk and GPU counters, last update age and budget separately. At the budget deadline the supervisor can interrupt only its own worker, with a 60-second margin before scheduled provider stop. Nonfinite values, OOM, generic process failures or incomplete exports produce no readiness signal. Abrupt host loss may leave stale status.

On the controller, after the first status record for this permit, the following command polls, prints telemetry and warnings, then downloads manifest-listed files through rsync, checks hashes on the independent copy and writes one idempotent `READY_TO_STOP` record to the local controller inbox. Omit `--wait` to retrieve an existing completed run immediately. It never sends an instruction to the provider. The external stop controller or operator must consume this event separately. An interrupted transfer is retryable. Existing destination files are preserved. Use a fresh destination if a file is damaged.

~~~bash
python3 -B -m Scripts.final_control collect "$HOST" "$PERMIT" "$CONTROL/results" --inbox "$CONTROL/inbox" --wait
COPY="$CONTROL/results/$RUN"
python3 -B -m Scripts.final_control verify "$COPY"
RUN_ID=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_id"])' "$COPY/completion.json")
EVAL=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["evaluation"])' "$COPY/completion.json")
cat "$COPY/evaluation/$EVAL/acceptance.json"
~~~

After a separately managed stop, query the actual provider state from the external controller. Exit 0 requires the matching Pod's status to be `EXITED`. Running, errors, missing credentials, a deleted Pod or an unavailable API cannot confirm shutdown.

~~~bash
python3 -B -m Scripts.final_control confirm "$CONTROL/inbox/$RUN_ID.json"
~~~

The independent copy includes the final resumable checkpoint, immutable session logs, approvals, revision, runtime, preflight, diagnostics, ordered raw scores, inference timings, PSD, backend identities and `generated.f32`. Read the latter as little-endian float32 reshaped to (5400, 64000) at 16 kHz, in report order. The current acceptance file must report **BLOCKED** because historical protocol parity is unresolved. This does not invalidate a complete export.

## 5. Recovery only

For interrupted training run `bash Scripts/runpod_final.sh preflight-resume formal_01` on the Pod. For epoch 400 reached but scoring or export interrupted, use `bash Scripts/runpod_final.sh preflight-finish formal_01`. Repeat section 3 with `MODE=resume` or `MODE=finish` respectively. A finish invocation evaluates into a fresh ID without optimizer updates. No automatic relaunch occurs.

Resume verifies the rolling checkpoint receipt before restricted loading, original run identity, revision, split index, model/EMA membership, optimizer steps and epoch history. Snapshots commit after epoch 1 and every 20 epochs. Work after the last committed epoch may need replay. If no first snapshot was committed, preserve all files. A fresh start requires a new name and approval. Pre-supervisor snapshots without receipts require separate review. An existing completed export cannot be overwritten. Reuse the same GPU and library environment for the best replay fidelity. Bitwise CUDA replay remains unverified.
