# V8 formal execution guide

The only production configuration is [cinebrain_final.json](../Configs/cinebrain_final.json). No pilot, validation search or released initialization is required. The run name below is `formal_01`. Use the existing single-GPU training environment, Python 3.11 or later, PyTorch with CUDA BF16 and `torch.nn.utils.get_total_norm`, and the existing CineBrain files. Keep all commands in the checkout root.

## 1. Transfer the committed branch

On the development machine, when ready to publish the local commits to the existing project remote, run the following.

~~~bash
cd /Users/chenqiyu/Desktop/Research/Re-Neurosonic
git push -u origin feature/neurosonic-final-reproduction-v8
~~~

On RunPod, use the same checkout and training environment that handled V7. No checkout reset or cleanup is needed. Stop and preserve any local files if Git reports a conflict.

~~~bash
set -euo pipefail
cd /workspace/Re-Neurosonic
git fetch origin feature/neurosonic-final-reproduction-v8
git switch feature/neurosonic-final-reproduction-v8
git pull --ff-only origin feature/neurosonic-final-reproduction-v8
git rev-parse HEAD
git status --short
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())'
~~~

The existing environment needs the dependencies in `requirements-train.txt`. For evaluation it also needs `requirements-eval.txt` and a compatible TorchAudio installation. Keep the existing CUDA build. The formal preflight reads the paired NPZ under `datasets/cinebrain/eeg_audio_paired` and verifies the audio and EEG TARs under `datasets/cinebrain/{audio,eeg}`. Missing test data is listed separately from training readiness.

## 2. Read-only training preflight

~~~bash
cd /workspace/Re-Neurosonic
bash Scripts/runpod_final.sh preflight formal_01
~~~

Expected output includes `ready=true`, `archives_hashed=true`, 400 epochs, 270,000 updates, batch 32, microbatch 4 and the [frozen SHA-256](FINAL_PARAMETER_REGISTRY.md). Reading the archive hashes can take time. The formal launch repeats this check. Exit 2 means a prerequisite failed. The preflight cannot establish runtime peak GPU memory. Subject 6 must be available for final evaluation even if training readiness is true.

## 3. Formal launch

Only this explicit command starts the fresh 400-epoch run.

~~~bash
cd /workspace/Re-Neurosonic
bash Scripts/runpod_final.sh train formal_01
~~~

This invokes `python -B -u -m Scripts.train_final --run formal_01 --device cuda --execute --verify-archives` and tees to a new persistent console log. No release weight path or general initialization override exists. Monitor the run from another terminal using the following.

~~~bash
cd /workspace/Re-Neurosonic
run=outputs/cinebrain_final/formal_01
tail -n 2 "$run"/updates-*.jsonl
tail -n 2 "$run"/epochs-*.jsonl
ls -lh "$run"
~~~

### Restart only after interruption

~~~bash
cd /workspace/Re-Neurosonic
bash Scripts/runpod_final.sh resume formal_01
~~~

- `latest.pt` contains raw weights, both EMA tracks, both AdamW moments, completed epoch and optimizer step, RNG states, config, run identity and committed epoch history. The schedule follows the restored step. Sampler order is reconstructed by epoch. A matching V8 checkpoint and run manifest are required. Concurrent writers are excluded by a run lock.
- The first commit is after epoch 1, then after epochs 20, 40, …, 400. An interruption may require replay since the last committed epoch. Earlier segment logs remain available. Use the session IDs in the checkpoint history or final `history.json` to identify canonical epochs. If there is no committed epoch, preserve the incomplete folder and start a fresh run with a new name.
- Only this run's `latest.pt` is replaced, atomically. At FP32, five state-sized tensors per parameter require about 5.83 GiB plus metadata. A staged replacement temporarily needs another 5.83 GiB. Reserve 13 GiB free initially or 7 GiB additional free on resume. The reported 153 GiB prior usage is separate. No previous experiment is pruned.
- Validation uses the entire subject-5 split at the fixed cadence. The final checkpoint is selected by epoch, independently of validation scores. The trainer does not launch the test evaluation.

## 4. Final evaluation

In a compatible evaluation environment on the pod, prepare caches only if missing. The optional preparation command permits downloads by the installed metric libraries. No NeuroSonic release weights are required. Verify the digests before evaluation.

~~~bash
cd /workspace/Re-Neurosonic
CUDA_VISIBLE_DEVICES="" python -B -m Scripts.evaluate_final --prepare-backends
CUDA_VISIBLE_DEVICES="" python -B -m Scripts.evaluate_final --check-backends
~~~

Use `--check-backends` alone with existing caches. If dependencies are missing, install `requirements-eval.txt` in the evaluation environment. The pinned local backend versions are listed in [verification](FINAL_LOCAL_VERIFICATION.md). Run the following once the final epoch is committed.

~~~bash
cd /workspace/Re-Neurosonic
python -B -u -m Scripts.evaluate_final --run formal_01 --device cuda --name test_01
~~~

This checks the complete subject-6 archive, uses EMA1 and all ordered pairs, then writes `metadata.json`, `config.json`, `psd.json` and `report.json` under `outputs/cinebrain_final/formal_01/evaluation/test_01/`. An existing evaluation directory is never overwritten. Each fresh evaluation requires a new name. CPU execution is supported by `--device cpu` for verification, with different timing and FP32 arithmetic.

## 5. Acceptance

~~~bash
cd /workspace/Re-Neurosonic
python -B -m Scripts.accept_final outputs/cinebrain_final/formal_01/evaluation/test_01/report.json
~~~

The script prints the six signed relative errors, numeric band comparisons and evidence status. Exit codes are 0 for a verified pass, 1 for a verified miss and 2 for blocked. Under the current unverified historical protocol the expected status is `BLOCKED` with `accepted=null`. A numerical match does not remove that requirement. See [remaining blockers](FINAL_REMAINING_BLOCKERS.md). Do not tune on subject 6 or weaken the symmetric ±5% criterion.
