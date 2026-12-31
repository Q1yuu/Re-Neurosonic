# V8 local verification · 2026-12-30

## Deployment regression after remediation

**108 passed, 0 failures, 0 errors, 0 skipped in 181.106 s.** The reproduction commands below use the original reference path and genuine pilot archive. The original 96 cases and 12 new [deployment tests](../Tests/test_execution.py) all ran. The official V7 solver comparison again had maximum absolute difference zero for all 199 inputs, 199 predictions and both final tensors. No V8 GPU equivalence follows from V7 parity.

- Independent restricted loading confirmed the official digest and model-only payload. The paired index, model count, dropout mask, overfit digests, pilot inputs and recorded promotion decision were checked directly. Local read-only CPU preflight returned 2, including missing subjects 2–6, as expected.
- The initial sandboxed ARM PyTorch import aborted. CPU commands used the existing environment outside that sandbox. An initial 96-test run found two errors in the new receipt path construction. Converting the staging string to a Path fixed both. A focused rerun passed all 14 V8 cases. The complete rerun above supersedes that failed attempt. The tiny VGGish fixture can yield a singular covariance warning. This is a backend plumbing check.
- Actual local tests cover a damaged checkpoint rejected before deserialization, schedule and resume regression, independent output roots and config hashes, low-amplitude warnings, resource accounting, CLI refusal and duplicate detection. The failure tests simulated worker exits, missing imports, an expired deadline, interrupted export and transfer damage. The automated completion fixture exercises 270,000 simulated log rows, an artificial evaluation report and a reduced sample file. No training or metric result is inferred from that fixture. Separate real VGGish and DNSMOS tests ran.
- The provider adapter received mocked HTTP responses only. It sent only GET requests to the mock and accepted only EXITED as confirmed shutdown. A local rsync file-list copy and byte comparison passed. SSH retrieval was simulated, with verified repeated handoff producing one signal. No live quota, billing, CUDA memory, mounted storage, authenticated transfer, provider state change or shutdown was tested.
- A copy of the test output and file inventory is retained locally under `outputs/execution_checks/7d2e1b0_deployment/`. Logs and absolute local file paths are excluded from the Git commit.

## Original freeze

**Original regression run — 96 passed, 0 failures, 0 errors, 0 skipped in 287.527 seconds.** The suite covered 33 V1–V6 tests, 23 original V7 tests, 10 V7 pilot tests, 9 V7 diagnostics tests, 7 pinned reference comparisons and 14 V8 tests. The separate V7 reference solver comparison had zero maximum absolute error in all 199 states and predictions and the returned waveform. That comparison does not assert V8 numerical identity with the reference. Ruff checks, formatting checks, Bash syntax checks and local documentation links passed.

**CPU only.** Local Python 3.12.14, PyTorch 2.16.0, four threads, CUDA hidden. No paid job, formal training, hyperparameter search or subject-6 evaluation ran. All optimizer steps in this verification used reduced synthetic fixtures in temporary directories.

## Concrete checks

| Check | Observed result |
|---|---|
| Real-pair V8 forward/backward | Fresh 312,800,832-parameter model. Subject 1, EEG ID 0, audio ID 0. Inputs (1,64,4000) and (1,64000). At t=0.5 the velocity L1 was 0.1986065656, final decoder weight gradient norm 0.2624833584. Verified target X−ε. Zero optimizer updates. |
| Full V8 inference | 100 Heun intervals, 201 predictions including final clean readout. The initial zero head produced RMS 0, target RMS 0.15552545, MAE 0.09930328, LSD 112.57477 and SC 1.0. These are initialization checks only. |
| Preprocessing | The paired index passed its digest and alignment checks. The audio and subject-1 TARs matched their pinned sizes and full SHA-256 digests. Silent inputs, gain limiting and known-gain inversion passed. |
| Fresh start and dropout | Shape manifest, LayerNorm residuals, Q/K and decoder RMSNorm, 4–11 dropout probabilities, train/eval switch and seeded draw checks passed. |
| Solver | Constant-clean and time-linear analytical checks passed. Exact interior denominator at 0.99, finite terminal handling, rejection of training time 1 and the analytical L1 gradient were checked. No claim of a unique continuous learned endpoint. |
| Optimizer and accumulation | Two microbatches versus one effective batch agreed with identical draws and stochastic dropout disabled in this isolated fixture. AdamW groups, scheduler boundaries and both EMA updates passed. |
| Save and resume | A tiny four-update run with active dropout reproduced the uninterrupted raw model, both EMAs and optimizer moments tensor-for-tensor after a restart at epoch 1. Final validation loss also agreed. One full snapshot remained. A simulated save failure preserved the last committed state. |
| Synthetic end-to-end | A separate two-update reduced network with 64,000-sample synthetic audio passed training, validation, save, EMA reload, short solver, scoring and blocked acceptance. Two generated and two reference clips yielded eight VGGish frames on each side and 513 PSD bins. |
| Real scorer smoke | Four SHA-256-checked backend weights. A four-second synthetic sine gave VGGish shape 4 × 128 and DNSMOS SIG 1.127874, BAK 1.078332, OVRL 1.015337. These are backend checks with real weights, not model scores. |
| Acceptance and launch safeguards | Both ±5% edges included, both just-outside values rejected. A fabricated input fixture exactly at the six targets still returned `BLOCKED`, exit 2. Invalid launcher arguments were rejected. CPU preflight without subjects 2–5 exited 2 without creating a formal run. The subject-6 archive is also absent. |

The initial real-data smoke attempted to open the complete training partition on a machine with only subject 1. Its loader correctly rejected missing subjects. The bounded smoke now opens subject 1 through the same V7 transform. Formal loading is unchanged. Two analytical test models initially lacked the sampler's required waveform-length metadata. Correcting the fixtures resolved both errors. The four focused flow tests subsequently passed.

Local scorer package versions were frechet-audio-distance 0.3.4, TorchMetrics 1.9.0, ONNX Runtime 1.32.0, SciPy 1.17.1, SoundFile 0.14.0 and librosa 0.11.0. CPU results do not verify CUDA BF16, GPU resource use or a 400-epoch trajectory.

## Reproduce the bounded checks

~~~bash
cd /Users/chenqiyu/Desktop/Research/Re-Neurosonic
export PATH="/opt/anaconda3/envs/neurosonic/bin:$PATH"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export NEUROSONIC_PILOT_RECORDS="$HOME/Downloads/v7_pilot01_records.tar.gz"
export NEUROSONIC_REF=/private/tmp/neurosonic-stage02.lFlipJ/ref
export NEUROSONIC_CINE=/private/tmp/neurosonic-stage02.lFlipJ/checkpoint-last.pth
python -B -m Scripts.check_final
python -B -m Scripts.evaluate_final --check-backends
python -B -m unittest discover -s Tests -p 'test_*.py' -v
~~~

The last two reference variables belong only to earlier parity tests. If those temporary assets expire, use the pinned [reference provenance](REFERENCE_PROVENANCE.md). The formal trainer accepts no release initializer.
