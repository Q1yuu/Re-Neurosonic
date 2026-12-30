# V7 numerical verification

## Prespecified gates

Defined before running V7 tests on 2026-12-30. Comparison uses CPU FP32, dropout off and a common fixed seed. The elementwise rule is |V7 − reference| ≤ atol + rtol × |reference| for **every** value. Report maxima of absolute error and of |difference| / max(|reference|, 1e−8), including near-zero elements. The denominator floor is for displaying relative errors only. Nonfinite values always fail.

| Quantity | atol | rtol |
|---|---:|---:|
| State keys, shapes, tensor dtypes, count, token order, grid and random inputs | 0 | 0 |
| Intermediate activations and clean output | 1e−5 | 1e−5 |
| Velocity loss | 1e−7 | 1e−6 |
| Parameter gradients | 1e−6 | 1e−5 |
| Heun states, endpoint prediction and waveform | 1e−5 | 1e−5 |

These are numerical implementation checks. They accommodate small FP32 rounding differences and do not alter the project's symmetric ±5% relative-error criterion under matched paper evaluation. A strict release check requires all 243 tensors and 312,800,832 trainable scalar parameters at construction. Missing external assets must be reported explicitly.

## Observed results · 2026-12-30

**Combined CPU discovery passed 63 of 63 in 217.193 seconds. Zero failures, errors or skips.** The gates above were unchanged. Pinned full-model inference, activation and backward tests used a real training-subject clip. The same external reference classes never enter production V7 training.

| Suite | Passed | Scope |
|---|---:|---|
| Existing V1–V6 | 33 | 6 legacy regression methods, 7 inference, 8 metrics including real backends, 5 reporting, 7 V6 training |
| U · [test_v7.py](../Tests/test_v7.py) | 23 | 7 model, 6 flow, 3 input and 7 experiment tests |
| R7 · [test_v7_reference.py](../Tests/test_v7_reference.py) | 7 | Actual pinned state, forward, loss/backward, clock laws, late velocities and solver. Separate reduced initialization and optimizer fixtures |

The synthetic integration checks exercise two-update fresh runs, checkpoint round trips, generation comparisons, manifest guards and promotion logic. They are excluded from reference-equivalence evidence. The upstream module emitted a deprecation warning for its disabled CUDA autocast context. The comparison ran on CPU.

### R7 · Full released model

- [GitHub commit](https://github.com/Y-Research-SBU/NeuroSonic/tree/f71445d55a9614e24372013ae4f7d165281c5e18) `f71445d55a9614e24372013ae4f7d165281c5e18`. [Model revision](https://huggingface.co/Y-Research-Group/NeuroSonic/tree/4a5d269c66fda5f76ac4268b38f339c52f769529/neurosonic_cine) `4a5d269c66fda5f76ac4268b38f339c52f769529`. Local SHA-256 `d2a9f95909914cf39ada8704033bcb711097b409c1817016d3b213c0a3522b60` verified before restricted CPU deserialization.
- The reader checked the sole `model` dictionary, SHA, globals, names, shape and dtype. Strict assignment and post-load comparisons covered **243/243 FP32 tensors**, 0 missing, 0 unexpected, 0 discarded and **312,800,832 parameters**. The nonpersistent audio index was constructed on CPU. No EMA state was manufactured. The checkpoint was never optimized.
- The independent V7 forward and pinned official forward ran separately. The test extracted only the upstream argument parser to bypass its absent loader imports. The official model used the Stage 02 shape overrides. The inputs were raw (subject 1, EEG 0, audio 0) via the local reader with the retained 64 channels. Both paths received the same input arrays. These checks do not test author-side preprocessing.
- EEG projection input [1,50,5120], audio [1,250,256], joint [1,300,1024], decoded suffix [1,250,1024], output patches [1,250,256], waveform [1,64000]. The hook comparisons checked shape and dtype as well as numerical values.

| Direct comparison | Observations | Max absolute | Max relative |
|---|---:|---:|---:|
| EEG and audio frames at t = 0, .5, .99, 1 | 8 | 0 | 0 |
| Encoder and time outputs, joint and suffix inputs, both norms, attention, MLP, each block and decoder | 344 | 0 | 0 |
| Clean output | 4 | 0 | 0 |
| Sampled interpolation time and state | 2 tensors | 0 | 0 |
| Coordinate mean velocity L1 | 1 scalar | 0 | 0 |
| Gradients, all 312,800,832 parameter elements | 243 tensors | 0 | 0 |
| Clamped velocities at .98, .99999994, 1 | 3 | 0 | 0 |
| Solver input states including predictors, corrected states and final input | 199 | 0 | 0 |
| Clean predictions throughout integration | 199 | 0 | 0 |
| Terminal prediction and returned waveform | 2 | 0 | 0 |

**Loss.** For the combined run, both values were **0.01596558280289173**. Seed 42, t = 0.10309401899576187, initial sample 0.3 times the common unit draw. Both objective functions generated the same random inputs by seed and call order. Hooks asserted exact equality of time and corrupted state. The V7 target equaled the clean waveform minus the scaled noise. Absolute velocity errors were averaged over coordinates and batch. Backward was enabled with dropout disabled. An earlier standalone comparison gave 0.01596558466553688 on both sides. The tiny between-run difference is consistent with CPU reduction order. It had no effect on paired errors.

**Solver.** Independent noise seeded at 42, no GT in the start state. Both paths had the same initial state and exact time sequence. Each evaluated 99 Heun pairs and one terminal clean call. The last two calls both used t=1. The shared output had RMS 0.0316437483 and peak 0.648762584 on raw EEG. The combined solver check took 141.91 s for both implementations and comparison overhead. This is not a timing benchmark. The reference's 100-node interpretation remains separate from the paper's 100-step wording.

**Additional controls.** For each of uniform, sigmoid and lognormal time laws, all 4,096 seeded draws matched. An independently initialized 4-block, width-16 network matched all 75 seeded reference tensors exactly. Under identical synthetic gradients one AdamW update, first and second moments and both EMA tracks gave 375 comparisons with maximum absolute and relative errors of 0. Fractional LR values agreed at update coordinates 0, 1, 225, 450, 674 and 675 under the common short-run settings. These controls do not identify the original training arguments.

### D7 · Real data and signal levels

Validated the pinned index SHA, 32,400 rows, all per-subject EEG indices and episode audio offsets. Only subject 1 EEG is present. Read and verified the SHA-256 of **5,400 EEG and 5,400 paired audio members** against the packaged file manifest. There were 5,130 arrays of shape [69,4000] and 270 of shape [70,4000]. The retained slices were [64,4000] and mono WAVs [64000] at 16 kHz. No zero-energy clip in either modality. Selected overfit IDs 4542, 1127, 2166, 3151 also loaded individually.

| Population over 5,400 clips | Mean | Population SD | RMS | Absolute peak | Clip RMS p05 / p50 / p95 |
|---|---:|---:|---:|---:|---|
| Raw EEG, retained channels | −1.06718e−8 | 3.13606e−5 | 3.13606e−5 | .00780447 | 1.46464e−5 / 2.26654e−5 / 4.99635e−5 |
| Per-clip channel EEG | −1.46024e−11 | 1.00000 | 1.00000 | 12.24675 | 1 / 1 / 1 |
| Raw audio | −1.37400e−5 | .01508357 | .01508357 | .26733398 | .00812579 / .01450411 / .02103738 |
| Peak-normalized audio | −.00011346 | .13814553 | .13814558 | .95000011 | .08020113 / .13134852 / .18432319 |

**Known-noise SNR.** At t=.5, the equal mixture coefficients cancel. For each representation use 10 log10(sum X² / sum (0.3 ε)²) over all clips, with the same seeded unit Gaussian draws. Measured raw audio **−25.9722 dB**, transformed audio **−6.73555 dB**. Using expected noise power gives −25.97234 and −6.73569 dB. This quantifies sensitivity to gain, with no inference about which gain was used historically. Intrinsic EEG and acoustic recording SNR are unknown because there is no isolated noise or clean recording reference.

### I7 · Real normalized generation and backends

Two CPU invocations of the inference entry produced identical saved tensors on (1,0,0). These runs used the candidate clip EEG and capped peak transforms. This is a separate fixture from raw R7. The local scoring inputs were floating-point arrays with no extra clipping. Eleven of 64,000 generated samples exceeded unit magnitude. Reconstruction SNR was **7.69873 dB**, calculated as 10 log10(sum target² / sum (prediction − target)²).

| Diagnostic | Observation |
|---|---|
| Generated / target RMS, generated peak | .16672243 / .15552545, peak 1.07547426 |
| LSD, SC and MAE | 22.40484428, .30933884, .04008406 |
| Local VGGish FAD | 30.38588044, identity 0. Four × 128 features per side |
| Non-personalized DNSMOS SIG / BAK / OVRL | Reference 1.395764 / 1.235680 / 1.299233. Prediction 1.214527 / 1.172431 / 1.123950 |
| Independent raw WAV half-gain control | LSD 6.020524, SC .5, VGGish FAD .94608007, identity 0. DNSMOS OVRL 1.069721 original and 1.079412 half gain |

Actual cached VGGish weights and ONNX DNSMOS models were used. A single four-frame distribution has rank-deficient covariance. No table FAD or protocol equivalence is inferred. The untracked local diagnostics were written under `outputs/cinebrain_v7/v7_stage03_pair0` and `outputs/cinebrain_v7/v7_stage03_pair0_snr`. No released audio or weights are committed.

## Replay

From the repository root, use the environment described in [Stage 02 provenance](REFERENCE_PROVENANCE.md#reproduce-the-checks), Python 3.12.14 and PyTorch 2.16.0 here. Set `D` to the directory containing the clean pinned `ref` and verified `checkpoint-last.pth` from that note. This machine used `/private/tmp/neurosonic-stage02.lFlipJ`, a temporary cache subject to cleanup. Existing local dataset and backend caches are required. No author loader substitution is performed. If the reference variables are omitted, the optional class reports a skip and provides no parity evidence.

~~~sh
export NEUROSONIC_REF="$D/ref" NEUROSONIC_CINE="$D/checkpoint-last.pth"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:1 HTTPS_PROXY=http://127.0.0.1:1
python -B -m unittest discover -s Tests -p 'test_*.py' -v
python -B -m Scripts.check_v7_data --backends
python -B -m Scripts.run_v7 infer --name v7_pair0_replay --release "$NEUROSONIC_CINE" --perceptual
~~~

Use a fresh replay name for every invocation. No full training, real-data optimization, paid run or held-out scoring was performed. [Missing evidence](V7_REMAINING_BLOCKERS.md) prevents a matched-protocol decision.
