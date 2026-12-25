# NeuroSonic — Reproduction Deviation Log

## 1. Purpose

This document records implementation assumptions, deviations, unresolved specifications, and engineering decisions made during the independent reproduction of NeuroSonic.

The implementation is developed from the published paper without consulting the original NeuroSonic source code.

**Paper:** [NeuroSonic: Conditional Flow Matching for EEG-to-Speech Reconstruction](https://arxiv.org/html/2606.24087v1)

**Scope:** CineBrain main-model reproduction, followed by additional experiments where applicable.

**Audit status:** Preliminary static source-code audit. Full-scale training and quantitative reproduction remain pending.

### Status Definitions

- **ASSUMPTION:** The paper does not explicitly specify the implementation detail.
- **DEVIATION:** The current implementation differs from the published description.
- **EQUIVALENT:** The implementation uses a mathematically equivalent formulation.
- **ENGINEERING:** An implementation decision introduced for computational efficiency or reproducibility.
- **UNVERIFIED:** Additional evidence or testing is required.
- **PENDING:** A reported experiment has not yet been reproduced.

---

## 2. Model Architecture

| ID | Component | Current Implementation | Status |
|---|---|---|---|
| ARCH-01 | EEG patch size | 40 time points | ASSUMPTION |
| ARCH-02 | Audio patch size | 640 samples | ASSUMPTION |
| ARCH-03 | Patch encoders | Modality-specific linear projections | ASSUMPTION |
| ARCH-04 | Positional encoding | Fixed sinusoidal encoding | ASSUMPTION |
| ARCH-05 | Position indexing | EEG and audio positions independently start at zero | ASSUMPTION |
| ARCH-06 | Modality embedding initialization | Zero initialization | ASSUMPTION |
| ARCH-07 | Time embedding | Sinusoidal embedding followed by a two-layer MLP | ASSUMPTION |
| ARCH-08 | Time embedding dimension | 256 | ASSUMPTION |
| ARCH-09 | Time embedding scale | 1000 | ASSUMPTION |
| ARCH-10 | Maximum frequency period | 10000 | ASSUMPTION |
| ARCH-11 | Gated MLP | SwiGLU-style, using SiLU activation | ASSUMPTION |
| ARCH-12 | Dropout probability | 0.1 for attention, projection and MLP | ASSUMPTION |
| ARCH-13 | Dropout placement | Blocks 4–11, zero-based indexing | ASSUMPTION |
| ARCH-14 | Normalization epsilon | 1e-6 | ASSUMPTION |
| ARCH-15 | LayerNorm affine parameters | Disabled before adaptive modulation | ASSUMPTION |
| ARCH-16 | Weight initialization | PyTorch defaults unless explicitly initialized | ASSUMPTION |
| ARCH-17 | Audio prediction head | Linear projection followed by unpatchification | ASSUMPTION |
| ARCH-18 | Attention implementation | PyTorch scaled dot-product attention (SDPA) | EQUIVALENT |
| ARCH-19 | Total parameter count | 374,661,760 | UNVERIFIED |

### Rationale and Potential Impact

The paper describes the overall architecture but does not fully specify the internal parameterization of each component.

The selected EEG and audio patch sizes represent matching temporal intervals:

- EEG: 40 / 1000 Hz = 40 ms.
- Audio: 640 / 16000 Hz = 40 ms.
- EEG tokens per segment: 100.
- Audio tokens per segment: 100.
- Total joint sequence length: 200 tokens.

These values provide temporal alignment between modalities while controlling attention complexity. However, they have not been confirmed as the authors' original patch sizes.

Patch sizes, embedding construction, initialization, and gated MLP design may affect parameter count, training stability, computational cost, and reconstruction quality.

**Relevant files:** `tokenization.py`, `embeddings.py`, `transformer.py`, `neurosonic.py`, `config.py`.

---

## 3. Dataset and Preprocessing

| ID | Component | Current Implementation | Status |
|---|---|---|---|
| DATA-01 | Dataset scope | CineBrain only | PENDING |
| DATA-02 | Dataset revision | Pinned Hugging Face commit | ENGINEERING |
| DATA-03 | EEG channel selection | First 64 rows of the original 69/70-row arrays | UNVERIFIED |
| DATA-04 | EEG sampling rate | 1000 Hz | UNVERIFIED |
| DATA-05 | Audio sampling rate | 16000 Hz | Verified on inspected sample |
| DATA-06 | Segment duration | 4 seconds | Verified on inspected sample |
| DATA-07 | EEG artifact removal | Relies on existing dataset preprocessing | UNVERIFIED |
| DATA-08 | EEG normalization | Training-set channel-wise standardization | ASSUMPTION |
| DATA-09 | Normalization epsilon | 1e-8 | ASSUMPTION |
| DATA-10 | Audio preprocessing | Float32 waveform loading without additional normalization | ASSUMPTION |
| DATA-11 | EEG–audio alignment | Provided dataset pairing index | UNVERIFIED |
| DATA-12 | Cross-subject split | Train: 1–4; Validation: 5; Test: 6 | ASSUMPTION |
| DATA-13 | Shared audio stimuli | Possible overlap between training and test subjects | UNVERIFIED |
| DATA-14 | Full dataset integrity | Metadata and partial local checks completed; full verification pending | UNVERIFIED |

### Artifact Removal

The paper specifies preprocessing involving:

- MRI-related artifact correction where applicable.
- 0.1–30 Hz band-pass filtering.
- 50 Hz notch filtering.
- ICA-based artifact removal.

The current dataset loader does not independently perform these procedures.

It assumes that the released EEG arrays have already undergone the necessary preprocessing.

The preprocessing history of the downloaded arrays must be confirmed before formal training. Additional filtering should not be applied blindly because the data may already have been processed.

### EEG Channel Selection

The current implementation uses:

```python
eeg = eeg[:64, :].astype(np.float32)
```

The original arrays contain 69 or 70 rows. The identity and ordering of the first 64 channels must be verified across all subjects.

Selecting the wrong channels could introduce physiological artifacts, auxiliary signals, event markers, or inconsistent electrode ordering.

### Dataset Split

The current candidate split contains:

| Split | Subjects | Expected pairs |
|---|---|---:|
| Training | 1, 2, 3, 4 | 21,600 |
| Validation | 5 | 5,400 |
| Testing | 6 | 5,400 |

This satisfies subject-level separation. However, the exact subject allocation used in the paper has not been established.

Shared stimuli must be quantified separately. Cross-subject evaluation does not necessarily imply generalization to unseen audio content.

**Relevant files:** `dataset.py`, `preprocessing.py`, `data_integrity.py`, `config.py`.

---

## 4. Flow Matching Objective

| ID | Component | Current Implementation | Status |
|---|---|---|---|
| FM-01 | Target velocity | Clean audio minus initial noise | EQUIVALENT |
| FM-02 | Flow-time distribution | Uniform sampling | ASSUMPTION |
| FM-03 | Flow-time range | [0, 0.999) | ASSUMPTION |
| FM-04 | Training time epsilon | 0.001 | ASSUMPTION |
| FM-05 | Loss reduction | Per-sample L1 sum, averaged over the batch | Consistent with Equation 11 |
| FM-06 | Velocity calculation precision | At least FP32 for low-precision predictions and states | ENGINEERING |
| FM-07 | Large gradients near t = 1 | Gradient monitoring without clipping by default | UNVERIFIED |

### Equivalent Target Velocity

The paper's target velocity can be simplified algebraically to:

```python
v_target = clean_audio - noise
```

This is mathematically equivalent under the linear interpolation path and avoids unnecessary division near the terminal flow time.

### Flow-Time Sampling

The current implementation samples:

```python
t = torch.rand(batch_size) * (1.0 - time_eps)
```

The paper does not specify the precise sampling distribution or endpoint exclusion policy.

The selected epsilon prevents division by zero but changes the training distribution near the terminal time.

Because velocity supervision amplifies clean-state prediction errors as t approaches 1, this decision may substantially influence optimization stability.

**Relevant files:** `flow_matching.py`, `objectives.py`.

---

## 5. Inference and ODE Solver

| ID | Component | Current Implementation | Status |
|---|---|---|---|
| INF-01 | Integration steps | 100 | Matches paper |
| INF-02 | Integration method | Heun with a final Euler interval | DEVIATION |
| INF-03 | Endpoint handling | Direct clean-state prediction at the final interval | ASSUMPTION |
| INF-04 | Inference time epsilon | Configured as 0.001 but not used by the current solver | Implementation issue |
| INF-05 | Initial noise seed | 42 | ASSUMPTION |
| INF-06 | Inference model weights | EMA checkpoint | ASSUMPTION |
| INF-07 | Inference precision | Model parameter dtype, currently FP32 by default | ENGINEERING |

### Final Integration Interval

The paper specifies 100 fixed Heun steps from t = 0 to t = 1.

However, the clean-state-to-velocity conversion becomes singular at t = 1.

The current implementation avoids evaluating the singular endpoint:

```python
if step == num_steps - 1:
    z = x_pred
    break
```

This is equivalent to a final Euler update for the remaining interval, but it is not a complete Heun correction.

For 100 integration intervals, the implementation performs:

- 99 Heun intervals.
- 1 final Euler interval.
- 199 model evaluations.

The authors' endpoint handling procedure is not specified in the paper. This numerical difference must be documented and tested.

### Unused Configuration Parameter

`InferenceConfig.time_eps` is currently not passed into `generate_audio()` or `neurosonic_heun_solver()`.

Changing this configuration value therefore has no effect on inference.

**Required action:** Remove the inactive parameter or explicitly connect it to a documented endpoint-handling strategy.

**Relevant files:** `inference.py`, `ode_solver.py`, `config.py`.

---

## 6. Training Hyperparameters

| ID | Parameter | Current Value | Status |
|---|---|---|---|
| TRAIN-01 | Initial learning rate | 1e-4 | ASSUMPTION |
| TRAIN-02 | Minimum learning rate | 1e-6 | ASSUMPTION |
| TRAIN-03 | Weight decay | 0.01 | ASSUMPTION |
| TRAIN-04 | AdamW beta and epsilon values | PyTorch defaults | ASSUMPTION |
| TRAIN-05 | Learning-rate scheduler | Epoch-level cosine annealing | ASSUMPTION |
| TRAIN-06 | Learning-rate warm-up | None | ASSUMPTION |
| TRAIN-07 | EMA decay | 0.999 | ASSUMPTION |
| TRAIN-08 | EMA update frequency | Once per optimizer update | ASSUMPTION |
| TRAIN-09 | Effective batch size | 32 | Matches paper |
| TRAIN-10 | Micro-batch size | 8 | ENGINEERING |
| TRAIN-11 | Gradient accumulation steps | 4 | ENGINEERING |
| TRAIN-12 | Mixed precision | BF16 AMP | ENGINEERING |
| TRAIN-13 | AdamW foreach | False | ENGINEERING |
| TRAIN-14 | Gradient clipping | Disabled | ASSUMPTION |
| TRAIN-15 | Training seed | 42 | ASSUMPTION |
| TRAIN-16 | Model selection | Lowest EMA validation loss | ASSUMPTION |
| TRAIN-17 | Validation noise and time | Fixed random sequence using seed + 1000 | ENGINEERING |
| TRAIN-18 | Full training epochs | 400 | Matches paper |
| TRAIN-19 | Pilot training epochs | 5 | ENGINEERING |
| TRAIN-20 | DataLoader workers | 0 | ENGINEERING |

### Gradient Accumulation

The effective batch size is maintained at 32 using four micro-batches of eight samples.

Gradients are accumulated using sample-count weighting, including incomplete final batches.

This is intended to reproduce full-batch gradient averaging while reducing peak memory usage. Numerical equivalence under controlled conditions still requires verification.

### Mixed Precision

BF16 automatic mixed precision is used for CUDA training to reduce memory consumption and improve computational efficiency.

CPU development tests use FP32.

The original paper does not specify training precision.

### Pilot Training

The five-epoch pilot uses an independent cosine learning-rate schedule.

It must not be treated as the first five epochs of the formal 400-epoch experiment unless the original 400-epoch schedule is used from the beginning.

**Relevant files:** `train.py`, `config.py`, `ema.py`.

---

## 7. Evaluation Protocol

| ID | Component | Current Implementation | Status |
|---|---|---|---|
| EVAL-01 | FAD backbone | VGGish | ASSUMPTION |
| EVAL-02 | VGGish PCA | Disabled | ASSUMPTION |
| EVAL-03 | VGGish activation | Disabled | ASSUMPTION |
| EVAL-04 | FAD covariance | Sample covariance, FP64 computation | ASSUMPTION |
| EVAL-05 | LSD definition | Frame-wise RMS log-magnitude difference | ASSUMPTION |
| EVAL-06 | SC definition | Relative Frobenius norm error | ASSUMPTION |
| EVAL-07 | STFT FFT size | 1024 | ASSUMPTION |
| EVAL-08 | STFT window length | 1024 | ASSUMPTION |
| EVAL-09 | STFT hop length | 256 | ASSUMPTION |
| EVAL-10 | STFT window | Hann | ASSUMPTION |
| EVAL-11 | STFT centering | Enabled | ASSUMPTION |
| EVAL-12 | Spectral epsilon | 1e-7 | ASSUMPTION |
| EVAL-13 | DNSMOS implementation | TorchMetrics, non-personalized | ASSUMPTION |
| EVAL-14 | DNSMOS device | CPU | ENGINEERING |
| EVAL-15 | PSD estimator | Welch method | ASSUMPTION |
| EVAL-16 | PSD segment length | 1024 | ASSUMPTION |
| EVAL-17 | PSD overlap | 50% | ASSUMPTION |
| EVAL-18 | PSD aggregation | Average linear power before dB conversion | ASSUMPTION |
| EVAL-19 | Inference timing | Synchronized computation after warm-up | ASSUMPTION |
| EVAL-20 | Statistical reporting | Sample-level mean and standard deviation | UNVERIFIED |
| EVAL-21 | Repeated training runs | Currently one training seed | UNVERIFIED |
| EVAL-22 | Ground-truth DNSMOS baseline | Not yet included in formal comparison | PENDING |
| EVAL-23 | Conditioning controls | Matched, shuffled, and zero EEG | Additional experiment |

### Metric Comparability

Although the implemented metric categories correspond to those reported in the paper, the precise evaluation parameters are not fully specified.

FAD, LSD, SC, and DNSMOS values may differ because of:

- Different audio embedding models or weights.
- Different spectral analysis parameters.
- Different waveform amplitude handling.
- Different audio segmentation policies.
- Different aggregation and statistical reporting procedures.

Numerical results should not be treated as directly comparable until these differences are resolved or explicitly acknowledged.

### Conditioning Control Experiments

Matched, shuffled, and zero EEG evaluation conditions are additional experiments introduced during this reproduction.

The initial noise and inference settings are held constant across conditions.

However, the current shuffled implementation guarantees different sample indices rather than different audio stimulus identities.

**Required action:** Verify stimulus identity during permutation and record the corresponding subject, EEG index, and audio index.

**Relevant files:** `metrics.py`, `perceptual_metrics.py`, `evaluate.py`.

---

## 8. Engineering and Reproducibility

| ID | Component | Current Implementation | Status |
|---|---|---|---|
| ENG-01 | Dataset storage | Random access to uncompressed TAR archives | ENGINEERING |
| ENG-02 | Experiment configuration | JSON-based configuration management | ENGINEERING |
| ENG-03 | Checkpoint interval | Every 10 epochs, plus latest and best checkpoints | ENGINEERING |
| ENG-04 | Checkpoint retention | Keep two periodic checkpoints | ENGINEERING |
| ENG-05 | Checkpoint writing | Temporary file followed by atomic replacement | ENGINEERING |
| ENG-06 | RNG state restoration | PyTorch CPU, CUDA and Python RNG states | ENGINEERING |
| ENG-07 | NumPy RNG state restoration | Not included in checkpoint state | UNVERIFIED |
| ENG-08 | Exact interrupted-training equivalence | Not yet established | UNVERIFIED |
| ENG-09 | Cross-platform environment | Different local Mac and CUDA environments | ENGINEERING |
| ENG-10 | Training hardware | RTX A4000 used for short benchmarks | DEVIATION |
| ENG-11 | Formal training hardware | Not yet selected | PENDING |
| ENG-12 | Pretrained evaluator versions | Locally tested, exact model artifacts not fully pinned | UNVERIFIED |
| ENG-13 | Dataset path resolution | Relative data paths may depend on working directory | Implementation issue |

### Hardware Benchmark

The currently implemented model has been tested on an NVIDIA RTX A4000 using synthetic data and BF16 precision.

Batch sizes 1, 2, and 4 completed successfully.

These experiments establish initial computational feasibility but do not establish full-training stability or reconstruction performance.

The benchmark did not include the complete formal training workload, including EMA overhead and full dataset loading.

---

## 9. Experiments Not Yet Reproduced

| Experiment | Paper reference | Status |
|---|---|---|
| Full-scale CineBrain training | Section 3 | PENDING |
| CineBrain objective evaluation | Table 1 | PENDING |
| CineBrain perceptual evaluation | Table 2 | PENDING |
| EAV dataset preparation | Section 3.1 | PENDING |
| EAV model training and evaluation | Tables 1–2 | PENDING |
| Mean Flow baseline | Tables 1–2 | PENDING |
| GAN baseline | Tables 1–2 | PENDING |
| Diffusion baseline | Tables 1–2 | PENDING |
| Direct x-loss ablation | Table 3 | PENDING |
| Real-audio waveform comparison | Figure 2 | PENDING |
| Mel-spectrogram comparison | Figure 2 | PENDING |
| Real-audio PSD comparison | Figure 3 | PENDING |

The current scope prioritizes independently reproducing the main NeuroSonic model on CineBrain.

The project should not yet be described as a complete experimental reproduction of the entire paper.

---

## 10. Pre-GPU Audit Priorities

### P0 — Resolve before formal training

- [ ] Confirm EEG channel identities and ordering.
- [ ] Confirm the preprocessing history of the released EEG arrays.
- [ ] Verify the EEG–audio pairing procedure and sampling rates.
- [ ] Quantify stimulus overlap across dataset splits.
- [ ] Complete the objective-function mathematical audit.
- [ ] Verify gradient accumulation against full-batch gradients.
- [ ] Resolve and document the inference endpoint strategy.
- [ ] Fix the unused inference time-epsilon configuration.
- [ ] Verify full-scale BF16 training with EMA.
- [ ] Confirm dataset completeness and training-only normalization.
- [ ] Confirm dataset licensing and permitted cloud-computing usage.

### P1 — Finalize before quantitative comparison

- [ ] Confirm or document patch-size assumptions.
- [ ] Confirm or document all unspecified optimization parameters.
- [ ] Pin software dependencies and pretrained evaluation artifacts.
- [ ] Verify checkpoint restoration and interrupted-training equivalence.
- [ ] Record the final evaluation metric configuration.
- [ ] Establish the statistical reporting protocol.
- [ ] Implement stimulus-aware shuffled EEG evaluation.
- [ ] Include ground-truth DNSMOS scores.
- [ ] Verify inference-time measurement conditions.

### P2 — Extended reproduction

- [ ] Reproduce EAV experiments.
- [ ] Implement the direct x-loss ablation.
- [ ] Implement representative baseline models.
- [ ] Reproduce qualitative figures.
- [ ] Conduct sensitivity analyses for unspecified hyperparameters.

---

## 11. Current Conclusion

The independent implementation follows the principal NeuroSonic mathematical formulation and architectural description.

However, multiple implementation-level specifications remain unspecified in the published paper, and several experimental components remain incomplete.

Successful software integration tests demonstrate that the current implementation can execute training, checkpoint restoration, inference, and evaluation. They do not establish equivalence to the authors' complete experimental setup or reported performance.

All assumptions, deviations, and unresolved issues should remain documented throughout subsequent training and evaluation.

No reproduction claim should be made solely on the basis of successful code execution.