# V7 implementation plan · CineBrain reference comparison

**Next decision — evaluate the released model before training another one.** A strict forward already works on CPU. The remaining uncertainty is whether we can feed and score that model under the authors' protocol. Resolving this first separates data and evaluation problems from training problems.

This is a plan. Stage 02 adds audit records only. Any V7 implementation should live on a new branch with its own model, entry point, configuration, output namespace and tests. Keep `8809336`, `63dd3dc`, the paper-only audit, earlier artifacts and all V1–V6 paths intact. Retain the current six-subject CineBrain scope.

Use [the matrix](OFFICIAL_CODE_ALIGNMENT.md) for the numbered decisions, [source and probe instructions](REFERENCE_PROVENANCE.md) for replay, and [the comparison](OFFICIAL_CONFIG_COMPARISON.json) for the precise separation of paper, CLI, constructor, EAV example and checkpoint evidence.

## 1 · Establish comparable inputs and scoring first

**D01–D05, E01–E07.** Complete the available checks without model training. Keep every unknown explicitly unresolved.

- [ ] Preserve the pinned 32,400-row index, original order and all three IDs per sample. Check first and last IDs around the 2,700 boundary and every subject's audio-ID range. Compare raw EEG and decoded WAV arrays on the same triplets. Verify leading channel names and order, alignment offsets, MRI artifact handling, band-pass, notch and ICA history. Avoid filtering a second time without evidence.
- [ ] Recover the missing paired reader, actual Cine command or run log and train/validation/evaluation ID manifests. Record any exclusions, seeds, folds and repeats. Verify that each held-out subject is absent from training. Retain V6's 1–4 / 5 / 6 manifest as a labeled baseline. Do not substitute the CLI's full dataset or forced 5 / 1 / 0 split. Track shared stimuli without introducing stimulus exclusion.
- [ ] Obtain input/output examples for the transformations. Compare training-set channel statistics with per-clip channel statistics, including constant and near-constant channels. Separate WAV decoding, gain and scoring-domain conversion. Validate normal, silent, near-silent and clipped inputs. Keep the exact standard deviation convention, gain clamp and inverse transform unresolved until established.
- [ ] Recover the exact table scorer and dependency versions. Generate a small reference set with GT, duplicate, silence, half/double gain, a known frequency change and a known embedding translation. Freeze per-ID LSD and SC, pre- and post-quantization features, FAD covariance precision and population, and all DNSMOS channels for reference and prediction. Preserve negative raw values in the candidate KADtk diagnostic. Identify the actual extractor before changing scoring.
- [ ] Require one saved prediction and reference per requested ID per run. Check a cap smaller than the final batch and uneven distributed shard sizes. Verify counted IDs against saved IDs before aggregating. Recover the grouping for means and SD, model-selection key and timing boundaries. Keep validation selection independent of held-out targets.

**Exit evidence** includes an ordered manifest, preprocessing examples checked against the actual loader, a reference scoring fixture and an identified grouping and selection protocol. Local raw checks and synthetic fixtures can be developed while the reference records are missing. They leave matched scoring blocked.

## 2 · Load the release without a training dependency

**K01, A01–A10.** This work can proceed alongside step 1. Start with the exact export and fixed CPU inputs in probe P. The model-only profile below is compatible with the released weights. It conveys no recovered training flags.

| Component | Reference-derived implementation | Check before proceeding |
|---|---|---|
| Import | Verify pinned SHA-256. Load only `model` with restricted CPU loading and strict key/shape checks. Rebuild the nonpersistent audio position index. Reject a training resume from this export. | All 243 tensors, 312,800,832 elements, no key or shape exceptions. Missing or corrupted tensors must fail visibly. Never synthesize EMA history. |
| Input | Test 64 × 4,000 EEG, 80-sample contiguous frames and hop 80. Project 5,120 → 1,024 → GELU → 1,024. Audio 64,000 → 250 × 256, linear embedding. Add learned positions and modality vectors, EEG first. | Capture both pre-projection inputs, both encoder outputs and the 300-token sequence. Compare shape and numerical order with the reference. Model EEG channels and the loader's input channel count are separate settings. |
| Time and blocks | Use raw t, 256 cosine/sine features and SiLU MLP. Use 16 blocks at width 1,024 and 16 heads. Implement learned residual RMSNorm, shift then unit-offset scale then gate, packed QKV, head RMSNorm, explicit FP32 logits and fused 2,730-wide SwiGLU. | Compare embeddings, attention, both residuals and full block outputs at early, middle and late times. Use the original tensors. Check QKV bias ordering and expose maximum absolute and relative differences. |
| Output | Apply final RMSNorm and time-conditioned shift/scale on the audio suffix, project to 256, flatten and crop. | Compare all audio samples on identical inputs at interior and terminal times. Require a complete independent V7 forward comparison. The Stage 02 hybrid check covers only two operations. |
| Fresh initialization | Xavier linear weights, zero biases, specified normal initialization for time weights, positions and types. Zero all modulation outputs and the final head. Use the middle four-through-eleven dropout mask and couple FF and projection rate. | Verify identity blocks and zero initial waveform before any update. Compare with dropout off in eval mode. Resolve actual dropout rates independently before training. |

Record each reference-derived behavior in the V7 run manifest with the upstream hash, evidence ID and any divergence from the paper. Use only reviewed dependencies and retain required licensing and attribution for any future source reuse.

## 3 · Verify the solver before interpreting waveform scores

**S01–S02, F01–F03, F05.**

- [ ] Freeze EEG and per-ID Gaussian arrays. Keep initial state independent of the target at time zero. Control the initial scale separately from the integration test. Preserve conditional inference with no guidance unless the run evidence establishes otherwise.
- [ ] Implement the reference path with inclusive nodes, two field evaluations per interval, positive denominator floor and a separate final clean prediction. For `steps=100` and guidance 1 expect **99 intervals, 199 network calls, two calls at t=1**. Match intermediate states, predictor and corrector slopes and final output. Preserve the V6 interval interpretation in its own branch.
- [ ] Compare a known ODE, a reduced real Transformer and then a small fixed released-weight fixture. Separate the clamped field from an analytical endpoint oracle. Verify finite outputs at the last two nodes. Label the paper's 100-step wording and the released 100-node convention independently.
- [ ] After steps 1–3, score a small paired reference export with both pipelines. If results disagree, diagnose IDs, normalization, solver states and feature statistics in that order. Keep benchmark scoring blocked until the protocol is verified. No tuning against the paper values.

## 4 · Reconcile training only after the comparison path works

**F01–F05, T01–T04, E07.** Use a reduced CPU fixture for implementation checks. No full run is authorized by this plan.

| Decision | Reference implementation to test | Run evidence still needed |
|---|---|---|
| Path and loss | Draw time then noise, form the linear mixture, predict clean audio and compare velocity to X minus the scaled noise. Match the denominator clamp and elementwise mean absolute error. Check both scalar and parameter gradients on a common fixture. Keep spectral supervision off. | Time law, parameters, noise scale, epsilon and any EEG dropout. Eq. 3 states unit noise. The CLI's .3 scale is only a comparison case. |
| Training clock | Paper specifies 400 epochs and batch 32. Test reference random/distributed sampling, tail handling, BF16 policy and one optimizer step per batch. | Effective versus local batch, world size, precision, initialization seed and loader order. CPU tests leave accelerator rounding unverified. |
| Optimizer | Compare AdamW (.9,.95), excluded parameter groups and pre-step fractional-epoch schedule. Verify moments, first warmup step, boundary, midpoint and final actual update. | Base or explicit LR, minimum LR, warmup, weight decay. EAV values and CLI defaults stay in separate evidence columns. |
| EMA and selection | Test two parameter tracks after each optimizer step. Save raw and both EMA states, args, optimizer, epoch, scheduler position and reproducibility metadata. Test round-trip, selection and restoration. | Decays, chosen weight branch, selection rule and evaluation frequency. No retroactive EMA reconstruction from the export. |

The checks above require no full retraining. A new V7 trajectory would be required to demonstrate the effects of changed learned architecture, training inputs, objective or update policy. Evaluation-only changes can be checked with existing compatible weights.

## 5 · Decision before a future GPU run

1. Record the reference checkpoint result on the verified protocol, including any failure to match. A discrepancy here requires diagnosis before attributing it to independent training.
2. Confirm all model, solver, loss, EMA and checkpoint checks, plus unchanged regression coverage. Preserve input and output hashes, raw score components and the reference-derived decision log.
3. Resolve conflicting run settings from evidence or keep them explicitly unknown. Do not backfill from parser defaults. Label any separately authorized assumption-based run as exploratory.
4. Keep the original **symmetric ±5% relative-error requirement under matched evaluation**. For each existing comparison use `abs(estimate − paper_mean) / abs(paper_mean) <= 0.05` on unrounded values. Neither standard deviations nor CPU test tolerances alter acceptance. Record no acceptance decision while protocol parity is blocked.

**Current decision — hold.** The training record, two imported readers, exact evaluation recipe and full local data are unavailable. Probe P provides a practical starting point for the model adapter while these items remain open.
