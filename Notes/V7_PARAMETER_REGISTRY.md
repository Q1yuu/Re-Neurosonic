# V7 parameter design registry

**2026-12-30 · CineBrain · pre-training only**

[Config](../Configs/cinebrain_v7.json) contains an executable diagnostic profile. No historical run arguments were recovered from the release. A matching weight shape cannot identify the original hyperparameters. The only pilot changes are the two single-factor comparisons below.

## How to read this register

- **P** explicit [paper v1](https://arxiv.org/html/2606.24087v1) requirement. **M** follows by calculation. **L** literature-derived. No additional setting was taken solely from other literature.
- **R** observed in the [pinned source](https://github.com/Y-Research-SBU/NeuroSonic/tree/f71445d55a9614e24372013ae4f7d165281c5e18) or [model export](https://huggingface.co/Y-Research-Group/NeuroSonic/tree/4a5d269c66fda5f76ac4268b38f339c52f769529/neurosonic_cine). A flag default is evidence for a runnable option only. **D** comes from data or the pinned index. **E** is an unresolved choice or a local experimental control.
- Source IDs refer to both line-numbered trees in the [Stage 02 matrix](OFFICIAL_CODE_ALIGNMENT.md). See the [configuration comparison](OFFICIAL_CONFIG_COMPARISON.json) for exact CLI defaults, the separate EAV command and the tested model interface. The **Train?** column indicates whether a new trajectory is needed to assess a choice's effect, not whether the CPU check needs training. Only original records can establish historical usage.
- Verification keys in [results](V7_PARITY_RESULTS.md) are **U** for unit/temporary integration tests, **R7** for the pinned comparison, **D7** for the archive scan, **I7** for diagnostic inference and **X** for the planned [experiments](V7_PILOT_PROTOCOL.md).

## Data and conditioning

| Parameter or value | Class and source | Rationale and uncertainty | Verify | Train? |
|---|---|---|---|---|
| 6 subjects, 32,400 triplets, 5,400 each, 8,100 unique audio IDs | D · D01–D02, packaged NPZ | Preserve the pinned paired corpus and sample identity. Episode offset 2,700 for EEG IDs ≥2,700 of subjects 3–5. | D7 hash, exact per-row mapping and archive digests | No |
| Train 1–4, validation 5, test 6 | P separation, E IDs · D02, V6 | Fixed independent subject split. Historical folds unknown. This stage excludes subject 6 inputs. | D7 counts and U rejection, request author manifest | Yes if changed |
| Four seconds, EEG 1,000 Hz × 64, audio 16,000 Hz mono | D, M, R · D01–D03, A01–A02 | 4,000 EEG and 64,000 waveform samples. First 64 of 69/70 channels agree with the tested interface. Channel map and upstream preprocessing still unknown. | D7 and R7 tensor probes | Only if changed |
| Artifact handling, 0.1–30 Hz band-pass, 50 Hz notch, ICA | P · §3.1, D03 | Use preprocessed input as supplied. Do not repeat unverified upstream operations. | Obtain raw preprocessing record and time alignment | If inputs change |
| EEG `clip_channel` with 1e−6 std floor, or `none` / `train_channel` | R default, E convention · D04 | Per-channel temporal centering and scaling per clip. Population SD is an explicit assumption. Optional training-wide statistics require `statistics_path` with subject/revision metadata, using V6 std + 1e−8. Raw for parity. | D7 before/after moments, U constant channels and stats | Yes |
| Audio `peak` target .95, epsilon 1e−8, gain cap 20, or `none` / `rms` | R default, E formula · D05 | Multiply by min(20, target / max(level, epsilon)). The missing reader leaves exact gain convention unknown. No inverse or clipping in the diagnostic. | U silent/low/high amplitude, D7 and I7 | Yes |

## Network and state interface

| Parameter or value | Class and source | Rationale | Verify | Train? |
|---|---|---|---|---|
| EEG frame = hop = 80, count 50, flattened width 5,120 | R, M · A01 | 4,000 / 80 = 50. First weight expects 64 × 80. Reference hop determines frame count and the view is contiguous. | R7 exact frame order, U crop/pad | No |
| EEG MLP 5,120 → 1,024 → GELU → 1,024 | R · A01 | Both biased linear layers in export. | R7 MLP activation and strict shapes | No |
| Audio patch 256, 250 tokens, linear 256 → 1,024 | R, M · A02 | ceil(64,000 / 256) = 250. Right pad and crop preserve length. | R7 and U partial patch | No |
| Learned modality vectors and positions. EEG first, 300 tokens | P, R, M · Eqs. 5–6, A03 | Separate learned tables and type vectors. No active rotary embedding. Integer index rebuilt on load. | R7 first joint input | No |
| Width 1,024, 16 blocks, 16 heads, head width 64 | P, M, R · §3.2, A06 | 1,024 / 16 = 64. Global attention, packed biased QKV, score factor 1/8, FP32 logits. | R7 attention, outputs, gradients | No |
| Time scale 1, frequency width 256, period 10,000 | R · A04 | 128 decreasing frequencies, cosine then sine of raw t. Two linear layers with SiLU. | R7 early, middle, late and terminal times | No |
| Learned RMS norms, epsilon 1e−6, shift/scale/gate, multiplier 1 + scale | R · A05–A06, Eqs. 7–10 | Match the active block implementation. Residual RMSNorm differs from literal paper LN. Q/K normalized per head. | U affine, R7 both norms and residuals | No |
| SwiGLU nominal expansion 4, actual 2,730, packed 5,460 | P, R, M · §3.2, A07 | floor(4 × 1,024 × 2/3). SiLU on first half times second, then dropout and projection. | U shape manifest, R7 activations | No |
| Decoder RMSNorm, time projection 2,048, 256 outputs per audio token | R, M · A08 | Modulate only the audio suffix. Flatten and trim to 64,000. | R7 suffix and waveform | No |
| Xavier uniform linears, zero biases, normal SD .02 for time weights, positions and types, zero modulation projections and head | R · A09 | Initialize gated residuals as identity and clean output at zero. | U zero head and R7 seeded reduced-model state comparison | No |
| Dropout indices 4–11, attention 0 and projection/FF 0 in diagnostic config | P mask, R mask and CLI rates, E run rates · A10 | Projection rate shared with FF. Paper describes enabled middle dropout. Zero CLI rates do not establish historical use. No search here. | U mask and eval checks, obtain flags | Yes for active rates |
| 243 FP32 parameter tensors, 312,800,832 scalars | R, M · K01 | Strict interface includes both final modulation tensors and all learned norms. No optimizer or EMA in export. | SHA-256, R7 exact keys, values, shapes, dtype and count | No |

## Objective, generation and optimizer

| Parameter or value | Class and source | Rationale and uncertainty | Verify | Train? |
|---|---|---|---|---|
| Initial standard deviation .3 or 1 | R CLI, P Eq. 3, E · F01 | Multiply a unit draw once. Use the same prior for inference and training. Unit scale is the paper arm. | U interpolation, D7 injected SNR, X | Yes |
| Time law `lognormal`, normal mean −2.5, SD 1. Alternative `uniform` | R CLI, E · F02 | Exponentiate normal draw, map σ/(1+σ), cap at .98. Uniform samples [0,.98). Supported sigmoid path is algebraically equivalent to the normal mapping so it gets no pilot arm. | R7 seeded samples in three branches, U overflow check | Yes |
| `t_eps` .02 | R CLI, E · F03, S02 | Cap training time at 1 − epsilon. Floor the divisor at epsilon for finite late field values. Historical epsilon unknown. | U boundaries and R7 late velocity | If training law changes |
| Velocity L1, mean over batch and time | P Eqs. 1–3, 11, R reduction, M target · F03–F04 | (prediction − state) / max(1−t,epsilon) against X minus scaled noise. No spectral objective. | U coordinate reduction and R7 scalar plus every gradient | No |
| Conditional only, no mask, guidance factor 1 | R CLI · F05 | No unconditional pass or training modification. Historical flags unknown. | R7 state, prediction and call count | No for default path |
| Start 0, Heun 100 nodes, 99 intervals, 199 evaluations | P §3.2 wording, R grid, M calls · S01–S02 | 2 × 99 + one terminal clean call. The last corrector and final clean prediction both use t=1. Independent noise only. | U analytic two-node case, R7 every state | No |
| AdamW betas (.9,.95), epsilon 1e−8, weight decay 0 | P optimizer, R betas, PyTorch default epsilon and CLI decay, E run · T02 | Skip decay for one-dimensional and bias parameters. No clipping. Keep update policy fixed in the pilot. | U group test, R7 first update and moments | Yes for historical choices |
| LR 1e−4, minimum 1e−6, zero warmup updates | R EAV example, E · T03 | Explicit short-run controls also consistent with V6 endpoints. Fractional half cosine applied before each step over the bounded budget. The CLI's batch-scaled rate and five-epoch warmup are separate defaults. | R7 fractional schedule and U warmup boundary | Yes |
| EMA .9999 and .9996, branch 1 | P tracking, R CLI, E run · T04 | Two parameter averages updated once after each optimizer step. Evaluate raw during overfit and first EMA during pilot. | R7 both tracks, U restore and snapshot checks | Yes for decays |
| 400 epochs and batch 32 in paper. Bounded pilot batch 32, microbatch 4 | P, E · T01 | No full-run entry. A four-pair microbatch bounds memory. Scale each mean by its example fraction. Accumulation changes random draw ordering versus a single large batch. | U temporary update, X memory and order | Yes |
| FP32 CPU, CUDA BF16 autocast with FP32 parameters and loss | R, E · T01, E06 | Explicit CPU verification precision. Hardware and autocast can change rounding. No GPU verification here. | R7 CPU, future hardware test | For hardware behavior |

## Experiment and score controls

| Value | Class and source | Rationale | Verify | Train? |
|---|---|---|---|---|
| Seed 42 for fresh init, sampling, permutation and fixed validation noise | E · inherited from V6 and Stage 02 | Repeatability across candidates. CLI seed 0 is not a recovered seed. | U and X IDs, RNG replay | No |
| Four real pairs, 40 updates, every 10 | E · requested 4–16, V6 interval and reference evaluation frequency as budget anchors | Smallest requested subset. Four progress snapshots. Counts are local resource choices in **updates**, independent of original epoch cadence. | X matched/shuffled generations and gradient logs | Yes |
| 675 pilot updates, every 225, 32 validation pairs | M, E · 21,600 / 32 and three equal segments | One pass at the retained split, one fixed validation batch. Only three listed candidates. | U guard and X identical manifests | Yes |
| Matched versus one-position EEG rotation. Strict lower LSD and SC at last two evaluations | E · [protocol](V7_PILOT_PROTOCOL.md) | No fixed points. Avoid selecting on training loss, one lucky checkpoint, or test data. These gates are diagnostic only. | U tie and no-promotion checks, X | Yes |
| LSD/SC Hann 1,024, hop 256, floor 1e−7. VGGish 16 kHz, 128-D, no PCA or last activation. CPU DNSMOS non-personalized | E · V6 local scorers, E01–E04 | Fixed diagnostics while official evaluation pipeline is missing. FAD uses pooled float64 covariance arithmetic. | U, D7 and I7 real backends | No |
| Symmetric relative error ≤ .05 per existing criterion | Project requirement, fixed outside model selection | Only under matched evaluation. No numeric acceptance on pre-training outputs. | Existing V6 reporting tests | No |

No parameter is classified as confirmed historical solely because it appears in an argument parser. The [blocker list](V7_REMAINING_BLOCKERS.md) identifies missing evidence.
