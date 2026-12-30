# V7 change log

**2026-12-30 · feature/neurosonic-reference-aligned-v7 · parent f288035**

V7 implements the reference architecture independently. The V7 source imports no author model or training module. Only the optional numerical tests load the isolated upstream checkout. Earlier code, configuration, audits, checkpoints and experiment directories remain intact.

## Reference and scope

The source of implementation decisions is the [Stage 02 matrix](OFFICIAL_CODE_ALIGNMENT.md), with the [frozen comparison](OFFICIAL_CONFIG_COMPARISON.json), [plan](V7_IMPLEMENTATION_PLAN.md) and [provenance](REFERENCE_PROVENANCE.md). Evidence is tied to [NeuroSonic v1](https://arxiv.org/html/2606.24087v1), [official code f71445d](https://github.com/Y-Research-SBU/NeuroSonic/tree/f71445d55a9614e24372013ae4f7d165281c5e18) and [Cine model 4a5d269](https://huggingface.co/Y-Research-Group/NeuroSonic/tree/4a5d269c66fda5f76ac4268b38f339c52f769529/neurosonic_cine). Public model and flow behavior, state-dict naming and diagnostic defaults are reference-derived. The paper-only V6 interpretation is retained at `63dd3dc`, the independent baseline at `8809336`.

## Files added

| File | Purpose and behavior change |
|---|---|
| [Configs/cinebrain_v7.json](../Configs/cinebrain_v7.json) | Fixed Cine dimensions, diagnostic reference options and bounded experiment recipes. No claim of recovered historical flags. |
| [Src/v7_model.py](../Src/v7_model.py) | Replaces the V6 100+100 fixed-position design with 50+250 learned-position tokens. Implements the raw clock, packed attention, RMS modulation, gated FF and modulated decoder. |
| [Src/v7_flow.py](../Src/v7_flow.py) | Time-first sampling, matched scaled prior and target, mean velocity L1 and finite reference endpoint. |
| [Src/v7_release.py](../Src/v7_release.py) | Diagnostic-only SHA-256 and restricted state loading with complete strict assignment. |
| [Src/v7_data.py](../Src/v7_data.py) | Uses the existing local TAR reader, validates exact index membership and exposes explicit transform modes. |
| [Src/v7_evaluation.py](../Src/v7_evaluation.py) | Matched and deranged EEG generation, V6 spectral functions and real local perceptual backends. |
| [Src/v7_training.py](../Src/v7_training.py) | Fresh model creation, AdamW, fractional schedule, two EMA tracks, snapshots, comparison gates. |
| [Scripts/run_v7.py](../Scripts/run_v7.py) | Bounded train and CPU inference entry points with separate release and experiment paths. |
| [Scripts/check_v7_data.py](../Scripts/check_v7_data.py) | Checksums, clip statistics, known-noise SNR and real backend sanity. |
| [Scripts/overfit_v7.py](../Scripts/overfit_v7.py) and [Scripts/pilot_v7.py](../Scripts/pilot_v7.py) | Explicit next-stage commands, read-only by default. |
| [Tests/test_v7.py](../Tests/test_v7.py) | Mathematical, data, safety, scheduler and reduced synthetic experiment tests. |
| [Tests/test_v7_reference.py](../Tests/test_v7_reference.py) | Full-weight reference comparison plus reduced fresh initialization and optimizer controls. |
| [V7_PARAMETER_REGISTRY.md](V7_PARAMETER_REGISTRY.md), [V7_PARITY_RESULTS.md](V7_PARITY_RESULTS.md), [V7_REMAINING_BLOCKERS.md](V7_REMAINING_BLOCKERS.md), [V7_PILOT_PROTOCOL.md](V7_PILOT_PROTOCOL.md) and this log | Parameter decisions, measurements, outstanding dependencies and next-stage commands. |

## Disposition of all 34 findings

**15 RESOLVED · 17 BLOCKED · 2 NOT APPLICABLE**. RESOLVED refers to the specified implementation behavior. BLOCKED includes cases where a configurable mechanism works but run or protocol evidence needed for the finding is absent. NOT APPLICABLE identifies functionality outside the requested conditional CPU verification. A reference default is never evidence of its use in the published run.

| ID | Stage 02 finding | Status | V7 action or dependency |
|---|---|---|---|
| D01 | Pair lookup and storage | BLOCKED | Local triplet membership, stimulus routing and every available pair's bytes verified. No official paired reader for raw I/O equivalence. |
| D02 | Subject assignment | BLOCKED | Retained 1–4 / 5 / 6 and rejected test access in the pre-training loader. Official folds unavailable. |
| D03 | EEG preprocessing and channels | BLOCKED | Raw shapes and leading 64 verified on subject 1. Electrode identities and upstream history unavailable. |
| D04 | EEG normalization | BLOCKED | Configurable clip, training statistics and raw EEG modes tested. Historical statistics and convention missing. |
| D05 | Audio gain | BLOCKED | Explicit peak, RMS and raw gain paths tested. Training-time gain and evaluation domain missing. |
| E01 | Published spectral metrics | BLOCKED | Executable V6 spectral scorers retained. Reference STFT and table reducer missing. |
| E02 | FAD extractor and input | BLOCKED | Real VGGish frames verified. Paper feature extractor and conversion path unconfirmed. |
| E03 | FAD covariance and score | BLOCKED | Diagnostic FP64 FAD and identity checks retained. No scorer selection from the published run. |
| E04 | DNSMOS | BLOCKED | Real CPU DNSMOS reference and prediction verified. Historical windows and calibration unknown. |
| E05 | Sampling, output IDs and aggregation | BLOCKED | Pilot keeps ordered IDs, per-clip scores and fixed validation membership. Benchmark aggregation and repeats unknown. |
| E06 | Timing and inference precision | NOT APPLICABLE | No matched hardware timing benchmark in local pre-training verification. GPU precision and latency remain untested. |
| E07 | Selection and resume | BLOCKED | Explicit raw/EMA checkpoint choices and diagnostic gates implemented. Paper selection and epoch unknown. |
| K01 | State format and model factory | RESOLVED | Restricted model-only import with strict verification of all 243 tensors. Fresh run snapshots have a separate schema. |
| A01 | EEG frames and projection | RESOLVED | Contiguous 80-sample EEG frames, two learned projections and GELU. Hooked input and output compared. |
| A02 | Audio patching | RESOLVED | 256-sample audio patches, pad/trim handling, 250 tokens. Exact common frames. |
| A03 | Position and modality | RESOLVED | Learned positions and types with EEG first. Joint input checked directly. |
| A04 | Time embedding | RESOLVED | Raw-time sinusoidal features and two-layer SiLU time MLP. |
| A05 | Residual normalization and modulation | RESOLVED | Learned RMS norms, shift-first chunks, unit scale offset and residual gates. |
| A06 | Attention and Q/K | RESOLVED | Packed biased QKV, per-head RMS and FP32 logits. All 16 attention outputs checked. |
| A07 | Gated feed-forward network | RESOLVED | SwiGLU effective width 2,730, fused width 5,460, projected after gated dropout. |
| A08 | Decoder and final modulation | RESOLVED | Time-modulated final RMS head on audio suffix, reshape and crop. |
| A09 | Initialization | RESOLVED | Seeded reduced initialization matched the reference. Fresh zero-output and identity tests passed. |
| A10 | Dropout | BLOCKED | Correct middle mask and shared FF/projection dropout tested. Paper describes enabled dropout. Actual rates unknown. |
| F01 | Gaussian prior and sampling order | BLOCKED | Prior scaling applied once throughout. Unit and .3 paths implemented. Actual run scale unresolved. |
| F02 | Time distribution | BLOCKED | All three sampler implementations verified on paired seeded draws. Run law and parameters unknown. |
| F03 | Velocity target and denominator | RESOLVED | Reference floor, scaled target and late velocities tested through t=1. Epsilon remains configurable. |
| F04 | L1 reduction | RESOLVED | Coordinate mean replaces V6 waveform sum. Full-model scalar and parameter gradients verified. |
| F05 | Condition dropout and CFG | NOT APPLICABLE | Conditional-only default requires no CFG or dropout extension. No extra spectral objective. |
| S01 | Start state and RNG | RESOLVED | Explicit fixed noise and GT-independent zero start. Shared initial state verified. Historical RNG seed unknown. |
| S02 | Heun grid and terminal prediction | RESOLVED | 100 inclusive nodes, 99 Heun predictor/corrector pairs and a separate terminal prediction verified. |
| T01 | Batching and precision | BLOCKED | Bounded single-device batching, tail policy and accumulation implemented. Actual world size and precision unverified. |
| T02 | AdamW and decay groups | RESOLVED | AdamW beta and parameter groups aligned. One common-gradient update and both moments compared. Run decay unknown. |
| T03 | LR and cadence | BLOCKED | Pre-update fractional scheduler and configurable warmup implemented and tested. Cine LR arguments missing. |
| T04 | EMA tracking and evaluation | BLOCKED | Dual EMA updates and explicit branch reload verified. Actual decay pair and selected weights missing. |

## Interpretation

The strict import resolves the structural obstacle to using the released network for diagnosis. It is excluded from training initialization. The empirical controls, gate logic, seeded RNG streams, numerical tests and real-data checks are local engineering decisions. Reference-specific behavior differs from the paper at the residual normalization, possible prior scale, dropout defaults and interpretation of 100 solver steps. These differences remain visible in the parameter register. Neither a passing CPU comparison nor a future pilot promotion changes the matched-protocol ±5% criterion.

Reference attribution follows the upstream [MIT license](https://github.com/Y-Research-SBU/NeuroSonic/blob/f71445d55a9614e24372013ae4f7d165281c5e18/LICENSE). The local perceptual dependencies and data retain their own terms.
