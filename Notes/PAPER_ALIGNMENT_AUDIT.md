# Re-Neurosonic paper alignment audit

**Verdict — BLOCKED for a matched-protocol claim.** The configured CineBrain partition holds out the test subject. It reuses every test stimulus in training. The latter limits what the result demonstrates about novel stimuli. The [NeuroSonic v1 paper](https://arxiv.org/html/2606.24087v1) requires subject separation and gives no stimulus-disjoint rule. Preprocessing history, exact folds, metric implementations and the statistical unit behind the reported deviations remain unresolved. The saved V4 and V5 numbers also lie outside the symmetric bands, even as an informal comparison.

**Audit boundary.** 2026-12-29 · `8809336297310c7782743a0308eccdcd518220ae` · CineBrain main model only. The [paper](#source) is the sole authority for requirements. No author code, external reference implementation, cited protocol, response or newer revision was used. Local dataset manifests describe the inputs. Repository notes identify the origin of choices only. All line references are 1-based. Paths under `datasets/` and `outputs/` are local observations outside the commit. No training, checkpoint loading, test regeneration, data preparation or historical edits were performed.

**Acceptance remains ±5% relative error under the matched paper evaluation protocol.** For paper mean `p` and estimate `y`, test `abs(y - p) / abs(p) <= 0.05` at full precision, in either direction. This is the project criterion. Metric arrows describe preference. Published standard deviations do not change the tolerance. No new pass count, combined score, target set or timing rule is introduced.

## Prioritized discrepancy matrix

The 68 detailed rows contain **23 MATCH**, **8 MISMATCH**, **27 UNSPECIFIED** and **10 BLOCKED** findings. The eight discrepancies span table coverage (E07–E08), historical comparison logic (E11), changes to the objective (Q11b–c), pilot scheduling (T07) and inference (H02–H03). They do not represent eight independent causes of score differences.

| Priority | Finding | Status | Consequence and first action |
|---|---|---|---|
| P0 · data | D02–D08 · history of the EEG arrays, channel map and clock alignment | BLOCKED | Establish what was done upstream before considering any filtering, channel changes or time shifts. |
| P0 · split | D09–D11 · disjoint subjects, exact benchmark allocation unknown | MATCH for separation, UNSPECIFIED for IDs and overlap | Preserve the split. Report all 5,400 shared test stimuli and withhold fold parity. |
| P0 · evaluation | E01–E13 · scoring details, aggregation and selection evidence | BLOCKED for equivalence | Recover the evaluation record and identify the repeat unit. Preserve waveform units and separate selection from scoring. |
| P0 · reporting | E08, E11 · missing dispersion and one-sided comparisons | MISMATCH | Produce a separate two-sided comparison only. Keep the historical flags intact. |
| P1 · objective | Q11b–Q11c · clipped velocities in V3–V5 and extra V5 loss | MISMATCH | Separate the unmodified velocity objective from these experimental variants. |
| P1 · inference | H02–H04 · final Euler interval and altered field | MISMATCH against literal solver and field | Count both slopes. A finite endpoint convention is still unresolved. |
| P2 · implementation | A01–A10, T01–T09 · architecture choices, run evidence and pilot exceptions | UNSPECIFIED for choices, MISMATCH for pilot schedule | Keep choices documented. Do not use diagnostic pilots as evidence of full training. |

[Dataset](#dataset-and-normalization) · [Evaluation](#evaluation-and-acceptance) · [Equations](#equations-1-through-11) · [Architecture](#architecture-and-conditioning) · [Training](#training-and-ema) · [Inference](#heun-inference) · [Checklist](#implementation-checklist) · [Verification](#executable-verification)

### How to read the evidence

- **MATCH** covers the stated property at the cited path. It does not certify an entire run. **MISMATCH** means a demonstrable difference from an explicit formula, procedure, reporting format or the separately identified project rule.
- **UNSPECIFIED** means v1 cannot choose between the alternatives. There is no required parameter change. **BLOCKED** means a concrete claim needs unavailable provenance, artifacts or protocol details. Missing in-repository processing does not establish missing upstream processing.
- **P** denotes a paper statement. **R** denotes a reference-derived choice as attributed by the repository. **I** denotes an independent assumption or engineering convention. **X** denotes an experimental change. **Data** denotes a package fact. Each row separates the paper statement from the evidence. Only an explicit conflict warrants a correction to the corresponding method.
- For **every row**, run `inspect_alignment ID` from [verification](#executable-verification) to display the exact source and compare the indicated behavior. In the final column, **P** checks provenance, **D** checks data, **R** recomputes results, **M** checks metrics and EMA, **A** checks architecture and **F** traces flow matching. These letters name executable checks independently of the origin labels in the implementation column. A missing artifact or undocumented paper setting cannot be resolved by a successful local test.

### Which path was audited

| Label used here | Actual entry points and boundaries |
|---|---|
| Base / V1 | `Scripts/run_training.py:382-400` and `Scripts/run_training.py:442-450` use `Src/neurosonic.py:14-47` and `Src/train.py:289-339` with `Configs/cinebrain_full.json:4-69`. `Scripts/run_evaluation.py:42-68` loads EMA. The separate `Configs/cinebrain_pilot.json:21-38` and `Configs/cinebrain_debug.json:4-38` describe short checks. |
| Corrected / extended pilots, called V2 here | `Scripts/run_corrected_pilot.py:107-159` and `Scripts/run_extended_pilot.py:107-174` reuse the full config, subsets and scale. This is a working mapping. The commit has no dedicated V2 config or result summary binding a particular historical run to this name. |
| V3 | `Scripts/run_v3.py:18-27` and `Scripts/run_v3.py:215-247` use the base network with `Src/v3.py:7-60`. |
| V4 | `Scripts/run_v4.py:18-26` and `Scripts/run_v4.py:238-250` use `Src/v4_model.py:7-40` and V3 loss and solver. `Scripts/finish_v4.py:56-89` selects the stored validation winner. |
| V5 | `Scripts/run_v5.py:18-27` and `Scripts/run_v5.py:245-257` use `Src/v5.py:10-99` and the V4 scheduler. `Scripts/finish_v5.py:56-110` selects checkpoint and guidance on validation. |

These labels describe code paths. The tracked results are `Results/independent_reproduction/v4_summary.json:1-75`, `Results/independent_reproduction/v5_summary.json:1-83` and two text histories. There are no corresponding tracked V1–V3 final summaries to rescore here. Older diagnostics, the generic velocity-network solver and synthetic examples are outside the main result path. The experiment-specific JSON sections are read separately by the versioned runners. `Src/config.py:339-383` alone loads only the common fields.

## Dataset and normalization

Priority P0. The local pair-index check covers six subjects. The signal check covers the entire audio archive and only the EEG files physically present. The two levels of evidence must stay separate.

| ID | Paper requirement or limit | Implementation and evidence | Status | Potential impact | Minimum correction or evidence needed | Check |
|---|---|---|---|---|---|---|
| D01 | §3.1 and Tables 1–2 report CineBrain and EAV separately. This row tests the CineBrain dataset identity only. The 48 subjects, approximately 60 h and 49,200 pairs are combined figures. EAV has 42 participants. | Data · CineBrain only, pinned revision `ba1498dab4e4c3e18d10b7ee6e957f4dcdfc4e6a`. Six IDs × 5,400 = 32,400 pair windows, nominal 36 subject-hours. 8,100 distinct audio IDs. `Configs/cinebrain_full.json:40-61`, `Src/data_integrity.py:116-171`. | MATCH | Applying combined totals to Cine would create a false deficit. | Keep the Cine scope and use the Cine rows. No EAV, baseline or ablation expansion. | D · counts |
| D02 | §§3.1–3.2 require the original dataset protocol. v1 gives no package revision or file hashes. | Data · preparation checks revision, sizes and available hashes, then inspects 20 examples per available subject. `Scripts/prepare_dataset.py:57-75`, `Scripts/prepare_dataset.py:129-156`, `Scripts/prepare_dataset.py:238-278`. The local index has a recorded hash check at `outputs/cinebrain_full/dataset_report_metadata.json:37-41`. Only EEG 1 and the audio TAR are present. `datasets/cinebrain/package_manifest.json:1-44`, `outputs/cinebrain_full/dataset_report_local-check.json:38-46`. | BLOCKED | A valid archive cannot prove signal processing or identify the files used in past runs. | Locate the existing full preparation record, statistics and archive digests for the run. Keep unverified subjects explicit. | D, P · hash and inventory |
| D03 | §3.1 requires MRI artifact correction where applicable. CineBrain includes concurrent fMRI. | Data · the package describes merged preprocessed segments. The loader reads NPY and selects rows. No MRI-correction step or per-record applicability log is evident. `datasets/cinebrain/README.md:14-22`, `Src/dataset.py:179-223`, `Scripts/prepare_dataset.py:260-302`. | BLOCKED | Residual scanner artifacts could dominate the EEG. Repeating correction could distort it. | Require segment-linked upstream correction or documented inapplicability. | P · MRI history |
| D04 | §3.1 specifies a 0.1–30 Hz band-pass. | Data · no band-pass in the loader or statistics code. `Src/dataset.py:179-223`, `Src/preprocessing.py:4-61`. | BLOCKED | Passband affects drift and signal content. | Verify both edges in the upstream record. Do not infer filter order, phase or processing order. | P · passband record |
| D05 | §3.1 specifies a 50 Hz notch. | Data · no local notch or upstream filter settings in the checked metadata. `Src/dataset.py:179-223`, `datasets/cinebrain/README.md:18-24`. | BLOCKED | A weak 50 Hz spectral component cannot identify the procedure after low-pass filtering. | Verify the recorded notch stage before any reprocessing. | P · notch record |
| D06 | §3.1 calls for ICA removal of ocular, muscular and cardiac components. | Data · range and finiteness checks only for this purpose. `Src/preprocessing.py:64-143`, `Src/dataset.py:189-223`. | BLOCKED | Non-neural components may drive conditioning. | Obtain upstream ICA provenance covering all three classes. No component count or threshold can be deduced. | P · ICA record |
| D07 | §§3.1–3.2 defer windows and channel counts to dataset protocols. No Cine row names, sample rates or numerical window length are printed. | Data/I · 69 or 70 × 4,000 accepted, first 64 rows retained as float32. Config assumes 1 kHz and 4 s. SoundFile requires mono 16 kHz × 64,000 samples. `Src/dataset.py:189-205`, `Src/dataset.py:225-257`, `Configs/cinebrain_full.json:45-48`. Package says five 0.8 s pieces per EEG window, `datasets/cinebrain/README.md:18-22`. | BLOCKED | Shape alone cannot identify EEG vs auxiliary rows, montage order or clock rate. | Verify channel names and order for both layouts and acquisition rate against provenance. Preserve current selection until evidence supports a change. | D, P · layout counts and channel map |
| D08 | §3.1 requires synchronized stimulus audio, including environmental sounds, and matching EEG segments. | Data · NPZ triples resolve one EEG file and one WAV, with no speech extraction. `Src/dataset.py:97-122`, `Src/dataset.py:162-187`, `Src/dataset.py:225-246`. All triples obey the local offset map in `datasets/cinebrain/eeg_audio_paired/pairing_config.json:10-27`. Bounds in `Src/data_integrity.py:131-171` alone would allow wrong permutations. | BLOCKED | Correct file IDs and equal durations do not prove acquisition-time alignment, especially at joins. | Compare original run IDs and start/end times, five-piece continuity and stimulus clock at boundaries. Keep the map unless a discrepancy is evidenced. | D, P · index equality and timestamp coverage |
| D09 | §3.1 requires test subjects to be unseen in training. | P · train 1–4, validation 5, test 6, respectively 21,600 / 5,400 / 5,400 pairs. Config rejects intersections. Training builds train and validation only. `Src/config.py:158-180`, `Scripts/run_training.py:87-154`, `Scripts/finish_v4.py:61-82`, `Scripts/finish_v5.py:61-103`. | MATCH | Satisfies the subject boundary at the inspected paths. | Retain the disjointness assertion and current split. | D · sets and sizes |
| D10 | §3.1 gives no ID list, validation fraction, fold rotation, seed or run count. | I · a single fixed split is shared across all six JSON configs. `Configs/cinebrain_full.json:49-61`, `Src/data_integrity.py:175-203`. V4 and V5 report subject 6 only. `Results/independent_reproduction/v4_summary.json:3-11`, `Results/independent_reproduction/v5_summary.json:3-19`. | UNSPECIFIED | A single subject can differ from a multi-subject estimate. | Record this as one holdout. Do not invent leave-one-out folds or change the partition. | D, R · compare IDs |
| D11 | §3.1 makes no requirement for novel audio, film or session. | Data · train covers 8,100 unique stimuli. Train/validation and train/test intersections are each 5,400. Validation/test share 2,700. `Src/data_integrity.py:203-252`, `outputs/cinebrain_full/dataset_report_local-check.json:6-37`. | UNSPECIFIED | Familiar stimuli may help memorization or checkpoint selection. This does not show a test subject entered training. | Disclose overlap. No stimulus repartition or deduplication across splits. | D · intersections |
| D12 | §§2.2, 3.1–3.2 give no EEG z-score rule or epsilon. | I · full train-only float64 channel moments over windows and time, population SD, float32 storage, `(E−μ)/(σ+1e−8)`. Checks subjects, revision, shape and positive SD on load. `Scripts/prepare_dataset.py:282-314`, `Src/preprocessing.py:22-61`, `Src/preprocessing.py:194-247`, `Src/dataset.py:211-223`, `Scripts/run_evaluation.py:127-157`. | UNSPECIFIED | Channel scale affects attention. A different statistics file changes evaluation. | Keep the convention explicit and reuse the same training statistics. Verify historical file identity separately. | M, D · synthetic moments and file presence |
| D13 | §2.2 Eq. 3 fixes the noise distribution but gives no waveform gain, centering or RMS normalization. | I · base reads float32 waveform and sends it directly to the objective and metrics. `Src/dataset.py:225-257`, `Src/train.py:82-99`, `Src/evaluate.py:200-235`. | UNSPECIFIED | Local train-pair waveform RMS is 0.01461536 against unit-scale noise. This changes the effective signal-to-noise ratio. | Document units. No paper-mandated rescaling. | D, F · RMS and noise |
| D14 | §2.2 Eq. 3 does not specify the scale of X relative to unit Gaussian noise. | I/X · corrected pilot and V3–V5 compute or reuse reciprocal train-pair RMS, weighting each distinct WAV by its training multiplicity. `Scripts/compute_audio_statistics.py:24-40`, `Scripts/compute_audio_statistics.py:53-116`, `Scripts/run_corrected_pilot.py:124-139`, `Scripts/run_extended_pilot.py:132-141`, `Scripts/run_v3.py:55-70`, `Scripts/run_v5.py:55-69`. Scale reproduced as 68.42118623496707. Pilots use full training statistics before subsetting. | UNSPECIFIED | Different gain changes the learned field. Pilot statistics include training clips outside the pilot subset. | Keep the scale bound to the training split and checkpoint. Do not estimate it from validation or test. | D · 1,382,400,000 weighted samples |
| D15 | §3.2 compares generated and reference audio. v1 specifies no inverse transform, clipping or loudness policy. | I · scaled paths multiply targets, then divide predictions once before scoring against unscaled references. `Scripts/run_corrected_pilot.py:77-89`, `Scripts/run_corrected_pilot.py:164-168`, `Scripts/run_extended_pilot.py:77-89`, `Scripts/run_extended_pilot.py:190-194`, `Scripts/run_v3.py:81-86`, `Scripts/run_v3.py:161-170`, `Scripts/run_v4.py:159-170`, `Scripts/run_v5.py:81-86`, `Scripts/run_v5.py:161-172`. | UNSPECIFIED | Sending a scaled pilot checkpoint through the unscaled base evaluator would confound level-sensitive scores. | Verify exactly one inverse gain for scaled paths and none for base. Keep evaluators paired with their corresponding runs. | D, M · gain and spectral test |

**Observed package checks.** Both available TARs matched the local manifest SHA-256 and size. All 8,100 WAVs decoded with the expected rate, length and finite samples. Subject 1 had 5,130 arrays with 69 rows and 270 with 70, each 4,000 columns with finite retained values. The index uses `audio_idx = eeg_idx` for subjects 1, 2, 6 and for the first 2,700 windows of 3, 4, 5. The latter group adds 2,700 from EEG index 2,700 onward. `Scripts/audit_eeg_audio_alignment.py:14-27` and `Scripts/audit_eeg_audio_alignment.py:73-98` describe a separate envelope diagnostic. Its lag search cannot certify the clocks. No timing correction was inferred.

## Evaluation and acceptance

Priority P0. The main comparison uses the **Cine, Ours** rows of Tables 1 and 2. Table 3 is an ablation. Its Cine direct-waveform FAD of 32.23 is a different target experiment and must not replace 39.06. Table 2 ground truth is a useful check of the perceptual pipeline, separate from model performance.

| ID | Paper requirement or limit | Implementation and evidence | Status | Potential impact | Minimum correction or evidence needed | Check |
|---|---|---|---|---|---|---|
| E01 | §§3.1–3.3 and Tables 1–2 evaluate paired EEG-conditioned reconstruction on unseen people. | P · V4/V5 final paths use matching EEG and all 5,400 distinct test clips, with reference samples reserved for shape and scoring. `Scripts/finish_v4.py:66-89`, `Scripts/finish_v5.py:97-110`, `Scripts/run_v4.py:125-168`, `Scripts/run_v5.py:126-169`. Base supports matched, shuffled and zero conditions. `Src/evaluate.py:168-206`. | MATCH | Shuffled, zero or subset diagnostics measure a different task. | Retain only matched full-test scores for the main row. Keep the ordered ID manifest. | D, R · count and condition |
| E02 | §3.2 and Tables 1–2 require FAD, LSD, SC and seconds ↓, DNSMOS SIG, BAK and OVRL ↑. | P · final paths compute the seven named quantities. `Scripts/finish_v4.py:99-149`, `Scripts/finish_v5.py:120-170`, `Scripts/run_v5.py:169-189`. V3 CLI makes perceptual metrics optional at `Scripts/run_v3.py:224-232`. MAE, RMS ratio and P.808 are additional outputs. | MATCH | Names alone cannot establish metric equivalence. Optional omissions leave incomplete rows. | Preserve names and units, require evidence of all scoring phases for a complete report. Exclude auxiliary measures from paper targets. | R · keys and exit codes |
| E03 | §3.2, Table 1 specify FAD ↓. No backbone, weights, resampling, reference pool, pooling or covariance convention is specified. | I · VGGish at 16 kHz, PCA and activation off. Concatenate embeddings over 16-clip chunks per side, one CPU float64 Fréchet distance using sample covariance and PSD eigenvalue clipping. `Src/perceptual_metrics.py:33-105`, `Src/metrics.py:134-224`, `Scripts/finish_v5.py:120-139`, `requirements-eval.txt:1-6`. | UNSPECIFIED | Encoder, frame count and covariance alter the distance. One pooled value has no repeat SD. | Freeze encoder and weight identifiers, preprocessing, both clip lists and embedding counts. Keep the chosen settings provisional. | M, P · identical/shifted features and artifact inventory |
| E04 | §3.2, Table 1 specify LSD ↓ without its formula, transform or reduction. | I · centered Hann STFT, FFT/window 1,024, hop 256. Convert magnitude floored at 1e−7 with `20 log10`. Per frame take RMS of dB differences over frequency, then mean over frames, then clips. `Src/metrics.py:6-94`, `Scripts/run_v4.py:168-186`. | UNSPECIFIED | Silence, floor, window and order of means can substantially change LSD. | Record the exact convention. Require matching parameters or an authoritative scoring fixture for parity. | M · identical and double-gain audio |
| E05 | §3.2, Table 1 specify SC ↓ without a norm, denominator floor or pooling rule. | I · same magnitude STFT. Per clip compute Frobenius norm of magnitude difference divided by reference norm floored at 1e−7, then mean the ratios. `Src/metrics.py:96-132`, `Scripts/run_v5.py:169-187`. V5 training uses a separate penalty at `Src/v5.py:32-53`. | UNSPECIFIED | Quiet references can dominate. A pooled ratio differs from the mean of ratios. | Keep evaluation SC separate from training SC. Record the treatment of silence and reduction. | M · expected 0, 1 and finite silent-reference result |
| E06 | §3.2 and Table 2 specify DNSMOS SIG, BAK, OVRL ↑. Model revision, internal window handling and calibration are absent. | I · TorchMetrics, non-personalized, 16 kHz, CPU, batch 8 within outer chunks of 32. Maps columns 0–3 to P.808, SIG, BAK, OVRL. `Src/perceptual_metrics.py:108-197`, `Scripts/finish_v5.py:143-157`. TorchMetrics lacks a pin in `requirements-eval.txt:3-7`. | UNSPECIFIED | A changed model, 4 s clip handling or column mapping changes perceptual scores. | Record package and model hashes, short-clip policy and returned column semantics. Retain P.808 separately. | M, P · stub routing only and asset record |
| E07 | Table 2 also reports Cine GT SIG 2.41, BAK 1.75 and OVRL 1.67. | P · reference audio is retained for FAD, DNSMOS processes generated audio only. `Scripts/finish_v4.py:83-89`, `Scripts/finish_v4.py:122-136`, `Scripts/finish_v5.py:104-110`, `Scripts/finish_v5.py:143-157`, `Scripts/run_evaluation.py:355-366`. | MISMATCH | The reported table lacks a reference control for scale and backend differences. | For Table 2 coverage, score the same held-out references once with identical settings in a separate report. No target gain adjustment or new acceptance test. | P, R · inspect DNSMOS input and missing GT fields |
| E08 | Tables 1–2 display mean ± SD for the six learned quality metrics. Time and GT are single entries. | P · V4/V5 final summaries keep only scalars. Each finish script drops DNSMOS SD. Each computes FAD once. `Scripts/finish_v4.py:115-149`, `Scripts/finish_v5.py:136-170`, `Scripts/run_v5.py:186-189`. Base computes clip SD for LSD/SC/time at `Src/evaluate.py:293-337`. | MISMATCH | Cannot reproduce the reported dispersion. Clip SD and variation across estimates have different meanings. | Preserve available per-clip and per-run records, then compute mean and SD at the confirmed level. Leave unestimable SD missing. | R, P · report fields and available replicates |
| E09 | §§3.1–3.3, Tables 1–2 give no repeat count, folds, noise seeds, weighting or SD estimator. | I · one fixed subject, one evaluation seed 10042 in V3–V5, pooled FAD, clip means, DNSMOS intermediate sample SD. `Configs/cinebrain_v3.json:85-89`, `Configs/cinebrain_v5.json:85-89`, `Scripts/run_v5.py:142-151`, `Src/perceptual_metrics.py:178-197`. | UNSPECIFIED | Even a correct clip mean need not equal a fold- or subject-weighted mean. | Document the unit and weighting. Do not assume the paper averaged seeds, subjects or clips. | R · inspect the available summary levels |
| E10 | §3.2, Table 1 give seconds ↓. No timing boundary, warm-up, inference hardware, denominator or batching protocol is supplied. | I · base excludes a warm-up, synchronizes and apportions elapsed time per clip, batch 1 by default. Versioned paths time generation plus inverse scale, CUDA sync, elapsed/batch, no explicit warm-up in evaluate, batch 4 despite common batch 1. `Src/evaluate.py:120-141`, `Src/evaluate.py:186-214`, `Src/evaluate.py:245-255`, `Configs/cinebrain_v5.json:63-68`, `Configs/cinebrain_v5.json:85-87`, `Scripts/run_v3.py:145-176`, `Scripts/run_v4.py:144-175`, `Scripts/run_v5.py:145-176`. | UNSPECIFIED | Amortized seconds per clip can differ from single-clip latency. V5 validation precedes final timing. | Record hardware, precision, warm-up, included operations, batch and denominator. Keep timing comparability open. | R, P · inspect timing boundary and runtime records |
| E11 | Project rule only, applied to Tables 1–2 after protocol match. ±5% is two-sided. | I · `Scripts/finish_v4.py:17-19`, `Scripts/finish_v4.py:150-163`, `Scripts/finish_v5.py:17-19` and `Scripts/finish_v5.py:171-184` use ≤105% for lower and ≥95% for higher on six quality metrics. Time is reported separately. V5 marks all three DNSMOS values true at `Results/independent_reproduction/v5_summary.json:59-79`. | MISMATCH | A large overshoot in the preferred direction can receive a true directional flag. | Never use the stored directional flags as acceptance. Derive symmetric errors from unrounded values in a separate comparison. | R · contrast both flags |
| E12 | §3.2 reports 400 training epochs. It gives no checkpoint selection metric, validation size or required evaluation epoch. | I/X · base picks lowest EMA validation loss. V3/V4 use matched SC on 16 scheduled validation clips. V5 screens 32 by `max(SC/0.672,LSD/14.952)` and compares best/latest × guidance 1, 1.5, 2 on 128 validation clips. `Src/train.py:398-427`, `Scripts/run_v3.py:275-281`, `Scripts/run_v4.py:277-283`, `Scripts/run_v5.py:194-196`, `Scripts/run_v5.py:284-290`, `Scripts/finish_v5.py:69-103`. | UNSPECIFIED | Early winners and small validation panels affect estimates. Spectral selection is separate from acceptance. | Disclose selection and evaluated epoch, keep selection on validation. Do not substitute epoch 400 or select by test scores. | R, P · training epoch vs selected epoch |
| E13 | Project prerequisite for comparing Tables 1–2 · the evaluation protocol must match. | I · historical summaries identify checkpoints and scores but the corresponding full artifacts, ordered per-example reports and run metadata are unavailable here. `Results/independent_reproduction/v4_summary.json:2-28`, `Results/independent_reproduction/v5_summary.json:2-36`, `Scripts/run_v5.py:58-70`, `Scripts/finish_v4.py:69-82`. | BLOCKED | Cannot independently replay or attest to the original protocol. | Bind archived config, statistics, checkpoint, evaluation IDs, waveforms, backend and aggregation evidence before a parity claim. Mark unresolvable paper details explicitly. | P, R · compare inventory to selections |
| E14 | §3.3 Figs. 2–3 provide waveform, mel and PSD illustrations. No PSD estimator or acceptance threshold is given. | I · base computes mean Welch density with 1,024-sample Hann, 50% overlap. V4/V5 final paths save waveforms and scalar metrics. `Src/metrics.py:226-254`, `Src/evaluate.py:344-418`, `Scripts/run_evaluation.py:380-390`, `Scripts/finish_v5.py:101-110`. | UNSPECIFIED | Qualitative agreement cannot validate a metric implementation. | Keep any visual checks descriptive and outside the criterion. | Inspect E14 · trace the PSD call |

### Separate numerical check of the archived summaries

Signed error is `100 × (estimate − paper mean) / paper mean`. Bands below use the paper mean alone. Values are rounded for display. Time is shown for transparency in its original separate role. **Formal acceptance is BLOCKED.** Neither saved run falls within the numeric band on any of the six quality means. V5's high DNSMOS values are outside on the upper side. Its recorded mean RMS ratio is 0.0840 versus V4's 0.7601, which warrants checking levels and the reference control. This observation does not identify a cause.

| Cine measure | Paper mean ± SD | Symmetric band | V4 value (error) | V5 value (error) |
|---|---:|---:|---:|---:|
| FAD ↓ | 39.06 ± 0.52 | 37.107–41.013 | 42.971892 (+10.02%) | 46.409021 (+18.81%) |
| LSD ↓ | 14.24 ± 0.31 | 13.528–14.952 | 17.062693 (+19.82%) | 17.472064 (+22.70%) |
| SC ↓ | 0.64 ± 0.04 | 0.608–0.672 | 1.107771 (+73.09%) | 0.988457 (+54.45%) |
| SIG ↑ | 1.95 ± 0.04 | 1.8525–2.0475 | 1.205219 (−38.19%) | 2.401722 (+23.17%) |
| BAK ↑ | 1.64 ± 0.04 | 1.558–1.722 | 1.346626 (−17.89%) | 3.370542 (+105.52%) |
| OVRL ↑ | 1.44 ± 0.01 | 1.368–1.512 | 1.121298 (−22.13%) | 1.875825 (+30.27%) |
| Time ↓, s | 0.86 | 0.817–0.903 | 0.713887 (−16.99%) | 0.687282 (−20.08%) |

Inputs for check R are `Results/independent_reproduction/v4_summary.json:2-28` and `Results/independent_reproduction/v5_summary.json:2-36`. Both report training through epoch 400 and 5,400 held-out pairs. The **evaluated** EMA checkpoints are epoch 5 for V4 and epoch 1 with guidance 1.0 for V5. No evidence here makes the choice of those epochs a paper violation.

## Equations 1 through 11

Priority P1 for the objective and P2 for the matching structure. Symbols below use `X` for clean audio in the run's chosen units, `ε` for initial noise and `X̂` for the predicted clean waveform. Eqs. 1–2 introduce general flow matching. Eqs. 3–11 and the surrounding definitions give the conditional implementation. The active path matters when a generic helper has a similar name.

| ID | Paper requirement or limit | Implementation and evidence | Status | Potential impact | Minimum correction or evidence needed | Check |
|---|---|---|---|---|---|---|
| Q01 | §2.1 Eq. 1 · `x(t)=(1−t)x₀+t x₁`, pair velocity `x₁−x₀`, ODE derivative given by the learned field. | P · broadcast time, linear interpolation, exact pair difference. `Src/flow_matching.py:29-31`, `Src/flow_matching.py:64-98`, `Src/objectives.py:101-126`. Learned field integration examined in H01–H04. | MATCH | Reversing endpoints would reverse transport. | Retain prior-to-data order. | F · compare interior states and slopes |
| Q02 | §2.1 Eq. 2 · expected L1 norm of learned velocity minus the pair velocity. | P · base calls `l1_velocity_loss`, sums absolute coordinates and averages examples. `Src/flow_matching.py:46-62`, `Src/objectives.py:122-132`, `Src/train.py:91-99`. The MSE helper at `Src/flow_matching.py:34-43` is outside this route. | MATCH | Auditing the unused MSE helper would misclassify training. | Preserve the active L1 path. See Q11 for variants. | F · manual L1 equality |
| Q03 | §2.2 Eq. 3 · `ε ∼ N(0,I)`, `z(t)=tX+(1−t)ε` with paired EEG. | P · standard normal draws and common interpolation in `Src/flow_matching.py:3-4`, `Src/objectives.py:88-113`, `Src/v3.py:21-28` and `Src/v5.py:59-68`. V5 condition masking is separate, Q11d. | MATCH | Keeps the corruption path linear for the chosen units. | Retain independent Gaussian noise and paired indices. | F · supplied noise and interpolation |
| Q04 | §2.2 Eq. 4 · non-overlapping patches of EEG and acoustic state, vectorized and separately projected to shared width d. | P · equal unfold size/stride, EEG rearranged to patch × (channel,time), separate encoders. Audio input is `z(t)` as specified near Eq. 10. `Src/tokenization.py:5-63`, `Src/tokenization.py:96-105`, `Src/tokenization.py:141-155`, `Src/neurosonic.py:151-155`. | MATCH | Avoids feeding clean speech as an input. | Retain patch order and disjoint coverage. | A · slice, dimensions and round trip |
| Q05 | §2.2 Eq. 5 · add modality-specific learned offsets and position terms to both streams. | P · two trainable parameters plus per-stream positions. `Src/tokenization.py:107-125`, `Src/tokenization.py:157-165`, `Src/embeddings.py:49-66`. | MATCH | Encodes modality and temporal index. | Keep both additions. See A02 for ambiguity about position learning. | A · compare explicit token sums |
| Q06 | §2.2 Eq. 6 · stack EEG then acoustic tokens into `(N_E+N_A) × d`. | P · EEG-first concatenation on token axis and acoustic suffix readout. `Src/tokenization.py:167-173`, `Src/neurosonic.py:162-174`. Fig. 1 sketches audio first. The indexed equation defines the order used here. | MATCH | A swap without changing extraction would decode EEG tokens. | Preserve the equation and corresponding slice together. | A · compare both portions |
| Q07 | §2.2 Eq. 7 · `Z′=Z+g_msa·MSA(AdaLN(Z,t))` with `AdaLN(U,t)=γ(t)⊙LN(U)+β(t)`. | P · affine-free pre-LN, time-derived scale and shift, attention and gated residual. `Src/transformer.py:224-236`, `Src/transformer.py:267-277`, `Src/transformer.py:325-355`. | MATCH | Preserves the ungated skip and time-dependent attention input. | Retain the order and direct scale convention. | A · reconstruct the first residual |
| Q08 | §2.2 Eq. 8 · add gated `MLP(AdaLN(Z′,t))` to the updated state `Z′`. | P · second pre-LN operates on the attention result, with separate modulation and residual gate. `Src/transformer.py:330-337`, `Src/transformer.py:357-373`. | MATCH | Normalizing the old state would change the block. | Preserve the second residual input. | A · reconstruct full block |
| Q09 | §2.2 Eq. 9 · each head uses `softmax(QKᵀ/√d_h)V` globally. Concatenate and apply output projection, `d_h=d/h`. | P · head splitting, explicit diagnostic and noncausal SDPA paths with the same scale, merge and output. `Src/transformer.py:42-51`, `Src/transformer.py:75-94`, `Src/transformer.py:127-170`. | MATCH | Permits full cross-modal attention. | Retain the unmasked joint sequence. | A · compare dense formula with SDPA |
| Q10 | §2.2 Eq. 10 · RMS-normalize Q and K within each head before attention. | P · separate RMSNorm over head width after splitting, V unchanged, then cast Q and K to V dtype. `Src/transformer.py:53-62`, `Src/transformer.py:109-125`. | MATCH | Headwise scaling controls logits. | Retain the normalization axis and placement. | A · manual per-head RMS |
| Q11a | §2.2 before Eq. 11 and Eq. 11 · `X̂=net(z,t,E)`, `v̂=(X̂−z)/(1−t)`, `v=(X−z)/(1−t)`, expected L1 of their difference. | P · base predicts clean audio, computes `v̂` in at least FP32 for `t<1`, uses `v=X−ε` by Eq. 3 and batch-mean L1. `Src/objectives.py:13-60`, `Src/objectives.py:108-145`, `Src/flow_matching.py:46-62`. | MATCH | Avoids subtractive cancellation in the target. | Keep the algebraic target and unmodified interior denominator. | F · compare both velocities and loss |
| Q11b | §2.2 Eq. 11 uses `1−t` throughout the interior. | R/X · V3/V4 replace it by `max(1−t,0.05)` in the canceled residual. V5 does likewise. `Src/v3.py:27-34`, `Scripts/run_v4.py:22-26`, `Src/v5.py:67-72`, `Configs/cinebrain_v3.json:70-73`. Origin recorded at `Notes/reproduction_specification_v3.md:7-10`. | MISMATCH | Changes relative weighting for `t>0.95` even away from the singularity. At 0.99 the factor is 20 versus 100. | For an Eq. 11 path use the base denominator for all sampled `t<1`. Retain clipped variants as experiments. | F · compare 0.5 and 0.99 |
| Q11c | §2.2 Eq. 11 defines the final objective as velocity L1. Table 3 treats direct waveform regression as an ablation. | X · V5 adds `0.15 × mean((1−t) × spectral penalty)` at FFT sizes 512 and 1,024, with normalized magnitude error and log1p term. `Src/v5.py:32-53`, `Src/v5.py:70-76`, `Configs/cinebrain_v5.json:95-101`. | MISMATCH | Alters the minimizing objective and gradients beyond a constant rescale. | Exclude the added term from the strict path. Keep V5 separately identified. | F · compare V5 with clipped L1 alone |
| Q11d | §2.2 conditions `net` on paired E. No classifier-free training or guidance procedure is specified. | X · V5 replaces EEG with zeros with probability 0.1 in training only, retaining the spectral objective in validation. `Src/v5.py:56-76`, `Scripts/run_v5.py:108-118`, `Configs/cinebrain_v5.json:95-97`. | UNSPECIFIED | Introduces unconditional examples and changes the conditioning distribution. | Separate the augmentation from a paired-only path. No dropout probability can be inferred for v1. | Inspect Q11d · training guard and mask |
| Q11e | §§2.1–2.2 Eqs. 2, 11 show a vector L1 norm. No implementation reduction option is given. | I · pilots divide by waveform length. V3–V5 use element means. `Scripts/run_corrected_pilot.py:164-168`, `Scripts/run_extended_pilot.py:190-194`, `Src/v3.py:29-34`, `Src/v5.py:67-72`. | UNSPECIFIED | Relative to a literal sum this is a constant 1/64,000 at fixed length, before the independent effects in Q11b–c. It changes gradient scale and clipping. | Use the base sum for literal norm equality. Label per-coordinate values and convert units for comparisons. No evidence of the authors' numerical reduction. | F · divide base loss by length before comparing |

**Algebra check.** For `t<1`, subtracting the two velocities cancels `z` exactly and yields `(X̂−X)/(1−t)`. Canceling the common state is valid. Replacing the denominator changes the objective in a time-dependent way. Separating this from the constant reduction factor prevents two different effects being attributed to the same cause.

## Architecture and conditioning

| ID | Paper requirement or limit | Implementation and evidence | Status | Potential impact | Minimum correction or evidence needed | Check |
|---|---|---|---|---|---|---|
| A01 | §2.2 Eq. 4 leaves patch lengths, flatten order and encoder internals open. | I · 40 EEG samples × 64 channels = 2,560 features, 640 audio samples, nominally 40 ms each. 100 tokens per stream, 200 × 1,024 joint shape. Affine encoders. `Configs/cinebrain_full.json:4-14`, `Src/config.py:256-294`, `Src/tokenization.py:54-63`, `Src/tokenization.py:96-105`. | UNSPECIFIED | Patch size controls temporal granularity, alignment and cost. | Keep divisibility and capacity checks. No exact patch size follows from v1. | A, R · shapes and config |
| A02 | §2.2 Eq. 5 requires position information. It gives no numerical encoding or unambiguous separate trainability rule for `p`. | I · separate fixed sinusoid buffers start at index 0 with base 10,000. Modality vectors start at zero in base/V3. `Src/embeddings.py:28-66`, `Src/tokenization.py:107-125`. | UNSPECIFIED | Shared local indices encode nominal temporal correspondence. Fixed and learned encodings differ. | Retain the distinction between trainable modality and fixed position. No forced embedding replacement. | A · buffers and parameters |
| A03 | §3.2 specifies 16 blocks, width 1,024, 16 heads, RMS-normalized attention and gated MLP at 4× expansion. | P · 64-dimensional heads and two 4,096-wide gate/value branches feeding a projection to 1,024. `Configs/cinebrain_full.json:8-11`, `Src/neurosonic.py:89-118`, `Src/transformer.py:42-62`, `Src/transformer.py:189-222`. V4/V5 inherit the stack. | MATCH | Preserves declared capacity and head geometry. | Retain the full configurations. Exclude debug dimensions from comparisons. | A, R · all block shapes |
| A04 | §3.2 enables attention, projection and feed-forward dropout only in the middle blocks. | P · layer-index predicate sets all three probabilities to zero outside the middle. SDPA explicitly disables dropout in evaluation. `Src/neurosonic.py:92-118`, `Src/transformer.py:140-165`, `Src/transformer.py:208-222`. | MATCH | Limits regularization to interior layers. | Retain the three-site mask and inference mode. | A · all 16 masks |
| A05 | §§2.2, 3.2 give no exact middle boundaries, dropout rates, MLP activation, biases, normalization epsilon or head parameter sharing rule. | I · zero-based blocks 4–11 use 0.1 at each site. SiLU gate times linear value, hidden dropout, affine projections, LN without affine, RMSNorm weights shared across heads separately for Q and K, epsilon 1e−6. `Configs/cinebrain_full.json:15-19`, `Src/transformer.py:22-73`, `Src/transformer.py:189-222`, `Src/transformer.py:253-287`. | UNSPECIFIED | Changes optimization and regularization without changing the stated topology. | Document these as choices. No inferred corrective values. | A · inspect widths, masks and norm axis |
| A06 | §2.2 Eqs. 7–8 and Fig. 1 require time conditioning via the layer-normalization parameters. | P · `t` embedded once per example, passed to every block. Each block maps the embedding to two sets of scale, shift and residual gate. `Src/neurosonic.py:83-87`, `Src/neurosonic.py:154-160`, `Src/transformer.py:296-337`. | MATCH | Each residual branch can adapt across the path. | Preserve modulation of both pre-normalized branches. | A · two times, six vectors and residuals |
| A07 | §2.2 specifies no time feature family, frequency count, scaling, gate shape or initialization. | I · `1000t`, 128 frequency pairs, period parameter 10,000, cosine/sine concatenation, linear 256→1,024, SiLU, linear 1,024→1,024. Each block uses SiLU then linear to 6d with channelwise gates broadcast over tokens. `Src/embeddings.py:76-140`, `Src/transformer.py:296-303`, `Src/transformer.py:325-370`. | UNSPECIFIED | Time resolution and initial gate magnitudes change optimization. | Keep these settings explicit. Do not infer them from another model. | A · embedding and broadcast shape |
| A08 | Eqs. 4–8 do not prescribe projection normalization or identity initialization. | X · V4 inserts LayerNorm after both encoders, initializes modality vectors with SD 0.02, zeros modulation output weights and biases except unit scales. V5 retains EEG LN and removes audio LN. `Src/v4_model.py:7-25`, `Src/v5.py:10-16`. | UNSPECIFIED | Initially zero gates make blocks identities. Patch LN can change amplitude cues. | Label adaptations separately. No evidence either initialization is required. | A · initial block identity and encoder outputs |
| A09 | Fig. 1b and §2.2 after Eq. 10 require decoding the clean acoustic state given `z(t),t,E`. | P · extract the acoustic suffix, map each token to a patch and reshape to the full waveform. `Src/neurosonic.py:126-181`, `Src/tokenization.py:176-194`. | MATCH | Produces one clean prediction per waveform coordinate before velocity conversion. | Preserve correspondence and output length. | A · reconstruct the waveform from tokens |
| A10 | Fig. 1b shows an audio decoder. No layer count, activation, final norm or linear-vs-MLP requirement is printed. | I/X · base through V4 use a linear 1,024→640 head. V5 uses linear 1,024→1,024, GELU, linear →640. `Src/neurosonic.py:120-124`, `Src/v5.py:17-19`. The motivation cited by `Notes/reproduction_specification_v5.md:8-9` is outside v1. | UNSPECIFIED | A nonlinear head changes capacity. A linear head is not a demonstrated bug. | Retain both as identified choices. Do not import the external claim as a requirement. | A · head type and output |

## Training and EMA

| ID | Paper requirement or limit | Implementation and evidence | Status | Potential impact | Minimum correction or evidence needed | Check |
|---|---|---|---|---|---|---|
| T01 | §3.2 specifies 400 epochs and batch size 32. | P · full and V3–V5 set epochs 400, batch and microbatch 32. 21,600/32 = 675 updates per complete epoch. `Configs/cinebrain_full.json:21-24`, `Scripts/run_training.py:164-177`, `Src/train.py:118-148`, `Scripts/run_v3.py:237-248`, `Scripts/run_v4.py:238-250`, `Scripts/run_v5.py:245-257`. | MATCH | Effective schedule fits the stated budget. Configuration alone cannot prove execution. | Keep the full schedule. Record realized epochs and updates independently. | R · load configs and check step counts |
| T02 | §3.2 describes completed 400-epoch training. | P · V4 text records epochs 21–400, V5 records 1–400. Both end at 270,000 updates. `v4_epoch_history.txt:1-2`, `v4_epoch_history.txt:379-381`, `v5_epoch_history.txt:1-5`, `v5_epoch_history.txt:399-402`. `Scripts/run_v3.py:194-203` defaults to pausing at 20. Same convention in `Scripts/run_v4.py:193-202` and `Scripts/run_v5.py:199-209`. | BLOCKED | V4/V5 completion is supported by end records, but early V4 history and base/V3 completion cannot be reconstructed from these files. | Obtain any missing historical records before claiming full execution for each path. Preserve pause behavior as a control. | R, P · exact epoch spans |
| T03 | §3.2 uses AdamW with cosine LR scheduling. | P · base and V3 use epoch-stepped CosineAnnealingLR. V4/V5 use AdamW and a cosine phase after warm-up. `Src/train.py:318-339`, `Src/train.py:419-420`, `Scripts/run_v3.py:241-246`, `Scripts/run_v3.py:268-272`, `Scripts/run_v4.py:243-245`, `Scripts/run_v4.py:270-274`, `Scripts/run_v5.py:250-252`, `Scripts/run_v5.py:277-281`, `Src/v4_model.py:28-40`. | MATCH | Matches the optimizer and scheduling family. | Preserve both. Keep the warm-up distinction visible. | R · histories and optimizer construction |
| T04 | §3.2 does not specify LR extrema, betas, weight decay, clipping, precision, seed, warm-up or update cadence. | I/X · peak LR 1e−4 base, 3e−5 V3/V4, 5e−5 V5. Minimum 1e−6, decay 0.01, seed 42, BF16 CUDA autocast. No base clipping, norm cap 1 in V3–V5. Base/V3 AdamW defaults for betas. V4/V5 use (0.9,0.95) and five warm-up epochs. `Configs/cinebrain_full.json:25-34`, `Configs/cinebrain_v3.json:25-34`, `Configs/cinebrain_v4.json:25-34`, `Configs/cinebrain_v4.json:93-94`, `Configs/cinebrain_v5.json:25-34`, `Configs/cinebrain_v5.json:93-94`, `Src/train.py:19-39`. | UNSPECIFIED | Alters gradients, convergence and throughput. | Retain run-specific settings. Make no claim of paper values. | R · compare config to recorded LR |
| T05 | §3.2 requires EMA tracking. | P · frozen clone updated after each optimizer step, `θema ← d θema + (1−d) θ`. Buffers copied. State includes decay and model. `Src/ema.py:11-68`, `Src/train.py:171-175`, `Src/checkpoint.py:30-43`, `Src/checkpoint.py:77-85`, `Scripts/run_v3.py:89-94`, `Scripts/run_v4.py:88-93`, `Scripts/run_v5.py:89-94`. | MATCH | Averaged weights follow optimizer updates, independent of accumulation. | Keep one update per optimizer step and preserve state on resume. | M · one synthetic update and buffer copy |
| T06 | §3.2 gives no EMA decay, update frequency or requirement to select EMA for inference. | I · d=0.999 in full runs, EMA validation and final EMA loads. `Configs/cinebrain_full.json:29-33`, `Src/train.py:398-404`, `Scripts/run_evaluation.py:50-66`, `Scripts/run_v3.py:219-226`, `Scripts/finish_v4.py:69-76`, `Scripts/finish_v5.py:76-96`. | UNSPECIFIED | Raw and EMA checkpoints can give different scores. | Record EMA usage, decay and selected epoch. | M, R · recurrence and chosen weights |
| T07 | §3.2 full schedule is 400 epochs with cosine LR. | X · corrected pilot defaults to 100 epochs and constant LR on 1,024/256 train/validation examples. Extended pilot targets 400 from a saved pilot, reuses indices and lacks a cosine scheduler. `Scripts/run_corrected_pilot.py:107-115`, `Scripts/run_corrected_pilot.py:134-162`, `Scripts/run_extended_pilot.py:107-118`, `Scripts/run_extended_pilot.py:132-174`, `Scripts/run_extended_pilot.py:188-214`. | MISMATCH | Deliberate pilots cannot establish the full schedule. | Keep pilots in the diagnostic category. No retrospective edits to pilot results. | Inspect T07 · subset, defaults and optimizer loop |
| T08 | §3.2 reports an NVIDIA GeForce RTX 5090 with 32 GB for training. | P · code records device details at runtime, `Src/runtime.py:71-113`, `Scripts/run_v5.py:275-276`. Tracked summaries omit GPU identity. `Notes/gpu_benchmark.md:3-14` and `Notes/gpu_benchmark.md:32-41` describe a separate synthetic A4000 benchmark. | BLOCKED | Hardware parity and any speed inference remain unverified. | Locate run-specific runtime records. Do not attribute the benchmark device to V4/V5 or infer inference hardware from the training line. | P · runtime records |
| T09 | §§2.1–2.2 use `t∈[0,1]`. No time distribution, sample cutoff or seed is specified. | I · base and pilots draw Uniform[0,0.999). R · V3/V4 use sigmoid of normal with μ=−0.8, σ=0.8. X · V5 mixes that with 50% uniform and caps at 0.999. `Src/flow_matching.py:6-26`, `Src/objectives.py:92-99`, `Src/v3.py:7-11`, `Src/v5.py:22-29`, `Configs/cinebrain_v5.json:70-73`, `Configs/cinebrain_v5.json:90-95`. | UNSPECIFIED | Changes exposure to near-clean and noisy states independently of the denominator. | Record the actual sampler. Keep reference-derived parameters separate from v1. | F · sample ranges and means |

## Heun inference

| ID | Paper requirement or limit | Implementation and evidence | Status | Potential impact | Minimum correction or evidence needed | Check |
|---|---|---|---|---|---|---|
| H01 | §§2.1–2.2, 3.2 · deterministic propagation from prior at 0 toward data at 1 over 100 fixed steps, EEG held as condition. | P · Gaussian initial state, eval mode, 100 equal intervals of 0.01 with no new random draws inside the loop. `Src/inference.py:34-75`, `Src/ode_solver.py:148-172`, `Src/v3.py:44-60`, `Src/v5.py:79-99`. | MATCH | Fixed EEG, weights and initial noise determine the numerical path. Redrawing noise can change a reconstruction. | Retain interval count, time direction and fixed-input repeatability. | F, R · repeat each trace |
| H02 | §§2.2, 3.2 · 100 fixed **Heun** steps, literally predictor and corrector for each interval. | P/I · base and pilots do 99 Heun updates then set `z=X̂` at 0.99, equivalent to one last unclipped Euler step. V3–V5 do 99 Heun updates then keep the last clipped Euler predictor. `Src/ode_solver.py:158-211`, `Src/v3.py:48-60`, `Src/v5.py:91-99`. `Src/ode_solver.py:41-91` is a generic two-slope velocity solver, outside the clean-state route. | MISMATCH | 199 one-branch network calls rather than 200 slope evaluations in textbook Heun. The final corrector is absent. | Report the hybrid accurately. Literal parity would require a justified finite last slope and a corrected last interval. Do not evaluate the raw quotient at 1. | F · 199 calls, latest evaluation 0.99, generic control 200 |
| H03 | §2.2 defines `v̂=(X̂−z)/(1−t)` on the interior. | R/X · V3/V4 use `Src/v3.py:14-18` and `Src/v3.py:50-59`. V5 imports the same velocity at `Src/v5.py:5-7` and `Src/v5.py:85-98`. The 0.05 floor affects both predictor and corrector for times above 0.95. | MISMATCH | The final step becomes `0.8z+0.2X̂`. Even a constant clean oracle can retain residual error. | Use the exact interior field on a strict path. Keep clipped controls separate from endpoint policy. | F · constant oracle and final affine update |
| H04 | §§2.2, 3.2 give the terminal time but no extension of the singular velocity formula to `t=1`. | I · `Src/objectives.py:33-39` rejects 1. The active solvers avoid that evaluation. The field `inference.time_eps` is validated at `Src/config.py:314-317` but never forwarded by `Src/inference.py:64-69` or `Scripts/run_v5.py:161-166`. `Scripts/compare_v3_solvers.py:13-36` contains diagnostic alternatives. | UNSPECIFIED | A nominal solver name or epsilon field cannot establish the endpoint convention. | Keep endpoint parity unresolved pending evidence. Do not prescribe a new epsilon, grid truncation or limiting value. | F · trace maximum time and last update |
| H05 | §2.2 gives no fixed evaluation noise, batch seed, unconditional branch or guidance scale. | I/X · base uses per-example seeded noise. Pilots repeat a draw within a group. V3–V5 use per-example streams. V5 validation tries guidance, final guidance 1.0 uses only the conditional branch. `Src/evaluate.py:102-111`, `Src/evaluate.py:186-193`, `Scripts/run_corrected_pilot.py:77-84`, `Scripts/run_extended_pilot.py:77-84`, `Scripts/run_v5.py:144-165`, `Src/v5.py:83-90`, `Results/independent_reproduction/v5_summary.json:9-18`. | UNSPECIFIED | Different noise assignments alter comparisons. Guidance other than 1 changes the field and doubles network calls here. | Keep seeds and assignment visible. Separate guided validation variants from the ordinary conditional result. | F · 199 vs 398 calls |

With zero start and a network returning constant one, the active base solver returned 1.000000 and the clipped solvers returned about 0.981915. This tests the numerical methods on a controlled input. It cannot establish the size or cause of the historical score gaps.

## Implementation checklist

These are prospective actions. None authorize rewriting V1–V5, extending the dataset, launching training or changing the criterion.

### P0 · Establish what can be compared

- [ ] **D02–D08** Bind existing archive hashes and the pair-index revision to processing records. Check MRI applicability, band-pass edges, notch, all three ICA categories, both channel maps, sampling clocks and window boundaries. Mark missing fields unknown. Avoid double filtering.
- [ ] **D09–D15** Preserve the 1–4 / 5 / 6 partition and overlap report. Verify normalization provenance, train-only population moments, multiplicity-weighted gain and a single inverse transform for scaled runs. Keep EEG feature normalization separate from signal preprocessing.
- [ ] **E01–E07** Recover the ordered clip manifest, stored waveforms and checkpoint identity. Document exact STFT, reductions and quiet-clip rules, FAD encoder and reference pool, DNSMOS model and clip policy, and hardware/timing boundaries. Retain the paired GT control separately.
- [ ] **E08–E13** Recover replicate-level measurements and the unit behind mean ± SD. Keep single pooled FAD separate from dispersion estimates. Leave exact comparability blocked where v1 is silent and no matching evidence exists.
- [ ] **E11** Preserve the existing summaries. Use check R to calculate signed errors and symmetric limits independently. Apply ±5% relative error only under the matched paper evaluation protocol. Never select checkpoints, backends or gain using test proximity to targets.

### P1 · Isolate explicit method differences

- [ ] **Q11a–Q11e, H03** Use the existing base interior velocity and L1 norm as the literal comparison. Isolate denominator clipping, length reduction, added spectral loss and EEG masking by name. Preserve V3–V5 as their own experiments.
- [ ] **H01–H05** Trace the two slopes per interval, final time, finite values and call count. Keep the 99+1 convention visible until the final slope has a defensible specification. Retain noise per example and report any extra guidance branch.

### P2 · Lock down implementation evidence

- [ ] **Q01–Q10, A01–A10** Keep non-overlap, paired input, EEG-first sequence, Q/K head axis, time modulation, middle dropout and acoustic suffix under executable checks. Record patch lengths, embedding design, initialization and decoder design as implementation choices.
- [ ] **T01–T09** Preserve the 400-epoch, batch-32, AdamW, cosine and EMA settings for the full path. Record realized steps, schedule, EMA state, hardware, selected epoch and validation policy with any future result. Keep pilots distinct.

## Executable verification

From the repository root, use a shell with the project's Python environment active. The checks below are independent and read-only. This audit used Python 3.12 in the local `neurosonic` environment, NumPy 1.26.4 and PyTorch 2.16.0. Checks D and R ran against the local data and tracked results. M, A and F ran on CPU without gradients, training or checkpoint reads. M uses stubbed perceptual backends to test routing. It does not evaluate VGGish or DNSMOS weights. A uses metadata-only tensors for the full stack and one narrower block for actual numeric forwards. The tests establish local behavior only. No training runner, smoke test or finish script is invoked.

### Inspect any matrix row

Run the following definition once in the shell. Use `inspect_alignment D04`, `inspect_alignment E11 Q11b H02` or any other row IDs. With no arguments it checks all matrix IDs and cited ranges. It reads tracked files from the preserved commit and local metadata from disk. The check is source inspection, with the expected behavior in the row. A successful range check alone cannot establish scientific equivalence.

```sh
inspect_alignment() {
  python -B - "$@" <<'PY'
import re, subprocess, sys
from pathlib import Path
from functools import lru_cache
doc=Path("Notes/PAPER_ALIGNMENT_AUDIT.md").read_text()
rows=dict(re.findall(r"^\| ([DEQATH]\d\d[a-z]?) \| (.*)$",doc,re.M))
@lru_cache(None)
def lines(path):
    if path.startswith(("datasets/","outputs/")):
        return Path(path).read_text().splitlines() if Path(path).exists() else None
    return subprocess.check_output(["git","show","8809336:"+path],text=True).splitlines()
for key in sys.argv[1:] or rows:
    row=rows[key]
    refs=re.findall(r"`([\w./-]+):(\d+)-(\d+)`",row)
    assert refs and len(row.split("|"))==7, key
    for path,first,last in refs:
        a,b=int(first),int(last)
        src=lines(path)
        if src is None:
            print("LOCAL EVIDENCE MISSING",key,path)
            continue
        assert 1<=a<=b<=len(src),(key,path,a,b,len(src))
        if sys.argv[1:]:
            print(key,path)
            for n in range(a,b+1): print(n,src[n-1])
if not sys.argv[1:]: print("Rows checked",len(rows))
PY
}
inspect_alignment
```

### P · Provenance and evaluation inventory

Look for records tied to the actual subject, segment, processing stage or run. A mention in comments, a checksum, a timestamp of file creation or a clean spectrum is insufficient. Locally, the only full-experiment outputs found were the metadata and local-check reports. The five missing EEG TARs, full dataset report, normalization file, audio statistics JSON and versioned test artifacts cannot be verified from this checkout. A silent search is evidence about the inspected paths only.

```sh
git rev-parse HEAD
git diff --exit-code 8809336 -- Src Scripts Configs Results v4_epoch_history.txt v5_epoch_history.txt
git ls-files Results
git grep -inE 'notch|band.?pass|artifact|MRI|(^|[^a-z])ICA([^a-z]|$)|montage|timestamp' 8809336 -- Src Scripts Configs || true
grep -inE 'filter|notch|ICA |artifact|MRI|channel|montage|preprocessed|timestamp|clock' datasets/cinebrain/README.md datasets/cinebrain/eeg_audio_paired/README.md || true
find datasets/cinebrain -maxdepth 3 -type f ! -path '*/.cache/*' -print
find outputs -type f -path '*/cinebrain_*/*' ! -path '*/cinebrain_debug/*' -print
git grep -nE 'audio_scale|compute_dnsmos|reference_embeddings|summary|selection_score|generation_seconds|warmup' 8809336 -- Scripts/finish_v4.py Scripts/finish_v5.py Scripts/run_v5.py Src/evaluate.py
```

### D · Pairing, split, archive integrity and gain

This scans roughly 13 GB on the audited machine without extracting files to disk. It verifies available archives against the local manifest, prints missing ones, checks the NPZ against the offset rule and independently recomputes training-weighted RMS. Expected counts and limitations are in D01–D15.

```sh
python -B - <<'PY'
from pathlib import Path
from collections import Counter
import json, tarfile, io, math
import numpy as np
import soundfile as sf
from Src.config import ExperimentConfig
from Src.data_integrity import load_pair_index, validate_pair_index, analyze_subject_split, verify_file
cfg = ExperimentConfig.load("Configs/cinebrain_full.json")
d = cfg.dataset
root = Path(d.data_root)
p = load_pair_index(root)
assert validate_pair_index(p)
s,e,a = p.T
meta = json.loads((root/'eeg_audio_paired/pairing_config.json').read_text())
shift = np.isin(s,meta["group_b"]) & (e >= meta["split"])
assert np.array_equal(a, e + shift*meta["offset"])
r = analyze_subject_split(p,d.train_subjects,d.val_subjects,d.test_subjects)
print(r)
for f in Path("Configs").glob("cinebrain_*.json"):
    assert ExperimentConfig.load(f).dataset == d
for obj in json.loads((root/'package_manifest.json').read_text()):
    f = root/obj["path"]
    if not f.exists():
        print("MISSING", f)
        continue
    assert verify_file(f, obj["size"], obj["sha256"])
    print("verified", f)
for name in ("dataset_report_full.json","normalization.npz","audio_statistics.json"):
    print(name,(cfg.output_dir/name).is_file())
counts = Counter(a[np.isin(s,d.train_subjects)].tolist())
ss,n,seen = 0.,0,set()
with tarfile.open(root/"audio/pcm16k_wav.tar","r:") as t:
    for m in t:
        if not m.isfile(): continue
        j = int(Path(m.name).stem)
        assert j in counts and j not in seen
        seen.add(j)
        w,sr = sf.read(io.BytesIO(t.extractfile(m).read()),dtype="float32")
        assert sr==16000 and w.shape==(64000,) and np.isfinite(w).all()
        ss += counts[j]*np.square(w.astype("float64")).sum()
        n += counts[j]*len(w)
assert seen==set(counts)
scale = math.sqrt(n/ss)
print(len(seen),n,1/scale,scale)
for v in ("v3","v4","v5"):
    val = json.loads(Path(f"Configs/cinebrain_{v}.json").read_text())[v]
    assert math.isclose(scale,val["expected_audio_scale"],rel_tol=1e-8)
for f in sorted((root/"eeg").glob("*.tar")):
    shapes,ids = Counter(),set()
    with tarfile.open(f,"r:") as t:
        for m in t:
            if not m.isfile(): continue
            x = np.load(io.BytesIO(t.extractfile(m).read()),allow_pickle=False)
            assert x.shape in ((69,4000),(70,4000)) and np.isfinite(x[:64]).all()
            shapes[x.shape]+=1
            ids.add(int(Path(m.name).stem))
    assert ids==set(range(5400)) and sum(shapes.values())==5400
    print(f,shapes)
PY
```

### R · Configs, epoch coverage and two-sided errors

This prints both the derived in-band Boolean and the legacy directional flag. It omits trailing non-history lines from the text logs. A missing timing flag is expected. This arithmetic never establishes protocol parity.

```sh
python -B - <<'PY'
from pathlib import Path
import json,math
from Src.config import ExperimentConfig
targets = dict(fad=39.06,lsd=14.24,sc=.64,inference_seconds=.86,sig=1.95,bak=1.64,ovrl=1.44)
for name in ("full","v3","v4","v5","pilot","debug"):
    path = Path(f"Configs/cinebrain_{name}.json")
    c = ExperimentConfig.load(path)
    t,m,i = c.training,c.model,c.inference
    print(name,t.epochs,t.batch_size,t.learning_rate,t.ema_decay,i.solver,i.num_steps)
    if name in ("pilot","debug"): continue
    assert (m.num_blocks,m.hidden_dim,m.num_heads,m.expansion_ratio)==(16,1024,16,4)
    assert (t.epochs,t.batch_size,t.micro_batch_size,t.ema_decay)==(400,32,32,.999)
    assert (i.solver,i.num_steps)==("heun",100)
    if name!="full":
        v=json.loads(path.read_text())[name]
        assert (v["evaluation_seed"],v["evaluation_batch_size"])==(10042,4)
    if name not in ("v4","v5"): continue
    hist = [json.loads(line) for line in Path(f"{name}_epoch_history.txt").read_text().splitlines()
            if line.startswith('{"epoch":')]
    assert [r["epoch"] for r in hist] == list(range(21 if name=="v4" else 1,401))
    assert all(r["global_step"]==675*r["epoch"] for r in hist)
    doc=json.loads(Path(f"Results/independent_reproduction/{name}_summary.json").read_text())
    ev=doc["evaluation"]
    print(name,doc["training_epoch"],ev["epoch"],ev["subjects"],ev["samples"],doc["phase_exit_codes"])
    for k,p in targets.items():
        value=doc["metrics"][k]
        prior=doc["comparison"].get(k,{})
        if prior: assert prior["paper"]==p
        print(k,f"{value:.6f}",f"{100*(value-p)/p:+.2f}%",.95*p,1.05*p,
              abs(value-p)/abs(p)<=.05,prior.get("meets_directional_5pct_limit"))
PY
```

### M · Metric arithmetic, output mapping, channel moments and EMA

For identical waveforms both spectral errors should vanish. Doubling amplitude gives about 6.0206 dB and SC 1 on this fixture. The two-dimensional feature shift has squared distance 2. Mock outputs identify column-routing errors without loading any model assets.

```sh
python -B - <<'PY'
import torch, numpy as np, sys
from types import SimpleNamespace
from unittest.mock import patch
from Src.metrics import log_spectral_distance as lsd, spectral_convergence as sc, frechet_distance as fd
from Src.perceptual_metrics import compute_dnsmos, summarize_dnsmos, VGGishEvaluator
from Src.preprocessing import compute_eeg_statistics
from Src.ema import ModelEMA
torch.set_grad_enabled(False)
torch.manual_seed(7)
x=torch.randn(2,4096)
close=torch.testing.assert_close
close(lsd(x,x),torch.zeros(2))
close(sc(x,x),torch.zeros(2))
close(sc(2*x,x),torch.ones(2))
close(lsd(2*x,x),torch.full((2,),6.0206),atol=.0001,rtol=0)
assert sc(x,torch.zeros_like(x)).isfinite().all()
a=torch.tensor([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
assert fd(a,a)<1e-10 and abs(fd(a,a+1)-2)<1e-10
def mock_dns(preds,fs,personalized,**kw):
    assert fs==16000 and not personalized
    return torch.arange(4.).expand(len(preds),4)
def mock_fad(**kw):
    assert kw["model_name"]=="vggish" and kw["sample_rate"]==16000
    assert not kw["use_pca"] and not kw["use_activation"]
    return SimpleNamespace(get_embeddings=lambda clips,sr: np.array(clips)[:,:2])
with patch.dict(sys.modules,{"torchmetrics.functional.audio.dnsmos":
     SimpleNamespace(deep_noise_suppression_mean_opinion_score=mock_dns),
     "frechet_audio_distance":SimpleNamespace(FrechetAudioDistance=mock_fad)}):
    mos=summarize_dnsmos(compute_dnsmos(x,batch_size=1))
    assert [mos[k]["mean"] for k in ("p808","sig","bak","ovrl")]==[0,1,2,3]
    assert VGGishEvaluator().score(a,a)<1e-10
u=torch.arange(2*64*4.).reshape(2,64,4)
mu,sd=compute_eeg_statistics([(row,None) for row in u])
np.testing.assert_allclose(mu,u.numpy().mean((0,2))[:,None])
np.testing.assert_allclose(sd,u.numpy().std((0,2))[:,None])
layer=torch.nn.Linear(1,1,bias=False)
layer.register_buffer("b",torch.zeros(1))
layer.weight.zero_()
ema=ModelEMA(layer,.999)
layer.weight.fill_(1)
layer.b.fill_(3)
ema.update(layer)
close(ema.model.weight,torch.full_like(layer.weight,.001))
close(ema.model.b,layer.b)
assert not ema.model.training
print("Metric arithmetic, wrapper routing, synthetic statistics and EMA verified")
PY
```

### A · Tokenization, attention, residuals and decoder

The output should show 200 joint tokens and 64,000 waveform samples for each class. Manual attention uses the initialized unit RMS weights. Only the full configuration shape check uses the original 1,024-wide stack.

```sh
python -B - <<'PY'
from dataclasses import asdict
import torch
from Src.config import ExperimentConfig
from Src.neurosonic import NeuroSonic
from Src.v4_model import NeuroSonicV4
from Src.v5 import NeuroSonicV5
from Src.tokenization import patchify_audio, patchify_eeg, unpatchify_audio
torch.set_grad_enabled(False)
torch.manual_seed(42)
close=torch.testing.assert_close
kwargs=asdict(ExperimentConfig.load("Configs/cinebrain_full.json").model)
with torch.device("meta"):
    big=NeuroSonic(**kwargs)
    assert len(big.blocks)==16
    for i,b in enumerate(big.blocks):
        a=b.attention
        assert (a.num_heads,a.head_dim,b.mlp.gate_proj.out_features)==(16,64,4096)
        assert [a.attn_dropout.p,a.proj_dropout.p,b.mlp.dropout.p]==[.1 if 4<=i<12 else 0.]*3
e=torch.randn(2,64,4000)
x=torch.randn(2,64000)
t=torch.tensor([.25,.75])
pe,pa=patchify_eeg(e,40),patchify_audio(x,640)
assert pe.shape==(2,100,2560) and pa.shape==(2,100,640)
close(pe[:,1],e[:,:,40:80].flatten(1))
close(unpatchify_audio(pa),x)
kwargs.update(hidden_dim=16,num_heads=4,num_blocks=1,dropout_start=0,dropout_end=0)
for cls in (NeuroSonic,NeuroSonicV4,NeuroSonicV5):
    m=cls(**kwargs).eval()
    k=m.tokenizer
    assert k.eeg_modality.requires_grad and k.audio_modality.requires_grad
    eq5=torch.cat([k.eeg_encoder(pe)+k.eeg_modality+k.eeg_position.pe,
                   k.audio_encoder(pa)+k.audio_modality+k.audio_position.pe],1)
    z=k(e,x)
    close(z,eq5)
    b=m.blocks[0]
    te=m.time_embedding(t)
    assert te.shape==(2,16) and not torch.allclose(te[0],te[1])
    g,h,r,j,l,s=b.time_modulation(te).unsqueeze(1).chunk(6,-1)
    u=g*b.norm1(z)+h
    a=b.attention
    q,k0,v=[a.split_heads(f(u)) for f in (a.q_proj,a.k_proj,a.v_proj)]
    rms=lambda y:y*(y.square().mean(-1,keepdim=True)+1e-6).rsqrt()
    close(a.q_norm(q),rms(q))
    close(a.k_norm(k0),rms(k0))
    w=((rms(q)@rms(k0).transpose(-1,-2))/a.head_dim**.5).softmax(-1)
    close(a(u),a.out_proj(a.merge_heads(w@v)))
    y=z+r*a(u)
    out=y+s*b.mlp(j*b.norm2(y)+l)
    close(b(z,te),out)
    if cls!=NeuroSonic: close(out,z)
    close(m(x,t,e),m.audio_head(out[:,100:]).reshape(2,-1))
    print(cls.__name__,z.shape,m(x,t,e).shape,type(m.audio_head).__name__)
PY
```

### F · Equations, time sampling and solver trace

The synthetic oracle isolates the effect of the floor and additional penalty. The generic solver control counts slopes only. It does not evaluate the singular quotient at time 1.

```sh
python -B - <<'PY'
import torch
from Src.flow_matching import interpolate, sample_time
from Src.objectives import neurosonic_loss
from Src.ode_solver import neurosonic_heun_solver, heun_solver
from Src import v3,v5
torch.set_grad_enabled(False)
torch.manual_seed(42)
close=torch.testing.assert_close
class One(torch.nn.Module):
    def forward(self,z,t,e):
        trace.append((float(t[0]),z.clone()))
        return torch.ones_like(z)
m=One().eval()
x=torch.zeros(2,2048)
e=torch.zeros(2,1,1)
n=torch.randn_like(x)
for f in (lambda b:sample_time(b,time_eps=.001),v3.sample_time,v5.sample_time):
    u=f(8192)
    print(float(u.min()),float(u.mean()),float(u.max()))
    assert ((0<=u)&(u<1)).all()
for time in (.5,.99):
    trace=[]
    t=torch.full((2,),time)
    loss,d=neurosonic_loss(m,e,x,noise=n,t=t,return_details=True)
    z=(1-t[:,None])*n+t[:,None]*x
    close(d["zt"],z)
    close(d["v_target"],x-n)
    close(d["v_pred"],(1-z)/(1-t[:,None]))
    close(loss,(d["v_pred"]-d["v_target"]).abs().sum(-1).mean())
    a=v3.objective(m,e,x,noise=n,t=t)
    b=v5.objective(m,e,x,noise=n,t=t)
    close(a,1/(1-t).clamp_min(.05).mean())
    assert b>a
    print(time,float(loss/x.shape[-1]),float(a),float(b))
for name,fn in [("base",lambda:neurosonic_heun_solver(m,x,e)),
                ("V3/V4",lambda:v3.generate(m,e,x)),
                ("V5",lambda:v5.generate(m,e,x)),
                ("V5 guided",lambda:v5.generate(m,e,x,guidance=1.5))]:
    trace=[]
    result=fn()
    print(name,len(trace),trace[-1][0],float(result[0,0]))
    assert len(trace)==(398 if name=="V5 guided" else 199)
    assert abs(max(t for t,_ in trace)-.99)<1e-6
    if name=="base": close(result,torch.ones_like(x))
    else: close(result,.8*trace[-1][1]+.2)
    trace=[]
    close(result,fn())
trace=[]
heun_solver(lambda z,t:m(z,t,e),x)
assert len(trace)==200 and trace[-1][0]==1.
PY
```

## Source

Wenhao Gao, Yifan Wang, Yijia Ma, Carl Yang, Wen Li and Chenyu You. [NeuroSonic: Conditional Flow Matching for EEG-to-Speech Reconstruction, arXiv:2606.24087v1](https://arxiv.org/html/2606.24087v1), 23 June 2026. The audit uses §§2.1–2.2, [Figure 1](https://arxiv.org/html/2606.24087v1/NEUROSONIC_6.png), §§3.1–3.3, Tables 1–3 and the captions of Figures 2–3. The v1 HTML has no protocol appendix. References [6], [12], [14] and [20] identify the paper’s links to CineBrain, EAV, clean-state supervision and DNSMOS. No settings were imported from those works. Repository attributions for reference-derived and extended choices appear in `Notes/reproduction_specification_v3.md:7-15`, `Notes/reproduction_specification_v4.md:1-3` and `Notes/reproduction_specification_v5.md:7-13`.
