# NeuroSonic V7 · Pilot 01 diagnosis

**Archived decision — no promotion.** The original EMA1 rule selected no candidate. V8 resolves the final settings independently from the paper and pinned reference.

## Verified from the supplied records

The SHA-256 of `v7_pilot01_records.tar.gz` is `de8fb493a9d4db80ea611ae427f91f8f315fd80a1f05f3906e84ab2db101ee02`. All 36 data files are pinned in the [file manifest](../Results/cinebrain_v7/pilot_01/SHA256SUMS). See [recomputed statistics](../Results/cinebrain_v7/pilot_01/analysis/summary.json) and [768 paired comparisons](../Results/cinebrain_v7/pilot_01/analysis/paired.csv). The archive contains the recorded evaluations and update logs. It contains no model weights.

- Three contiguous sequences of 675 finite updates, 2,025 total. The saved plans match the original V7 recipes, including the verified 200-update overfit plan. The preflight hashes match the genuine overfit_02 config and report. Only Unit changes noise scale from 0.3 to 1. Only Uniform changes the lognormal mapping to uniform time sampling.
- All 24 branch snapshots at 0, 225, 450 and 675 agree with their report histories. Recalculation from the per-clip arrays agrees with every mean. Identical target RMS arrays, 32 ordered subject-5 IDs and the one-position EEG rotation were verified. The pinned index and seed 42 reproduce these IDs. The raw ranking and EMA1 decision were recomputed with the original functions. No subject-6 examples were used.
- All three learning-rate schedules agree with `schedule(training, step - 1, 675)` to maximum absolute difference 1.36 × 10⁻²⁰. Updates 1, 225, 450 and 675 used 1.0000e−4, 7.5449e−5, 2.5950e−5 and 1.00054e−6. A schedule discrepancy does not explain the divergence.

## Validation at update 675

Matched means over exactly the same clips. RMS recovery is 100 × mean output RMS / mean target RMS. The target mean was 0.128982. The last column counts clips with lower waveform MAE than the zero waveform.

| Weights | LSD | SC | MAE | RMS recovery | Beats silence |
|---|---:|---:|---:|---:|---:|
| Silent initialization | 124.431561 | 1.000000 | 0.08305299 | 0% | — |
| CLI raw | 62.921581 | 0.999838 | 0.08305284 | 0.1283% | 22/32 |
| CLI EMA1 | 33.485459 | 0.998884 | 0.08305967 | 0.3460% | 9/32 |
| Unit raw | 24.808106 | 0.990050 | 0.08334340 | 2.9248% | 0/32 |
| Unit EMA1 | 30.745933 | 0.997524 | 0.08307289 | 0.5886% | 3/32 |
| Uniform raw | 25.815637 | 0.995246 | 0.08544140 | 15.9685% | 1/32 |
| Uniform EMA1 | 20.321664 | 0.984557 | 0.08348463 | 3.8019% | 1/32 |

At initialization every output peak and RMS was zero. Replaying zero output against the 32 original WAVs locally gave mean LSD 124.431558, SC 1.0 and MAE 0.08305298. Maximum absolute per-clip differences from the pod were 2.29e−5, 0 and 1.49e−8 respectively. CLI raw's mean MAE advantage over silence was only 1.42e−7. Lower LSD alone is weak evidence of reconstruction when the output is nearly silent.

The raw recovery sequences at updates 225 → 450 → 675 were 0.190 → 0.138 → 0.128% for CLI, 1.125 → 2.491 → 2.925% for Unit and 17.025 → 15.216 → 15.969% for Uniform. Uniform's last per-clip recovery ranged from 0.60% to 48.93%, with a maximum absolute output sample of 1.125. No clipping or gain adjustment was applied in the analysis. The 0.9999 EMA retains an initialization coefficient of 0.9999⁶⁷⁵ ≈ 93.47%. That arithmetic alone cannot explain the raw results or predict the amplitude of a nonlinear model.

### Conditioning evidence

Differences are shuffled error minus matched error. Positive favors matched. Wins/ties/losses use unrounded per-clip SC at 675. Joint wins require both lower LSD and lower SC for the same clip. These counts describe a single fixed rotation and do not constitute independent statistical trials.

| Weights | ΔLSD 450 | ΔSC 450 | ΔLSD 675 | ΔSC 675 | SC W/T/L | Joint wins |
|---|---:|---:|---:|---:|---:|---:|
| CLI raw | −0.073233 | −1.86e−9 | +0.004302 | +1.12e−8 | 10/13/9 | 10 |
| CLI EMA1 | −0.006327 | +9.50e−8 | −0.000457 | +1.61e−6 | 20/0/12 | 15 |
| Unit raw | +0.001554 | +1.89e−5 | +0.000643 | −9.68e−6 | 15/0/17 | 12 |
| Unit EMA1 | +1.89e−5 | +1.30e−8 | −1.35e−5 | +6.52e−8 | 17/2/13 | 11 |
| Uniform raw | −0.054441 | −0.000465 | +0.032872 | −0.001461 | 14/0/18 | 10 |
| Uniform EMA1 | +5.85e−5 | −3.09e−7 | −0.000367 | −6.63e−7 | 14/0/18 | 8 |

Uniform EMA1 led on both absolute errors at both decision steps. It failed the conditioning requirement. In particular, shuffled SC was lower at both steps. Neither of the other EMA1 branches passed separation. Uniform raw also had worse matched MAE than shuffled at 675 by 6.07e−5. A large EEG gradient is compatible with a model that responds to EEG without making useful paired predictions.

## Optimization evidence

Each entry is the arithmetic mean across 225 updates. Logged norms refer to the first EEG projection weight and the final decoder linear weight, measured after microbatch accumulation. They are not whole-module norms. See [train_update](../Src/v7_training.py#L112).

| Candidate | Updates | Sampled L1 | EEG norm | Decoder norm | Total norm |
|---|---|---:|---:|---:|---:|
| CLI | 1–225 | .095856 | 7.06e−4 | .013466 | .065168 |
| CLI | 226–450 | .096013 | 3.60e−8 | .000454 | .001580 |
| CLI | 451–675 | .094019 | 4.82e−8 | .000183 | .001179 |
| Unit | 1–225 | .095869 | 8.54e−7 | .005263 | .005841 |
| Unit | 226–450 | .096005 | 2.22e−6 | .000804 | .001836 |
| Unit | 451–675 | .094004 | 2.74e−6 | .000714 | .001580 |
| Uniform | 1–225 | .168692 | .003822 | .750280 | .759870 |
| Uniform | 226–450 | .135442 | .002468 | .364388 | .380567 |
| Uniform | 451–675 | .127062 | .001287 | .156483 | .168671 |

CLI's first-window EEG mean is dominated by update 46, which contributed 0.15117 of the 0.15890 sum. The median was 7.96e−8. The last-window EEG medians were 4.38e−8, 1.99e−6 and 1.07e−3 respectively. The pilot logs do not contain per-sample times, noise or historical activations, so the cause of that spike cannot be recovered from them.

### Why the loss scales differ

[Flow.times, velocity and loss](../Src/v7_flow.py#L30) implement `s = scale × unit_noise`, `z = tX + (1−t)s`, `v_target = X−s`, `v_pred = (prediction−z)/max(1−t,0.02)` and elementwise mean absolute velocity error. On the training support through 0.98, the residual reduces algebraically to `(prediction−X)/(1−t)` up to floating-point rounding. A predictor that always emits clean audio equal to zero incurs `mean(abs(X))/(1−t)`, independent of starting noise scale.

I decoded the 8,100 distinct training WAVs, applied the saved peak/gain convention and weighted each by its occurrence in the 21,600 training pairs. Mean absolute audio was 0.08403836. For the lognormal mapping the expected multiplier is `1 + E[min(exp(N(−2.5,1)),49)] = 1.135335`. For the uniform law it is `−log(0.02)/0.98 = 3.991860`.

| Candidate | Observed 675-update mean | Expected zero-predictor L1 under own law | Relative reduction |
|---|---:|---:|---:|
| CLI | .095296 | .095412 | 0.12% |
| Unit | .095293 | .095412 | 0.12% |
| Uniform | .143732 | .335469 | 57.15% |

These are distributional expectations, not a replay of the sampled times. The observations span changing weights and batches. Neither the small differences for CLI and Unit nor the relative reductions select a winner. Uniform may have learned to recover information already present in `z` at larger `t`. The lognormal mapping puts about 91.9% of draws below 0.25. At `t=0` the state contains no target audio. This makes early-time conditional error a sharper test of the EEG pathway.

At `t=0.99` the divisor is 0.02 even though `1−t=0.01`. Even an exact clean prediction gives half the target velocity there. Treat this point as an out-of-training-support check. No denominator or loss change is proposed.

## Verified official checkpoint control on CPU

The local machine has the pinned Cine release and EEG for subject 1 only. I used two subject-1 training-split pairs, 1127 and 2166, with audio IDs also present at zero-based positions 1 and 2 of the validation manifest. This is a positive control on those two examples. The released model's exposure to them is unknown. They do not stand in for validation. Noise scale 0.3 is a common diagnostic setting, with no claim about the release's historical training flags.

The [input checks](../Results/cinebrain_v7/pilot_01/official_cpu/inputs.json) showed maximum absolute normalized channel mean 2.10e−8, channel standard deviations within 6e−8 of one and no channels at the floor. Peak gains were 8.602 and 10.233, both below the cap of 20. Both target peaks were approximately 0.95 and their mean RMS was 0.140987. The fixed unit draws had RMS 1.002935 across samples, giving a mean per-clip starting RMS of 0.300880 after scaling.

### Fixed states

The matched clean and velocity columns are MAEs. Δclean is shuffled MAE minus matched MAE. Change is mean RMS of the waveform difference under the EEG swap. Gradients are L2 norms of the same two weights logged by the pilot. All rows below are FP32, with the full [precision and condition table](../Results/cinebrain_v7/pilot_01/official_cpu/fixed.csv) and [per-clip measurements](../Results/cinebrain_v7/pilot_01/official_cpu/fixed.jsonl) available separately.

| t | Clean | Velocity | Output RMS | Δclean | Change | EEG grad | Decoder grad |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .08127 | .08127 | .05108 | +.03521 | .10142 | .02775 | .00421 |
| .05 | .08068 | .08493 | .05196 | +.03587 | .10195 | .01473 | .00455 |
| .10 | .08030 | .08922 | .05356 | +.03540 | .10065 | .01330 | .00493 |
| .25 | .06820 | .09093 | .09764 | +.01538 | .06376 | .01144 | .00758 |
| .50 | .04926 | .09852 | .12245 | +.000414 | .00688 | .00080 | .01227 |
| .75 | .03162 | .12646 | .13402 | +.000005 | .00114 | .00021 | .02908 |
| .90 | .01917 | .19167 | .13767 | +.000001 | .00086 | .00070 | .08494 |
| .95 | .01549 | .30971 | .13937 | −.000002 | .00098 | .00182 | .18977 |
| .99 | .01495 | .77429 | .14134 | −.000012 | .00132 | .02241 | .63298 |

At zero time matched, swapped and zero-EEG MAEs were .08127, .11648 and .09798. Later mixtures increasingly reveal the target. At .99 a large decoder gradient coexists with almost no advantage from the correct EEG. A large gradient alone is not a measure of paired reconstruction quality.

Using identical inputs, CPU BF16 autocast changed matched clean MAE by at most 2.91e−5 across the nine times. The largest mean per-clip RMS of the matched prediction difference was .001246. A [separate BF16 backward probe](../Results/cinebrain_v7/pilot_01/official_cpu/bf16_gradient_t0.json) at zero time measured .028714 and .004205 for the first EEG and final decoder weights. FP32 gradients were measured at all nine times. CPU BF16 gradients were limited to that matched zero-time case on the full release. CPU results do not establish CUDA precision behavior for the pilot.

### Target-free generation

[Full 100-node FP32 generation](../Results/cinebrain_v7/pilot_01/official_cpu/generate.csv) ran with the same two inputs, 199 network calls per condition and no target argument to the solver.

| EEG | LSD | SC | MAE | RMS recovery |
|---|---:|---:|---:|---:|
| Matched | 16.30252 | .801431 | .097890 | 65.98% |
| Shuffled | 19.12348 | 1.154151 | .134724 | 73.13% |
| Zero | 19.24138 | .983618 | .100875 | 18.41% |

Even here the shuffled output is louder while giving worse errors. The solver received the same starting noise in all conditions. A separate nonzero reduced-network test replaced only the scoring target and observed identical generated tensors. Fixed-time predictions were invariant to that replacement at zero time and changed at 0.5, as expected for the training mixture.

## Hypotheses and remaining blockers

1. **Low-time optimization failure is plausible for CLI and Unit.** Their mean losses sit close to their respective zero-output expectations. Test matched versus shuffled and zero EEG at low time on training examples before drawing a conclusion about generalization.
2. **Uniform may rely on intermediate audio.** It improves substantially over its zero predictor while failing validation separation. Check whether its advantage persists at zero time and whether zeroing EEG removes it.
3. **EMA lag, mixed precision and normalization remain possible contributors.** Compare paired raw versus EMA1, FP32 versus BF16 and the release versus the retained states on identical inputs. Neither the current evidence nor the original gate supports changing these settings.
4. **The training/validation gap is unresolved.** Pilot 01 logged sampled training losses and generated validation metrics. These refer to different inputs and objectives. The three retained snapshots and EEG archives for subjects 2–5 were unavailable locally. Their hashes, replay, branch behavior and CUDA comparisons require RunPod. The validation split holds out subjects but shares audio stimuli with training.

The [diagnostic protocol](V7_TARGETED_DIAGNOSTIC_PROTOCOL.md) gives the minimum next steps. No training, checkpoint modification, change in selection or test-set evaluation was performed. The symmetric ±5% matched-protocol criterion remains unchanged.
