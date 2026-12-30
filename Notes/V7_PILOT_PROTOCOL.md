# V7 controlled overfit and pilot protocol

**Planned next stage.** Only preflights and reduced synthetic tests ran during implementation. All real-data parameter updates remain pending. These are experiment-design controls, independent of the paper acceptance criterion. See [parameter sources](V7_PARAMETER_REGISTRY.md).

## Invocation

Run from the checkout root with the train environment active. Each run name must be new under `outputs/cinebrain_v7`. The following commands perform read-only preflight.

~~~sh
python -B -m Scripts.overfit_v7 --name overfit_01
python -B -m Scripts.pilot_v7 --name pilot_01
~~~

**Next real experiment, only on a suitable authorized device.** The explicit switch below enables bounded training. `--device cpu` is also supported but very slow for the full network. The local verification machine used CPU only. These example CUDA commands were not executed.

~~~sh
python -B -m Scripts.overfit_v7 --name overfit_01 --device cuda --execute
~~~

The pilot requires a successful overfit report from the same config plus subjects 1–5. The local machine lacks EEG archives 2–5. Keep the existing partition and do not substitute subject 1 for validation.

~~~sh
python -B -m Scripts.pilot_v7 --name pilot_01 --device cuda --execute \
  --overfit-report outputs/cinebrain_v7/overfit_01/fresh/report.json
~~~

Equivalent general entry points are `python -B -m Scripts.run_v7 train --stage overfit` and `--stage pilot` with the same options. After a successful controlled run, this optional CPU diagnostic loads its raw trained network and reconstructs the first selected subject 1 pair.

~~~sh
python -B -m Scripts.run_v7 infer --name overfit_01_check --index 4542 \
  --checkpoint outputs/cinebrain_v7/overfit_01/fresh/step_0040.pt --branch model --perceptual
~~~

Expect large checkpoint files. Each FP32 snapshot holds the model, two EMA tracks and two AdamW moments, about **6.26 GB** plus metadata. Budget roughly 25 GB for four overfit snapshots and 56.3 GB for nine pilot snapshots. A pilot uses four evaluation points including initialization, 32 clips, two conditions and 199 predictions per clip per candidate. Check storage and device memory before executing. Neither the script nor a successful pilot starts full training.

## 1. Controlled overfit

- Start from fresh V7 weights with seed 42. Use exactly four training examples by default, configurable from 4 through 16. A seeded random permutation without replacement of subject 1 gives the ordered EEG/audio IDs 4542, 1127, 2166 and 3151, all verified locally. IDs are the same on both sides for this subject.
- Use the same pairs for fitting and diagnostics. Perform 40 optimizer updates with all four examples per update, independently redrawing flow times and noise. Log loss, global gradient norm and EEG input and final decoder weight gradient norms after each backward pass. Expect zero upstream gradients at initialization because the output layer starts at zero. Inspect later updates for propagation.
- Generate complete 64,000-sample waveforms with the **raw** model at steps 0, 10, 20, 30 and 40. Use the same per-pair unit noise throughout. Repeat with EEG rotated one place and the target and noise unchanged. The zero head makes this a useful initial tie control. Record ordered IDs, per-clip and mean LSD, SC, MAE, generated and target RMS and output peak. The shuffled EEG only diagnoses conditioning.
- **Advance only if** matched mean LSD and SC are both strictly lower than their respective initial and same-step shuffled means at **both** steps 30 and 40. No rounding or scalar weighting. Ties and divergent metrics fail the gate. Inspect gradient logs and amplitude drift before interpreting failure. A fail stops promotion. Do not automatically extend the budget or tune on subject 6.

## 2. Hyperparameter pilot

The pilot uses a new initialization for each candidate. It never imports overfit or released weights. Training subjects remain 1–4. Validation is a fixed random permutation prefix of **32 subject 5 pairs**, drawn once per candidate with the same seed. Subject 6 is unavailable to the experiment dataset class.

| Candidate | Difference from the common control | Evidence |
|---|---|---|
| `cli` | Noise SD .3, lognormal mapping with normal parameters −2.5 and 1 | Official CLI defaults for these two settings, historical use unknown |
| `unit` | Change only SD to 1, consistently in training and generation | Paper Eq. 3 |
| `uniform` | Change only time law to uniform on [0,.98) | Released alternative and V6 law with the V7 upper bound |

Fixed for every candidate are architecture, batch 32, microbatch 4, initializer seed 42, sample permutation, data transforms, optimizer and LR policy, two EMA rates, evaluation branch and budget. Changing the time distribution can change the training RNG consumption. Validation uses an independent generator with the same unit draws for all candidates. Scaling those draws is part of the noise-scale intervention. No search over token sizes, widths, loss reductions, decoder, solver or other established settings.

One bounded pass gives **675 optimizer updates** (21,600 / 32). Evaluate EMA1 at 0, 225, 450 and 675 updates, on the same validation IDs, noise and EEG rotation. Keep raw and both EMA tracks at each positive checkpoint. The 0.9999 track retains about 93.5% of its initial coefficient after 675 updates. A weak pilot can therefore be inconclusive. There is no post-hoc switch to another EMA.

**Promotion rule.** Require the same separation as overfit at 450 and 675. The winner must also have strictly lower matched means for **both** LSD and SC than **every** other arm at **both** checkpoints. Any disagreement, tie or absence of a qualifying arm gives no promotion. This rule compares actual generated waveforms. Loss alone never selects a candidate. DNSMOS and FAD can be inspected separately under a verified protocol. The small-subset covariance estimate is unsuitable for model selection here.

**Stopping and records.** Abort on invalid configuration, missing required data, mismatched validation manifests or schedules, nonfinite loss/gradients/generation/metrics or an existing run directory. Stop at the fixed budget even if no winner emerges. An interrupted or incomplete cohort provides no decision. Each candidate saves `config.json`, `updates.jsonl`, `generation_*.json`, `step_*.pt` and `report.json`. The run root records `decision.json` with `accepted` null. A fresh reproduction must be initialized independently after the protocol and configuration are frozen. Formal acceptance remains symmetric ±5% relative error under matched evaluation.
