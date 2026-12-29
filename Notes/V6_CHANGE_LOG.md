# NeuroSonic V6 · Stage 01 change log

**Scope** — the CineBrain main model on `feature/neurosonic-paper-aligned-v6`, starting from `8809336297310c7782743a0308eccdcd518220ae`. All eight MISMATCH rows of [the alignment audit](PAPER_ALIGNMENT_AUDIT.md) are accounted for below. The only paper used was [NeuroSonic v1, Gao et al., 23 June 2026](https://arxiv.org/html/2606.24087v1). No author implementation was consulted.

**Result** — the unambiguous method and reporting changes are implemented. The model's terminal Heun slope and the paper's statistical unit remain unresolved. The [CPU verification results](V6_VERIFICATION_RESULTS.md) establish behavior on controlled inputs. Formal reproduction remains blocked.

## Decisions by finding

| Audit ID | Authority | Before | V6 behavior and limit |
|---|---|---|---|
| E07 | §3.2, Table 2 | V4/V5 scored generated DNSMOS only. | Score reference and generated clips with the same non-personalized backend and order. Save `reference_dnsmos.json` separately, with the original IDs. The GT control never changes gain, checkpoint selection or the acceptance rule. |
| E08 | Tables 1–2 | The final summaries dropped dispersion and FAD was a single pooled estimate. | Store individual measurements, count, mean and sample SD across clips for LSD, SC and DNSMOS. Keep each run's pooled FAD and both embedding counts. `summarize_runs` separately computes mean and sample SD across supplied run estimates for all six quality measures. Singleton SD is null. The paper's actual aggregation unit remains unknown. |
| E11 | Project rule applied to Tables 1–2 | Historical flags use preferred-direction limits. | Report signed relative error and an inclusive two-sided numeric flag on the six original quality targets. Time stays a separate measurement. Paper-protocol status remains BLOCKED and `accepted` stays null, including when all numbers equal the targets. |
| Q11b | §2.2, Eqs. 3 and 11 | V3–V5 used a floor of 0.05 on the velocity denominator. | Reuse the original unfloored objective on every sampled interior time, with the exact target `X − ε`. At t = 0.99 the scale is about 100 instead of 20. |
| Q11c | §2.2, Eq. 11 | V5 added a two-resolution spectral penalty. | Only batch-mean waveform L1 velocity norms remain. No auxiliary loss. The requested removal of the V5 conditioning mask and CFG is also explicit here. The paper does not specify these extensions (Q11d, H05). |
| T07 | §3.2 | Corrected pilot used a subset and 100-epoch default. Extended pilot retained a constant LR. | Full training schedule of 400 epochs, batch 32, AdamW, cosine and EMA. Legacy pilots remain diagnostics. No full run was launched. |
| H02 | §§2.2 and 3.2 | All active learned paths used 99 Heun intervals and a final Euler update. | For a known finite terminal velocity, the solver supports 100 full Heun updates. Learned evaluation keeps the disclosed 99+1 convention. **Open for the learned model** because Eq. 11 supplies no value at t = 1. |
| H03 | §2.2 velocity definition | V3–V5 altered the inference field for t > 0.95. | Use the unfloored interior field. In the learned fallback the final update returns the clean prediction directly. |

## What V6 reuses

The audit identified the original full path as the literal Eq. 11 implementation. V6 is based on `Configs/cinebrain_full.json`. Only the experiment name and checkpoint directory differ in `Configs/cinebrain_v6.json`. This explicitly retains existing assumptions instead of inferring any missing paper settings from later experiments.

- **Data** — use the same pinned CineBrain revision, pair index, first 64 channels, 4 s windows and subject partition (train 1–4, validation 5, test 6). Reuse the existing full preparation report and training-only EEG standardization, read-only. No re-filtering, re-pairing or new partition. The 5,400 overlapping test stimuli remain disclosed. Raw float32 waveform units are used throughout. The pilot and V3–V5 gain of 68.42118623496707 is absent on this base path.
- **Model** — preserve the base 16 × 1,024, 16-head, 4× gated Transformer, 40/640 patches, time embedding, middle-block dropout and linear decoder. The V4 projection/initialization adaptations and V5 decoder are outside this path. Decoder design, patch lengths and exact dropout settings remain assumptions.
- **Training** — `Src/train.py:82-99` and `Src/train.py:240-269` invoke `Src/objectives.py:62-145` for both training and validation. Noise is standard Gaussian. Eq. 3 gives `z = tX + (1−t)ε` and therefore `(X−z)/(1−t) = X−ε` for t < 1. Eq. 11 sums absolute velocity errors per waveform and averages examples. This is the literal vector norm. The reduction differs by a factor of 64,000 from a per-coordinate mean at this window length. No gain, spectral loss, EEG dropout or guidance switch is applied.
- **Inherited choices** — training samples FP32 times uniformly on [0, 0.999), using the existing training cutoff of 0.001. The cutoff changes sampling support only. Velocity conversion rejects invalid FP32 times and uses at least FP32 arithmetic. Retain base LR 1e−4, minimum 1e−6, decay 0.01, no gradient clipping or warm-up, seed 42, CUDA BF16 when selected, and EMA decay 0.999. None of these numbers is established by the paper. Selection uses lowest EMA validation loss. The full-run optimizer, scheduler and EMA updates are unchanged in `Src/train.py:318-339`, `Src/train.py:398-427` and `Src/ema.py:23-53`.
- **Endpoint** — at h = 0.01, the final interior Euler formula reduces to `z + h(X̂−z)/h = X̂`. This uses 199 learned-network calls. The general Heun path takes a callable supplying the missing slope at the predicted terminal state and performs 200 slope evaluations. It never divides by zero. A finite learned slope cannot be deduced from the paper. No inference epsilon, denominator clamp or guessed terminal slope was introduced. The inherited `inference.time_eps` field remains unused.
- **Evaluation** — reuse the base matched evaluation with one excluded warm-up, fixed per-example Gaussian stream, seed 42 and batch 1. Synchronized generation time per clip is separate from scoring. This differs from V4/V5's batch 4 and seed 10042. These timing and seed conventions are independent choices. Existing spectral and perceptual implementations remain unchanged.

## Files and operation

| File | Purpose |
|---|---|
| `Configs/cinebrain_v6.json` | Isolated experiment and checkpoint path. |
| `Scripts/run_v6.py` | Validate the base comparison, preflight inputs, train or evaluate through explicit actions. |
| `Src/v6.py` | Known-terminal solver interface and named learned-model assumption. The evaluation runner and default interface both use `Src/ode_solver.py:114-211`. |
| `Src/v6_evaluation.py` | Paired DNSMOS control, pooled FAD, clip/run reporting, comparison and report persistence. |
| `Tests/test_v6_training.py`, `Tests/test_v6_inference.py` | Objective, isolated config, CPU training integration and analytical ODEs. |
| `Tests/test_v6_metrics.py`, `Tests/test_v6_reporting.py` | Signal fixtures, real backend checks, GT reporting, dispersion and numerical limits. |
| `Tests/test_legacy_regression.py` | Base, both pilots and existing V3–V5 CPU regressions. |
| `Notes/PAPER_ALIGNMENT_AUDIT.md` | Existing untracked audit preserved byte-for-byte. |
| `Notes/V6_CHANGE_LOG.md`, `Notes/V6_VERIFICATION_RESULTS.md` | Decisions and measured results. |

From the project root with the NeuroSonic environment active, `python -B -m Scripts.run_v6 --dry-run` performs the read-only preflight. This is also the default action. The separate `--train` and `--evaluate` actions require the existing full inputs and never fetch data. The trainer creates a new `outputs/cinebrain_v6/` directory exclusively. No prior checkpoint is resumed. The evaluator loads only its own `checkpoints/best.pt` and refuses to overwrite an existing `evaluation/` folder. Neither action was run on the real dataset.

**Acceptance is unchanged.** For each paper mean p, the numerical condition is `abs(y − p) / abs(p) <= 0.05`. A matched evaluation protocol is also required. GT, P.808, timing diagnostics and synthetic checks introduce no new acceptance criteria.
