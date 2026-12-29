# NeuroSonic V6 · Stage 01 verification

**2026-12-29 · CPU · 33 passed, 0 failures, 0 errors, 0 skipped** in 44.683 s for the final combined run. Exit code 0. The two actual perceptual backends were available. No mock backend results were counted. **Paper reproduction remains BLOCKED.**

Scope and implementation decisions are in [the change log](V6_CHANGE_LOG.md). Source requirements come from [NeuroSonic v1](https://arxiv.org/html/2606.24087v1), §§2.1–2.2, §§3.1–3.3 and Tables 1–2, with finding IDs from [the preserved audit](PAPER_ALIGNMENT_AUDIT.md).

## Reproduce the checks

Run from the repository root in the local `neurosonic` environment. The local proxy settings prevent remote model lookups during this test run. No dependencies, datasets or weights were downloaded. The test suite checks the local caches first and reports missing perceptual dependencies or weights as skips. A loaded backend that fails scoring produces a test error or failure.

```sh
conda activate neurosonic
python -B -m Scripts.run_v6 --dry-run
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    HF_HUB_OFFLINE=1 HTTPS_PROXY=http://127.0.0.1:1 HTTP_PROXY=http://127.0.0.1:1 \
    python -B -m unittest discover -s Tests -p 'test_*.py' -v
```

Python 3.12.14, PyTorch 2.16.0, NumPy 1.26.4, SciPy 1.17.1, SoundFile 0.14.0, frechet-audio-distance 0.3.4, TorchMetrics 1.9.0, ONNX Runtime 1.32.0 and librosa 0.11.0. VGGish forwards were placed on CPU explicitly. DNSMOS used CPU with one thread. No real-data training, GPU training, held-out generation, or production checkpoint loading occurred.

| Test module | Passed | What ran |
|---|---:|---|
| `Tests/test_v6_training.py` | 7 | Configuration isolation, data drift rejection, Gaussian and time sampling, Eqs. 3 and 11, edge times, temporary CPU fit, EMA best-checkpoint reload and 100-interval generation |
| `Tests/test_v6_inference.py` | 7 | Analytic exponential and ramp ODEs, convergence, corrector count, unclipped tail, constant clean oracle, learned fallback and invalid terminal slopes |
| `Tests/test_v6_metrics.py` | 8 | Five signal/feature tests, one real DNSMOS test, one real VGGish test and one paired integration test using both real models |
| `Tests/test_v6_reporting.py` | 5 | Both boundaries, large overshoots, missing and nonfinite values, old result comparisons, singleton and multi-run SD, protocol gate |
| `Tests/test_legacy_regression.py` | 6 | V1 base loss and endpoint, both V2 pilot evaluators, existing V3, V4 and V5 CPU suites |
| **Total** | **33** | **0 failed, 0 errors, 0 skipped** |

Counts are unittest methods in one discovery run. Each existing `Scripts/test_v3.py`, `Scripts/test_v4.py` and `Scripts/test_v5.py` main function counts once. Earlier development runs exposed missing V6 entry points and a training helper signature mismatch before those pieces were implemented. These were resolved and are excluded from the final counts. No failed backend was substituted or waived.

## Objective and solver evidence

- **Q11b, Q11c, T07** — verified the paired interpolation with known values and checked both `X−ε` and `(X−z)/(1−t)` against the returned target. A deterministic 131,072-coordinate Gaussian draw had mean within 0.01 of zero and SD within 0.01 of one. These are fixture tolerances. Unit errors over three coordinates at times 0.5 and 0.99 gave a batch loss within 0.001 of 153 and the expected near-terminal gradient of 50 per coordinate.
- At the last representable FP32 time below 1, the three-coordinate unit-error loss remained finite at 50,331,648. Large values are expected for the literal quotient. The training cutoff makes this a stress test. Times 1, 1.01, −0.01 and NaN were rejected. Training uses FP32 times even with CUDA autocast configured.
- One temporary, reduced-width CPU integration used four random training examples, two validation examples, batch 2, one block, width 16, one epoch and the full signal lengths. The shared AdamW/cosine/EMA path produced a reloadable EMA checkpoint and two finite 64,000-sample outputs. A second attempt to reuse the output directory failed as required. This did not exercise the full 400-epoch run.
- **H02, H03** — for `dz/dt=t` with `z(0)=1` the known terminal slope gave `z(1)=1.5` within the tensor tolerance, with 200 slope evaluations and the final corrector at 1. A field active only near the end produced 1.01 from 1. The clean oracle gave the exact zero endpoint and repeated deterministically. The hybrid's two-step exponential test gave 2.4375. Nonfinite terminal output was rejected.

For `dz/dt=z` with `z(0)=1` the analytical value at 1 is e. A separate CPU probe used the test class `LinearField` and identical starts for both policies.

| Intervals | Full Heun with known terminal slope · absolute error | Final Euler assumption · absolute error |
|---:|---:|---:|
| 10 | 0.00420126 | 0.01648220 |
| 20 | 0.00109061 | 0.00432142 |
| 40 | 0.00027736 | 0.00110587 |
| 100 | 0.00004586 | 0.00018033 |

The 100-step full solution was 2.71823597. The learned-path convention on this analytical fixture gave 2.71810150. The difference is measurable. The analytical terminal slope does not identify a terminal value for a learned EEG-conditioned network.

## Signal and perceptual measurements

The inspected paths are `Src/metrics.py:6-132` (LSD, SC), `Src/metrics.py:134-224` (Fréchet distance), `Src/perceptual_metrics.py:33-105` (VGGish) and `Src/perceptual_metrics.py:108-197` (DNSMOS). `Src/evaluate.py:120-255` supplies the warm-up, matched generation timing and per-clip spectral comparisons. `Src/v6_evaluation.py` preserves these measurements and adds paired GT scores and separate statistics.

- **LSD and SC** — centered magnitude STFT, Hann window and FFT 1,024, hop 256, floor 1e−7. LSD takes RMS dB differences over frequency then averages frames. SC divides the norm of the magnitude difference by the floored reference norm. Identical signals, including silent pairs, gave zero. Silent prediction against a tone gave SC 1. The reverse comparison stayed finite and positive. Doubling and halving a broadband input yielded approximately 6.0206 dB and SC 1 and 0.5 respectively. The 500 and 1,500 Hz tones peaked at bins 32 and 96. Narrowband LSD can differ from the broadband gain identity due to the floor.
- **FAD** — a translated two-dimensional feature fixture gave squared distance 25. Both identical and singular all-zero features gave zero. The actual VGGish path used 16 kHz, no PCA, no final activation and four 128-dimensional embeddings per 4 s input. FAD uses one pooled distribution per side with float64 covariance arithmetic. Tiny fixture distances below are backend checks and are unsuitable as benchmark estimates.
- **DNSMOS** — non-personalized 16 kHz ONNX inference, with the installed TorchMetrics implementation repeating short inputs until they cover its 9.01 s analysis window. Repeated input produced matching values. P.808 remains auxiliary. The backend's silence scores illustrate why a large DNSMOS value alone cannot demonstrate faithful reconstruction.

| Synthetic clip | FAD vs 500 Hz | SIG | BAK | OVRL | P.808 |
|---|---:|---:|---:|---:|---:|
| Duplicate 500 Hz, amplitude 0.1 | 0.000000 | 1.247891 | 1.225067 | 1.088924 | 2.334119 |
| Silence | 12.532294 | 2.513565 | 3.472424 | 1.839863 | 2.146801 |
| 500 Hz, amplitude 0.2 | 0.577331 | 1.485746 | 1.842060 | 1.292287 | 2.334119 |
| 1,500 Hz, amplitude 0.1 | 3.341490 | 1.569855 | 1.541787 | 1.271598 | 2.145532 |

**E07–E08 paired test.** Two synthetic pairs used a controlled model with an exactly known output, once with doubled amplitude and once with the correct signal. The real backends scored the outputs and references. The run produced eight embeddings per side, positive pooled FAD, SC mean 0.5 and clip sample SD approximately 0.707107. The reference control agreed with independent DNSMOS scoring of the same inputs. Per-run FAD SD was null. The stored report and GT file were read back and overwrite protection was checked. A separate two-run arithmetic fixture with FAD 1 and 3 yielded mean 2 and sample SD √2.

### Local weights

All required evaluation assets were available. SHA-256 values identify this machine's files only. The paper does not identify backend hashes.

| Cached file | SHA-256 |
|---|---|
| `~/.cache/torch/hub/checkpoints/vggish-10086976.pth` | `10086976245803799d9194e9a73d9b6c1549c71d1b80106f5cade5608a561f4b` |
| `~/.cache/torch/hub/checkpoints/vggish_pca_params-970ea276.pth` (PCA disabled) | `970ea276ddb99e236d4140292aa5c7ba53128f3ebb0b4bda3efccabf94f5b7b4` |
| `~/.torchmetrics/DNSMOS/DNSMOS/model_v8.onnx` | `9246480c58567bc6affd4200938e77eef49468c8bc7ed3776d109c07456f6e91` |
| `~/.torchmetrics/DNSMOS/DNSMOS/sig_bak_ovr.onnx` | `269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd` |

## Regression, remaining blockers and acceptance

- The base path returned the expected vector L1 and clean endpoint. As in the audit, V2 denotes the corrected and extended pilot entry points. Each ran on CPU with controlled gain and temporary WAV output. Matched SC was 0 and RMS ratio 1, shuffled SC was 0.75. The V3–V5 scripts exercised their original clipped, initialized and adapted paths. These are functional regressions. No archival model replay was attempted.
- **E11** — read both saved V4/V5 summaries without updating them. On each, all six quality means are outside the inclusive symmetric band. The historical V5 directional SIG flag is true while its symmetric flag is false. Exact lower and upper FAD boundaries 37.107 and 41.013 were included, and values just outside excluded. A synthetic exact-target row still returned `accepted = null` with protocol status BLOCKED.
- **Seven missing real-run inputs** — the preflight found no `datasets/cinebrain/eeg/sub-0002_EEG_merged.tar` through `sub-0006_EEG_merged.tar`, no `outputs/cinebrain_full/normalization.npz` and no `outputs/cinebrain_full/dataset_report_full.json`. The subject 1 EEG archive, WAV archive and shared pair index are present. A trained V6 model is not available. The base path does not require the V3–V5 audio gain file.
- **Unresolved protocol** — upstream MRI correction, 0.1–30 Hz filtering, 50 Hz notch, ICA, channel identities and clocks, exact subject allocation and repeat design, metric implementations and weights, clip handling, scoring reductions, timing boundaries, evaluated checkpoint policy, endpoint rule and SD unit remain unverified. No new settings were inferred and no dataset scope was changed.
- Base commit `8809336297310c7782743a0308eccdcd518220ae` and all original tracked files remain intact. The preserved audit has SHA-256 `24a411fc116ebcba4951b1947c8bd26341d037ab675a86023199021c1f351032`. The complete list of additions is in [the change log](V6_CHANGE_LOG.md).

**The ±5% relative-error criterion under the matched paper evaluation protocol remains unchanged. No V6 paper score or reproduction success is claimed.**
