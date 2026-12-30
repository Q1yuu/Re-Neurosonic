# Final reproduction change log

**Branch** `feature/neurosonic-final-reproduction-v8`, created from `0e89b19`. The independent `8809336` history, V6 `63dd3dc`, reference comparison `f288035` and V7 commits remain in its ancestry. Commit `3349875` preserves the pre-existing Pilot 01 records, analysis, read-only tools and tests separately. V8 introduces no further pilot stage. No existing dataset files, weights, output folders or prior source implementations were changed.

| File | Implemented change |
|---|---|
| [Configs/cinebrain_final.json](../Configs/cinebrain_final.json) | One SHA-256-locked training configuration, no model or optimizer override flags. |
| [Src/final.py](../Src/final.py) | Reuse V7 tokenization, attention, initialization, time embedding, decoder, flow sampling and solver implementation. Add paper-priority residual LN, unit prior, exact interior denominator, 100 intervals, split enforcement and reversible source gain. |
| [Src/final_training.py](../Src/final_training.py) | Full epoch loop, one-device microbatch accumulation via the V7 update, two EMAs, isolated validation, deterministic permutations, archive verification, run lock, state restoration, logs and atomic retention. |
| [Scripts/train_final.py](../Scripts/train_final.py), [RunPod launcher](../Scripts/runpod_final.sh) | Preflight by default. Explicit fresh launch and same-run resume only. No public-weight input. |
| [Src/final_evaluation.py](../Src/final_evaluation.py) | Ordered matched held-out scoring, metadata and scorer digests, pooled reference-style FAD, both DNSMOS sides, LSD/SC, PSD, warmed inference time and protocol gating. |
| [Scripts/evaluate_final.py](../Scripts/evaluate_final.py), [Scripts/accept_final.py](../Scripts/accept_final.py) | Separate backend setup, final evaluation and numeric comparison with an independent protocol requirement. |
| [Scripts/check_final.py](../Scripts/check_final.py), [Tests/test_final.py](../Tests/test_final.py) | One real-data full-size CPU check without an optimizer, plus bounded architecture, equation, solver, training, interruption, backend and reporting regressions. |

## Intentional differences from V7

V7's execution path remains the parity baseline. Its reference-compatible residual RMSNorm, disabled dropout and 99-interval sampler remain available in that implementation. V8 uses residual LayerNorm for Eqs. 7–8, active middle-only dropout and 100 intervals. It prioritizes the unscaled standard normal in Eq. 3 and the unclamped interior velocity in Eq. 11. The endpoint still needs a documented finite extension. Weight count and token geometry are unchanged.

The short-run optimizer controls were replaced by the frozen reference-default scaling, warmup and cosine policy. Formal training always starts fresh, except when restoring its own committed V8 state. The 400th epoch's EMA1 is the only evaluation state. No pilot promotion, released weights, CFG, extra objectives, guidance sweep, test selection or extra dataset enters the run.

See the [registry](FINAL_PARAMETER_REGISTRY.md), [local verification](FINAL_LOCAL_VERIFICATION.md), [remaining blockers](FINAL_REMAINING_BLOCKERS.md) and [execution guide](FINAL_EXECUTION_GUIDE.md).
