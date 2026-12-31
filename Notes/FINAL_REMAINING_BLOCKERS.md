# V8 remaining blockers

**The training configuration is frozen. No experimental parameter-selection stage remains.** The formal run still needs the original files and hardware. Quantitative paper equivalence remains unresolved.

## Operational requirements

- The local host has the paired index, audio and subject 1. Training requires the verified complete subject 1–4 EEG archives and subject 5 for validation. Final evaluation additionally requires subject 6. The launcher checks sizes and SHA-256 values. It never fills an absent split with other subjects.
- CUDA BF16, available accelerator memory, Pod filesystem capacity, runtime and full-run restart behavior remain unverified on RunPod. The formal target is a 32 GB RTX 5090 as in paper §3.2. Allow at least 15 GiB free for rolling replacement, logs and exact predictions, plus separate space for missing archives and metric caches. The supervised workflow requires all six subjects and working evaluation dependencies before starting.
- No existing Pod connection, approved per-invocation cap or configured rate was available for this audit. Follow the [execution guide](FINAL_EXECUTION_GUIDE.md) for the independent controller and provider deadline. No termination, stop, launch or volume operation is implemented by that controller.
- V7 remains independently runnable for its recorded diagnostics. Approval of a formal route alone leaves the exact training configuration unresolved. Supply the actual final V7 specification or commit before implementing that route. Neither the V7 CLI example nor an unpromoted pilot arm establishes it.
- The full 400 epochs and the 5,400-example held-out evaluation have not run. The existing checkpoints cannot be passed as V8 initial weights.

## Evidence still missing

| Evidence | Consequence |
|---|---|
| Historical Cine split, exclusion lists, temporal alignment, channel order, artifact correction, filtering and ICA records | The fixed split holds out subjects but shares stimuli. Upstream processing is taken from the supplied arrays without claiming provenance beyond the pinned files. |
| Historical normalization, source gain policy and scoring amplitude domain | V8 implements the documented defaults with the recorded local conventions. Target-derived gains cannot be used to calibrate reconstructed output. |
| Historical training arguments | Neither the release nor the pilot establishes author-used dropout rates, residual norm interpretation, distribution flags, seed, LR, EMA branch or endpoint convention. Paper conflicts and explicit fallback choices are fixed in the [registry](FINAL_PARAMETER_REGISTRY.md). |
| Original spectral implementation, FAD encoder, weight versions, feature conversion, DNSMOS variant and runtime | The available VGGish and DNSMOS implementations are real. Their local identities are recorded. The reference training engine reports MSE and L1, and its bundled KADtk does not establish the paper's FAD invocation. |
| Checkpoint selection, fold and repetition manifests, metric aggregation, SD unit and timing protocol | Report a single held-out cohort, per-clip variation and pooled FAD. No invented run SD. Generation seconds per clip and PSD remain descriptive. |

## Acceptance boundary

The published Cine targets are FAD 39.06, LSD 14.24, SC 0.64, SIG 1.95, BAK 1.64 and OVRL 1.44. Keep each inclusive symmetric bound `abs(measured − paper) / abs(paper) ≤ 0.05` at full precision, even when the deviation improves the score. Never widen it by the published SD or combine errors into an average.

The frozen local protocol has `protocol_matched=false`. The acceptance command always returns `BLOCKED` for this protocol, including a numeric six-of-six match. There is no CLI override or trusted flag in a supplied report. Only verified protocol evidence and a reviewed implementation matching that evidence could enable formal acceptance. Any correction affecting training inputs or dynamics would require an independently labeled new trajectory. Scorer-only corrections require matched reevaluation. This distinction does not delay the requested frozen run.
