## Multimodal Tokenization and Alignment

**Paper reference:** NeuroSonic, Section 2.2, Equations 4–6.

### Paper-specified components

- Non-overlapping EEG and audio patches.
- Modality-specific encoders projecting patches into a shared latent space.
- Learnable modality embeddings.
- Positional encodings.
- Joint EEG–audio token sequence.
- Hidden dimension of 1024.

### Implementation assumptions

| Component | Implementation choice | Rationale |
|---|---|---|
| EEG patchification | Temporal patches containing all EEG channels | Preserves multichannel information within each temporal window |
| Audio patchification | Non-overlapping waveform segments | Direct implementation of patch-based representation |
| Modality-specific encoders | Independent linear projections | Minimal learnable implementation consistent with Equation 4 |
| Modality initialization | Zero-initialized learnable vectors | Provides independent trainable modality identifiers |
| Positional encoding | Fixed sinusoidal encoding | Standard Transformer-compatible representation |
| Position indexing | Separate zero-based position indices for each modality | Preserves within-modality temporal ordering |
| Non-divisible signal lengths | Raise an explicit error | Prevents silent truncation |
| Patch sizes | Configurable | Exact patch sizes are not specified in the paper |

### Validation

- Patch content and shape verification.
- Joint sequence shape verification.
- Learnable parameter count verification.
- Token ordering verification.
- Gradient flow verification.

### Limitations

The exact encoder architecture, patch sizes, positional encoding strategy, and modality initialization used by the authors are not fully specified. The current implementation represents an independently designed realization of Equations 4–6 rather than a confirmed exact match to the authors' implementation.