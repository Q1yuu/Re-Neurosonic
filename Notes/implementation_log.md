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



## Global Multi-head Self-Attention and Q/K RMSNorm

**Paper reference:** NeuroSonic, Section 2.2, Equations 9–10; Section 3.2.

### Paper-specified components

- Global self-attention over the joint EEG–audio token sequence.
- Hidden dimension: 1024.
- Number of attention heads: 16.
- Per-head RMS normalization of queries and keys.
- Scaled dot-product attention.
- Multi-head output concatenation and projection.
- Selective attention and projection dropout in middle Transformer blocks.

### Mathematically derived specifications

- Head dimension: 1024 / 16 = 64.
- Attention score shape: (B, H, N, N).
- Attention scaling factor: 1 / sqrt(64) = 0.125.
- Input and output shape: (B, N, 1024).

### Implementation assumptions

| Component | Implementation choice |
|---|---|
| Q/K/V projections | Three independent affine projections |
| Projection bias | Enabled |
| RMSNorm epsilon | 1e-6 |
| RMSNorm affine scale | Learnable |
| RMSNorm parameters | Separate Q/K scales shared across heads |
| Attention masking | No causal mask; global bidirectional attention |
| Attention computation | Explicit scaled dot-product attention |
| Default dropout | 0.0, configured later at block level |

### Validation

- Input and output shape verification.
- Attention matrix shape verification.
- RMS normalization verification.
- Softmax row-sum verification.
- Cross-modal computational dependency test.
- Parameter count verification.
- Gradient flow verification.

### Limitations

The paper does not fully specify projection biases, RMSNorm epsilon, affine parameter sharing, or dropout probabilities. These choices are configurable implementation assumptions. Attention visualization and cross-modal dependency tests on randomly initialized models do not establish learned neural-acoustic alignment.