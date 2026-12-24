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


## Time-Conditioned Gated Transformer

**Paper reference:** NeuroSonic, Section 2.2, Equations 7–8; Section 3.2.

### Paper-specified components

- Pre-normalized Transformer architecture.
- Time-conditioned adaptive layer normalization.
- Gated attention and MLP residual connections.
- Hidden dimension of 1024.
- Sixteen attention heads.
- MLP expansion ratio of 4.
- Sixteen Transformer blocks.
- Selective dropout in middle blocks.

### Implementation assumptions

| Component | Implementation choice |
|---|---|
| Time embedding | Sinusoidal embedding followed by a two-layer MLP |
| Frequency dimension | 256 |
| Maximum sinusoidal period | 10000 |
| Time embedding input scale | 1000 |
| Time activation | SiLU |
| Time modulation | Independent six-vector projection per Transformer block |
| Adaptive normalization | Non-affine LayerNorm followed by time-dependent scale and shift |
| LayerNorm epsilon | 1e-6 |
| Residual gate | Unconstrained feature-wise modulation |
| Gated MLP | SwiGLU-style architecture |
| Initialization | Standard PyTorch initialization |
| MLP dropout placement | After gated feature multiplication |

### Validation

- Time embedding shape and numerical stability.
- Adaptive modulation correctness.
- Gated MLP input/output shape.
- Complete Transformer block forward pass.
- Time-conditioning dependency.
- Zero-gate residual identity.
- End-to-end gradient propagation.
- Parameter count verification.

### Limitations

The paper does not fully specify the time embedding architecture, modulation network, gate parameterization, gated MLP variant, or initialization strategy. These components are independently designed implementations consistent with the published equations. Exact correspondence to the authors' implementation cannot be established from the paper alone.




## Complete NeuroSonic Architecture Integration

**Paper reference:** NeuroSonic, Section 2.2, Figure 1, and Section 3.2.

### Paper-specified components

- Joint EEG and corrupted-audio token processing.
- Time-conditioned Transformer stack.
- 16 Transformer blocks.
- Hidden dimension of 1024.
- 16 attention heads.
- Gated MLP expansion ratio of 4.
- Selective attention, projection, and feed-forward dropout in middle blocks.
- Predicted clean acoustic state as the network output.

### Implementation assumptions

| Component | Implementation choice |
|---|---|
| Transformer stack | Independent blocks registered with PyTorch ModuleList |
| Time conditioning | Shared time embedding with independent block-level modulation |
| Early dropout-free blocks | Blocks 1–4 |
| Middle dropout blocks | Blocks 5–12 |
| Late dropout-free blocks | Blocks 13–16 |
| Dropout probabilities | 0.1 for attention, projection, and MLP |
| Audio-token extraction | Retain the audio portion of the final joint sequence |
| Output head | Linear projection from hidden dimension to audio patch size |
| Final normalization | No additional normalization |
| Output activation | Unconstrained linear output |
| Waveform reconstruction | Concatenate predicted non-overlapping audio patches |

### Validation

- Audio patchification and unpatchification round-trip.
- Complete model forward pass.
- Output waveform shape verification.
- Selective dropout configuration and behavior.
- EEG-conditioning dependency.
- Flow-time-conditioning dependency.
- Corrupted-audio dependency.
- End-to-end gradient propagation.
- Optimizer parameter update.

### Limitations

Exact dropout rates, middle-block boundaries, output projection architecture, and waveform reconstruction details are not specified in the paper. These choices are configurable independent implementation assumptions.

The debug model is intended for functional validation only. The paper-scale architecture and dataset-specific configurations have not yet been empirically validated. Successful forward and backward passes do not establish EEG-to-speech reconstruction quality.



## Clean-state Velocity Objective and Numerical Integration

**Paper reference:** NeuroSonic, Sections 2.1–2.2, Equations 1–3 and 11; Section 3.2.

### Paper-specified components

- Standard Gaussian source distribution.
- Linear interpolation between Gaussian noise and clean acoustic signals.
- Clean acoustic state prediction.
- Conversion from predicted clean state to transport velocity.
- L1 velocity supervision.
- Fixed-step Heun integration with 100 inference steps.

### Mathematically derived specifications

- Target velocity: clean audio minus initial Gaussian noise.
- Predicted velocity: predicted clean state minus corrupted state, divided by remaining flow time.
- Velocity L1 loss is algebraically equivalent to time-weighted waveform L1 loss for t < 1.
- The final Euler update is algebraically equivalent to returning the predicted clean state.

### Implementation assumptions

| Component | Implementation choice |
|---|---|
| Training time distribution | Uniform |
| Training time cutoff | 1 - 1e-3 |
| Loss reduction | Per-sample L1 sum followed by batch mean |
| Target velocity computation | Direct subtraction of Gaussian noise from clean audio |
| Numerical precision | FP32 velocity arithmetic for low-precision inputs |
| Inference endpoint handling | 99 Heun intervals followed by one Euler interval for 100-step inference |
| Final state | Clean-state prediction at the beginning of the final interval |

### Validation

- Velocity conversion correctness.
- Equation 11 loss correctness.
- Weighted waveform-loss equivalence.
- Perfect-prediction zero-loss test.
- Endpoint validation.
- Oracle-model solver test.
- End-to-end gradient propagation.
- Fixed-batch overfitting.
- Generation smoke test.

### Limitations

The paper does not specify the training-time cutoff, exact loss reduction convention, mixed-precision strategy, or endpoint handling at t = 1. These choices are explicit reproduction assumptions and should be revisited if additional methodological information becomes available.

The endpoint-corrected solver is not strictly identical to 100 unmodified Heun steps. The fixed-batch training experiment validates optimization behavior but does not establish meaningful EEG-to-speech reconstruction performance.

## Formal Training Infrastructure

**Paper reference:** NeuroSonic, Section 3.2 — Implementation Details.

### Paper-specified components

- AdamW optimizer.
- Cosine learning-rate scheduling.
- Exponential moving average tracking.
- 400 training epochs.
- Batch size of 32.
- Velocity-based L1 training objective.

### Implementation assumptions

| Component | Implementation choice |
|---|---|
| Initial learning rate | 1e-4 |
| Minimum learning rate | 1e-6 |
| AdamW weight decay | 1e-2 |
| EMA decay | 0.999 |
| EMA update frequency | Every optimizer update |
| Scheduler granularity | Once per epoch |
| Validation objective | L1 velocity loss |
| Validation model | EMA model |
| Validation corruption | Fixed reproducible noise and flow times |
| Best checkpoint | Lowest validation velocity loss |
| Periodic checkpoints | Every 10 epochs |
| Training precision | FP32 for initial functional validation |

### Validation

- EMA numerical correctness.
- DataLoader interface compatibility.
- Complete epoch-based training.
- Cosine learning-rate scheduling.
- Training and validation history.
- Checkpoint serialization and restoration.
- Inference using restored EMA parameters.

### Limitations

The paper does not disclose exact learning rates, weight decay, EMA decay, scheduler update frequency, or checkpoint selection criteria. The current values are provisional reproduction assumptions.

The initial training pipeline is validated using synthetic tensors. Real-data training, mixed-precision optimization, GPU memory profiling, and complete interrupted-run reproducibility remain to be validated.