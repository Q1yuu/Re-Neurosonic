# Parameters in Tensor

# E - EEG wave condition
(B, C, T1)	EEG recordings

# x{0} - Gaussian noise
(B, T2)	Gaussian noise

# x{1} - Real audio record
(B, T2)	Clean audio waveform

# x{t} - Intermediate state
(B, T2)	Corrupted audio waveform

# t - Flow time
(B,)
# v{target} - Target velocity
# v{predict} - Predicted velocity
# L - Loss
# Batch size - number of EEG-Audio pair samples


# Neurosonic Architecture requirement
Input: EEG(E) corrupted audio(Zt) flow time(t)
Tokenization: Non-overlapping patches
Embedding: Shared latent space
Transformer depth: 16
Hidden dimension: 1024
Attention heads: 16
MLP expansion: 4
Normalization: AdaLN Q/K RMSNorm
Residual connections: Gated
Dropout: Middle blocks only
Model output: Predicted clean acoustic state(X{pred})

objectives.py
Equation 3、11、velocity conversion、loss reduction

inference.py
Heun integration、endpoint handling

ode_solver.py
Numerical integration

tokenization.py
Patch ordering、projection、unpatchify

embeddings.py
Time、position、modality embeddings

transformer.py
AdaLN、RMSNorm、SDPA、gated MLP

neurosonic.py
Complete architecture

dataset.py
EEG selection、audio pairing

preprocessing.py
Normalization、signal processing

config.py
All hyperparameters

train.py
Optimization、EMA、scheduling

checkpoint.py
Training state restoration