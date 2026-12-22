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
