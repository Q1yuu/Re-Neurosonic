import torch
import torch.nn as nn


def patchify_audio(audio, patch_size):
    """
    Partition audio waveforms into non-overlapping patches.

    Args:
        audio: Tensor of shape (B, T2).
        patch_size: Number of samples per patch.

    Returns:
        Tensor of shape (B, N_A, P_A).
    """

    # Validate input dimensions
    if audio.ndim != 2:
        raise ValueError("Audio must have shape (B, T2)")

    if patch_size <= 0:
        raise ValueError("Patch size must be positive")

    if audio.shape[-1] % patch_size != 0:
     raise ValueError("Audio length must be divisible by patch size")
    
    # Partition the waveform into patches
    patches = audio.unfold(dimension=-1, size = patch_size, step = patch_size)

    return patches

def patchify_eeg(eeg, patch_size):
    """
    Partition EEG into non-overlapping temporal patches.

    Args:
        eeg: Tensor of shape (B, C, T1).
        patch_size: Number of time points per patch.

    Returns:
        Tensor of shape (B, N_E, C * P_E).
    """

    # Validate input dimensions
    if eeg.ndim != 3:
        raise ValueError("EEG must have shape (B, C, T1)")

    if patch_size <= 0:
        raise ValueError("Patch size must be positive")

    if eeg.shape[-1] % patch_size != 0:
        raise ValueError("EEG length must be divisible by patch size")

    # Partition along the temporal dimension
    patches = eeg.unfold(-1, patch_size, patch_size)

    # Rearrange dimensions
    patches = patches.permute(0, 2, 1, 3)

    # Flatten each EEG patch
    patches = patches.flatten(start_dim=2)

    return patches