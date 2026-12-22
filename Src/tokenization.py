import torch
import torch.nn as nn
from .embeddings import SinusoidalPositionalEncoding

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

class MultimodalTokenizer(nn.Module):
    """
    NeuroSonic multimodal tokenization.

    Paper reference:
        Section 2.2, Equations 4-6.

    Inputs:
        eeg:   (B, C, T1)
        audio: (B, T2)

    Output:
        Joint tokens: (B, N_E + N_A, D)
    """

    def __init__(
        self,
        eeg_channels,
        eeg_patch_size,
        audio_patch_size,
        hidden_dim=1024,
        max_eeg_tokens=4096,
        max_audio_tokens=4096
    ):
        super().__init__()

        self.eeg_channels = eeg_channels
        self.eeg_patch_size = eeg_patch_size
        self.audio_patch_size = audio_patch_size
        self.hidden_dim = hidden_dim

        # Equation 4: modality-specific projection
        self.eeg_encoder = nn.Linear(
            eeg_channels * eeg_patch_size,
            hidden_dim
        )

        self.audio_encoder = nn.Linear(
            audio_patch_size,
            hidden_dim
        )

        # Equation 5: learnable modality embeddings
        self.eeg_modality = nn.Parameter(
            torch.zeros(1, 1, hidden_dim)
        )

        self.audio_modality = nn.Parameter(
            torch.zeros(1, 1, hidden_dim)
        )

        # Equation 5: positional encoding
        self.eeg_position = SinusoidalPositionalEncoding(
            hidden_dim,
            max_len=max_eeg_tokens
        )

        self.audio_position = SinusoidalPositionalEncoding(
            hidden_dim,
            max_len=max_audio_tokens
        )

    def forward(self, eeg, audio):

        # Validate input
        if eeg.ndim != 3 or audio.ndim != 2:
            raise ValueError(
                "Expected EEG (B, C, T1) and audio (B, T2)"
            )

        if eeg.shape[0] != audio.shape[0]:
            raise ValueError("Batch sizes must match")

        if eeg.shape[1] != self.eeg_channels:
            raise ValueError("Unexpected EEG channel count")

        # Step 1: Patchification
        eeg_patches = patchify_eeg(
            eeg,
            self.eeg_patch_size
        )

        audio_patches = patchify_audio(
            audio,
            self.audio_patch_size
        )

        # Step 2: Equation 4
        eeg_tokens = self.eeg_encoder(eeg_patches)

        audio_tokens = self.audio_encoder(audio_patches)

        # Step 3: Equation 5 - modality identity
        eeg_tokens = eeg_tokens + self.eeg_modality

        audio_tokens = audio_tokens + self.audio_modality

        # Step 4: Equation 5 - position information
        eeg_tokens = self.eeg_position(eeg_tokens)

        audio_tokens = self.audio_position(audio_tokens)

        # Step 5: Equation 6 - joint sequence
        joint_tokens = torch.cat(
            (eeg_tokens, audio_tokens),
            dim=1
        )

        return joint_tokens


def unpatchify_audio(patches):
    """
    Reconstruct audio waveforms from non-overlapping patches.

    Args:
        patches: Tensor of shape (B, N_A, P_A).

    Returns:
        Waveform tensor of shape (B, T2).
    """

    if patches.ndim != 3:
        raise ValueError(
            "Expected patches of shape (B, N_A, P_A)"
        )

    batch_size = patches.shape[0]

    return patches.reshape(batch_size, -1)