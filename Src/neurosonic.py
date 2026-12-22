import torch
import torch.nn as nn

from .tokenization import (
    MultimodalTokenizer,
    unpatchify_audio
)

from .embeddings import TimeEmbedding

from .transformer import GatedTransformerBlock


class NeuroSonic(nn.Module):
    """
    Independent implementation of NeuroSonic.

    Paper:
        NeuroSonic: Conditional Flow Matching
        for EEG-to-Speech Reconstruction.

    Inputs:
        zt:  (B, T2)    Corrupted audio
        t:   (B,)       Flow time
        eeg: (B, C, T1) EEG conditioning

    Output:
        X_pred: (B, T2) Predicted clean audio
    """

    def __init__(
        self,
        eeg_channels,
        eeg_patch_size,
        audio_patch_size,
        hidden_dim=1024,
        num_heads=16,
        num_blocks=16,
        expansion_ratio=4,
        frequency_dim=256,
        max_eeg_tokens=4096,
        max_audio_tokens=4096,
        attn_dropout=0.1,
        proj_dropout=0.1,
        mlp_dropout=0.1,
        dropout_start=4,
        dropout_end=12
    ):
        super().__init__()

        if num_blocks <= 0:
            raise ValueError(
                "num_blocks must be positive"
            )

        if not (
            0 <= dropout_start
            <= dropout_end
            <= num_blocks
        ):
            raise ValueError(
                "Invalid dropout block range"
            )

        self.eeg_channels = eeg_channels
        self.eeg_patch_size = eeg_patch_size
        self.audio_patch_size = audio_patch_size

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_blocks = num_blocks

        # 1. Equations 4-6
        self.tokenizer = MultimodalTokenizer(
            eeg_channels=eeg_channels,
            eeg_patch_size=eeg_patch_size,
            audio_patch_size=audio_patch_size,
            hidden_dim=hidden_dim,
            max_eeg_tokens=max_eeg_tokens,
            max_audio_tokens=max_audio_tokens
        )

        # 2. Flow-time conditioning
        self.time_embedding = TimeEmbedding(
            hidden_dim=hidden_dim,
            frequency_dim=frequency_dim
        )

        # 3. Equations 7-10
        self.blocks = nn.ModuleList()

        for block_index in range(num_blocks):

            use_dropout = (
                dropout_start
                <= block_index
                < dropout_end
            )

            block = GatedTransformerBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                expansion_ratio=expansion_ratio,

                attn_dropout=(
                    attn_dropout if use_dropout else 0.0
                ),

                proj_dropout=(
                    proj_dropout if use_dropout else 0.0
                ),

                mlp_dropout=(
                    mlp_dropout if use_dropout else 0.0
                )
            )

            self.blocks.append(block)

        # 4. Audio waveform prediction
        self.audio_head = nn.Linear(
            hidden_dim,
            audio_patch_size
        )

    def forward(self, zt, t, eeg):

        # Validate input shapes
        if zt.ndim != 2:
            raise ValueError(
                "zt must have shape (B, T2)"
            )

        if eeg.ndim != 3:
            raise ValueError(
                "eeg must have shape (B, C, T1)"
            )

        batch_size = zt.shape[0]

        if t.shape != (batch_size,):
            raise ValueError(
                "t must have shape (B,)"
            )

        if eeg.shape[0] != batch_size:
            raise ValueError(
                "EEG and audio batch sizes must match"
            )

        # 1. Joint EEG-audio token sequence
        Z = self.tokenizer(eeg, zt)

        # 2. Time embedding
        time_emb = self.time_embedding(t)

        # 3. Transformer stack
        for block in self.blocks:

            Z = block(Z, time_emb)

        # 4. Extract audio-token representations
        num_eeg_tokens = (
            eeg.shape[-1] // self.eeg_patch_size
        )

        audio_tokens = Z[
            :, num_eeg_tokens:, :
        ]

        # 5. Predict clean audio patches
        predicted_patches = self.audio_head(
            audio_tokens
        )

        # 6. Reconstruct predicted clean waveform
        X_pred = unpatchify_audio(
            predicted_patches
        )

        return X_pred