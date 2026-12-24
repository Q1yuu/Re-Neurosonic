import math
import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """
    Fixed sinusoidal positional encoding.

    Input:
        tokens: (B, N, D)

    Output:
        tokens with positional information: (B, N, D)
    """

    def __init__(self, hidden_dim, max_len=4096):
        super().__init__()

        if hidden_dim <= 0 or hidden_dim % 2 != 0:
            raise ValueError(
                "hidden_dim must be positive and even"
            )

        if max_len <= 0:
            raise ValueError("max_len must be positive")

        # Token positions: (max_len, 1)
        position = torch.arange(
            max_len,
            dtype=torch.float32
        ).unsqueeze(1)

        # Frequencies: (hidden_dim // 2,)
        div_term = torch.exp(
            torch.arange(
                0, hidden_dim, 2,
                dtype=torch.float32
            ) * (-math.log(10000.0) / hidden_dim)
        )

        # Positional encoding matrix
        pe = torch.zeros(max_len, hidden_dim)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Shape: (1, max_len, hidden_dim)
        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, tokens):

        num_tokens = tokens.shape[1]

        if num_tokens > self.pe.shape[1]:
            raise ValueError(
                "Token sequence exceeds maximum length"
            )

        position_encoding = self.pe[:, :num_tokens]

        return tokens + position_encoding.to(
            dtype=tokens.dtype
        )

class TimeEmbedding(nn.Module):
    """
    Sinusoidal flow-time embedding followed by an MLP.

    Input:  (B,)
    Output: (B, hidden_dim)
    """

    def __init__(
        self,
        hidden_dim=1024,
        frequency_dim=256,
        max_period=10000,
        time_scale=1000.0
    ):
        super().__init__()

        if frequency_dim <= 0 or frequency_dim % 2 != 0:
            raise ValueError(
                "frequency_dim must be positive and even"
            )

        self.frequency_dim = frequency_dim
        self.time_scale = time_scale

        half_dim = frequency_dim // 2

        frequencies = torch.exp(
            -math.log(max_period)
            * torch.arange(
                half_dim,
                dtype=torch.float32
            )
            / half_dim
        )

        self.register_buffer(
            "frequencies",
            frequencies
        )

        self.mlp = nn.Sequential(
            nn.Linear(frequency_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, t):

        if t.ndim != 1:
            raise ValueError(
                "Flow time must have shape (B,)"
            )

        angles = (
            t.unsqueeze(-1)
            * self.time_scale
            * self.frequencies.unsqueeze(0)
        )

        embedding = torch.cat(
            (
                torch.cos(angles),
                torch.sin(angles)
            ),
            dim=-1
        )

        embedding = embedding.to(
            dtype=self.mlp[0].weight.dtype
        )

        return self.mlp(embedding)