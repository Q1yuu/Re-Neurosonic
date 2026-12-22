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

    