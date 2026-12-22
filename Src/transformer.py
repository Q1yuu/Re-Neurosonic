import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """
    Global multi-head self-attention with Q/K RMSNorm.

    Paper reference:
        NeuroSonic, Section 2.2, Equations 9-10.

    Input:
        x: (B, N, D)

    Output:
        out: (B, N, D)
    """

    def __init__(
        self,
        hidden_dim=1024,
        num_heads=16,
        attn_dropout=0.0,
        proj_dropout=0.0,
        eps=1e-6
    ):
        super().__init__()

        if hidden_dim <= 0 or num_heads <= 0:
            raise ValueError(
                "hidden_dim and num_heads must be positive"
            )

        if hidden_dim % num_heads != 0:
            raise ValueError(
                "hidden_dim must be divisible by num_heads"
            )

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.scale = self.head_dim ** -0.5

        # Query, Key, Value projections
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)

        # Equation 10: per-head Q/K normalization
        self.q_norm = nn.RMSNorm(
            self.head_dim,
            eps=eps
        )

        self.k_norm = nn.RMSNorm(
            self.head_dim,
            eps=eps
        )

        # Equation 9: output projection
        self.out_proj = nn.Linear(
            hidden_dim,
            hidden_dim
        )

        # Selective dropout will be configured
        # at the transformer-block level
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.proj_dropout = nn.Dropout(proj_dropout)

    def split_heads(self, x):

        B, N, D = x.shape

        x = x.reshape(
            B,
            N,
            self.num_heads,
            self.head_dim
        )

        return x.transpose(1, 2)

    def merge_heads(self, x):

        B, H, N, Dh = x.shape

        x = x.transpose(1, 2)

        return x.reshape(B, N, self.hidden_dim)

    def forward(self, x, return_attention=False):

        if x.ndim != 3:
            raise ValueError(
                "Expected input shape (B, N, D)"
            )

        if x.shape[-1] != self.hidden_dim:
            raise ValueError(
                "Unexpected input embedding dimension"
            )

        # 1. Linear projections
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Split into attention heads
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # 3. Equation 10: Q/K RMSNorm
        q = self.q_norm(q)
        k = self.k_norm(k)

        # 4. Equation 9: scaled dot-product
        scores = (
            q @ k.transpose(-2, -1)
        ) * self.scale

        # 5. Softmax over key positions
        attention = torch.softmax(
            scores,
            dim=-1
        )

        # 6. Attention dropout
        weights = self.attn_dropout(attention)

        # 7. Weighted aggregation of values
        out = weights @ v

        # 8. Merge attention heads
        out = self.merge_heads(out)

        # 9. Output projection
        out = self.out_proj(out)
        out = self.proj_dropout(out)

        if return_attention:
            return out, attention

        return out