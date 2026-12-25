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

        # 4. Ensure compatible dtypes for mixed precision
        q = q.to(v.dtype)
        k = k.to(v.dtype)

        # 5. Attention computation
        if return_attention:

            # Explicit attention for inspection
            scores = (
                q @ k.transpose(-2, -1)
            ) * self.scale

            attention = torch.softmax(
                scores,
                dim=-1
            )

            weights = self.attn_dropout(attention)

            out = weights @ v

        else:

            # Optimized attention for training/inference
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=(
                    self.attn_dropout.p
                    if self.training
                    else 0.0
                ),
                is_causal=False,
                scale=self.scale
            )

        # 6. Merge attention heads
        out = self.merge_heads(out)

        # 7. Output projection
        out = self.out_proj(out)
        out = self.proj_dropout(out)

        if return_attention:
            return out, attention

        return out


class GatedMLP(nn.Module):
    """
    SwiGLU-style gated feed-forward network.

    Input:  (B, N, D)
    Output: (B, N, D)
    """

    def __init__(
        self,
        hidden_dim=1024,
        expansion_ratio=4,
        dropout=0.0
    ):
        super().__init__()

        intermediate_dim = int(
            hidden_dim * expansion_ratio
        )

        self.gate_proj = nn.Linear(
            hidden_dim,
            intermediate_dim
        )

        self.value_proj = nn.Linear(
            hidden_dim,
            intermediate_dim
        )

        self.out_proj = nn.Linear(
            intermediate_dim,
            hidden_dim
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        gate = F.silu(self.gate_proj(x))

        value = self.value_proj(x)

        hidden = gate * value

        hidden = self.dropout(hidden)

        output = self.out_proj(hidden)

        return output

def modulate(x, scale, shift):
    """
    Apply time-dependent feature modulation.

    x:     (B, N, D)
    scale: (B, D)
    shift: (B, D)
    """

    return (
        x * scale.unsqueeze(1)
        + shift.unsqueeze(1)
    )

class GatedTransformerBlock(nn.Module):
    """
    Time-conditioned pre-normalized Transformer block.

    Paper reference:
        NeuroSonic, Equations 7-10.

    Inputs:
        x:              (B, N, D)
        time_embedding: (B, D)

    Output:
        x:              (B, N, D)
    """

    def __init__(
        self,
        hidden_dim=1024,
        num_heads=16,
        expansion_ratio=4,
        attn_dropout=0.0,
        proj_dropout=0.0,
        mlp_dropout=0.0,
        eps=1e-6
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        # Pre-normalization
        self.norm1 = nn.LayerNorm(
            hidden_dim,
            elementwise_affine=False,
            eps=eps
        )

        self.norm2 = nn.LayerNorm(
            hidden_dim,
            elementwise_affine=False,
            eps=eps
        )

        # Equations 9-10
        self.attention = MultiHeadSelfAttention(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
            proj_dropout=proj_dropout,
            eps=eps
        )

        # Gated feed-forward network
        self.mlp = GatedMLP(
            hidden_dim=hidden_dim,
            expansion_ratio=expansion_ratio,
            dropout=mlp_dropout
        )

        # Generate six modulation vectors
        self.time_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                hidden_dim,
                6 * hidden_dim
            )
        )

    def forward(self, x, time_embedding):

        if x.ndim != 3:
            raise ValueError(
                "Expected tokens of shape (B, N, D)"
            )

        if x.shape[-1] != self.hidden_dim:
            raise ValueError(
                "Unexpected token dimension"
            )

        if time_embedding.shape != (
            x.shape[0],
            self.hidden_dim
        ):
            raise ValueError(
                "Unexpected time embedding shape"
            )

        # Generate modulation parameters
        modulation = self.time_modulation(
            time_embedding
        )

        (
            scale_msa,
            shift_msa,
            gate_msa,
            scale_mlp,
            shift_mlp,
            gate_mlp
        ) = modulation.chunk(6, dim=-1)

        # Equation 7: AdaLN + attention
        attention_input = modulate(
            self.norm1(x),
            scale_msa,
            shift_msa
        )

        attention_output = self.attention(
            attention_input
        )

        # Gated attention residual
        x = (
            x
            + gate_msa.unsqueeze(1)
            * attention_output
        )

        # Equation 8: AdaLN + gated MLP
        mlp_input = modulate(
            self.norm2(x),
            scale_mlp,
            shift_mlp
        )

        mlp_output = self.mlp(mlp_input)

        # Gated MLP residual
        x = (
            x
            + gate_mlp.unsqueeze(1)
            * mlp_output
        )

        return x