from dataclasses import dataclass


@dataclass
class NeuroSonicConfig:

    # Dataset-dependent parameters
    eeg_channels: int
    eeg_patch_size: int
    audio_patch_size: int

    # Paper architecture
    hidden_dim: int = 1024
    num_heads: int = 16
    num_blocks: int = 16
    expansion_ratio: int = 4

    # Implementation assumptions
    frequency_dim: int = 256

    max_eeg_tokens: int = 4096
    max_audio_tokens: int = 4096

    attn_dropout: float = 0.1
    proj_dropout: float = 0.1
    mlp_dropout: float = 0.1

    dropout_start: int = 4
    dropout_end: int = 12


@dataclass
class TrainingConfig:

    # Paper-specified settings
    epochs: int = 400
    batch_size: int = 32

    # Optimizer assumptions
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2

    # Cosine scheduler assumption
    min_learning_rate: float = 1e-6

    # EMA assumption
    ema_decay: float = 0.999

    # Numerical stability assumption
    time_eps: float = 1e-3

    # Training infrastructure
    seed: int = 42
    num_workers: int = 0
    checkpoint_dir: str = "checkpoints"
    checkpoint_interval: int = 10
    log_interval: int = 100