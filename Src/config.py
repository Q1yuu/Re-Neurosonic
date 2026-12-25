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

    # Paper-specified training settings
    epochs: int = 400
    batch_size: int = 32

    # Micro-batch configuration
    micro_batch_size: int = 8

    # Optimizer assumptions
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    min_learning_rate: float = 1e-6

    # Mixed precision
    precision: str = "bf16"

    # AdamW implementation
    optimizer_foreach: bool = False

    # Gradient monitoring
    max_grad_norm: float | None = None

    # EMA
    ema_decay: float = 0.999

    # Flow matching numerical stability
    time_eps: float = 1e-3

    # Reproducibility
    seed: int = 42

    # Data loading
    num_workers: int = 0

    # Checkpoints
    checkpoint_dir: str = "checkpoints"
    checkpoint_interval: int = 10
    keep_last_n: int = 2

    # Logging
    log_interval: int = 100

    @property
    def accumulation_steps(self):

        if self.micro_batch_size <= 0:
            raise ValueError(
                "micro_batch_size must be positive"
            )

        if self.batch_size <= 0:
            raise ValueError(
                "batch_size must be positive"
            )

        if self.batch_size % self.micro_batch_size != 0:
            raise ValueError(
                "batch_size must be divisible "
                "by micro_batch_size"
            )

        return (
            self.batch_size // self.micro_batch_size
        )
