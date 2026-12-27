from dataclasses import (
    dataclass,
    field,
    asdict
)

from pathlib import Path

import json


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


@dataclass
class DatasetConfig:

    # Dataset identity
    dataset_name: str = "cinebrain"

    repo_id: str = "Y-Research-Group/NeuroSonic"

    data_root: str = "datasets/cinebrain"

    revision: str = (
        "ba1498dab4e4c3e18d10b7ee6e957f4dcdfc4e6a"
    )

    # Signal configuration
    eeg_channels: int = 64

    eeg_sampling_rate: int = 1000

    audio_sampling_rate: int = 16000

    duration_seconds: int = 4

    # Proposed cross-subject split
    train_subjects: tuple = (1, 2, 3, 4)

    val_subjects: tuple = (5,)

    test_subjects: tuple = (6,)

    # Preprocessing
    normalization: str = "channelwise"

    @property
    def eeg_length(self):

        return (
            self.eeg_sampling_rate
            * self.duration_seconds
        )

    @property
    def audio_length(self):

        return (
            self.audio_sampling_rate
            * self.duration_seconds
        )

    def validate(self):

        train = set(self.train_subjects)
        val = set(self.val_subjects)
        test = set(self.test_subjects)

        if not train or not val or not test:

            raise ValueError(
                "Dataset splits cannot be empty"
            )

        if train & val or train & test or val & test:

            raise ValueError(
                "Subject leakage detected"
            )

        if train | val | test != set(range(1, 7)):

            raise ValueError(
                "Invalid CineBrain subject allocation"
            )

        if self.normalization not in (
            "none",
            "channelwise"
        ):

            raise ValueError(
                "Unsupported normalization"
            )

@dataclass
class InferenceConfig:

    num_steps: int = 100

    solver: str = "heun"

    time_eps: float = 1e-3

    batch_size: int = 1

    seed: int = 42


@dataclass
class ExperimentConfig:

    experiment_name: str = "cinebrain_neurosonic_v1"

    output_root: str = "outputs"

    model: NeuroSonicConfig = field(
        default_factory=NeuroSonicConfig
    )

    training: TrainingConfig = field(
        default_factory=TrainingConfig
    )

    dataset: DatasetConfig = field(
        default_factory=DatasetConfig
    )

    inference: InferenceConfig = field(
        default_factory=InferenceConfig
    )

    @property
    def output_dir(self):

        project_root = Path(__file__).resolve().parent.parent

        return (
            project_root
            / self.output_root
            / self.experiment_name
        ).resolve()

    def validate(self):

        self.dataset.validate()

        # Validate accumulation configuration
        _ = self.training.accumulation_steps

        # Model and dataset compatibility
        if (
            self.model.eeg_channels
            != self.dataset.eeg_channels
        ):

            raise ValueError(
                "EEG channel mismatch"
            )

        if (
            self.dataset.eeg_length
            % self.model.eeg_patch_size != 0
        ):

            raise ValueError(
                "Invalid EEG patch size"
            )

        if (
            self.dataset.audio_length
            % self.model.audio_patch_size != 0
        ):

            raise ValueError(
                "Invalid audio patch size"
            )

        eeg_tokens = (
            self.dataset.eeg_length
            // self.model.eeg_patch_size
        )

        audio_tokens = (
            self.dataset.audio_length
            // self.model.audio_patch_size
        )

        if eeg_tokens > self.model.max_eeg_tokens:

            raise ValueError(
                "EEG token capacity exceeded"
            )

        if audio_tokens > self.model.max_audio_tokens:

            raise ValueError(
                "Audio token capacity exceeded"
            )

        if self.inference.solver != "heun":

            raise ValueError(
                "Unsupported inference solver"
            )

        if self.inference.num_steps <= 0:

            raise ValueError(
                "Invalid inference steps"
            )

        if not 0 < self.training.time_eps < 1:

            raise ValueError(
                "Invalid training time epsilon"
            )

        if not 0 < self.inference.time_eps < 1:

            raise ValueError(
                "Invalid inference time epsilon"
            )

    def save(self, path):

        self.validate()

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with path.open("w") as f:

            json.dump(
                asdict(self),
                f,
                indent=4
            )

    @classmethod
    def load(cls, path):

        with Path(path).open("r") as f:

            data = json.load(f)

        dataset_args = data["dataset"]

        for name in (
            "train_subjects",
            "val_subjects",
            "test_subjects"
        ):

            dataset_args[name] = tuple(
                dataset_args[name]
            )

        config = cls(

            experiment_name=data["experiment_name"],

            output_root=data["output_root"],

            model=NeuroSonicConfig(
                **data["model"]
            ),

            training=TrainingConfig(
                **data["training"]
            ),

            dataset=DatasetConfig(
                **dataset_args
            ),

            inference=InferenceConfig(
                **data["inference"]
            )
        )

        config.validate()

        return config
