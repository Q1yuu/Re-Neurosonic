
import argparse
import time
import json

from pathlib import Path
from dataclasses import asdict

import torch

from torch.utils.data import (
    DataLoader,
    TensorDataset
)

from Src.config import ExperimentConfig

from Src.dataset import CineBrainDataset

from Src.preprocessing import (
    load_eeg_statistics
)

from Src.neurosonic import NeuroSonic

from Src.train import fit

from Src.runtime import (
    seed_everything,
    resolve_device,
    collect_runtime_info,
    save_json
)


def build_datasets(config, synthetic=False):

    dataset_config = config.dataset

    if synthetic:

        generator = torch.Generator()

        generator.manual_seed(
            config.training.seed
        )

        def make_dataset(num_samples):

            eeg = torch.randn(
                num_samples,
                dataset_config.eeg_channels,
                dataset_config.eeg_length,
                generator=generator
            )

            audio = torch.randn(
                num_samples,
                dataset_config.audio_length,
                generator=generator
            ) * 0.05

            return TensorDataset(eeg, audio)

        return (
            make_dataset(23),
            make_dataset(8)
        )

    # Require completed dataset preparation
    report_path = (
        config.output_dir
        / "dataset_report_full.json"
    )

    if not report_path.exists():

        raise FileNotFoundError(
            "Full dataset preparation report missing. "
            "Run Scripts.prepare_dataset first."
        )

    with report_path.open("r") as f:

        report = json.load(f)

    if (
        report["dataset_revision"]
        != dataset_config.revision
    ):

        raise ValueError(
            "Dataset revision mismatch"
        )

    if (
        report["split"]["train"]["subjects"]
        != sorted(dataset_config.train_subjects)
        or
        report["split"]["validation"]["subjects"]
        != sorted(dataset_config.val_subjects)
        or
        report["split"]["test"]["subjects"]
        != sorted(dataset_config.test_subjects)
    ):

        raise ValueError(
            "Dataset preparation split mismatch"
        )

    if (
        report["normalization"]
        != dataset_config.normalization
    ):

        raise ValueError(
            "Normalization configuration mismatch"
        )

    eeg_mean = None
    eeg_std = None

    if dataset_config.normalization == "channelwise":

        stats_path = (
            config.output_dir
            / "normalization.npz"
        )

        eeg_mean, eeg_std = load_eeg_statistics(
            stats_path,
            expected_train_subjects=(
                dataset_config.train_subjects
            ),
            expected_revision=(
                dataset_config.revision
            )
        )

    train_dataset = CineBrainDataset(
        data_root=dataset_config.data_root,
        subject_ids=dataset_config.train_subjects,
        eeg_mean=eeg_mean,
        eeg_std=eeg_std
    )

    val_dataset = CineBrainDataset(
        data_root=dataset_config.data_root,
        subject_ids=dataset_config.val_subjects,
        eeg_mean=eeg_mean,
        eeg_std=eeg_std
    )

    return train_dataset, val_dataset


def build_dataloaders(
    config,
    train_dataset,
    val_dataset,
    device
):

    training = config.training

    common_args = {
        "batch_size": training.micro_batch_size,
        "num_workers": training.num_workers,
        "pin_memory": device.type == "cuda",
        "drop_last": False
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **common_args
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **common_args
    )

    return train_loader, val_loader


def validate_resume_config(
    checkpoint_path,
    config
):

    # Only load trusted, self-generated checkpoints
    state = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    old_model = state["model_config"]

    if old_model != asdict(config.model):

        raise ValueError(
            "Checkpoint model configuration mismatch"
        )

    old_training = state["training_config"]

    new_training = asdict(config.training)

    # Keep the original optimization schedule
    protected_fields = [
        "epochs",
        "batch_size",
        "micro_batch_size",
        "learning_rate",
        "weight_decay",
        "min_learning_rate",
        "ema_decay",
        "time_eps",
        "precision",
        "max_grad_norm",
        "seed"
    ]

    for name in protected_fields:

        if old_training[name] != new_training[name]:

            raise ValueError(
                f"Resume configuration mismatch: {name}"
            )

    completed_epochs = state["epoch"]

    if completed_epochs >= config.training.epochs:

        raise ValueError(
            "Training has already completed"
        )

    del state


def run_training(
    config,
    device_name="auto",
    resume_from=None,
    dry_run=False,
    synthetic=False
):

    # 1. Validate configuration
    config.validate()

    device = resolve_device(device_name)

    print("Experiment:", config.experiment_name)
    print("Device:", device)

    print(
        "Effective batch size:",
        config.training.batch_size
    )

    print(
        "Micro-batch size:",
        config.training.micro_batch_size
    )

    print(
        "Accumulation steps:",
        config.training.accumulation_steps
    )

    print("Epochs:", config.training.epochs)

    if dry_run:

        print(json.dumps(
            asdict(config),
            indent=4
        ))

        print("Dry run passed.")
        return

    # Prevent synthetic experiments from writing
    # into formal experiment directories
    if synthetic:

        if not config.experiment_name.endswith("_debug"):

            raise ValueError(
                "Synthetic training requires a "
                "dedicated _debug configuration"
            )

        if config.model.hidden_dim > 128:

            raise ValueError(
                "Synthetic local test model is too large"
            )

    if (
        device.type == "cuda"
        and config.training.precision == "bf16"
        and not torch.cuda.is_bf16_supported()
    ):

        raise RuntimeError(
            "Selected GPU does not support BF16"
        )

    # 2. Set random seed before model initialization
    seed_everything(config.training.seed)

    output_dir = config.output_dir

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_dir = output_dir / "checkpoints"

    config.training.checkpoint_dir = str(
        checkpoint_dir
    )

    latest_checkpoint = (
        checkpoint_dir / "latest.pt"
    )

    # Prevent accidental overwrite
    if resume_from is None:

        if latest_checkpoint.exists():

            raise FileExistsError(
                "Experiment already has a checkpoint. "
                "Use --resume or a new experiment name."
            )

    else:

        resume_from = Path(resume_from)

        if not resume_from.is_file():

            raise FileNotFoundError(resume_from)

        if (
            resume_from.parent.resolve()
            != checkpoint_dir.resolve()
        ):

            raise ValueError(
                "Resume checkpoint must belong "
                "to this experiment"
            )

        saved_config = ExperimentConfig.load(
            output_dir / "experiment_config.json"
        )

        if asdict(saved_config.dataset) != asdict(
            config.dataset
        ):

            raise ValueError(
                "Resume dataset configuration mismatch"
            )

        validate_resume_config(
            resume_from,
            config
        )

    # 3. Prepare training and validation data
    train_dataset, val_dataset = build_datasets(
        config,
        synthetic=synthetic
    )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    train_loader, val_loader = build_dataloaders(
        config,
        train_dataset,
        val_dataset,
        device
    )

    # 4. Initialize model
    model = NeuroSonic(
        **asdict(config.model)
    )

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        "Trainable parameters:",
        f"{parameter_count:,}"
    )

    # 5. Save experiment configuration
    config.save(
        output_dir / "experiment_config.json"
    )

    runtime_info = collect_runtime_info(device)

    runtime_info["model_parameters"] = (
        parameter_count
    )

    runtime_info["synthetic_data"] = synthetic

    runtime_info["training_samples"] = (
        len(train_dataset)
    )

    runtime_info["validation_samples"] = (
        len(val_dataset)
    )

    save_json(
        runtime_info,
        output_dir / "runtime_info.json"
    )

    # 6. Execute training
    start_time = time.perf_counter()

    model, ema, history = fit(
        model,
        train_loader,
        val_loader,
        config.model,
        config.training,
        device=device,
        resume_from=resume_from
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    # 7. Save training history
    save_json(
        history,
        output_dir / "training_history.json"
    )

    summary = {
        "experiment": config.experiment_name,
        "completed_epochs": len(
            history["train_loss"]
        ),
        "best_validation_loss": min(
            history["val_loss"]
        ),
        "session_runtime_seconds": elapsed,
        "model_parameters": parameter_count,
        "synthetic_data": synthetic
    }

    save_json(
        summary,
        output_dir / "training_summary.json"
    )

    print(
        json.dumps(summary, indent=4)
    )

    print("Training completed.")
    print("Outputs:", output_dir)

    return model, ema, history


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True
    )

    parser.add_argument(
        "--device",
        default="auto"
    )

    parser.add_argument(
        "--resume",
        default=None
    )

    parser.add_argument(
        "--dry-run",
        action="store_true"
    )

    parser.add_argument(
        "--synthetic",
        action="store_true"
    )

    args = parser.parse_args()

    config = ExperimentConfig.load(
        args.config
    )

    run_training(
        config,
        device_name=args.device,
        resume_from=args.resume,
        dry_run=args.dry_run,
        synthetic=args.synthetic
    )
