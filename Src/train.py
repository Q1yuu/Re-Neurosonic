import random
from pathlib import Path

import torch

from .ema import ModelEMA

from .objectives import neurosonic_loss

from .checkpoint import (
    save_checkpoint,
    load_checkpoint
)

# Single epoch training
def train_one_epoch(
    model,
    dataloader,
    optimizer,
    ema,
    device,
    config,
    global_step=0
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_index, batch in enumerate(
        dataloader
    ):

        eeg, clean_audio = batch

        eeg = eeg.to(device)

        clean_audio = clean_audio.to(device)

        batch_size = eeg.shape[0]

        optimizer.zero_grad(set_to_none=True)

        loss = neurosonic_loss(
            model,
            eeg,
            clean_audio,
            time_eps=config.time_eps
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                f"Non-finite loss at step {global_step}"
            )

        loss.backward()

        optimizer.step()

        ema.update(model)

        global_step += 1

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

        if (
            global_step % config.log_interval == 0
        ):

            print(
                f"Step {global_step} | "
                f"Loss: {loss.item():.6f}"
            )

    if total_samples == 0:
        raise ValueError("Empty training dataloader")

    mean_loss = total_loss / total_samples

    return mean_loss, global_step

# Validation
@torch.no_grad()
def validate(
    model,
    dataloader,
    device,
    config
):

    model.eval()

    generator = torch.Generator(
        device="cpu"
    )

    generator.manual_seed(
        config.seed + 1000
    )

    total_loss = 0.0
    total_samples = 0

    for eeg, clean_audio in dataloader:

        batch_size = eeg.shape[0]

        noise = torch.randn(
            clean_audio.shape,
            generator=generator,
            dtype=torch.float32
        ).to(device)

        t = torch.rand(
            batch_size,
            generator=generator
        ).to(device)

        t = t * (1.0 - config.time_eps)

        eeg = eeg.to(device)

        clean_audio = clean_audio.to(device)

        loss = neurosonic_loss(
            model,
            eeg,
            clean_audio,
            noise=noise,
            t=t
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite validation loss"
            )

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Empty validation dataloader")

    return total_loss / total_samples

def fit(
    model,
    train_loader,
    val_loader,
    model_config,
    training_config,
    device="cpu",
    resume_from=None
):

    config = training_config

    if config.epochs <= 0:
        raise ValueError("epochs must be positive")

    if config.log_interval <= 0:
        raise ValueError("Invalid log interval")

    if config.checkpoint_interval <= 0:
        raise ValueError("Invalid checkpoint interval")

    random.seed(config.seed)

    torch.manual_seed(config.seed)

    device = torch.device(device)

    model = model.to(device)

    # Paper: AdamW optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    # Paper: cosine learning rate scheduling
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.epochs,
            eta_min=config.min_learning_rate
        )
    )

    # Paper: EMA tracking
    ema = ModelEMA(
        model,
        decay=config.ema_decay
    )

    start_epoch = 0

    global_step = 0

    best_val_loss = float("inf")

    history = {
        "train_loss": [],
        "val_loss": [],
        "learning_rate": []
    }

    checkpoint_dir = Path(
        config.checkpoint_dir
    )

    # Resume training if requested
    if resume_from is not None:

        state = load_checkpoint(
            resume_from,
            model,
            ema,
            optimizer,
            scheduler
        )

        start_epoch = state["epoch"]

        global_step = state["global_step"]

        best_val_loss = state["best_val_loss"]

        history = state["history"]

    for epoch in range(
        start_epoch,
        config.epochs
    ):

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        # 1. Train
        train_loss, global_step = (
            train_one_epoch(
                model,
                train_loader,
                optimizer,
                ema,
                device,
                config,
                global_step
            )
        )

        # 2. Validate using EMA parameters
        val_loss = validate(
            ema.model,
            val_loader,
            device,
            config
        )

        # 3. Record training history
        history["train_loss"].append(
            train_loss
        )

        history["val_loss"].append(
            val_loss
        )

        history["learning_rate"].append(
            current_lr
        )

        # 4. Advance learning rate schedule
        scheduler.step()

        # 5. Best model tracking
        improved = val_loss < best_val_loss

        if improved:

            best_val_loss = val_loss

        # 6. Print epoch summary
        print(
            f"Epoch {epoch + 1}/{config.epochs} | "
            f"Train: {train_loss:.6f} | "
            f"Val: {val_loss:.6f} | "
            f"LR: {current_lr:.2e}"
        )

        # 7. Save checkpoints
        checkpoint_args = dict(
            model=model,
            ema=ema,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch + 1,
            global_step=global_step,
            best_val_loss=best_val_loss,
            model_config=model_config,
            training_config=config,
            history=history
        )

        save_checkpoint(
            checkpoint_dir / "latest.pt",
            **checkpoint_args
        )

        if improved:

            save_checkpoint(
                checkpoint_dir / "best.pt",
                **checkpoint_args
            )

        if (
            (epoch + 1)
            % config.checkpoint_interval == 0
        ):

            save_checkpoint(
                checkpoint_dir
                / f"epoch_{epoch + 1:04d}.pt",
                **checkpoint_args
            )

    return model, ema, history