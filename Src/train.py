import random
from pathlib import Path

import torch

import time
from contextlib import nullcontext

from .ema import ModelEMA

from .objectives import neurosonic_loss

from .checkpoint import (
    save_checkpoint,
    load_checkpoint,
    prune_periodic_checkpoints
)

def precision_context(device, config):

    device = torch.device(device)

    if config.precision == "fp32":
        return nullcontext()

    if config.precision == "bf16":

        if device.type != "cuda":
            return nullcontext()

        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "Current GPU does not support BF16"
            )

        return torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16
        )

    raise ValueError(
        f"Unsupported precision: {config.precision}"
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

    device = torch.device(device)

    accumulation_steps = config.accumulation_steps

    if len(dataloader) == 0:
        raise ValueError("Empty training dataloader")

    if dataloader.batch_size != config.micro_batch_size:
        raise ValueError(
            "DataLoader batch size must match "
            "config.micro_batch_size"
        )

    total_loss = 0.0
    total_samples = 0

    accumulated_samples = 0
    accumulated_loss = 0.0

    optimizer.zero_grad(set_to_none=True)

    start_time = time.perf_counter()

    for batch_index, batch in enumerate(dataloader):

        eeg, clean_audio = batch

        eeg = eeg.to(device)
        clean_audio = clean_audio.to(device)

        batch_size = eeg.shape[0]

        # 1. Forward pass
        with precision_context(device, config):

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

        # 2. Accumulate sample-weighted gradients
        (loss * batch_size).backward()

        accumulated_samples += batch_size

        batch_loss = loss.detach().item()

        accumulated_loss += batch_loss * batch_size

        total_loss += batch_loss * batch_size
        total_samples += batch_size

        # 3. Determine optimizer update boundary
        reached_boundary = (
            (batch_index + 1)
            % accumulation_steps == 0
        )

        last_batch = (
            batch_index + 1 == len(dataloader)
        )

        should_update = (
            reached_boundary or last_batch
        )

        if not should_update:
            continue

        # 4. Normalize accumulated gradients
        parameters = [
            p for p in model.parameters()
            if p.grad is not None
        ]

        if not parameters:
            raise RuntimeError("No gradients found")

        with torch.no_grad():

            for p in parameters:

                p.grad.div_(accumulated_samples)

        # 5. Gradient norm monitoring
        if config.max_grad_norm is None:

            grad_norm = (
                torch.nn.utils.get_total_norm(
                    [p.grad for p in parameters],
                    norm_type=2.0,
                    error_if_nonfinite=True
                )
            )

        else:

            grad_norm = (
                torch.nn.utils.clip_grad_norm_(
                    parameters,
                    max_norm=config.max_grad_norm,
                    error_if_nonfinite=True
                )
            )

        # 6. Update parameters
        optimizer.step()

        # 7. Update EMA once per optimizer step
        ema.update(model)

        global_step += 1

        # 8. Logging
        if global_step % config.log_interval == 0:

            mean_update_loss = (
                accumulated_loss
                / accumulated_samples
            )

            elapsed = (
                time.perf_counter() - start_time
            )

            throughput = (
                total_samples / max(elapsed, 1e-8)
            )

            print(
                f"Step {global_step} | "
                f"Samples: {accumulated_samples} | "
                f"Loss: {mean_update_loss:.6f} | "
                f"Grad norm: {grad_norm.item():.3e} | "
                f"Throughput: {throughput:.2f} samples/s",
                flush=True
            )

        # 9. Reset accumulation state
        optimizer.zero_grad(set_to_none=True)

        accumulated_samples = 0
        accumulated_loss = 0.0

    if total_samples == 0:
        raise ValueError("No training samples processed")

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

        with precision_context(device, config):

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
    weight_decay=config.weight_decay,
    foreach=config.optimizer_foreach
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

            prune_periodic_checkpoints(
                checkpoint_dir,
                keep_last_n=config.keep_last_n
            )

    return model, ema, history
