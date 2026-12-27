import os
import random
from pathlib import Path
from dataclasses import asdict

import torch


def save_checkpoint(
    path,
    model,
    ema,
    optimizer,
    scheduler,
    epoch,
    global_step,
    best_val_loss,
    model_config,
    training_config,
    history
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    state = {
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),

        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,

        "model_config": asdict(model_config),
        "training_config": asdict(training_config),

        "history": history,

        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),

        "cuda_rng_state": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        )
    }

    temporary_path = path.with_suffix(".tmp")

    torch.save(state, temporary_path)

    os.replace(temporary_path, path)


def load_checkpoint(
    path,
    model,
    ema,
    optimizer,
    scheduler
):

    # Only load trusted checkpoints.
    state = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(state["model"])

    ema.load_state_dict(state["ema"])

    optimizer.load_state_dict(
        state["optimizer"]
    )

    scheduler.load_state_dict(
        state["scheduler"]
    )

    torch.set_rng_state(
        state["torch_rng_state"]
    )

    random.setstate(
        state["python_rng_state"]
    )

    if (
        torch.cuda.is_available()
        and state["cuda_rng_state"] is not None
    ):

        torch.cuda.set_rng_state_all(
            state["cuda_rng_state"]
        )

    return state

def prune_periodic_checkpoints(
    checkpoint_dir,
    keep_last_n=2
):

    checkpoint_dir = Path(checkpoint_dir)

    if keep_last_n < 0:
        raise ValueError(
            "keep_last_n cannot be negative"
        )

    checkpoints = sorted(
        checkpoint_dir.glob("epoch_*.pt")
    )

    remove_count = max(
        0,
        len(checkpoints) - keep_last_n
    )

    for path in checkpoints[:remove_count]:

        path.unlink()

        print(
            "Removed old checkpoint:",
            path.name
        )