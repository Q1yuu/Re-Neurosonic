
import argparse
import json
import time
import random
import math

from pathlib import Path
from dataclasses import asdict

import numpy as np
import torch
import soundfile as sf

from Src.config import ExperimentConfig
from Src.dataset import CineBrainDataset
from Src.neurosonic import NeuroSonic
from Src.objectives import neurosonic_loss
from Src.train import precision_context
from Src.inference import generate_audio
from Src.metrics import (
    log_spectral_distance,
    spectral_convergence
)


ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda"
SEED = 42


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_samples(config, num_pairs):

    with np.load(
        ROOT / "outputs/cinebrain_full/normalization.npz"
    ) as stats:

        mean = stats["mean"].copy()
        std = stats["std"].copy()

    dataset = CineBrainDataset(
        data_root=ROOT / config.dataset.data_root,
        subject_ids=[1],
        eeg_mean=mean,
        eeg_std=std
    )

    selected = []
    audio_ids = set()

    for i, row in enumerate(dataset.pairs):

        audio_id = int(row[2])

        if audio_id in audio_ids:
            continue

        eeg, audio = dataset[i]

        # Exclude nearly silent targets.
        if audio.square().mean().sqrt() < 0.005:
            continue

        selected.append((eeg, audio))
        audio_ids.add(audio_id)

        if len(selected) == num_pairs:
            break

    if len(selected) != num_pairs:
        raise RuntimeError("Insufficient samples")

    eeg = torch.stack([
        s[0] for s in selected
    ]).to(DEVICE)

    audio = torch.stack([
        s[1] for s in selected
    ]).to(DEVICE)

    return eeg, audio, sorted(audio_ids)


@torch.no_grad()
def evaluate(
    model,
    eeg,
    audio,
    scale,
    initial_noise,
    step,
    output_dir
):

    records = []

    conditions = [("matched", eeg)]

    if len(eeg) > 1:

        conditions.append(
            ("shuffled", eeg.roll(1, dims=0))
        )

    for condition, condition_eeg in conditions:

        prediction = generate_audio(
            model,
            condition_eeg,
            audio_length=audio.shape[-1],
            num_steps=100,
            initial_noise=initial_noise
        ).float()

        # Restore original audio units.
        prediction = prediction / scale

        if not torch.isfinite(prediction).all():
            raise RuntimeError(
                "Non-finite generated audio"
            )

        mae = (
            prediction - audio
        ).abs().mean().item()

        silence_mae = (
            audio.abs().mean().item()
        )

        reference_rms = (
            audio.square()
            .mean()
            .sqrt()
            .item()
        )

        generated_rms = (
            prediction.square()
            .mean()
            .sqrt()
            .item()
        )

        result = {
            "step": step,
            "condition": condition,
            "mae": mae,
            "vs_silence_pct":
                100 * (1 - mae / silence_mae),
            "generated_rms": generated_rms,
            "reference_rms": reference_rms,
            "rms_ratio":
                generated_rms / reference_rms,
            "lsd": log_spectral_distance(
                prediction, audio
            ).mean().item(),
            "sc": spectral_convergence(
                prediction, audio
            ).mean().item()
        }

        records.append(result)

        print(
            json.dumps(result),
            flush=True
        )

        # Preserve original-scale audio tensors.
        torch.save(
            prediction.cpu(),
            output_dir /
            f"step_{step:05d}_{condition}.pt"
        )

        # Export audio for listening.
        for i, wav in enumerate(prediction):

            sf.write(
                str(
                    output_dir /
                    f"step_{step:05d}_{condition}_{i}.wav"
                ),
                wav.cpu().numpy(),
                16000,
                subtype="FLOAT"
            )

    return records


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pairs",
        type=int,
        choices=[1, 4],
        required=True
    )

    parser.add_argument(
        "--scaled",
        action="store_true"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=None
    )

    parser.add_argument(
        "--normalize-loss",
        action="store_true"
    )

    parser.add_argument(
        "--clip-grad",
        type=float,
        default=None
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--eval-interval",
        type=int,
        default=250
    )

    args = parser.parse_args()

    if args.steps < 1 or args.eval_interval < 1:
        raise ValueError("Invalid step configuration")

    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be finite and positive")

    if args.clip_grad is not None and (not math.isfinite(args.clip_grad) or args.clip_grad <= 0):
        parser.error("--clip-grad must be finite and positive")

    set_seed(SEED)

    config = ExperimentConfig.load(
        ROOT / "Configs/cinebrain_full.json"
    )

    eeg, audio, audio_ids = load_samples(
        config,
        args.pairs
    )

    reference_rms = (
        audio.square().mean().sqrt().item()
    )

    scale = (
        1.0 / reference_rms
        if args.scaled
        else 1.0
    )

    target = audio * scale

    experiment_name = (
        f"pairs_{args.pairs}_"
        f"{'scaled' if args.scaled else 'original'}"
    )

    output_dir = (
        ROOT / "outputs"
        / "controlled_overfit"
        / f"{experiment_name}_{time.time_ns()}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    print("Experiment:", experiment_name)
    print("Output directory:", output_dir)
    print("Audio IDs:", audio_ids)
    print("Reference RMS:", reference_rms)
    print("Audio scale:", scale)
    print("Training target RMS:",
          target.square().mean().sqrt().item())

    # Identical model initialization across experiments.
    set_seed(SEED)

    model = NeuroSonic(
        **asdict(config.model)
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=(
            args.lr
            if args.lr is not None
            else config.training.learning_rate
        ),
        weight_decay=config.training.weight_decay,
        foreach=False
    )

    eval_generator = torch.Generator()

    eval_generator.manual_seed(SEED + 10000)

    # Same initial noise for each EEG condition.
    initial_noise = torch.randn(
        1,
        audio.shape[-1],
        generator=eval_generator
    ).to(DEVICE)

    initial_noise = initial_noise.repeat(
        args.pairs, 1
    )

    history = {
        "experiment": experiment_name,
        "audio_ids": audio_ids,
        "audio_scale": scale,
        "seed": SEED,
        "num_steps": args.steps,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "normalize_loss": args.normalize_loss,
        "clip_grad": args.clip_grad,
        "backward_loss": [],
        "grad_norm_pre_clip": [],
        "model_config": asdict(config.model),
        "train_loss": [],
        "evaluation": []
    }

    torch.save(
        audio.cpu(),
        output_dir / "reference_audio.pt"
    )

    for i, wav in enumerate(audio):

        sf.write(
            str(output_dir / f"reference_{i}.wav"),
            wav.cpu().numpy(),
            16000,
            subtype="FLOAT"
        )

    history["evaluation"].extend(
        evaluate(
            model,
            eeg,
            audio,
            scale,
            initial_noise,
            0,
            output_dir
        )
    )

    start = time.perf_counter()

    for step in range(1, args.steps + 1):

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        # New Gaussian noise and flow time every step.
        with precision_context(
            DEVICE,
            config.training
        ):

            loss = neurosonic_loss(
                model,
                eeg,
                target,
                time_eps=config.training.time_eps
            )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss at step {step}"
            )

        if args.normalize_loss:

            backward_loss = loss / audio.shape[-1]

        else:

            backward_loss = loss

        backward_loss.backward()

        gradients = [
            p.grad
            for p in model.parameters()
            if p.grad is not None
        ]

        grad_norm = torch.nn.utils.get_total_norm(
            gradients,
            error_if_nonfinite=True
        )

        if args.clip_grad is not None:

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=args.clip_grad,
                error_if_nonfinite=True
            )

        optimizer.step()

        history["backward_loss"].append(backward_loss.item())
        history["grad_norm_pre_clip"].append(grad_norm.item())

        history["train_loss"].append(
            loss.item()
        )

        if step % 50 == 0:

            mean_loss = np.mean(
                history["train_loss"][-50:]
            )

            elapsed = (
                time.perf_counter() - start
            )

            print(
                f"Step {step}/{args.steps} | "
                f"Mean loss={mean_loss:.6f} | "
                f"Grad norm (pre-clip)={grad_norm.item():.3e} | "
                f"Elapsed={elapsed:.1f}s",
                flush=True
            )

        if (
            step % args.eval_interval == 0
            or step == args.steps
        ):

            history["evaluation"].extend(
                evaluate(
                    model,
                    eeg,
                    audio,
                    scale,
                    initial_noise,
                    step,
                    output_dir
                )
            )

            (output_dir / "report.json").write_text(
                json.dumps(history, indent=2)
            )

    # Diagnostic weights only, no optimizer state.
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": asdict(config.model),
            "audio_scale": scale,
            "audio_ids": audio_ids,
            "completed_steps": args.steps
        },
        output_dir / "final_model.pt"
    )

    print("\nExperiment completed.")
    print("Results:", output_dir)


if __name__ == "__main__":

    main()
