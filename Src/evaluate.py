import time

import numpy as np
import torch

from torch.utils.data import Subset

from .inference import generate_audio

from .metrics import (
    log_spectral_distance,
    spectral_convergence,
    power_spectral_density
)

# Device synchronization
def synchronize_device(device):

    device = torch.device(device)

    if device.type == "cuda":

        torch.cuda.synchronize(device)

    elif device.type == "mps":

        torch.mps.synchronize()


def build_condition_indices(
    num_samples,
    seed=42
):

    if num_samples < 2:

        raise ValueError(
            "At least two samples are required"
        )

    generator = torch.Generator()
    generator.manual_seed(seed)

    order = torch.randperm(
        num_samples,
        generator=generator
    )

    indices = torch.empty_like(order)

    indices[order] = order.roll(1)

    assert torch.all(
        indices != torch.arange(num_samples)
    )

    return indices


@torch.no_grad()
def evaluate_model(
    model,
    dataset,
    device="cpu",
    batch_size=1,
    num_steps=100,
    condition="matched",
    seed=42,
    max_samples=None
):

    device = torch.device(device)

    if condition not in (
        "matched",
        "shuffled",
        "zero"
    ):
        raise ValueError("Invalid EEG condition")

    if batch_size <= 0 or num_steps <= 0:
        raise ValueError("Invalid evaluation settings")

    if max_samples is not None:

        if max_samples <= 0:
            raise ValueError("Invalid max_samples")

        dataset = Subset(
            dataset,
            range(min(max_samples, len(dataset)))
        )

    num_samples = len(dataset)

    if num_samples == 0:
        raise ValueError("Empty evaluation dataset")

    model = model.to(device)
    model.eval()

    # Same initial-noise sequence for all conditions
    noise_generator = torch.Generator()
    noise_generator.manual_seed(seed)

    if condition == "shuffled":

        condition_indices = build_condition_indices(
            num_samples,
            seed=seed + 1
        )

    results = []

    generated_audio = []
    reference_audio = []

    total_generation_time = 0.0

    # Warm-up: exclude initialization overhead
    warmup_eeg, warmup_audio = dataset[0]

    warmup_eeg = warmup_eeg.unsqueeze(0).to(device)

    warmup_noise = torch.zeros(
        1,
        warmup_audio.shape[-1],
        device=device
    )

    _ = generate_audio(
        model,
        warmup_eeg,
        audio_length=warmup_audio.shape[-1],
        num_steps=num_steps,
        initial_noise=warmup_noise
    )

    synchronize_device(device)

    # Evaluation loop
    for start in range(
        0,
        num_samples,
        batch_size
    ):

        end = min(
            start + batch_size,
            num_samples
        )

        samples = [
            dataset[i]
            for i in range(start, end)
        ]

        eeg = torch.stack([
            sample[0]
            for sample in samples
        ])

        target = torch.stack([
            sample[1]
            for sample in samples
        ])

        # Modify EEG conditioning only
        if condition == "shuffled":

            eeg = torch.stack([
                dataset[
                    int(condition_indices[i])
                ][0]
                for i in range(start, end)
            ])

        elif condition == "zero":

            eeg = torch.zeros_like(eeg)

        eeg = eeg.to(device)

        target = target.to(device)

        # Generate noise independently of target
        initial_noise = torch.stack([
            torch.randn(
                target.shape[-1],
                generator=noise_generator
            )
            for _ in range(end - start)
        ]).to(device)

        # Measure inference time
        synchronize_device(device)

        start_time = time.perf_counter()

        prediction = generate_audio(
            model,
            eeg,
            audio_length=target.shape[-1],
            num_steps=num_steps,
            initial_noise=initial_noise
        )

        synchronize_device(device)

        elapsed = (
            time.perf_counter() - start_time
        )

        total_generation_time += elapsed

        if prediction.shape != target.shape:
            raise ValueError(
                "Generated audio shape mismatch"
            )

        if not torch.isfinite(prediction).all():
            raise RuntimeError(
                "Non-finite generated audio"
            )

        # Compute reconstruction metrics
        lsd = log_spectral_distance(
            prediction,
            target
        )

        sc = spectral_convergence(
            prediction,
            target
        )

        if not (
            torch.isfinite(lsd).all()
            and torch.isfinite(sc).all()
        ):
            raise RuntimeError(
                "Non-finite evaluation metrics"
            )

        per_sample_time = elapsed / (end - start)

        for j in range(end - start):

            results.append({
                "sample_index": start + j,
                "condition": condition,
                "lsd": lsd[j].item(),
                "sc": sc[j].item(),
                "inference_seconds": per_sample_time
            })

        generated_audio.append(
            prediction.float().cpu()
        )

        reference_audio.append(
            target.float().cpu()
        )

        print(
            f"{condition}: "
            f"{end}/{num_samples} samples | "
            f"LSD: {lsd.mean().item():.4f} | "
            f"SC: {sc.mean().item():.4f}",
            flush=True
        )

    return {
        "condition": condition,
        "records": results,
        "generated_audio": torch.cat(
            generated_audio,
            dim=0
        ),
        "reference_audio": torch.cat(
            reference_audio,
            dim=0
        ),
        "total_generation_seconds": (
            total_generation_time
        ),
        "num_samples": num_samples,
        "num_steps": num_steps,
        "batch_size": batch_size,
        "seed": seed
    }

def summarize_evaluation(result):

    records = result["records"]

    if not records:
        raise ValueError("No evaluation results")

    summary = {
        "condition": result["condition"],
        "num_samples": len(records),
        "num_steps": result["num_steps"],
        "batch_size": result["batch_size"],
        "seed": result["seed"]
    }

    for metric in (
        "lsd",
        "sc",
        "inference_seconds"
    ):

        values = np.asarray([
            record[metric]
            for record in records
        ], dtype=np.float64)

        summary[metric] = {

            "mean": float(values.mean()),

            "std": float(
                values.std(ddof=1)
                if len(values) > 1
                else 0.0
            ),

            "median": float(
                np.median(values)
            ),

            "min": float(values.min()),

            "max": float(values.max())
        }

    summary["total_generation_seconds"] = (
        result["total_generation_seconds"]
    )

    return summary

def summarize_psd(
    result,
    sample_rate=16000,
    chunk_size=32
):

    if chunk_size <= 0:
        raise ValueError("Invalid chunk size")

    generated = result["generated_audio"]
    reference = result["reference_audio"]

    generated_sum = None
    reference_sum = None

    num_samples = len(reference)

    for start in range(
        0,
        num_samples,
        chunk_size
    ):

        end = min(
            start + chunk_size,
            num_samples
        )

        frequencies, generated_psd = (
            power_spectral_density(
                generated[start:end],
                sample_rate=sample_rate
            )
        )

        _, reference_psd = (
            power_spectral_density(
                reference[start:end],
                sample_rate=sample_rate
            )
        )

        current_generated = generated_psd.sum(
            axis=0,
            dtype=np.float64
        )

        current_reference = reference_psd.sum(
            axis=0,
            dtype=np.float64
        )

        if generated_sum is None:

            generated_sum = current_generated

            reference_sum = current_reference

        else:

            generated_sum += current_generated

            reference_sum += current_reference

    return {
        "frequencies": frequencies,

        "generated_psd": (
            generated_sum / num_samples
        ),

        "reference_psd": (
            reference_sum / num_samples
        )
    }