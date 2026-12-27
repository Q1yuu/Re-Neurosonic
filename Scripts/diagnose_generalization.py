
import json
import torch
import numpy as np

from pathlib import Path
from dataclasses import asdict

from Src.config import ExperimentConfig
from Src.dataset import CineBrainDataset
from Src.neurosonic import NeuroSonic
from Src.inference import generate_audio
from Src.metrics import (
    log_spectral_distance,
    spectral_convergence
)


ROOT = Path(__file__).resolve().parent.parent

NUM_SAMPLES = 10
BATCH_SIZE = 4
NUM_STEPS = 100
SEED = 42
DEVICE = "cuda"


def rms(x):
    return x.square().mean(dim=-1).sqrt()


def envelope_correlation(reference, generated):

    def envelope(x):
        return (
            x.unfold(-1, 800, 400)
            .square()
            .mean(-1)
            .sqrt()
        )

    a = envelope(reference)
    b = envelope(generated)

    correlations = torch.stack([
        torch.corrcoef(
            torch.stack([x, y])
        )[0, 1]
        for x, y in zip(a, b)
    ])

    return correlations.nanmean().item()


def build_subject_dataset(config, subject):

    with np.load(
        ROOT / "outputs/cinebrain_full/normalization.npz"
    ) as stats:

        mean = stats["mean"].copy()
        std = stats["std"].copy()

    return CineBrainDataset(
        data_root=ROOT / config.dataset.data_root,
        subject_ids=[subject],
        eeg_mean=mean,
        eeg_std=std
    )


def select_common_stimuli(datasets):

    indices = []

    for dataset in datasets:

        mapping = {}

        for i, row in enumerate(dataset.pairs):

            audio_id = int(row[2])

            if audio_id not in mapping:
                mapping[audio_id] = i

        indices.append(mapping)

    common_ids = sorted(
        set.intersection(
            *[set(m.keys()) for m in indices]
        )
    )

    if len(common_ids) < NUM_SAMPLES:
        raise ValueError(
            "Insufficient shared audio stimuli"
        )

    rng = np.random.default_rng(SEED)

    selected = rng.choice(
        common_ids,
        size=NUM_SAMPLES,
        replace=False
    ).tolist()

    return selected, indices


@torch.no_grad()
def main():

    config = ExperimentConfig.load(
        ROOT / "Configs/cinebrain_full.json"
    )

    checkpoint = torch.load(
        ROOT / "outputs/cinebrain_full/checkpoints/best.pt",
        map_location="cpu",
        weights_only=False
    )

    model = NeuroSonic(
        **asdict(config.model)
    ).to(DEVICE)

    model.eval()

    subjects = [1, 5, 6]

    datasets = [
        build_subject_dataset(config, s)
        for s in subjects
    ]

    audio_ids, mappings = select_common_stimuli(
        datasets
    )

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Selected audio IDs:", audio_ids)

    generator = torch.Generator().manual_seed(SEED)

    noise = torch.randn(
        NUM_SAMPLES,
        64000,
        generator=generator
    ).to(DEVICE)

    records = []
    reference_check = None

    for weight_type in ["ema", "raw"]:

        weights = (
            checkpoint["ema"]["model"]
            if weight_type == "ema"
            else checkpoint["model"]
        )

        model.load_state_dict(weights)
        model.eval()

        for subject, dataset, mapping in zip(
            subjects, datasets, mappings
        ):

            samples = [
                dataset[mapping[audio_id]]
                for audio_id in audio_ids
            ]

            eeg = torch.stack([
                s[0] for s in samples
            ]).to(DEVICE)

            audio = torch.stack([
                s[1] for s in samples
            ]).to(DEVICE)

            if reference_check is None:
                reference_check = audio.clone()

            if not torch.equal(
                audio, reference_check
            ):
                raise ValueError(
                    "Audio references differ across subjects"
                )

            eeg_rms = eeg.square().mean().sqrt().item()

            print(
                f"\nWeights={weight_type} | "
                f"Subject={subject} | "
                f"EEG RMS={eeg_rms:.6f}",
                flush=True
            )

            # All selected audio IDs are unique.
            # Rolling EEG guarantees a different stimulus.
            for condition, condition_eeg in [
                ("matched", eeg),
                ("shuffled", eeg.roll(1, dims=0))
            ]:

                predictions = []

                for start in range(
                    0, NUM_SAMPLES, BATCH_SIZE
                ):

                    end = min(
                        start + BATCH_SIZE,
                        NUM_SAMPLES
                    )

                    pred = generate_audio(
                        model,
                        condition_eeg[start:end],
                        audio_length=64000,
                        num_steps=NUM_STEPS,
                        initial_noise=noise[start:end]
                    )

                    predictions.append(pred.float())

                generated = torch.cat(
                    predictions, dim=0
                )

                if not torch.isfinite(generated).all():
                    raise RuntimeError(
                        "Non-finite generated audio"
                    )

                mae = (
                    generated - audio
                ).abs().mean().item()

                silence_mae = (
                    audio.abs().mean().item()
                )

                generated_rms = (
                    generated.square()
                    .mean()
                    .sqrt()
                    .item()
                )

                reference_rms = (
                    audio.square()
                    .mean()
                    .sqrt()
                    .item()
                )

                record = {
                    "weights": weight_type,
                    "subject": subject,
                    "condition": condition,
                    "eeg_rms": eeg_rms,
                    "reference_rms": reference_rms,
                    "generated_rms": generated_rms,
                    "rms_ratio": generated_rms / reference_rms,
                    "mae": mae,
                    "vs_silence_pct": (
                        1 - mae / silence_mae
                    ) * 100,
                    "lsd": log_spectral_distance(
                        generated, audio
                    ).mean().item(),
                    "sc": spectral_convergence(
                        generated, audio
                    ).mean().item(),
                    "envelope_r": envelope_correlation(
                        audio, generated
                    )
                }

                records.append(record)

                print(
                    json.dumps(record, indent=2),
                    flush=True
                )

    output_dir = (
        ROOT
        / "outputs/cinebrain_full"
        / "evaluation/generalization_diagnostic"
    )

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    report = {
        "checkpoint_epoch": checkpoint["epoch"],
        "num_samples_per_subject": NUM_SAMPLES,
        "num_steps": NUM_STEPS,
        "seed": SEED,
        "audio_ids": audio_ids,
        "results": records
    }

    output_file = output_dir / "report.json"

    output_file.write_text(
        json.dumps(report, indent=2)
    )

    print("\nDiagnostic completed.")
    print("Report:", output_file)


if __name__ == "__main__":
    main()
