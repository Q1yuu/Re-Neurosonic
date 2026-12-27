
import json
import torch
import numpy as np

from pathlib import Path
from dataclasses import asdict

from Src.config import ExperimentConfig
from Src.dataset import CineBrainDataset
from Src.neurosonic import NeuroSonic
from Src.flow_matching import interpolate


ROOT = Path(__file__).resolve().parent.parent

PILOT = (
    ROOT / "outputs"
    / "cinebrain_extended_pilot_1798246610295664539"
)

DEVICE = "cuda"
NUM_SAMPLES = 16
SEED = 42

TIMES = [
    0.0, 0.1, 0.25, 0.5,
    0.75, 0.9, 0.95, 0.99
]


def load_dataset(config, subjects):

    with np.load(
        ROOT / "outputs/cinebrain_full/normalization.npz"
    ) as stats:

        mean = stats["mean"].copy()
        std = stats["std"].copy()

    return CineBrainDataset(
        data_root=ROOT / config.dataset.data_root,
        subject_ids=subjects,
        eeg_mean=mean,
        eeg_std=std
    )


def select_samples(dataset, indices):

    rng = np.random.default_rng(SEED)

    indices = rng.permutation(indices)

    selected = []
    seen = set()

    for index in indices:

        index = int(index)
        audio_id = int(dataset.pairs[index][2])

        if audio_id in seen:
            continue

        selected.append(index)
        seen.add(audio_id)

        if len(selected) == NUM_SAMPLES:
            break

    if len(selected) != NUM_SAMPLES:
        raise RuntimeError("Insufficient unique stimuli")

    samples = [dataset[i] for i in selected]

    eeg = torch.stack(
        [s[0] for s in samples]
    ).to(DEVICE)

    audio = torch.stack(
        [s[1] for s in samples]
    ).to(DEVICE)

    return eeg, audio


@torch.no_grad()
def main():

    config = ExperimentConfig.load(
        ROOT / "Configs/cinebrain_full.json"
    )

    checkpoint = torch.load(
        PILOT / "final_model.pt",
        map_location="cpu",
        weights_only=False
    )

    scale = float(checkpoint["audio_scale"])

    model = NeuroSonic(
        **asdict(config.model)
    ).to(DEVICE)

    ema = checkpoint["ema"]

    if "model" in ema:
        ema = ema["model"]

    model.load_state_dict(ema)
    model.eval()

    del checkpoint

    pilot_config = json.loads(
        (PILOT / "pilot_config.json").read_text()
    )

    train_dataset = load_dataset(
        config,
        config.dataset.train_subjects
    )

    val_dataset = load_dataset(
        config,
        config.dataset.val_subjects
    )

    print("Audio scale:", scale)

    records = []

    for split, dataset, indices in [
        (
            "train",
            train_dataset,
            pilot_config["train_indices"]
        ),
        (
            "validation",
            val_dataset,
            pilot_config["val_indices"]
        )
    ]:

        eeg, audio = select_samples(
            dataset, indices
        )

        target = audio * scale

        generator = torch.Generator().manual_seed(SEED)

        noise = torch.randn(
            target.shape,
            generator=generator
        ).to(DEVICE)

        silence_mae = target.abs().mean().item()

        print("\nSplit:", split)
        print("Silence MAE:", silence_mae)

        for time_value in TIMES:

            t = torch.full(
                (len(eeg),),
                time_value,
                device=DEVICE
            )

            zt = interpolate(
                noise, target, t
            )

            errors = {}

            for condition, condition_eeg in [
                ("matched", eeg),
                ("shuffled", eeg.roll(1, 0)),
                ("zero", torch.zeros_like(eeg))
            ]:

                predictions = []

                for start in range(0, len(eeg), 4):

                    end = start + 4

                    pred = model(
                        zt[start:end],
                        t[start:end],
                        condition_eeg[start:end]
                    )

                    predictions.append(pred.float())

                prediction = torch.cat(predictions)

                errors[condition] = (
                    prediction - target
                ).abs().mean().item()

            acoustic_mae = None

            if time_value > 0:

                acoustic_mae = (
                    zt / time_value - target
                ).abs().mean().item()

            result = {
                "split": split,
                "t": time_value,
                "matched_mae": errors["matched"],
                "shuffled_mae": errors["shuffled"],
                "zero_mae": errors["zero"],
                "acoustic_only_mae": acoustic_mae,
                "vs_silence_pct": (
                    100 * (
                        1 - errors["matched"]
                        / silence_mae
                    )
                ),
                "conditioning_advantage_pct": (
                    100 * (
                        1 - errors["matched"]
                        / max(errors["shuffled"], 1e-8)
                    )
                )
            }

            records.append(result)

            print(
                json.dumps(result),
                flush=True
            )

    output_path = (
        PILOT / "flow_conditioning_diagnostic.json"
    )

    output_path.write_text(
        json.dumps(records, indent=2)
    )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
