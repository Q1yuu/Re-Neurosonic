
import json
import math
import time

from pathlib import Path
from collections import Counter

import numpy as np

from Src.config import ExperimentConfig
from Src.dataset import CineBrainDataset


ROOT = Path(__file__).resolve().parent.parent


def main():

    config = ExperimentConfig.load(
        ROOT / "Configs/cinebrain_full.json"
    )

    dataset = CineBrainDataset(
        data_root=ROOT / config.dataset.data_root,
        subject_ids=config.dataset.train_subjects
    )

    counts = Counter()
    representative_indices = {}

    for i, row in enumerate(dataset.pairs):

        audio_id = int(row[2])

        counts[audio_id] += 1

        representative_indices.setdefault(
            audio_id, i
        )

    print("Training pairs:", len(dataset))
    print("Unique audio IDs:", len(counts))

    squared_sum = 0.0
    total_samples = 0

    global_min = float("inf")
    global_max = float("-inf")

    start = time.perf_counter()

    for index, (audio_id, count) in enumerate(
        counts.items(), start=1
    ):

        dataset_index = representative_indices[
            audio_id
        ]

        _, audio = dataset[dataset_index]

        audio = audio.numpy().astype(
            np.float64
        )

        if not np.isfinite(audio).all():
            raise ValueError(
                f"Invalid audio ID: {audio_id}"
            )

        squared_sum += (
            np.square(audio).sum() * count
        )

        total_samples += audio.size * count

        global_min = min(
            global_min,
            float(audio.min())
        )

        global_max = max(
            global_max,
            float(audio.max())
        )

        if index % 500 == 0:

            print(
                f"Processed {index}/{len(counts)} "
                "unique audio files",
                flush=True
            )

    rms = math.sqrt(
        squared_sum / total_samples
    )

    if not math.isfinite(rms) or rms <= 0:

        raise ValueError("Invalid audio RMS")

    scale = 1.0 / rms

    report = {
        "dataset": config.dataset.dataset_name,
        "revision": config.dataset.revision,
        "train_subjects": list(
            config.dataset.train_subjects
        ),
        "training_pairs": len(dataset),
        "unique_audio_ids": len(counts),
        "total_waveform_samples": total_samples,
        "audio_rms": rms,
        "audio_scale": scale,
        "raw_audio_min": global_min,
        "raw_audio_max": global_max,
        "scaled_audio_min": global_min * scale,
        "scaled_audio_max": global_max * scale,
        "elapsed_seconds":
            time.perf_counter() - start
    }

    output_path = (
        config.output_dir
        / "audio_statistics.json"
    )

    output_path.write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))
    print("Saved:", output_path)


if __name__ == "__main__":

    main()
