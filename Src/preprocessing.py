import numpy as np


def compute_eeg_statistics(dataset):
    """
    Compute channel-wise EEG statistics
    using training samples only.

    Returns:
        mean: (C, 1)
        std:  (C, 1)
    """

    if len(dataset) == 0:
        raise ValueError("Empty training dataset")

    channel_sum = None
    channel_squared_sum = None

    total_timepoints = 0

    for index in range(len(dataset)):

        eeg, _ = dataset[index]

        eeg = eeg.numpy().astype(np.float64)

        if channel_sum is None:

            channel_sum = np.zeros(
                eeg.shape[0],
                dtype=np.float64
            )

            channel_squared_sum = np.zeros_like(
                channel_sum
            )

        channel_sum += eeg.sum(axis=1)

        channel_squared_sum += (
            eeg ** 2
        ).sum(axis=1)

        total_timepoints += eeg.shape[1]

    mean = channel_sum / total_timepoints

    variance = (
        channel_squared_sum / total_timepoints
        - mean ** 2
    )

    variance = np.maximum(variance, 0.0)

    std = np.sqrt(variance)

    return (
        mean[:, None].astype(np.float32),
        std[:, None].astype(np.float32)
    )


def audit_eeg_channels(dataset, num_samples=20):

    if len(dataset) == 0:

        raise ValueError("Empty dataset")

    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    indices = np.linspace(
        0,
        len(dataset) - 1,
        min(num_samples, len(dataset)),
        dtype=int
    )

    channel_min = None
    channel_max = None

    for index in indices:

        eeg, audio = dataset[int(index)]

        eeg = eeg.numpy()

        if eeg.shape != (64, 4000):

            raise ValueError(
                f"Invalid EEG shape: {eeg.shape}"
            )

        if not np.isfinite(eeg).all():

            raise ValueError(
                f"Non-finite EEG: sample {index}"
            )

        current_min = eeg.min(axis=1)

        current_max = eeg.max(axis=1)

        if channel_min is None:

            channel_min = current_min
            channel_max = current_max

        else:

            channel_min = np.minimum(
                channel_min,
                current_min
            )

            channel_max = np.maximum(
                channel_max,
                current_max
            )

        if audio.shape != (64000,):

            raise ValueError(
                "Invalid audio shape"
            )

        if not np.isfinite(audio.numpy()).all():

            raise ValueError(
                "Non-finite audio"
            )

    return {
        "num_audited_samples": len(indices),
        "eeg_channels": 64,
        "eeg_length": 4000,
        "audio_length": 64000,
        "channel_min": channel_min.tolist(),
        "channel_max": channel_max.tolist(),
        "global_min": float(channel_min.min()),
        "global_max": float(channel_max.max())
    }


from pathlib import Path


def save_eeg_statistics(
    path,
    mean,
    std,
    train_subjects,
    revision
):

    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)

    if mean.shape != (64, 1):
        raise ValueError("Invalid mean shape")

    if std.shape != (64, 1):
        raise ValueError("Invalid std shape")

    if not (
        np.isfinite(mean).all()
        and np.isfinite(std).all()
    ):
        raise ValueError("Invalid EEG statistics")

    if np.any(std <= 0):
        raise ValueError("Zero or negative EEG std")

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        path,
        mean=mean,
        std=std,
        train_subjects=np.array(
            sorted(train_subjects),
            dtype=np.int32
        ),
        revision=np.array(revision)
    )


def load_eeg_statistics(
    path,
    expected_train_subjects,
    expected_revision
):

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        mean = data["mean"]
        std = data["std"]

        train_subjects = data[
            "train_subjects"
        ].tolist()

        revision = data["revision"].item()

    if sorted(train_subjects) != sorted(
        expected_train_subjects
    ):

        raise ValueError(
            "Normalization subject mismatch"
        )

    if revision != expected_revision:
        raise ValueError(
            "Normalization revision mismatch"
        )

    if (
        mean.shape != (64, 1)
        or std.shape != (64, 1)
    ):

        raise ValueError(
            "Invalid normalization shape"
        )

    if not (
        np.isfinite(mean).all()
        and np.isfinite(std).all()
    ):
        raise ValueError(
            "Non-finite normalization statistics"
        )

    if np.any(std <= 0):
        raise ValueError("Invalid standard deviation")

    return mean, std
