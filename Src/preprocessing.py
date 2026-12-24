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