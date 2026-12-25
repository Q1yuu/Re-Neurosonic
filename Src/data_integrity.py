
import hashlib
from pathlib import Path

import numpy as np


def compute_sha256(file_path, chunk_size=8 * 1024**2):
    """
    Compute SHA-256 without loading the
    entire file into memory.
    """

    file_path = Path(file_path)

    hasher = hashlib.sha256()

    with file_path.open("rb") as f:

        while True:

            chunk = f.read(chunk_size)

            if not chunk:
                break

            hasher.update(chunk)

    return hasher.hexdigest()


def verify_file(
    file_path,
    expected_size=None,
    expected_sha256=None
):

    file_path = Path(file_path)

    if not file_path.is_file():

        raise FileNotFoundError(file_path)

    actual_size = file_path.stat().st_size

    if expected_size is not None:

        if actual_size != expected_size:

            raise ValueError(
                f"File size mismatch: {file_path}"
            )

    if expected_sha256 is not None:

        actual_sha256 = compute_sha256(file_path)

        if actual_sha256.lower() != expected_sha256.lower():

            raise ValueError(
                f"SHA-256 mismatch: {file_path}"
            )

    return True


def load_pair_index(data_root):

    pairs_path = (
        Path(data_root)
        / "eeg_audio_paired"
        / "all_subjects_pairs.npz"
    )

    with np.load(
        pairs_path,
        allow_pickle=False
    ) as data:

        required_keys = [
            "subject_id",
            "eeg_idx",
            "audio_idx"
        ]

        for key in required_keys:

            if key not in data.files:

                raise KeyError(
                    f"Missing pair-index key: {key}"
                )

            if data[key].ndim != 1:
                raise ValueError(
                    f"Invalid index shape: {key}"
                )

            if not np.issubdtype(
                data[key].dtype,
                np.integer
            ):
                raise ValueError(
                    f"Non-integer index: {key}"
                )

        pairs = np.column_stack([
            data["subject_id"],
            data["eeg_idx"],
            data["audio_idx"]
        ])

    return pairs


def validate_pair_index(pairs):

    if pairs.shape != (32400, 3):

        raise ValueError(
            f"Unexpected pair index shape: "
            f"{pairs.shape}"
        )

    subjects = pairs[:, 0]

    if set(subjects) != set(range(1, 7)):

        raise ValueError("Invalid subject IDs")

    for subject in range(1, 7):

        subject_pairs = pairs[
            subjects == subject
        ]

        if len(subject_pairs) != 5400:

            raise ValueError(
                f"Unexpected sample count "
                f"for subject {subject}"
            )

        if not np.array_equal(
            np.sort(subject_pairs[:, 1]),
            np.arange(5400)
        ):

            raise ValueError(
                f"Invalid EEG indices "
                f"for subject {subject}"
            )

    audio_indices = pairs[:, 2]

    if (
        audio_indices.min() < 0
        or audio_indices.max() >= 8100
    ):

        raise ValueError(
            "Audio index out of range"
        )

    if len(np.unique(audio_indices)) != 8100:

        raise ValueError(
            "Unexpected number of audio clips"
        )

    return True

# subject split verification

def analyze_subject_split(
    pairs,
    train_subjects,
    val_subjects,
    test_subjects
):

    subject_groups = {
        "train": set(train_subjects),
        "validation": set(val_subjects),
        "test": set(test_subjects)
    }

    train = subject_groups["train"]
    val = subject_groups["validation"]
    test = subject_groups["test"]

    if train & val or train & test or val & test:

        raise ValueError(
            "Subject leakage detected"
        )

    if train | val | test != set(range(1, 7)):
        raise ValueError(
            "Invalid subject allocation"
        )

    audio_sets = {}
    report = {}

    for split_name, subjects in subject_groups.items():

        mask = np.isin(
            pairs[:, 0],
            list(subjects)
        )

        split_pairs = pairs[mask]

        audio_sets[split_name] = set(
            split_pairs[:, 2].tolist()
        )

        report[split_name] = {
            "subjects": sorted(subjects),
            "num_pairs": len(split_pairs),
            "unique_audio_clips": len(
                audio_sets[split_name]
            )
        }

    report["audio_overlap"] = {

        "train_validation": len(
            audio_sets["train"]
            & audio_sets["validation"]
        ),

        "train_test": len(
            audio_sets["train"]
            & audio_sets["test"]
        ),

        "validation_test": len(
            audio_sets["validation"]
            & audio_sets["test"]
        )
    }

    test_audio = audio_sets["test"]

    report["test_audio_seen_in_training_fraction"] = (
        len(audio_sets["train"] & test_audio)
        / len(test_audio)
    )

    return report
