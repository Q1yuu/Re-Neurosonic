import os
import io
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from torch.utils.data import Dataset

class TarArchiveReader:
    """
    Random-access reader for uncompressed TAR archives.
    """

    def __init__(self, archive_path):

        self.archive_path = Path(archive_path)

        if not self.archive_path.exists():
            raise FileNotFoundError(self.archive_path)

        self.members = {}

        with tarfile.open(
            self.archive_path, "r:"
        ) as tar:

            for member in tar:

                if member.isfile():

                    name = member.name.removeprefix("./")

                    self.members[name] = (
                        member.offset_data,
                        member.size
                    )

    def read(self, name):

        if name not in self.members:

            raise KeyError(
                f"File not found in archive: {name}"
            )

        offset, size = self.members[name]

        with open(self.archive_path, "rb") as f:

            f.seek(offset)

            data = f.read(size)

        if len(data) != size:
            raise IOError(f"Incomplete read: {name}")

        return data

class CineBrainDataset(Dataset):
    """
    Paired CineBrain EEG-audio dataset.

    Returns:
        eeg:   (64, 4000), float32
        audio: (64000,), float32
    """

    def __init__(
        self,
        data_root,
        subject_ids,
        eeg_mean=None,
        eeg_std=None,
        max_samples=None
    ):

        self.data_root = Path(data_root)

        self.subject_ids = tuple(
            int(s) for s in subject_ids
        )

        if not self.subject_ids:
            raise ValueError("No subjects selected")

        self.eeg_mean = eeg_mean
        self.eeg_std = eeg_std

        if (eeg_mean is None) != (eeg_std is None):
            raise ValueError(
                "Provide both mean and std, or neither"
            )

        # 1. Load pairing metadata
        pairs_path = (
            self.data_root
            / "eeg_audio_paired"
            / "all_subjects_pairs.npz"
        )

        with np.load(
            pairs_path,
            allow_pickle=False
        ) as pairs:

            subject_id = pairs["subject_id"]
            eeg_idx = pairs["eeg_idx"]
            audio_idx = pairs["audio_idx"]

            mask = np.isin(
                subject_id,
                self.subject_ids
            )

            self.pairs = np.column_stack([
                subject_id[mask],
                eeg_idx[mask],
                audio_idx[mask]
            ])

        if max_samples is not None:

            if max_samples <= 0:
                raise ValueError(
                    "max_samples must be positive"
                )

            self.pairs = self.pairs[:max_samples]

        if len(self.pairs) == 0:
            raise ValueError("No matching EEG-audio pairs")

        # 2. Create EEG archive readers
        self.eeg_readers = {}

        for subject in self.subject_ids:

            archive_path = (
                self.data_root
                / "eeg"
                / f"sub-{subject:04d}_EEG_merged.tar"
            )

            self.eeg_readers[subject] = (
                TarArchiveReader(archive_path)
            )

        # 3. Create audio archive reader
        self.audio_reader = TarArchiveReader(
            self.data_root
            / "audio"
            / "pcm16k_wav.tar"
        )

    def __len__(self):

        return len(self.pairs)

    def __getitem__(self, index):

        subject, eeg_idx, audio_idx = map(
            int,
            self.pairs[index]
        )

        # 4. Resolve matching filenames
        eeg_path = (
            f"sub-{subject:04d}_EEG_merged/"
            f"{eeg_idx}.npy"
        )

        audio_path = (
            f"pcm16k_wav/{audio_idx:06d}.wav"
        )

        # 5. Load EEG
        eeg_bytes = self.eeg_readers[
            subject
        ].read(eeg_path)

        eeg = np.load(
            io.BytesIO(eeg_bytes),
            allow_pickle=False
        )

        # 6. Validate EEG structure
        if (
            eeg.ndim != 2
            or eeg.shape[0] not in (69, 70)
            or eeg.shape[1] != 4000
        ):

            raise ValueError(
                f"Unexpected EEG shape: {eeg.shape}"
            )

        # Retain documented EEG channels only
        eeg = eeg[:64, :].astype(
            np.float32
        )

        if not np.isfinite(eeg).all():

            raise ValueError(
                f"Non-finite EEG: {eeg_path}"
            )

        # Optional channel-wise normalization
        if self.eeg_mean is not None:

            eeg = (
                eeg - self.eeg_mean
            ) / (
                self.eeg_std + 1e-8
            )

            eeg = eeg.astype(np.float32)

        if not np.isfinite(eeg).all():
            raise ValueError("Invalid normalized EEG")

        # 7. Load corresponding audio
        audio_bytes = self.audio_reader.read(
            audio_path
        )

        audio, sr = sf.read(
            io.BytesIO(audio_bytes),
            dtype="float32"
        )

        # 8. Validate audio structure
        if sr != 16000:

            raise ValueError(
                f"Unexpected sampling rate: {sr}"
            )

        if audio.shape != (64000,):

            raise ValueError(
                f"Unexpected audio shape: {audio.shape}"
            )

        if not np.isfinite(audio).all():

            raise ValueError(
                f"Non-finite audio: {audio_path}"
            )

        # 9. Convert to PyTorch tensors
        return (
            torch.from_numpy(eeg),
            torch.from_numpy(audio)
        )