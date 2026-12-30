"""CineBrain-only input policy. The unreleased reference loader is not assumed."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .data_integrity import load_pair_index, validate_pair_index
from .dataset import CineBrainDataset
from .preprocessing import load_eeg_statistics
from .v7_model import Architecture
from .v7_flow import Flow

CONFIG = Path(__file__).resolve().parents[1] / "Configs/cinebrain_v7.json"
INDEX_HASH = "23724de44a3a087c17dff06a0c8837d3350c3a8804a054fb4eb67fc4419d29c4"
REVISION = "ba1498dab4e4c3e18d10b7ee6e957f4dcdfc4e6a"


def check_policy(d):
    if d["normalization"] not in {"none", "clip_channel", "train_channel"}:
        raise ValueError("Unknown EEG normalization")
    if d["audio_normalization"] not in {"none", "peak", "rms"}:
        raise ValueError("Unknown audio normalization")
    for key in ("audio_target", "audio_eps", "eeg_eps", "audio_max_gain"):
        if not math.isfinite(d[key]) or d[key] <= 0:
            raise ValueError(key)


def load_config(path=CONFIG):
    c = json.loads(Path(path).read_text())
    d = c["dataset"]
    if (
        c["experiment_name"] != "cinebrain_v7"
        or c["output_root"] != "outputs/cinebrain_v7"
        or d["revision"] != REVISION
        or d["dataset_name"] != "cinebrain"
        or d["repo_id"] != "Y-Research-Group/NeuroSonic"
        or [d[k + "_subjects"] for k in ("train", "val", "test")] != [[1, 2, 3, 4], [5], [6]]
        or (
            d["eeg_channels"],
            d["eeg_sampling_rate"],
            d["audio_sampling_rate"],
            d["duration_seconds"],
        )
        != (64, 1000, 16000, 4)
    ):
        raise ValueError("V7 scope, partition or output drift")
    spec = Architecture(**c["model"])
    if spec != Architecture(
        attention_dropout=spec.attention_dropout, projection_dropout=spec.projection_dropout
    ):
        raise ValueError("Cine model dimensions are fixed")
    if c["solver"] != {"method": "heun", "nodes": 100}:
        raise ValueError("Expected the reference 100-node Heun grid")
    check_policy(d)
    Flow(**c["flow"])
    return c


def check_index(d):
    file = Path(d["data_root"]) / "eeg_audio_paired/all_subjects_pairs.npz"
    if hashlib.sha256(file.read_bytes()).hexdigest() != INDEX_HASH:
        raise ValueError("CineBrain index hash mismatch")
    pairs = load_pair_index(d["data_root"])
    validate_pair_index(pairs)
    s, i, j = pairs.astype(np.int64).T
    if not np.array_equal(j, i + 2700 * ((i >= 2700) & np.isin(s, [3, 4, 5]))):
        raise ValueError("Wrong stimulus mapping")
    return pairs


def missing(d, subjects):
    root = Path(d["data_root"])
    paths = [root / "audio/pcm16k_wav.tar", root / "eeg_audio_paired/all_subjects_pairs.npz"]
    paths.extend(root / f"eeg/sub-{i:04d}_EEG_merged.tar" for i in subjects)
    if d["normalization"] == "train_channel":
        paths.append(Path(d["statistics_path"]))
    return [str(p) for p in paths if not p.is_file()]


def transform(eeg, audio, d, stats=None):
    """Clip statistics use population std. This is an explicit diagnostic convention."""
    if d["normalization"] == "clip_channel":
        std, mean = torch.std_mean(eeg, dim=-1, correction=0, keepdim=True)
        eeg = (eeg - mean) / std.clamp_min(d["eeg_eps"])
    elif d["normalization"] == "train_channel":
        if stats is None:
            raise ValueError("Training-channel statistics required")
        mean, std = stats
        eeg = (eeg - mean) / (std + 1e-8)
    mode = d["audio_normalization"]
    if mode != "none":
        level = audio.abs().max() if mode == "peak" else audio.square().mean().sqrt()
        gain = d["audio_target"] / level.clamp_min(d["audio_eps"])
        audio = audio * gain.clamp_max(d["audio_max_gain"])
    if not eeg.isfinite().all() or not audio.isfinite().all():
        raise FloatingPointError("Nonfinite V7 input")
    return eeg, audio


class CineV7(CineBrainDataset):
    def __init__(self, d, subjects):
        check_policy(d)
        if not set(subjects) <= set(d["train_subjects"] + d["val_subjects"]):
            raise ValueError(
                "Pre-training access is restricted to training and validation subjects"
            )
        pairs = check_index(d)
        super().__init__(d["data_root"], subjects)
        if not np.array_equal(self.pairs, pairs[np.isin(pairs[:, 0], subjects)]):
            raise ValueError("Ordered sample membership changed")
        self.d = d
        self.stats = None
        if d["normalization"] == "train_channel":
            arrays = load_eeg_statistics(d["statistics_path"], d["train_subjects"], d["revision"])
            self.stats = tuple(torch.as_tensor(a) for a in arrays)

    def raw(self, index):
        return super().__getitem__(index)

    def __getitem__(self, index):
        return transform(*self.raw(index), self.d, self.stats)
