"""CPU sanity check on available training archives only. No optimizer or sampler."""

import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

from Src.v7_data import CineV7, check_index, load_config, missing, transform
from Src.v7_evaluation import perceptual, spectral


class Distribution:
    def __init__(self):
        self.n = 0
        self.total = self.energy = self.peak = 0.0
        self.clip_rms = []

    def add(self, x):
        v = x.numpy()
        self.n += v.size
        self.total += v.sum(dtype=np.float64)
        energy = np.square(v, dtype=np.float64).sum()
        self.energy += energy
        self.clip_rms.append(math.sqrt(energy / v.size))
        self.peak = max(self.peak, float(np.abs(v).max()))

    def summary(self):
        power, mean = self.energy / self.n, self.total / self.n
        return dict(
            mean=mean,
            std=math.sqrt(max(0.0, power - mean**2)),
            rms=math.sqrt(power),
            peak=self.peak,
            silent=sum(r == 0 for r in self.clip_rms),
            clip_rms_p05_p50_p95=np.quantile(self.clip_rms, [0.05, 0.5, 0.95]).tolist(),
        )


def scan(c):
    d = c["dataset"]
    pairs = check_index(d)
    subs = d["train_subjects"] + d["val_subjects"] + d["test_subjects"]
    print("Index", pairs.shape, "Missing", missing(d, subs), flush=True)
    available = [s for s in d["train_subjects"] if not missing(d, [s])]
    if not available:
        raise FileNotFoundError("No complete local training subjects")
    data = CineV7(d, available)
    root = Path(d["data_root"])
    manifest = {}
    with (root / "file_manifest.jsonl").open() as f:
        for row in map(json.loads, f):
            manifest[row["path"]] = row["sha256"]
    shapes = Counter()
    stats = {k: Distribution() for k in ("raw_eeg", "raw_audio", "input_eeg", "input_audio")}
    rng = torch.Generator().manual_seed(c["training"]["seed"])
    corruption = Distribution()
    for idx, (s, i, j) in enumerate(data.pairs):
        eeg, audio = data.raw(idx)
        if eeg.shape != (64, 4000) or audio.shape != (64000,):
            raise ValueError("Unexpected input size")
        ename = f"sub-{s:04d}_EEG_merged/{i}.npy"
        aname = f"pcm16k_wav/{j:06d}.wav"
        eraw, araw = data.eeg_readers[s].read(ename), data.audio_reader.read(aname)
        for name, raw in [(ename, eraw), (aname, araw)]:
            if hashlib.sha256(raw).hexdigest() != manifest[name]:
                raise ValueError(f"Digest mismatch at {name}")
        shapes[str(np.load(io.BytesIO(eraw), allow_pickle=False).shape)] += 1
        normalized = transform(eeg, audio, d, data.stats)
        corruption.add(torch.randn(audio.shape, generator=rng) * c["flow"]["noise_scale"])
        for dist, values in zip(stats.values(), (eeg, audio, *normalized), strict=True):
            dist.add(values)
    report = {k: dist.summary() for k, dist in stats.items()}
    # SNR for a controlled 50/50 corruption with the configured Gaussian prior.
    # No noise-only EEG or acoustic ground truth is available for intrinsic SNR.
    for key in ("raw_audio", "input_audio"):
        report[key]["measured_snr_at_half_db"] = 10 * math.log10(
            stats[key].energy / corruption.energy
        )
        report[key]["expected_snr_at_half_db"] = 20 * math.log10(
            report[key]["rms"] / c["flow"]["noise_scale"]
        )
    print(
        json.dumps(
            dict(subjects=available, pairs=len(data), raw_shapes=shapes, stats=report),
            indent=2,
            allow_nan=False,
        ),
        flush=True,
    )
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backends", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = scan(load_config())
    if args.backends:
        x = data.raw(0)[1][None]
        print(
            json.dumps(
                dict(
                    pair=data.pairs[0].tolist(),
                    half_gain=spectral(x / 2, x),
                    real_backends=perceptual(x, x / 2),
                ),
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
