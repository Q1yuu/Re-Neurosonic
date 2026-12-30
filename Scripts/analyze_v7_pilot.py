"""Verify Pilot 01 against the retained record hashes and recompute paired diagnostics."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean, median
import tarfile

import soundfile as sf
import torch

from Src.dataset import TarArchiveReader
from Src.v7_data import check_index, load_config
from Src.v7_evaluation import spectral, summarize_generation
from Src.v7_pilot import raw_rankings
from Src.v7_training import promotion, recipes, schedule, select_examples, separation, write_json

RESULTS = Path(__file__).resolve().parents[1] / "Results/cinebrain_v7"
PILOT = Path("outputs/cinebrain_v7/pilot_01")
STEPS = [0, 225, 450, 675]
ERRORS = ("lsd", "sc", "mae")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_records(path):
    """Only parse pinned JSON files. No archive extraction or object deserialization."""
    hashes = {
        key: digest
        for digest, key in (
            line.split() for line in (RESULTS / "pilot_01/SHA256SUMS").read_text().splitlines()
        )
    }
    data = {}

    def read(key, buf):
        require(hashlib.sha256(buf).hexdigest() == hashes[key], f"Changed record: {key}")
        data[key] = (
            [json.loads(row) for row in buf.splitlines()]
            if key.endswith(".jsonl")
            else json.loads(buf)
        )

    if path.is_dir():
        for key in hashes:
            read(key, (path / key).read_bytes())
    else:
        with tarfile.open(path, "r|gz") as tar:
            for member in tar:
                if member.isdir():
                    continue
                key = member.name.removeprefix(f"{PILOT}/")
                require(
                    member.isfile() and member.size < 200000 and key in hashes and key not in data,
                    f"Unexpected member: {member.name}",
                )
                read(key, tar.extractfile(member).read())
    require(data.keys() == hashes.keys(), "Incomplete pilot records")
    return data


def verify_inputs(records):
    c = load_config()
    c["overfit"] = load_config(RESULTS / "overfit_02/fresh/config.json")["overfit"]
    plans = dict(recipes(c, "pilot"))
    pre = records["preflight.json"]
    pairs = check_index(c["dataset"])
    pool = pairs[pairs[:, 0] == 5]
    ids = pool[select_examples(pool, 32, c["training"]["seed"])].tolist()
    require(
        pre["plan"] == c["pilot"]
        and pre["subjects"] == [1, 2, 3, 4, 5]
        and pre["validation_ids"] == ids
        and pre["candidates"] == list(plans)
        and pre["ready"]
        and pre["execute"]
        and not pre["missing"],
        "Preflight mismatch",
    )
    for field in ("report", "config"):
        source = RESULTS / f"overfit_02/fresh/{field}.json"
        require(
            hashlib.sha256(source.read_bytes()).hexdigest() == pre["overfit"][field + "_sha256"],
            f"Overfit {field} mismatch",
        )
    for name, config in plans.items():
        r = records[f"{name}/report.json"]
        require(config == records[f"{name}/config.json"], f"Unexpected config for {name}")
        require(
            r["stage"] == "pilot"
            and r["candidate"] == name
            and r["fresh"]
            and r["updates"] == 675
            and r["seed"] == 42
            and r["weights"] == pre["promotion_weights"] == "model_ema1"
            and r["evaluation_ids"] == ids
            and r["shuffled_ids"] == ids[-1:] + ids[:-1],
            f"Report mismatch for {name}",
        )
    return plans, ids


def difference(values):
    return dict(
        mean=fmean(values),
        median=median(values),
        wins=sum(v > 0 for v in values),
        ties=values.count(0),
        losses=sum(v < 0 for v in values),
    )


def audio_targets(d, indices):
    require(d["audio_normalization"] == "peak", "Expected pilot peak scaling")
    reader = TarArchiveReader(Path(d["data_root"]) / "audio/pcm16k_wav.tar")
    for idx in indices:
        buf = reader.read(f"pcm16k_wav/{idx:06d}.wav")
        a, sr = sf.read(io.BytesIO(buf), dtype="float32")
        require(sr == 16000 and a.shape == (64000,), "Audio format mismatch")
        wave = torch.from_numpy(a)
        yield wave * (d["audio_target"] / wave.abs().max().clamp_min(d["audio_eps"])).clamp_max(
            d["audio_max_gain"]
        )


def training_null(plans):
    """Population expectation of V7 velocity L1 under a zero clean prediction."""
    from collections import Counter
    from statistics import NormalDist

    d = plans["cli"]["dataset"]
    counts = Counter(int(a) for s, _, a in check_index(d) if s in d["train_subjects"])
    mean_abs = (
        math.fsum(
            counts[i] * wave.abs().double().mean().item()
            for i, wave in zip(counts, audio_targets(d, counts), strict=True)
        )
        / counts.total()
    )
    result = dict(
        pairs=counts.total(), distinct_targets=len(counts), mean_abs=mean_abs, expected={}
    )
    for name, config in plans.items():
        f = config["flow"]
        eps = f["t_eps"]
        if f["time_distribution"] == "uniform":
            factor = -math.log(eps) / (1 - eps)
        else:
            require(f["time_distribution"] == "lognormal", "Unexpected time law")
            mu, sd, cap = f["p_mean"], f["p_std"], 1 / eps - 1
            z = (math.log(cap) - mu) / sd
            cdf = NormalDist().cdf
            factor = 1 + math.exp(mu + sd**2 / 2) * cdf(z - sd) + cap * cdf(-z)
        result["expected"][name] = dict(time_factor=factor, velocity_mae=mean_abs * factor)
    return result


def silence(d, ids, baseline):
    """Recompute silence from shared audio without opening any EEG file."""
    target = torch.stack(list(audio_targets(d, [a for _, _, a in ids])))
    actual = spectral(torch.zeros_like(target), target)
    delta = {
        k: max(abs(x - y) for x, y in zip(row, baseline["per_clip"][k], strict=True))
        for k, row in actual.items()
    }
    return dict(mean=summarize_generation(actual)["mean"], max_abs_vs_logged=delta)


def trends(rows, training):
    require(
        [r["step"] for r in rows] == list(range(1, 676))
        and all(math.isfinite(v) for r in rows for v in r.values()),
        "Invalid update log",
    )
    lr_error = max(abs(r["lr"] - schedule(training, i, 675)) for i, r in enumerate(rows))
    require(lr_error < 1e-14, "Schedule mismatch")
    windows = {}
    for end in STEPS[1:]:
        window = rows[end - 225 : end]
        windows[str(end)] = {
            k: fmean(r[k] for r in window)
            for k in ("loss", "grad_norm", "decoder_grad_norm", "eeg_grad_norm")
        }
        windows[str(end)]["median_eeg_grad_norm"] = median(r["eeg_grad_norm"] for r in window)
    return dict(
        count=len(rows),
        mean_loss=fmean(r["loss"] for r in rows),
        peak_eeg_update=max(rows, key=lambda r: r["eeg_grad_norm"]),
        max_abs_lr_error=lr_error,
        lr_at_boundaries=[rows[i]["lr"] for i in (0, 224, 449, 674)],
        means=windows,
    )


def analyze(records, audio=True):
    plans, ids = verify_inputs(records)
    reports = [records[f"{n}/report.json"] for n in plans]
    baseline = reports[0]["history"][0]["matched"]
    require(
        all(v == 0 for v in baseline["per_clip"]["rms"] + baseline["per_clip"]["peak"]),
        "Nonzero baseline",
    )
    summary = dict(silence=baseline["mean"], candidates={})
    if audio:
        summary["independent_silence"] = silence(plans["cli"]["dataset"], ids, baseline)
    clips = []
    for r in reports:
        name = r["candidate"]
        metrics = summary["candidates"][name] = dict(
            updates=trends(records[f"{name}/updates.jsonl"], plans[name]["training"])
        )
        for branch, key, prefix in (
            ("model", "raw_history", "generation_raw"),
            ("model_ema1", "history", "generation"),
        ):
            history = r[key]
            require([x["step"] for x in history] == STEPS, "Wrong generation schedule")
            metrics[branch] = dict(separation=separation(history), steps={})
            for point in history:
                step = point["step"]
                require(
                    point == records[f"{name}/{prefix}_{step:04}.json"]
                    and point["weights"] == branch,
                    f"Inconsistent generation entry {name} {step}",
                )
                m, s = point["matched"], point["shuffled"]
                for side in (m, s):
                    values = side["per_clip"]
                    require(
                        all(len(row) == len(ids) for row in values.values())
                        and values["target_rms"] == baseline["per_clip"]["target_rms"],
                        "Target drift or missing clip",
                    )
                    recomputed = summarize_generation(
                        {k: v for k, v in values.items() if k != "rms_ratio"}
                    )
                    require(
                        recomputed["per_clip"] == values
                        and all(
                            math.isclose(v, side["mean"][k], abs_tol=1e-12, rel_tol=1e-12)
                            for k, v in recomputed["mean"].items()
                        ),
                        "Incorrect aggregate",
                    )
                    if not step:
                        require(side == baseline, "Baseline drift")
                diffs = {
                    k: [y - x for x, y in zip(m["per_clip"][k], s["per_clip"][k], strict=True)]
                    for k in ERRORS
                }
                vs_silence = {
                    k: [
                        y - x
                        for x, y in zip(m["per_clip"][k], baseline["per_clip"][k], strict=True)
                    ]
                    for k in ERRORS
                }
                for i, (_, e, a) in enumerate(ids):
                    clips.append(
                        dict(
                            candidate=name,
                            branch=branch,
                            step=step,
                            eeg=e,
                            audio=a,
                            shuffled_eeg=ids[i - 1][1],
                            **{k: diffs[k][i] for k in ERRORS},
                            **{"silence_minus_matched_" + k: vs_silence[k][i] for k in ERRORS},
                            matched_rms_ratio=m["per_clip"]["rms_ratio"][i],
                            shuffled_rms_ratio=s["per_clip"]["rms_ratio"][i],
                        )
                    )
                metrics[branch]["steps"][str(step)] = dict(
                    matched=m["mean"],
                    shuffled=s["mean"],
                    shuffled_minus_matched={k: difference(v) for k, v in diffs.items()},
                    silence_minus_matched={k: difference(v) for k, v in vs_silence.items()},
                    joint_wins=sum(
                        x > 0 and y > 0 for x, y in zip(diffs["lsd"], diffs["sc"], strict=True)
                    ),
                )
        require(r["separation"] == separation(r["history"]), "EMA separation mismatch")
    require(raw_rankings(reports) == records["raw_rankings.json"], "Raw ranking mismatch")
    decision = records["decision.json"]
    require(
        decision["pilot_candidate"] == promotion(reports)
        and decision["selection_weights"] == "model_ema1"
        and decision["accepted"] is None,
        "Decision mismatch",
    )
    summary["decision"] = decision
    return summary, clips


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=PILOT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--without-audio", action="store_true", help="Skip independent audio replay")
    p.add_argument(
        "--train-null",
        action="store_true",
        help="Read training audio for the zero-predictor expectation",
    )
    args = p.parse_args()
    torch.set_num_threads(4)
    records = read_records(args.records)
    summary, clips = analyze(records, not args.without_audio)
    if args.train_null:
        summary["training_null"] = training_null(verify_inputs(records)[0])
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "summary.json", summary)
    with (args.out / "paired.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(clips[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(clips)
    print(len(clips), "paired rows", summary["decision"], args.out)


if __name__ == "__main__":
    main()
