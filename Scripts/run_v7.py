"""CineBrain V7. Real-data training is opt-in, fresh and update bounded."""

import argparse
import json
import math
from pathlib import Path
import re

import torch

from Src.v7_data import CONFIG, CineV7, check_index, load_config, missing
from Src.v7_evaluation import spectral, perceptual
from Src.v7_flow import Flow
from Src.v7_training import (
    load_experiment,
    promotion,
    recipes,
    run_candidate,
    separation,
    write_json,
)


def destination(c, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Use a simple new run name")
    root = Path(c["output_root"])
    if root.is_symlink() or root.parent.is_symlink():
        raise ValueError("Use a separate V7 output directory")
    folder = root / name
    if folder.exists():
        raise FileExistsError(folder)
    return folder


def approved_overfit(file, c):
    record = json.loads(Path(file).read_text())
    plan = c["overfit"]
    if (
        record["stage"] != "overfit"
        or not record["fresh"]
        or record["seed"] != c["training"]["seed"]
        or record["updates"] != plan["updates"]
        or record["weights"] != "model"
        or not separation(record["history"])
        or len(record["evaluation_ids"]) != plan["pairs"]
        or any(row[0] != 1 for row in record["evaluation_ids"])
        or json.loads(Path(file).with_name("config.json").read_text()) != c
    ):
        raise ValueError("Require a successful controlled overfit with this config")


def train(c, args):
    d = c["dataset"]
    overfit = args.stage == "overfit"
    subjects = [1] if overfit else d["train_subjects"] + d["val_subjects"]
    plans = recipes(c, args.stage)
    folder = destination(c, args.name)
    absent = missing(d, subjects)
    print(
        json.dumps(
            dict(
                stage=args.stage,
                candidates=[name for name, _ in plans],
                plan=c[args.stage],
                subjects=subjects,
                missing=absent,
                requires_overfit_report=not overfit,
                execute=args.execute,
            )
        )
    )
    if not args.execute:
        if not absent:
            check_index(d)
        return
    if absent:
        raise FileNotFoundError(absent)
    if not overfit:
        if not args.overfit_report:
            raise ValueError("Pass --overfit-report from the controlled run")
        approved_overfit(args.overfit_report, c)
    device = torch.device(args.device)
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (c["training"]["precision"] == "bf16" and not torch.cuda.is_bf16_supported())
    ):
        raise RuntimeError("Requested accelerator or precision unavailable")
    training = CineV7(d, [1] if overfit else d["train_subjects"])
    validation = training if overfit else CineV7(d, d["val_subjects"])
    folder.mkdir(parents=True, exist_ok=False)
    runs = [
        run_candidate(run, args.stage, name, training, validation, folder / name, device)
        for name, run in plans
    ]
    decision = dict(
        overfit_separation=runs[0]["separation"] if overfit else None,
        pilot_candidate=None if overfit else promotion(runs),
        accepted=None,
        status="diagnostic only",
    )
    write_json(folder / "decision.json", decision)
    print(decision)


def infer(c, args):
    folder = destination(c, args.name)
    data = CineV7(c["dataset"], [1])
    if not 0 <= args.index < len(data):
        raise ValueError("Invalid subject 1 index")
    if args.release:
        from Src.v7_release import load_release

        if args.branch != "model":
            raise ValueError("The public release contains model only")
        net = load_release(args.release)
        flow, step = Flow(**c["flow"]), None
    else:
        net, flow, step = load_experiment(args.checkpoint, args.branch, c)
    eeg, target = (x[None] for x in data[args.index])
    seed = c["training"]["seed"]
    noise = torch.randn(target.shape, generator=torch.Generator().manual_seed(seed))
    wave = flow.generate(net, eeg, noise, nodes=c["solver"]["nodes"])
    signal = target.double().square().sum().item()
    error = (wave.double() - target.double()).square().sum().item()
    result = dict(
        pair=data.pairs[args.index].tolist(),
        weights=args.branch,
        step=step,
        seed=seed,
        path=str(args.release or args.checkpoint),
        diagnostic_release=bool(args.release),
        reconstruction_snr_db=10 * math.log10(signal / error) if signal and error else None,
        outside_unit_range=int((wave.abs() > 1).sum()),
        flow=vars(flow),
        metrics=spectral(wave, target),
        accepted=None,
    )
    if args.perceptual:
        result.update(perceptual(target, wave))
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "config.json", c)
    write_json(folder / "inference.json", result)
    with (folder / "prediction.pt").open("xb") as f:
        torch.save(wave, f)
    print(json.dumps(result, indent=2, allow_nan=False))


def main(argv=None, stage=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    training = actions.add_parser("train")
    sampling = actions.add_parser("infer")
    for action in (training, sampling):
        action.add_argument("--config", type=Path, default=CONFIG)
        action.add_argument("--name", required=True)
    if stage is None:
        training.add_argument("--stage", choices=["overfit", "pilot"], required=True)
    else:
        training.set_defaults(stage=stage)
    training.add_argument("--execute", action="store_true", help="Default is preflight only")
    training.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    training.add_argument("--overfit-report", type=Path)
    source = sampling.add_mutually_exclusive_group(required=True)
    source.add_argument("--release", type=Path, help="Pinned diagnostic export")
    source.add_argument("--checkpoint", type=Path, help="Fresh V7 experiment only")
    sampling.add_argument(
        "--branch", choices=["model", "model_ema1", "model_ema2"], default="model"
    )
    sampling.add_argument("--index", type=int, default=0)
    sampling.add_argument("--perceptual", action="store_true")
    args = parser.parse_args(argv)
    c = load_config(args.config)
    if args.action == "train":
        train(c, args)
    else:
        torch.set_num_threads(4)
        infer(c, args)


if __name__ == "__main__":
    main()
