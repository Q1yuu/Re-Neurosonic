"""CineBrain V7. Real-data training is opt-in, fresh and update bounded."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import torch

from Src.v7_data import CONFIG, CineV7, check_index, load_config, missing
from Src.v7_evaluation import spectral, perceptual
from Src.v7_flow import Flow
from Src.v7_pilot import CHECKPOINT_ROOT, raw_rankings, storage_plan
from Src.v7_training import (
    load_experiment,
    promotion,
    recipes,
    run_candidate,
    select_examples,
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
    report_bytes = Path(file).read_bytes()
    record = json.loads(report_bytes)
    if record.get("stage") != "overfit":
        raise ValueError("Require an overfit report")
    config_bytes = Path(file).with_name("config.json").read_bytes()
    plan = c["overfit"]
    recipes(c, "overfit")
    scheduled = list(range(0, plan["updates"], plan["eval_every"])) + [plan["updates"]]
    if (
        record["fresh"] is not True
        or record["seed"] != c["training"]["seed"]
        or record["updates"] != plan["updates"]
        or record["weights"] != "model"
        or [row["step"] for row in record["history"]] != scheduled
        or record.get("separation") is not True
        or not separation(record["history"])
        or len(record["evaluation_ids"]) != plan["pairs"]
        or any(len(row) != 3 or row[0] != 1 for row in record["evaluation_ids"])
        or len({tuple(row) for row in record["evaluation_ids"]}) != plan["pairs"]
        or json.loads(config_bytes) != c
    ):
        raise ValueError("Require a successful controlled overfit with this config")
    return dict(
        report=str(Path(file).absolute()),
        updates=record["updates"],
        verified=True,
        report_sha256=hashlib.sha256(report_bytes).hexdigest(),
        config_sha256=hashlib.sha256(config_bytes).hexdigest(),
        evaluation_steps=scheduled,
        separation=True,
        final_checks=[
            dict(
                step=row["step"],
                matched_sc=row["matched"]["mean"]["sc"],
                shuffled_sc=row["shuffled"]["mean"]["sc"],
            )
            for row in record["history"][-2:]
        ],
    )


def pilot_preflight(c, args, folder, candidates):
    plan = c["pilot"]
    if (plan["updates"], plan["eval_every"], plan["validation_pairs"]) != (675, 225, 32):
        raise ValueError(
            "Pilot requires 675 updates, evaluations every 225 and 32 validation pairs"
        )
    gate = None
    if args.overfit_report:
        gate = approved_overfit(args.overfit_report, c)
        if gate["updates"] != 200:
            raise ValueError("This pilot requires the 200-update overfit_02 report")
    storage = storage_plan(folder, args.checkpoint_root, candidates)
    ids = None
    d = c["dataset"]
    if (Path(d["data_root"]) / "eeg_audio_paired/all_subjects_pairs.npz").is_file():
        pairs = check_index(d)
        pool = pairs[pairs[:, 0] == 5]
        ids = pool[select_examples(pool, plan["validation_pairs"], c["training"]["seed"])].tolist()
    return dict(
        overfit=gate,
        storage=storage,
        validation_ids=ids,
        promotion_weights=f"model_ema{c['training']['ema_sampling']}",
    )


def train(c, args):
    d = c["dataset"]
    overfit = args.stage == "overfit"
    subjects = [1] if overfit else d["train_subjects"] + d["val_subjects"]
    plans = recipes(c, args.stage)
    folder = destination(c, args.name)
    absent = missing(d, subjects)
    candidates = [name for name, _ in plans]
    preflight = dict(
        stage=args.stage,
        candidates=candidates,
        plan=c[args.stage],
        subjects=subjects,
        missing=absent,
        requires_overfit_report=not overfit,
        execute=args.execute,
    )
    if not overfit:
        preflight.update(pilot_preflight(c, args, folder, candidates))
        storage = preflight["storage"]
        preflight["ready"] = bool(
            preflight["overfit"]
            and not absent
            and storage["persistent_ready"]
            and (not storage["temporary_issues"] or args.allow_metrics_only)
        )
    print(json.dumps(preflight, indent=2), flush=True)
    if not args.execute:
        if overfit and not absent:
            check_index(d)
        return
    if absent:
        raise FileNotFoundError(absent)
    scratch = None
    if not overfit:
        if not preflight["overfit"]:
            raise ValueError("Pass --overfit-report from the controlled run")
        if not storage["persistent_ready"]:
            raise OSError("Insufficient writable storage for pilot histories")
        if storage["temporary_issues"]:
            if not args.allow_metrics_only:
                raise OSError("Provide separate temporary space or explicitly --allow-metrics-only")
        else:
            scratch = Path(storage["temporary"]["path"])
    device = torch.device(args.device)
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (c["training"]["precision"] == "bf16" and not torch.cuda.is_bf16_supported())
    ):
        raise RuntimeError("Requested accelerator or precision unavailable")
    training = CineV7(d, [1] if overfit else d["train_subjects"])
    validation = training if overfit else CineV7(d, d["val_subjects"])
    if scratch is not None:
        scratch.mkdir(parents=True, exist_ok=False)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "preflight.json", preflight)
    runs = [
        run_candidate(
            run,
            args.stage,
            name,
            training,
            validation,
            folder / name,
            device,
            checkpoint_dir=scratch / name if scratch is not None else None,
        )
        for name, run in plans
    ]
    if not overfit:
        if any(r["evaluation_ids"] != preflight["validation_ids"] for r in runs):
            raise ValueError("Validation IDs differ from the approved pilot manifest")
        rankings = raw_rankings(runs)
        write_json(folder / "raw_rankings.json", rankings)
        print("Raw diagnostic rankings", rankings["matched_rankings"][-1])
    decision = dict(
        overfit_separation=runs[0]["separation"] if overfit else None,
        pilot_candidate=None if overfit else promotion(runs),
        selection_weights=runs[0]["weights"],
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
        action.add_argument("--config", type=Path)
        action.add_argument("--name", required=True)
    if stage is None:
        training.add_argument("--stage", choices=["overfit", "pilot"], required=True)
    else:
        training.set_defaults(stage=stage)
    training.add_argument("--execute", action="store_true", help="Default is preflight only")
    training.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    training.add_argument("--overfit-report", type=Path)
    training.add_argument(
        "--checkpoint-root",
        type=Path,
        default=CHECKPOINT_ROOT,
        help="Separate temporary filesystem for pilot final weights",
    )
    training.add_argument(
        "--allow-metrics-only",
        action="store_true",
        help="Permit a pilot without weights only if temporary space is unavailable",
    )
    source = sampling.add_mutually_exclusive_group(required=True)
    source.add_argument("--release", type=Path, help="Pinned diagnostic export")
    source.add_argument("--checkpoint", type=Path, help="Fresh V7 experiment only")
    sampling.add_argument(
        "--branch", choices=["model", "model_ema1", "model_ema2"], default="model"
    )
    sampling.add_argument("--index", type=int, default=0)
    sampling.add_argument("--perceptual", action="store_true")
    args = parser.parse_args(argv)
    c = load_config(args.config or CONFIG)
    if (
        args.action == "train"
        and args.stage == "pilot"
        and args.overfit_report
        and args.config is None
    ):
        # Recover the completed overfit plan only. The approval check still compares
        # every field of the resulting configuration to the recorded configuration.
        recorded = load_config(args.overfit_report.with_name("config.json"))
        c["overfit"] = recorded["overfit"]
    if args.action == "train":
        train(c, args)
    else:
        torch.set_num_threads(4)
        infer(c, args)


if __name__ == "__main__":
    main()
