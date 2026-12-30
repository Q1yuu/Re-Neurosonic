"""Run fixed-state probes or target-free generation without optimizer updates."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import fmean

import torch

from Scripts.analyze_v7_pilot import PILOT, read_records, verify_inputs
from Src.v7_diagnostics import TIMES, compare, prepare
from Src.v7_flow import Flow
from Src.v7_release import CINE_SHA256, load_release
from Src.v7_training import load_experiment, write_json

RETAINED = PILOT.parent / "pilot_01_retained_weights"


def inspect_retained(path, config, expected_bytes):
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"Wrong checkpoint size: {path}")
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if (
        set(state) != {"format", "config", "step", "model", "model_ema1"}
        or state["format"] != "v7-pilot-weights"
        or state["step"] != 675
        or state["config"] != config
    ):
        raise ValueError(f"Unexpected pilot snapshot: {path}")
    for branch in ("model", "model_ema1"):
        if any(t.dtype != torch.float32 for t in state[branch].values()):
            raise ValueError(f"Unexpected weight precision: {branch}")
    return digest


def sources(args, configs, records):
    paths = {}
    if not args.pilot_only:
        if args.release is None or not args.release.is_file():
            raise FileNotFoundError(
                "Pass the pinned Cine checkpoint with --release or NEUROSONIC_CINE"
            )
        paths["official"] = dict(path=str(args.release), sha256=CINE_SHA256, branch="model")
    if not args.local_official:
        for name, c in configs.items():
            path = args.retained / name / "step_0675.pt"
            expected = records[f"{name}/report.json"]["final_checkpoint"]["bytes"]
            digest = inspect_retained(path, c, expected)
            for branch in ("model", "model_ema1"):
                paths[f"{name}_{branch}"] = dict(
                    path=str(path), sha256=digest, branch=branch, candidate=name
                )
    return paths


def replay_delta(conditions, report, branch):
    """Only the first shuffled item changes when using a strict prefix of the 32 IDs."""
    history = report["raw_history" if branch == "model" else "history"]
    logged = history[-1]
    if logged["step"] != 675 or logged["weights"] != branch:
        raise ValueError("Missing final diagnostic reference")
    drift = {}
    for key in ("matched", "shuffled"):
        observed = conditions[key]["per_clip"]
        ref = logged[key]["per_clip"]
        n = len(observed["sc"])
        start = int(key == "shuffled" and n < len(ref["sc"]))
        drift[key] = dict(
            count=n - start,
            max_abs={
                field: max(abs(observed[field][i] - ref[field][i]) for i in range(start, n))
                for field in ("lsd", "sc", "mae", "rms", "target_rms", "peak")
            },
        )
    return drift


def evaluate_model(args, label, src, configs, batches, records):
    path = Path(src["path"])
    if label == "official":
        net = load_release(path)
        # A diagnostic convention only. The release has no training flags.
        flow = Flow(**configs["cli"]["flow"])
    else:
        config = configs[src["candidate"]]
        net, flow, step = load_experiment(path, src["branch"], config)
        if step != 675 or flow != Flow(**config["flow"]):
            raise ValueError("Snapshot changed after inspection")
    net.to(args.device).eval()
    before = [p._version for p in net.parameters()]
    scale = flow.noise_scale if args.scale == "native" else float(args.scale)
    times = [None] if args.mode == "generate" else TIMES
    count = 0
    with (args.out / f"{label}.jsonl").open("x") as out:
        for split, batch in batches.items():
            inputs = tuple(x.to(args.device) for x in batch)
            for t in times:
                row = compare(
                    net,
                    flow,
                    inputs,
                    t,
                    scale,
                    args.precisions,
                    configs["cli"]["training"]["micro_batch_size"],
                    configs["cli"]["solver"]["nodes"],
                    args.bf16_forward_only,
                )
                if (
                    split == "validation"
                    and t is None
                    and label != "official"
                    and scale == flow.noise_scale
                    and "bf16" in row["precisions"]
                ):
                    report = records[src["candidate"] + "/report.json"]
                    row["pilot_replay"] = replay_delta(
                        row["precisions"]["bf16"], report, src["branch"]
                    )
                    print(label, "Pilot 01 replay", row["pilot_replay"], flush=True)
                print(
                    json.dumps(dict(model=label, split=split, **row), allow_nan=False),
                    file=out,
                    flush=True,
                )
                count += 1
                print(
                    label,
                    split,
                    t,
                    {k: v["matched"]["mean"]["rms_recovery"] for k, v in row["precisions"].items()},
                    flush=True,
                )
    if before != [p._version for p in net.parameters()] or any(
        p.grad is not None for p in net.parameters()
    ):
        raise RuntimeError("Unexpected parameter mutation or accumulated gradients")
    return count


def write_comparison(out, counts):
    """Flatten the small per-condition aggregates, keeping per-clip results in JSONL."""
    rows = []
    for label, expected in counts.items():
        with (out / f"{label}.jsonl").open() as f:
            probes = [json.loads(line) for line in f]
        if len(probes) != expected:
            raise ValueError(f"Incomplete probes for {label}")
        train = {}
        for p in probes:
            for precision, conditions in p["precisions"].items():
                for name, stats in conditions.items():
                    key = (p["time"], precision, name)
                    row = dict(
                        model=label,
                        split=p["split"],
                        t=p["time"],
                        scale=p["scale"],
                        precision=precision,
                        condition=name,
                        **stats["mean"],
                        **stats.get("gradient_l2", {}),
                    )
                    row["output_change_vs_matched"] = fmean(
                        stats.get("rms_change_from_matched", [0])
                    )
                    if "vs_fp32" in stats:
                        row["output_change_vs_fp32"] = fmean(stats["vs_fp32"]["waveform_rms_delta"])
                    if p["split"] == "train":
                        train[key] = stats["mean"]
                    for metric in ("clean_mae", "velocity_mae", "lsd", "sc", "mae"):
                        if metric in stats["mean"]:
                            value = stats["mean"][metric]
                            row[metric + "_minus_matched"] = (
                                value - conditions["matched"]["mean"][metric]
                            )
                            if p["split"] == "validation":
                                row[metric + "_minus_train"] = value - train[key][metric]
                    rows.append(row)
    with (out / "comparison.csv").open("x", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=PILOT)
    p.add_argument("--retained", type=Path, default=RETAINED)
    p.add_argument("--release", type=Path, default=os.environ.get("NEUROSONIC_CINE"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["fixed", "generate"], default="fixed")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--precision", choices=["fp32", "bf16", "both"], default="both")
    p.add_argument(
        "--bf16-forward-only", action="store_true", help="Skip only BF16 gradients on slow CPUs"
    )
    p.add_argument("--pairs", type=int, default=4)
    p.add_argument("--scale", choices=["0.3", "1", "native"], default="0.3")
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--local-official", action="store_true", help="Subject 1 and release only")
    scope.add_argument(
        "--pilot-only", action="store_true", help="Explicitly omit the release control"
    )
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    args.precisions = ["fp32", "bf16"] if args.precision == "both" else [args.precision]
    if args.device == "cuda":
        if not torch.cuda.is_available() or (
            "bf16" in args.precisions and not torch.cuda.is_bf16_supported()
        ):
            raise RuntimeError("Requested CUDA precision unavailable")
        torch.backends.cudnn.allow_tf32 = False
    records = read_records(args.records)
    configs, ids = verify_inputs(records)
    checkpoints = sources(args, configs, records)
    batches, inputs = prepare(configs["cli"], ids, args.pairs, args.local_official)
    args.out.mkdir(parents=True, exist_ok=False)
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    write_json(
        args.out / "manifest.json",
        dict(
            settings=settings,
            inputs=inputs,
            checkpoints=checkpoints,
            torch_version=torch.__version__,
            device_name=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        ),
    )
    counts = {
        label: evaluate_model(args, label, src, configs, batches, records)
        for label, src in checkpoints.items()
    }
    write_comparison(args.out, counts)
    write_json(args.out / "complete.json", dict(rows=counts, optimizer_updates=0, accepted=None))
    print("Completed diagnostic only", args.out)


if __name__ == "__main__":
    main()
