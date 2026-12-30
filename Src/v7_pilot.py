"""Storage planning and raw diagnostics for the bounded V7 pilot only."""

import os
from pathlib import Path
import shutil

import torch

from .v7_release import ELEMENTS


CHECKPOINT_ROOT = Path("/tmp/neurosonic-v7-pilot")
MIB = 1024**2
GIB = 1024**3
# One FP32 raw state and one FP32 EMA state. Allow for serialization metadata.
WEIGHT_BYTES = 2 * ELEMENTS * 4
CHECKPOINT_BUDGET = WEIGHT_BYTES + 16 * MIB
LOG_BUDGET = 64 * MIB


def _volume(path):
    """Inspect the existing parent without creating a run or reservation."""
    parent = path.resolve()
    while not parent.exists():
        parent = parent.parent
    if not parent.is_dir():
        raise NotADirectoryError(parent)
    disk = shutil.disk_usage(parent)
    return dict(
        path=str(path.absolute()),
        device=parent.stat().st_dev,
        writable=os.access(parent, os.W_OK | os.X_OK),
        used_bytes=disk.used,
        free_bytes=disk.free,
        free_gib=round(disk.free / GIB, 3),
    )


def storage_plan(folder, checkpoint_root, candidates):
    """Never redirect pilot weights to the persistent log volume."""
    temp = Path(checkpoint_root) / folder.name
    persistent = _volume(folder)
    scratch = _volume(temp)
    count = len(candidates)
    persistent.update(required_bytes=LOG_BUDGET, required_mib=LOG_BUDGET // MIB)
    scratch.update(
        required_bytes=count * CHECKPOINT_BUDGET,
        required_gib=round(count * CHECKPOINT_BUDGET / GIB, 3),
    )
    if os.path.lexists(temp):
        raise FileExistsError(temp)
    issues = []
    if scratch["device"] == persistent["device"]:
        issues.append("checkpoint and log paths share a filesystem")
    if not scratch["writable"]:
        issues.append("checkpoint storage is not writable")
    if scratch["free_bytes"] < scratch["required_bytes"]:
        issues.append("insufficient temporary space for all final weights")
    return dict(
        persistent=persistent,
        temporary=scratch,
        temporary_issues=issues,
        persistent_ready=persistent["writable"] and persistent["free_bytes"] >= LOG_BUDGET,
        checkpoint_policy="metrics_only" if issues else "final_raw_and_selected_ema",
        checkpoint_count=0 if issues else count,
        tensor_bytes_per_checkpoint=WEIGHT_BYTES,
    )


def save_final(path, c, net, averages, branch, update):
    """Exclusive, inference-only export. A partial write is never treated as a completed run."""
    if branch not in (1, 2) or update != c["pilot"]["updates"]:
        raise ValueError("Expected the selected EMA and final pilot update")
    if shutil.disk_usage(path.parent).free < CHECKPOINT_BUDGET:
        raise OSError("Temporary space fell below the final weight budget")
    record = dict(format="v7-pilot-weights", config=c, step=update, model=net.state_dict())
    record[f"model_ema{branch}"] = averages.states[branch - 1]
    with path.open("xb") as handle:
        torch.save(record, handle)
    return dict(
        path=str(path.absolute()),
        bytes=path.stat().st_size,
        step=update,
        weights=["model", f"model_ema{branch}"],
        resumable=False,
    )


def raw_rankings(runs):
    """Separate ascending ranks for each matched error. Equal values share a rank."""
    rankings = []
    for idx, point in enumerate(runs[0]["raw_history"]):
        row = dict(step=point["step"])
        for metric in ("lsd", "sc", "mae"):
            values = {
                r["candidate"]: r["raw_history"][idx]["matched"]["mean"][metric] for r in runs
            }
            row[metric] = [
                dict(candidate=name, value=value, rank=1 + sum(x < value for x in values.values()))
                for name, value in sorted(values.items(), key=lambda item: item[1])
            ]
        rankings.append(row)
    return dict(weights="model", diagnostic_only=True, matched_rankings=rankings)
