"""Preflight by default. The only formal launch path is the budgeted supervisor."""

import argparse
import json
import os
from pathlib import Path
import time

from Src.final_handoff import check_permit, load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--execute", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--finish", action="store_true", help="Evaluation/export recovery only")
    p.add_argument("--permit", type=Path)
    p.add_argument("--verify-archives", action="store_true")
    a = p.parse_args()
    action = "finish" if a.finish else ("resume" if a.resume else "train")
    if a.execute and (not a.permit or a.device != "cuda" or not a.verify_archives):
        p.error(
            "Formal execution requires CUDA, archive verification and a run-specific budget permit"
        )
    import torch
    from Src.final import load_final
    from Src.final_training import directory
    from Src.final_supervisor import inspect_run, supervise
    from Src.runtime import get_git_commit

    c = load_final()
    folder = directory(c, a.run)
    if a.execute:
        permit = load(a.permit)
        check_permit(
            permit, a.run, action, os.getenv("RUNPOD_POD_ID"), get_git_commit(), time.time()
        )
    result = inspect_run(c, folder, torch.device(a.device), action, a.verify_archives)
    print(json.dumps(result, indent=2), flush=True)
    if not result["ready"]:
        raise SystemExit(2)
    if a.execute:
        supervise(folder, permit, action, result)


if __name__ == "__main__":
    main()
