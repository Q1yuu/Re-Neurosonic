"""V8 single-run entry point. The default action is preflight only."""

import argparse
import json

import torch

from Src.final import FinalDataset, load_final
from Src.final_training import directory, preflight, train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--execute", action="store_true")
    p.add_argument(
        "--resume", action="store_true", help="Only this V8 run's latest committed epoch"
    )
    p.add_argument("--verify-archives", action="store_true")
    a = p.parse_args()
    c = load_final()
    folder = directory(c, a.run)
    device = torch.device(a.device)
    result = preflight(c, folder, device, a.resume, verify_archives=a.verify_archives)
    print(json.dumps(result, indent=2), flush=True)
    if not result["ready"]:
        raise SystemExit(2)
    if a.execute:
        data = FinalDataset(c["dataset"], "train")
        val = FinalDataset(c["dataset"], "val")
        train(c, data, val, folder, device, resume=a.resume)


if __name__ == "__main__":
    main()
