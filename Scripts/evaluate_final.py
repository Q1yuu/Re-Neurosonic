"""Evaluate only the final V8 EMA on the complete held-out Cine partition."""

import argparse
import json
import re

import torch

from Src.final import load_final
from Src.final_evaluation import backend_info, cpu_encoder, evaluate
from Src.final_training import directory
from Src.perceptual_metrics import compute_dnsmos


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run")
    mode.add_argument("--check-backends", action="store_true")
    mode.add_argument(
        "--prepare-backends",
        action="store_true",
        help="Allow upstream libraries to populate missing caches",
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--name", default="test_01")
    args = p.parse_args()
    torch.set_num_threads(4)
    if not args.run:
        if args.check_backends:
            backend_info()
        signal = torch.sin(torch.arange(64000) * 0.08)[None] * 0.1
        x = cpu_encoder().extract_embeddings(signal)
        scores = compute_dnsmos(signal)
        print(
            json.dumps(
                dict(
                    **backend_info(),
                    features=list(x.shape),
                    dnsmos={k: v.item() for k, v in scores.items()},
                ),
                indent=2,
                allow_nan=False,
            )
        )
        return
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name):
        p.error("Use a new simple evaluation name")
    device = torch.device(args.device)
    if device.type == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("CUDA BF16 unavailable")
    c = load_final()
    folder = directory(c, args.run)
    if (folder / "evaluation").is_symlink():
        raise ValueError("Unsafe evaluation path")
    print("Diagnostic protocol only. Paper equivalence remains BLOCKED.", flush=True)
    print(evaluate(folder, folder / "evaluation" / args.name, c, device))


if __name__ == "__main__":
    main()
