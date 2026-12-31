"""Process-wide formal identity. Shared by the worker and stdlib-only Controller bridge."""

import os
from pathlib import Path

ROUTE = os.environ.get("NEUROSONIC_FORMAL_ROUTE", "v8")
if ROUTE not in ("v7", "v8"):
    raise ValueError("Unknown formal route")
REFERENCE = ROUTE == "v7"
EXPERIMENT = "cinebrain_v7_formal" if REFERENCE else "cinebrain_final"
OUTPUT = "outputs/cinebrain_v7/formal" if REFERENCE else "outputs/cinebrain_final"
CONFIG = Path(__file__).resolve().parents[1] / "Configs" / (EXPERIMENT + ".json")
CONFIG_SHA256 = (
    "f8cd89cdf69b51f16ef9f7ac68e9607d5b25641bc31a41b5c40396fe331987ec"
    if REFERENCE
    else "6bb9ef8864d32d05c8522b16e35a91fba3a2b24dbd37fac5d3616387d5d5a7ab"
)
KIND = ROUTE + "-formal-evaluation"
INCOMPLETE = f"Missing complete {ROUTE.upper()} final-run evidence"

# Exact additional V7 evaluation inputs, warm-up output and FAD feature matrices.
# The generated evaluation stream is mandatory for both routes.
EXTRA = (
    {
        "reference.f32": ("<f4", [5400, 64000]),
        "unit_noise.f32": ("<f4", [5400, 64000]),
        "eeg.f32": ("<f4", [5400, 64, 4000]),
        "warmup.f32": ("<f4", [4, 64000]),
        "reference.f16": ("<f2", [21600, 128]),
        "generated.f16": ("<f2", [21600, 128]),
    }
    if REFERENCE
    else {}
)
EXTRA_GIB = 8 if REFERENCE else 0


def grid(c):
    solver = c["solver"]
    key = "nodes" if REFERENCE else "steps"
    return {key: solver[key]}
