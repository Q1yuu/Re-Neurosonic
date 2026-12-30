"""Restricted, diagnostic-only import of the pinned CineBrain model export."""

import hashlib
from pathlib import Path

import torch

from .v7_model import NeuroSonicV7

CINE_SHA256 = "d2a9f95909914cf39ada8704033bcb711097b409c1817016d3b213c0a3522b60"
TENSORS = 243
ELEMENTS = 312_800_832


def load_release(path):
    path = Path(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != CINE_SHA256:
            raise ValueError("Cine checkpoint SHA-256 mismatch")
    if torch.serialization.get_unsafe_globals_in_checkpoint(path):
        raise ValueError("Unexpected checkpoint globals")
    archive = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if set(archive) != {"model"}:
        raise ValueError("Expected the pinned model-only export")
    with torch.device("meta"):
        net = NeuroSonicV7()
    state = archive["model"]
    expected = net.state_dict()
    if (
        len(state) != TENSORS
        or state.keys() != expected.keys()
        or sum(t.numel() for t in state.values()) != ELEMENTS
    ):
        raise ValueError("State manifest mismatch")
    for key, tensor in state.items():
        if tensor.dtype != expected[key].dtype or tensor.shape != expected[key].shape:
            raise ValueError(f"Invalid tensor {key}")
    net.load_state_dict(state, strict=True, assign=True)
    net.model.audio_pos_idx = torch.arange(net.model.spec.audio_tokens)
    if any(t.is_meta for t in (*net.parameters(), *net.buffers())):
        raise RuntimeError("Incomplete CPU materialization")
    # Input gradients and diagnostic backward tests are allowed. Training starts elsewhere.
    return net.eval()
