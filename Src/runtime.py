import json
import random
import platform
import subprocess

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import torch


def seed_everything(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


def resolve_device(requested="auto"):

    if requested == "auto":

        if torch.cuda.is_available():
            return torch.device("cuda")

        if torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    device = torch.device(requested)

    if device.type == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")

    if device.type == "mps":

        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")

    return device


def get_git_commit():

    try:

        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()

    except (
        subprocess.CalledProcessError,
        FileNotFoundError
    ):

        return None


def collect_runtime_info(device):

    device = torch.device(device)

    info = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "platform": platform.platform(),

        "python_version": platform.python_version(),

        "torch_version": torch.__version__,

        "numpy_version": np.__version__,

        "device": str(device),

        "git_commit": get_git_commit()
    }

    if device.type == "cuda":

        info["gpu_name"] = (
            torch.cuda.get_device_name(device)
        )

        info["cuda_version"] = (
            torch.version.cuda
        )

        info["gpu_memory_gib"] = (
            torch.cuda.get_device_properties(
                device
            ).total_memory / 1024**3
        )

        info["bf16_supported"] = (
            torch.cuda.is_bf16_supported()
        )

    return info


def save_json(data, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open("w") as f:

        json.dump(
            data,
            f,
            indent=4
        )

    temporary_path.replace(path)