"""Single-device final training, deterministic epoch boundaries and one rolling snapshot."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import uuid

import numpy as np
import torch
from torch.utils.data import DataLoader

from .final import CONFIG_SHA256, FinalFlow, build_model
from .final_route import EXPERIMENT, ROUTE
from .runtime import collect_runtime_info, seed_everything
from .v7_data import INDEX_HASH, check_index, missing
from .v7_training import Averages, optimizer_for, train_update, write_json

FORMAT = "cinebrain-final-" + ROUTE
GIB = 1024**3


def directory(c, name):
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Use a simple formal run name")
    folder = Path(c["output_root"]) / name
    if any(p.is_symlink() for p in (folder, *folder.parents, folder / "latest.pt")):
        raise ValueError("Use a separate non-symlink formal path")
    return folder


# Pinned CineBrain package_manifest.json at the retained dataset revision.
ARCHIVES = {
    "audio/pcm16k_wav.tar": [
        1045104640,
        "dd8807907ebc01529ef0626ee1f286be2d9249d820cab27e9e916717098cce2d",
    ],
    "eeg/sub-0001_EEG_merged.tar": [
        11936061440,
        "8c25fe62a8e808d5909fc6e2fdc5b28ca8a4d8fd66729afef957384a146e4564",
    ],
    "eeg/sub-0002_EEG_merged.tar": [
        11927357440,
        "53b0fca1223305a487a0da7c294ccbef7c92bcf74fa0ca54de97d98398877379",
    ],
    "eeg/sub-0003_EEG_merged.tar": [
        11936061440,
        "85323b247c6677dc4bf7d0aca4ee6797fff559223ad0da0c286105b0fb5dbc5b",
    ],
    "eeg/sub-0004_EEG_merged.tar": [
        11927357440,
        "e4b555d5781a8ba1df447b51e2e8f3abb402255a9ccdd864d64dcb4f590371bd",
    ],
    "eeg/sub-0005_EEG_merged.tar": [
        11927357440,
        "fad169959c01b8adaaac8dd8e90096c0d9bcf30399fb0a74820988638ce670f6",
    ],
    "eeg/sub-0006_EEG_merged.tar": [
        11927357440,
        "2525827afe648d67a5c1df8d5210f981d070ac5167912879ba9aafbeb309b109",
    ],
}


def archive_checks(d, subjects, verify):
    paths = ["audio/pcm16k_wav.tar"] + [f"eeg/sub-{s:04d}_EEG_merged.tar" for s in subjects]
    errors = []
    for rel in paths:
        path = Path(d["data_root"]) / rel
        size, digest = ARCHIVES[rel]
        if not path.is_file() or path.stat().st_size != size:
            errors.append(f"Missing or wrong size: {rel}")
        elif verify:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    errors.append(f"Wrong archive digest: {rel}")
    return errors


def preflight(c, folder, device, resume, *, verify_archives=False):
    d = c["dataset"]
    t = c["training"]
    absent = missing(d, d["train_subjects"] + d["val_subjects"])
    problems = archive_checks(
        d, d["train_subjects"] + d["val_subjects"], verify_archives and not absent
    )
    if absent:
        problems.append("Missing training or validation data")
    if (Path(d["data_root"]) / "eeg_audio_paired/all_subjects_pairs.npz").exists():
        idx = check_index(d)
        if [
            int(np.isin(idx[:, 0], d[key + "_subjects"]).sum()) for key in ("train", "val", "test")
        ] != [21600, 5400, 5400]:
            problems.append("Unexpected partition sizes")
    if resume:
        if not all((folder / k).is_file() for k in ("latest.pt", "config.json", "run.json")):
            problems.append(f"Missing {ROUTE.upper()} resume files")
    elif folder.exists():
        problems.append("Run already exists")
    parent = folder
    while not parent.exists():
        parent = parent.parent
    free = shutil.disk_usage(parent).free / GIB
    required = 7 if resume else 13
    if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK) or free < required:
        problems.append("Insufficient writable checkpoint space")
    if not hasattr(torch.nn.utils, "get_total_norm"):
        problems.append("PyTorch lacks get_total_norm required by the verified V7 update")
    if device.type == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        problems.append("CUDA BF16 unavailable")
    if t["batch_size"] % t["micro_batch_size"] or t["warmup_updates"] != 5 * 675:
        problems.append("Invalid accumulation or warmup")
    return dict(
        archives_hashed=verify_archives and not absent,
        gpu_memory_gib=(
            torch.cuda.get_device_properties(device).total_memory / GIB
            if device.type == "cuda" and torch.cuda.is_available()
            else None
        ),
        ready=not problems,
        problems=problems,
        missing=absent,
        missing_test_only=missing(d, d["test_subjects"]),
        device=str(device),
        resume=resume,
        run=str(folder),
        config_sha256=CONFIG_SHA256,
        epochs=t["epochs"],
        updates=675 * t["epochs"],
        effective_batch=t["batch_size"],
        microbatch=t["micro_batch_size"],
        free_gib=round(free, 3),
        required_free_gib=required,
    )


@contextmanager
def exclusive(folder):
    with (folder / "training.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def rng_state(device):
    alg, keys, pos, gauss, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(alg, keys.tolist(), pos, gauss, cached),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


def restore_rng(state, device):
    random.setstate(state["python"])
    alg, keys, pos, gauss, cached = state["numpy"]
    np.random.set_state((alg, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_latest(folder, state):
    """Atomic replacement is restricted to the current formal run's own latest.pt."""
    if (
        state["format"] != FORMAT
        or state["run_id"] != json.loads((folder / "run.json").read_text())["run_id"]
    ):
        raise ValueError("Wrong run identity")
    # A failed write discards only this staging directory. The last commit survives.
    with tempfile.TemporaryDirectory(dir=folder, prefix=f".{ROUTE}-") as staging:
        pending = Path(staging) / "latest.pt"
        with pending.open("xb") as tmp:
            torch.save(state, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        # Commit a content-addressed receipt first. A crash on either side of
        # replace leaves a valid receipt for the current latest.pt.
        digest = fingerprint(pending)
        receipt = Path(staging) / f"snapshot-{digest}.json"
        with receipt.open("x") as out:
            json.dump(dict(run_id=state["run_id"], epoch=state["epoch"], sha256=digest), out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(receipt, folder / receipt.name)
        sync_directory(folder)
        os.replace(pending, folder / "latest.pt")
        sync_directory(folder)


def load_state(folder, c, *, complete=False):
    meta = json.loads((folder / "run.json").read_text())
    if (
        meta["format"] != FORMAT
        or meta["config_sha256"] != CONFIG_SHA256
        or meta["index_hash"] != INDEX_HASH
        or meta["initialization"] != "fresh"
        or json.loads((folder / "config.json").read_text()) != c
    ):
        raise ValueError("Expected a fresh run with the frozen configuration")
    digest = fingerprint(folder / "latest.pt")
    receipt = folder / f"snapshot-{digest}.json"
    if not receipt.is_file() or receipt.is_symlink():
        raise ValueError("Missing snapshot receipt or checkpoint checksum mismatch")
    proof = json.loads(receipt.read_text())
    state = torch.load(folder / "latest.pt", weights_only=True, map_location="cpu", mmap=True)
    if (
        proof != dict(run_id=meta["run_id"], epoch=state["epoch"], sha256=digest)
        or state.get("format") != FORMAT
        or state.get("run_id") != meta["run_id"]
        or state["config"] != c
        or state["index_hash"] != INDEX_HASH
        or not 1 <= state["epoch"] <= c["training"]["epochs"]
        or state["step"] != state["epoch"] * state["steps_per_epoch"]
        or len(state["history"]) != state["epoch"]
        or any(
            row["epoch"] != i or row["step"] != i * state["steps_per_epoch"]
            for i, row in enumerate(state["history"], 1)
        )
        or (complete and state["epoch"] != c["training"]["epochs"])
    ):
        raise ValueError("Incompatible or incomplete formal snapshot")
    return state


def loader(data, t, epoch, training):
    gen = torch.Generator().manual_seed(t["seed"] + epoch)
    return DataLoader(
        data,
        batch_size=t["batch_size"] if training else t["micro_batch_size"],
        generator=gen,
        shuffle=training,
        num_workers=t["num_workers"],
        drop_last=False,
    )


@torch.no_grad()
def validate(net, flow, averages, val, t, device, *, measures=None):
    """Fixed corruption, all validation clips. Never controls checkpoint choice."""
    total = 0.0
    energy = torch.zeros(2, device=device, dtype=torch.float64)
    with torch.random.fork_rng(
        devices=[torch.cuda.current_device()] if device.type == "cuda" else []
    ):
        torch.random.default_generator.manual_seed(t["seed"])
        if device.type == "cuda":
            torch.cuda.manual_seed(t["seed"])
        net.eval()
        with averages.sampling(net, t["ema_sampling"]):
            for eeg, x in loader(val, t, 0, False):
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda" and t["precision"] == "bf16",
                ):
                    loss, detail = flow.loss(net, eeg.to(device), x.to(device), details=True)
                energy[0] += detail["prediction"].float().square().sum()
                energy[1] += x.to(device).float().square().sum()
                total += loss.item() * len(eeg)
    if not math.isfinite(total) or not len(val):
        raise FloatingPointError("Invalid validation loss")
    if measures is not None:
        output, target = energy.tolist()
        measures["validation_corrupted_input_rms_ratio"] = (
            math.sqrt(output / target) if target else None
        )
    return total / len(val)


def train(
    c,
    training,
    validation,
    folder,
    device,
    *,
    resume=False,
    until_epoch=None,
    progress=None,
    prepared=False,
):
    """Internal until_epoch allows a reduced synthetic interruption test. CLI has no budget override."""
    t = c["training"]
    epochs = t["epochs"]
    end = epochs if until_epoch is None else until_epoch
    if not (0 < end <= epochs) or not len(training) or len(training) % t["batch_size"]:
        raise ValueError("Training requires complete effective batches")
    if (
        list(training.subject_ids) != c["dataset"]["train_subjects"]
        or list(validation.subject_ids) != c["dataset"]["val_subjects"]
    ):
        raise ValueError("Unexpected training or validation subjects")
    per_epoch = len(training) // t["batch_size"]
    if c["experiment_name"] == EXPERIMENT and (per_epoch != 675 or len(validation) != 5400):
        raise ValueError("Formal run requires the complete training and validation partitions")
    if not resume and not prepared:
        folder.mkdir(parents=True, exist_ok=False)
    with exclusive(folder):
        seed_everything(t["seed"])
        flow = FinalFlow(**c["flow"])
        net = build_model(c).to(device)
        optimizer = optimizer_for(net, t)
        averages = Averages(net, t["ema_decays"])
        start, history = 0, []
        if resume:
            state = load_state(folder, c)
            if (
                state["steps_per_epoch"] != per_epoch
                or state["device"] != device.type
                or state["epoch"] >= end
            ):
                raise ValueError("Cannot resume a finished or incompatible run")
            start = state["epoch"]
            history = state["history"]
            run_id = state["run_id"]
            net.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            for i, track in enumerate(averages.states, 1):
                src = state[f"model_ema{i}"]
                if src.keys() != track.keys():
                    raise ValueError("EMA mismatch")
                for k, v in track.items():
                    v.copy_(src[k])
            restore_rng(state["rng"], device)
            del state, src
        else:
            run_id = uuid.uuid4().hex
            write_json(folder / "config.json", c)
            write_json(
                folder / "run.json",
                dict(
                    format=FORMAT,
                    run_id=run_id,
                    initialization="fresh",
                    config_sha256=CONFIG_SHA256,
                    index_hash=INDEX_HASH,
                    runtime=collect_runtime_info(device),
                ),
            )
        segment = uuid.uuid4().hex
        write_json(
            folder / f"session-{segment}.json",
            dict(
                start_epoch=start,
                resume=resume,
                runtime=collect_runtime_info(device),
                run_id=run_id,
            ),
        )
        with (
            (folder / f"updates-{segment}.jsonl").open("x") as log,
            (folder / f"epochs-{segment}.jsonl").open("x") as elog,
        ):
            for epoch in range(start + 1, end + 1):
                total = 0.0
                for i, batch in enumerate(loader(training, t, epoch - 1, True)):
                    step = (epoch - 1) * per_epoch + i
                    row = train_update(
                        net, flow, optimizer, averages, batch, t, step, epochs * per_epoch, device
                    )
                    total += row["loss"]
                    print(
                        json.dumps(dict(epoch=epoch, **row), allow_nan=False), file=log, flush=True
                    )
                    if progress and (step % 25 == 0 or i + 1 == per_epoch):
                        progress(
                            "training",
                            step + 1,
                            epochs * per_epoch,
                            loss=row["loss"],
                            eeg_grad_norm=row["eeg_grad_norm"],
                        )
                record = dict(
                    epoch=epoch,
                    step=epoch * per_epoch,
                    train_l1=total / per_epoch,
                    lr=row["lr"],
                    session=segment,
                )
                if epoch % t["validation_epochs"] == 0 or epoch == epochs:
                    record["validation_ema1_l1"] = validate(
                        net, flow, averages, validation, t, device, measures=record
                    )
                    if progress:
                        progress(
                            "training",
                            record["step"],
                            epochs * per_epoch,
                            corrupted_rms_ratio=record["validation_corrupted_input_rms_ratio"],
                        )
                history.append(record)
                print(json.dumps(record, allow_nan=False), file=elog, flush=True)
                print(record, flush=True)
                if epoch == 1 or epoch % t["checkpoint_epochs"] == 0 or epoch == end:
                    save_latest(
                        folder,
                        dict(
                            format=FORMAT,
                            run_id=run_id,
                            device=device.type,
                            index_hash=INDEX_HASH,
                            config=c,
                            epoch=epoch,
                            step=epoch * per_epoch,
                            steps_per_epoch=per_epoch,
                            model=net.state_dict(),
                            optimizer=optimizer.state_dict(),
                            model_ema1=averages.states[0],
                            model_ema2=averages.states[1],
                            history=history,
                            rng=rng_state(device),
                        ),
                    )
        if end == epochs:
            write_json(folder / "history.json", history)
        return history
