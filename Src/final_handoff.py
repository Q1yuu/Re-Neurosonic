"""Standard-library handoff. Files stay in place on the volume, with no second checkpoint copy."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
import uuid

from .final_route import CONFIG as FROZEN, CONFIG_SHA256, EXTRA, KIND, REFERENCE, ROUTE

SAMPLES_BYTES = 5400 * 64000 * 4


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return path.read_text(encoding="utf8")


def load(path):
    return json.loads(read(path))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, value, *, replace=False):
    """Publish a complete record. Only live status files allow replacement."""
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".publishing-") as tmp:
        staged = Path(tmp) / "record"
        with staged.open("x") as f:
            json.dump(value, f, allow_nan=False, sort_keys=True, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        if replace:
            os.replace(staged, path)
        else:
            os.link(staged, path)
        fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def check_permit(p, run, mode, pod, revision, now):
    """User-issued, one invocation only. No provider credentials enter a worker."""
    require(
        set(p)
        == {
            "id",
            "pod",
            "run",
            "mode",
            "route",
            "revision",
            "issued",
            "stop_at",
            "usd_hour",
            "approved_usd",
        },
        "Unexpected permit fields",
    )
    require(mode in ("train", "resume", "finish") and p["mode"] == mode, "Wrong action")
    require(
        p["route"] == ROUTE and p["run"] == run and p["revision"] == revision,
        "Wrong run or revision",
    )
    require(pod and p["pod"] == pod and re.fullmatch(r"[\w-]+", pod), "Wrong Pod")
    require(re.fullmatch("[0-9a-f]{32}", p["id"]), "Invalid permit ID")
    rate, cap = p["usd_hour"], p["approved_usd"]
    start, stop = p["issued"], p["stop_at"]
    require(
        all(map(positive, (rate, cap, start, stop))),
        "Need a positive finite rate, budget and times",
    )
    require(start <= now < stop - 60, "Expired, future or insufficient stop window")
    require((stop - start) * rate / 3600 <= cap, "Scheduled stop exceeds approved compute budget")
    return stop - 60


def issue(pod, run, mode, revision, cap):
    require(
        pod["status"] == "RUNNING" and not pod["locked"], "Require an existing unlocked running Pod"
    )
    require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]*", run), "Invalid run")
    now = time.time()
    p = dict(
        id=uuid.uuid4().hex,
        pod=pod["id"],
        run=run,
        mode=mode,
        route=ROUTE,
        revision=revision,
        issued=now,
        stop_at=pod["stop_at"],
        usd_hour=pod["cost"],
        approved_usd=cap,
    )
    check_permit(p, run, mode, pod["id"], revision, now)
    return p


def artifact(folder, name):
    path = folder / name
    require(
        path.is_file()
        and path.resolve() == folder.resolve() / name
        and not Path(name).is_absolute()
        and ".." not in Path(name).parts
        and str(Path(name)) == name
        and "\n" not in name,
        "Unsafe or absent artifact",
    )
    return path


def required(evaluation, checkpoint):
    require(re.fullmatch("test_[0-9a-f]{32}", evaluation), "Unexpected evaluation ID")
    require(re.fullmatch("[0-9a-f]{64}", checkpoint), "Invalid checkpoint hash")
    return {
        "config.json",
        "run.json",
        "history.json",
        "latest.pt",
        f"snapshot-{checkpoint}.json",
        *(
            f"evaluation/{evaluation}/{name}"
            for name in (
                "metadata.json",
                "config.json",
                "psd.json",
                "generated.f32",
                *EXTRA,
                "report.json",
                "acceptance.json",
            )
        ),
    }


def verify_files(folder, manifest):
    require(manifest["route"] == ROUTE and digest(FROZEN) == CONFIG_SHA256, "Wrong formal identity")
    entries = manifest["files"]
    mandatory = required(manifest["evaluation"], manifest["checkpoint"])
    require(mandatory <= entries.keys(), "Incomplete export")
    for pattern in (
        "session-",
        "epochs-",
        "updates-",
        "console-",
        "telemetry-",
        "permit-",
        "preflight-",
    ):
        require(any(name.startswith(pattern) for name in entries), f"Missing {pattern} records")
    for name, record in entries.items():
        path = artifact(folder, name)
        require(
            path.stat().st_size == record["bytes"] > 0 and digest(path) == record["sha256"],
            f"Export verification failed for {name}",
        )
    ev = "evaluation/" + manifest["evaluation"] + "/"
    require(entries["latest.pt"]["sha256"] == manifest["checkpoint"], "Source checkpoint changed")
    report = load(folder / ev / "report.json")
    permit_id = manifest["evaluation"].removeprefix("test_")
    for kind, suffix in (
        ("permit", "json"),
        ("preflight", "json"),
        ("telemetry", "jsonl"),
        ("console", "log"),
    ):
        require(f"{kind}-{permit_id}.{suffix}" in entries, "Missing final invocation records")
    permit = load(folder / f"permit-{permit_id}.json")
    require(
        permit["route"] == ROUTE
        and permit["pod"] == manifest["pod"]
        and permit["run"] == manifest["run"]
        and permit["id"] == permit_id
        and permit["revision"] == manifest["revision"],
        "Wrong permit identity",
    )
    require(
        load(folder / "config.json") == load(folder / ev / "config.json") == load(FROZEN)
        and report["config_sha256"] == digest(FROZEN)
        and report["subjects"] == [6]
        and report["source"]["epoch"] == 400
        and report["source"]["step"] == 270000
        and len(report["records"]) == 5400
        and all(r["index"] == i and r["subject"] == 6 for i, r in enumerate(report["records"]))
        and all(
            math.isfinite(report["metrics"][k]) for k in ("fad", "lsd", "sc", "sig", "bak", "ovrl")
        ),
        "Invalid evaluation or configuration",
    )
    history = load(folder / "history.json")
    for session in {row["session"] for row in history}:
        require(
            {f"session-{session}.json", f"epochs-{session}.jsonl", f"updates-{session}.jsonl"}
            <= entries.keys(),
            "Incomplete log inventory",
        )
    validate_logs(folder, history)
    require(
        report["source"]["run_id"] == manifest["run_id"] == load(folder / "run.json")["run_id"]
        and report["source"]["sha256"] == manifest["checkpoint"],
        "Wrong evaluation source",
    )
    if REFERENCE:
        require(
            report["kind"] == KIND
            and report["protocol"] == load(FROZEN)["evaluation"]
            and manifest["acceptance"]["status"] == "BLOCKED",
            "Wrong V7 report or protocol status",
        )
        for name, (dtype, shape) in EXTRA.items():
            data = entries[ev + name]
            require(
                data["bytes"] == math.prod(shape) * int(dtype[-1])
                and report["inputs"][name] == dict(dtype=dtype, shape=shape, sha256=data["sha256"]),
                f"Evaluation artifact mismatch for {name}",
            )
    audio = entries[ev + "generated.f32"]
    require(
        audio["bytes"] == SAMPLES_BYTES and audio["sha256"] == report["samples"]["sha256"],
        "Generated sample mismatch",
    )
    require(
        manifest["status"] == "EXPORTED"
        and manifest["acceptance"] == load(folder / ev / "acceptance.json"),
        "Missing completion or acceptance record",
    )


def validate_logs(folder, history):
    """Only canonical epochs count. A crashed session can have a partial trailing line."""
    require(len(history) == 400, "Incomplete epoch history")
    sessions = {}
    for i, row in enumerate(history, 1):
        session = row["session"]
        require(
            re.fullmatch("[0-9a-f]{32}", session)
            and row["epoch"] == i
            and row["step"] == i * 675
            and math.isfinite(row["train_l1"]),
            "Bad epoch history",
        )
        if i % 40 == 0:
            require(math.isfinite(row["validation_ema1_l1"]), "Missing validation")
        sessions.setdefault(session, []).append(row)
    for key, rows in sessions.items():
        start = load(artifact(folder, f"session-{key}.json"))["start_epoch"]
        require(start == rows[0]["epoch"] - 1, "Incorrect session start")
        with artifact(folder, f"epochs-{key}.jsonl").open() as f:
            for row in rows:
                require(json.loads(f.readline()) == row, "Wrong epoch record")
        with artifact(folder, f"updates-{key}.jsonl").open() as f:
            for step in range(start * 675 + 1, rows[-1]["step"] + 1):
                item = json.loads(f.readline())
                require(
                    item["step"] == step
                    and item["epoch"] == (step - 1) // 675 + 1
                    and all(
                        math.isfinite(item[k])
                        for k in ("loss", "lr", "grad_norm", "eeg_grad_norm", "decoder_grad_norm")
                    ),
                    "Missing, nonfinite or reordered optimizer updates",
                )


def publish(folder, evaluation, permit, decision):
    """Index immutable files only. A partial export must never create completion.json."""
    report = load(folder / "evaluation" / evaluation / "report.json")
    src = report["source"]
    paths = required(evaluation, src["sha256"])
    for pattern in (
        "session-*.json",
        "epochs-*.jsonl",
        "updates-*.jsonl",
        "console-*.log",
        "telemetry-*.jsonl",
        "alerts-*.jsonl",
        "permit-*.json",
        "preflight-*.json",
    ):
        paths.update(p.name for p in folder.glob(pattern) if p.stat().st_size)
    files = {}
    for name in sorted(paths):
        path = artifact(folder, name)
        with path.open("rb") as handle:
            os.fsync(handle.fileno())
        files[name] = dict(bytes=path.stat().st_size, sha256=digest(path))
    manifest = dict(
        status="EXPORTED",
        route=ROUTE,
        run=folder.name,
        run_id=src["run_id"],
        pod=permit["pod"],
        revision=permit["revision"],
        checkpoint=src["sha256"],
        evaluation=evaluation,
        files=files,
        acceptance=decision,
        created=time.time(),
    )
    verify_files(folder, manifest)
    atomic(folder / "completion.json", manifest)
    return manifest


def signal_ready(folder, inbox):
    """Run on the external controller only, after independent transfer."""
    require(not os.getenv("RUNPOD_POD_ID"), "Verify on the external controller")
    receipt = artifact(folder, "completion.json")
    manifest = load(receipt)
    verify_files(folder, manifest)
    require(re.fullmatch("[0-9a-f]{32}", manifest["run_id"]), "Bad run identity")
    key = digest(receipt)
    signal = dict(
        event="READY_TO_STOP",
        pod=manifest["pod"],
        run_id=manifest["run_id"],
        manifest_sha256=key,
        acceptance=manifest["acceptance"]["status"],
    )
    inbox.mkdir(parents=True, exist_ok=True)
    dest = inbox / (manifest["run_id"] + ".json")
    try:
        atomic(dest, signal)
    except FileExistsError:
        require(load(dest) == signal, "Conflicting stop signal")
    return signal
