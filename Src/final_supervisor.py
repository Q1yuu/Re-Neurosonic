"""Single explicitly authorized formal invocation. Never creates, stops or modifies a Pod."""

import importlib
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from .final_route import EXTRA_GIB, INCOMPLETE, ROUTE
from .final_handoff import atomic, check_permit, load, publish, require

GIB = 2**30


def gpu():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        timeout=8,
        text=True,
        capture_output=True,
        check=True,
    )
    rows = []
    for row in result.stdout.strip().splitlines():
        index, name, usage, used, total = (s.strip() for s in row.split(","))
        rows.append(
            dict(
                index=int(index),
                name=name,
                utilization_pct=float(usage),
                used_mib=int(used),
                total_mib=int(total),
            )
        )
    require(rows, "No GPU telemetry")
    return rows


def dependencies():
    packages = {}
    issues = []
    for module, dist in (
        ("torch", "torch"),
        ("torchaudio", "torchaudio"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("soundfile", "soundfile"),
        ("librosa", "librosa"),
        ("onnxruntime", "onnxruntime"),
        ("frechet_audio_distance", "frechet-audio-distance"),
        ("torchmetrics.functional.audio.dnsmos", "torchmetrics"),
    ):
        try:
            dep = importlib.import_module(module)
            packages[dist] = version(dist)
            if module == "soundfile":
                require("WAV" in dep.available_formats(), "Missing libsndfile WAV support")
            if module == "onnxruntime":
                require("CPUExecutionProvider" in dep.get_available_providers(), "Missing ONNX CPU")
        except Exception as exc:
            issues.append(f"{dist} unavailable or incompatible ({type(exc).__name__})")
    return packages, issues


def workspace(folder):
    volume = Path("/workspace")
    # Also recognize bind mounts, for which ismount can be false.
    mounts = Path("/proc/self/mountinfo")
    mounted = volume.is_mount() or (
        mounts.exists()
        and any(line.split()[4] == str(volume) for line in mounts.read_text().splitlines())
    )
    parent = folder if folder.exists() else Path.cwd()
    return (
        mounted
        and folder.resolve().is_relative_to(volume)
        and parent.stat().st_dev == volume.stat().st_dev
        and all(
            not p.exists() or p.stat().st_dev == volume.stat().st_dev
            for p in (folder.parent, folder / "evaluation")
        )
    )


def inspect_run(c, folder, device, mode, verify=True):
    import torch
    from .final import build_model
    from .final_training import archive_checks, load_state, preflight
    from .final_evaluation import backend_info
    from .runtime import get_git_commit
    from .v7_data import INDEX_HASH

    restart = mode != "train"
    result = preflight(c, folder, device, restart, verify_archives=verify)
    problems = result["problems"]
    result.update(
        mode=mode,
        route=ROUTE,
        flow=c["flow"],
        solver=c["solver"],
        residual_norm=c["residual_norm"],
        dropout=c["dropout"],
        training=c["training"],
        evaluation=c["evaluation"],
        revision=get_git_commit(),
        index_sha256=INDEX_HASH,
        persistent_workspace=workspace(folder),
        evaluation_subjects=[6],
    )
    if (
        not result["revision"]
        or subprocess.run(
            [
                "git",
                "diff",
                "--quiet",
                "HEAD",
                "--",
                "Src",
                "Scripts",
                "Configs",
                "requirements-train.txt",
                "requirements-eval.txt",
            ]
        ).returncode
    ):
        problems.append("Commit or restore pending production changes before execution")
    result["packages"], issues = dependencies()
    problems.extend(issues)
    try:
        result["backends"] = backend_info()
    except Exception as e:
        problems.append(f"Evaluation cache verification failed ({type(e).__name__})")
    problems.extend(archive_checks(c["dataset"], [6], False))
    if verify and not result["missing_test_only"]:
        from .final_training import ARCHIVES, fingerprint

        subject = "eeg/sub-0006_EEG_merged.tar"
        if fingerprint(Path(c["dataset"]["data_root"]) / subject) != ARCHIVES[subject][1]:
            problems.append("Subject 6 hash mismatch")
    with torch.device("meta"):
        net = build_model(c)
    result["parameters"] = sum(p.numel() for p in net.parameters())
    if result["parameters"] != 312800832:
        problems.append("Wrong formal model size")
    if device.type == "cuda":
        if not result["persistent_workspace"]:
            problems.append("Require the checkout and outputs on the mounted /workspace volume")
        try:
            result["gpus"] = gpu()
        except (OSError, ValueError, subprocess.SubprocessError):
            problems.append("GPU telemetry unavailable")
    else:
        problems.append("CPU inspection only")
    if restart and not any("resume files" in issue for issue in problems):
        try:
            s = load_state(folder, c, complete=mode == "finish")
            require(
                s["device"] == device.type and s["steps_per_epoch"] == 675,
                "Resume device or schedule mismatch",
            )
            require(mode == "finish" or s["epoch"] < 400, "Use finish after epoch 400")
            require(
                load(folder / "run.json")["runtime"]["git_commit"] == result["revision"],
                "Resume requires the original revision",
            )
            require(
                all(
                    s[key].keys() == net.state_dict().keys()
                    for key in ("model", "model_ema1", "model_ema2")
                ),
                "Incomplete model or EMA",
            )
            require(
                len(s["optimizer"]["state"]) == len(list(net.parameters()))
                and all(
                    int(slot["step"]) == s["step"] for slot in s["optimizer"]["state"].values()
                ),
                "Inconsistent optimizer state",
            )
            result["resume_step"] = s["step"]
        except Exception as exc:
            problems.append(f"Checkpoint integrity or compatibility failed ({type(exc).__name__})")
    if (folder / "completion.json").exists() or (folder / "evaluation").is_symlink():
        problems.append("Already exported or unsafe evaluation destination")
    result["required_free_gib"] = EXTRA_GIB + (
        15 if not restart else (4 if mode == "finish" else 9)
    )
    if result["free_gib"] < result["required_free_gib"]:
        problems.append("Insufficient storage reserve for snapshots, export and logs")
    result["ready"] = not problems and verify
    return result


def append(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def warning(row):
    ratio = row.get("generated_rms_ratio", row.get("corrupted_rms_ratio"))
    if row.get("silent_clips", 0) or (ratio is not None and ratio < 0.01):
        return "LOW_OUTPUT_RMS"
    if row.get("eeg_grad_norm") == 0:
        return "ZERO_EEG_GRADIENT"
    return None


def estimate(done, total, elapsed, rate):
    if done <= 0 or elapsed <= 0:
        return {}
    speed = done / elapsed
    remaining = max(0, total - done) / speed
    return dict(
        units_per_second=speed,
        phase_eta_seconds=remaining,
        phase_remaining_usd=rate * remaining / 3600,
    )


class Progress:
    def __init__(self, folder, p):
        self.folder = folder
        self.p = p
        self.phase = None

    def __call__(self, phase, completed, total, **measurements):
        now = time.time()
        if self.phase != phase:
            self.phase = phase
            self.start = time.monotonic()
            self.first = completed
        row = dict(
            at=now,
            phase=phase,
            completed=completed,
            total=total,
            permit=self.p["id"],
            **estimate(
                completed - self.first,
                total - self.first,
                time.monotonic() - self.start,
                self.p["usd_hour"],
            ),
            **measurements,
        )
        if phase == "training" and "units_per_second" in row:
            row["examples_per_second"] = row["units_per_second"] * 32
        alert = warning(row)
        if alert:
            append(self.folder / f"alerts-{self.p['id']}.jsonl", dict(**row, warning=alert))
        atomic(self.folder / "progress.json", row, replace=True)


def worker(folder, p, mode, deadline):
    # Spawned using multiprocessing, never exposed as an unguarded CLI.
    console = folder / f"console-{p['id']}.log"
    with console.open("x") as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
    sys.stdout.reconfigure(line_buffering=True)
    try:
        require(deadline > time.time(), "Budget expired")
        signal.alarm(max(1, int(deadline - time.time())))
        pipeline(folder, p, mode, "cuda")
    except BaseException:
        traceback.print_exc()
        raise


def pipeline(folder, p, mode, device):
    import torch
    from .final import load_final, FinalDataset
    from .final_training import train, load_state
    from .final_evaluation import evaluate, acceptance

    c = load_final()
    device = torch.device(device)
    print(ROUTE.upper(), mode, folder.name, p["id"], flush=True)
    progress = Progress(folder, p)
    if mode != "finish":
        train(
            c,
            FinalDataset(c["dataset"], "train"),
            FinalDataset(c["dataset"], "val"),
            folder,
            device,
            resume=mode == "resume",
            prepared=True,
            progress=progress,
        )
        torch.cuda.empty_cache()
    history = load_state(folder, c, complete=True)["history"]
    if not (folder / "history.json").exists():
        atomic(folder / "history.json", history)
    require(history == load(folder / "history.json"), "History differs from final snapshot")
    torch.set_num_threads(4)
    out = folder / "evaluation" / ("test_" + p["id"])
    print("Starting frozen evaluation", out, flush=True)
    evaluate(folder, out, c, device, progress=progress)
    decision = acceptance(load(out / "report.json"), c)
    require(
        INCOMPLETE not in decision["blockers"],
        "Incomplete formal evaluation",
    )
    atomic(out / "acceptance.json", decision)
    print("Evaluation complete", decision, flush=True)


def failure(code, tail):
    if code == -signal.SIGALRM:
        return "BUDGET_WINDOW_ENDED"
    text = tail.lower()
    if "out of memory" in text or "outofmemoryerror" in text:
        return "OOM"
    if any(x in text for x in ("nonfinite", "non-finite", "floatingpointerror")):
        return "NONFINITE"
    return "WORKER_CRASH"


def monitor(proc, folder, p, deadline):
    token = p["id"]
    log = folder / f"telemetry-{token}.jsonl"
    while True:
        now = time.time()
        if now >= deadline:
            raise TimeoutError("Budget window ended")
        usage = shutil.disk_usage(folder)
        row = dict(
            at=now,
            permit=token,
            phase="initializing",
            free_gib=usage.free / GIB,
            used_gib=usage.used / GIB,
            capacity_gib=usage.total / GIB,
            stop_at=p["stop_at"],
            usd_hour=p["usd_hour"],
            elapsed_compute_usd=(now - p["issued"]) * p["usd_hour"] / 3600,
        )
        progress = folder / "progress.json"
        if progress.exists():
            live = load(progress)
            if live["permit"] == token:
                row.update({k: v for k, v in live.items() if k != "at"})
                row["last_update_age_s"] = now - live["at"]
        alerts = folder / f"alerts-{token}.jsonl"
        if alerts.is_file():
            with alerts.open("rb") as f:
                f.seek(max(0, alerts.stat().st_size - 8192))
                lines = f.read().splitlines()
            if lines:
                try:
                    last = json.loads(lines[-1])
                    row["last_alert"] = dict(at=last["at"], warning=last["warning"])
                except ValueError:
                    pass  # Concurrent append. The full warning remains in the JSONL.
        try:
            row["gpus"] = gpu()
        except (OSError, ValueError, subprocess.SubprocessError):
            row["gpu_error"] = True
        row["peak_additional_reserve_gib"] = EXTRA_GIB + (
            2 if row["phase"] == "evaluation" else (8 if (folder / "latest.pt").exists() else 14)
        )
        if (
            row["free_gib"] < row["peak_additional_reserve_gib"]
            or row.get("gpu_error")
            or (now + row.get("phase_eta_seconds", 0) >= deadline)
        ):
            append(
                folder / f"alerts-{token}.jsonl", dict(**row, warning="CHECK_RESOURCES_OR_DEADLINE")
            )
        append(log, row)
        atomic(folder / "status.json", dict(**row, state="RUNNING"), replace=True)
        print(json.dumps(row, allow_nan=False), flush=True)
        proc.join(timeout=max(0, min(30, deadline - time.time())))
        if proc.exitcode is not None:
            return proc.exitcode


def supervise(folder, p, mode, inspection):
    from .final_training import exclusive

    require(
        inspection["ready"]
        and inspection["persistent_workspace"]
        and inspection["device"] == "cuda",
        "Preflight failed",
    )
    deadline = check_permit(
        p, folder.name, mode, os.getenv("RUNPOD_POD_ID"), inspection["revision"], time.time()
    )
    if mode == "train":
        folder.mkdir(parents=True, exist_ok=False)
    with (folder / "controller.lock").open("a") as fd:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with exclusive(folder):
            require(not (folder / "completion.json").exists(), "Already exported")
            token = p["id"]
            atomic(folder / f"permit-{token}.json", p)
            atomic(folder / f"preflight-{token}.json", inspection)
        proc = multiprocessing.get_context("spawn").Process(
            target=worker, args=(folder, p, mode, deadline)
        )
        state = "WORKER_CRASH"
        try:
            proc.start()
            code = monitor(proc, folder, p, deadline)
            if code:
                logfile = folder / f"console-{token}.log"
                tail = ""
                if logfile.exists():
                    with logfile.open("rb") as stream:
                        stream.seek(max(0, logfile.stat().st_size - 8192))
                        tail = stream.read().decode(errors="replace")
                state = failure(code, tail)
                raise RuntimeError(f"{state} worker exit {code}")
            state = "EXPORT_FAILED"
            evaluation = "test_" + token
            decision = load(folder / "evaluation" / evaluation / "acceptance.json")
            append(
                folder / f"telemetry-{token}.jsonl",
                dict(
                    at=time.time(),
                    phase="export",
                    elapsed_compute_usd=(time.time() - p["issued"]) * p["usd_hour"] / 3600,
                ),
            )
            manifest = publish(folder, evaluation, p, decision)
            state = "EXPORTED"
            print("Verified export. Awaiting off-Pod copy", manifest["run_id"], flush=True)
        except BaseException as exc:
            if proc.pid and proc.is_alive():
                proc.terminate()
                proc.join(10)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
            if isinstance(exc, TimeoutError):
                state = "BUDGET_WINDOW_ENDED"
            append(folder / f"alerts-{token}.jsonl", dict(at=time.time(), warning=state))
            raise
        finally:
            atomic(
                folder / "status.json",
                dict(
                    at=time.time(),
                    permit=token,
                    state=state,
                    elapsed_compute_usd=(time.time() - p["issued"]) * p["usd_hour"] / 3600,
                    shutdown_verified=False,
                ),
                replace=True,
            )
