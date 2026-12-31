"""Off-Pod controller. Read-only provider adapter and verified, idempotent filesystem signal."""

import argparse
from datetime import datetime
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import time

from Src.final_route import OUTPUT, ROUTE
from Src.final_handoff import atomic, issue, load, require, signal_ready, verify_files


def pod_status(pod):
    require(re.fullmatch("[A-Za-z0-9_-]+", pod), "Invalid Pod ID")
    key = os.getenv("RUNPOD_API_KEY")
    require(
        key and not os.getenv("RUNPOD_POD_ID"),
        "Use an external controller with a read-only RunPod key",
    )
    connection = http.client.HTTPSConnection("api.runpod.io", timeout=20)
    try:
        connection.request("GET", "/v2/pods/" + pod, headers={"Authorization": "Bearer " + key})
        response = connection.getresponse()
        require(response.status == 200, f"Provider returned HTTP {response.status}")
        data = json.load(response)
    except (OSError, http.client.HTTPException, ValueError):
        raise RuntimeError("Provider status unavailable. No shutdown confirmed") from None
    finally:
        connection.close()
    require(data["id"] == pod, "Provider identity mismatch")
    when = data.get("stopAt")
    if when:
        date = datetime.fromisoformat(when)
        require(date.tzinfo is not None, "Ambiguous provider stop time")
        when = date.timestamp()
    return dict(
        id=pod, status=data["status"], locked=data["locked"], cost=data["cost"], stop_at=when
    )


def confirm(signal):
    require(signal["event"] == "READY_TO_STOP", "Missing readiness signal")
    info = pod_status(signal["pod"])
    return dict(**info, shutdown_verified=info["status"] == "EXITED")


def collect(host, permit, destination, inbox, *, wait=False):
    """Pull only the manifest-listed files over the user's configured SSH alias."""
    run = permit["run"]
    require(
        re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*", host)
        and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", run),
        "Unsafe SSH alias or run",
    )
    require(permit.get("route") == ROUTE, "Wrong formal route")
    remote = f"/workspace/Re-Neurosonic/{OUTPUT}/{run}/"

    def get(name):
        data = subprocess.check_output(
            ["ssh", "-o", "BatchMode=yes", host, "cat", remote + name], timeout=45
        )
        return json.loads(data)

    if wait:
        while True:
            status = get("status.json")
            require(status["permit"] == permit["id"], "Wrong active invocation")
            print(json.dumps(status), flush=True)
            if status["state"] == "EXPORTED":
                break
            require(
                status["state"] == "RUNNING" and time.time() < permit["stop_at"],
                "No completed export. Inspect persistent logs",
            )
            require(time.time() - status["at"] < 300, "Stale supervisor heartbeat")
            time.sleep(30)
    manifest = get("completion.json")
    require(
        manifest.get("route") == ROUTE
        and manifest["run"] == run
        and manifest["pod"] == permit["pod"]
        and manifest["evaluation"] == "test_" + permit["id"]
        and manifest["revision"] == permit["revision"],
        "Completion does not match the permit",
    )
    folder = destination / run
    folder.mkdir(parents=True, exist_ok=True)
    require(not folder.is_symlink(), "Unsafe result directory")
    names = sorted(manifest["files"])
    for name in names:
        require(
            re.fullmatch(r"[a-zA-Z0-9_.-]+(/[a-zA-Z0-9_.-]+)*", name)
            and not {"..", "."}.intersection(name.split("/"))
            and (folder / name).resolve() == folder.resolve() / name,
            "Unsafe export member",
        )
    command = [
        "rsync",
        "-rt",
        "--ignore-existing",
        "--files-from=-",
        host + ":" + remote,
        str(folder) + "/",
    ]
    subprocess.run(command, input="\n".join(names) + "\n", text=True, check=True)
    receipt = folder / "completion.json"
    if receipt.exists():
        require(load(receipt) == manifest, "Destination already contains another manifest")
    else:
        atomic(receipt, manifest)
    return signal_ready(folder, inbox)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    commands.add_parser("provider").add_argument("pod")
    authorize = commands.add_parser("permit")
    authorize.add_argument("pod")
    authorize.add_argument("mode", choices=["train", "resume", "finish"])
    authorize.add_argument("run")
    authorize.add_argument("--approve-usd", type=float, required=True)
    authorize.add_argument("--out", type=Path, required=True)
    for name in ("verify", "handoff"):
        sub = commands.add_parser(name)
        sub.add_argument("folder", type=Path)
        if name == "handoff":
            sub.add_argument("--inbox", type=Path, required=True)
    commands.add_parser("confirm").add_argument("signal", type=Path)
    pull = commands.add_parser("collect")
    pull.add_argument("host")
    pull.add_argument("permit", type=Path)
    pull.add_argument("destination", type=Path)
    pull.add_argument("--inbox", type=Path, required=True)
    pull.add_argument("--wait", action="store_true")
    a = p.parse_args()
    if a.action == "provider":
        result = pod_status(a.pod)
    elif a.action == "permit":
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        result = issue(pod_status(a.pod), a.run, a.mode, revision, a.approve_usd)
        atomic(a.out, result)
    elif a.action == "verify":
        manifest = load(a.folder / "completion.json")
        verify_files(a.folder, manifest)
        result = dict(verified=True, run=manifest["run"], files=len(manifest["files"]))
    elif a.action == "handoff":
        result = signal_ready(a.folder, a.inbox)
    elif a.action == "collect":
        result = collect(a.host, load(a.permit), a.destination, a.inbox, wait=a.wait)
    else:
        result = confirm(load(a.signal))
    print(json.dumps(result, indent=2, allow_nan=False))
    if result.get("shutdown_verified") is False:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
