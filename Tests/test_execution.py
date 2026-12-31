"""Bounded deployment fixtures. No provider writes, real Pod, CUDA or optimizer runs."""

import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch, Mock


from Scripts import final_control as control
from Scripts.v7_checkpoint_inventory import volume_inventory
from Src import final_handoff as handoff
from Src import final_supervisor as ops
from Src.final import load_final
from Src.final_training import load_state, save_latest, FORMAT
from Src.final_evaluation import WEIGHTS
from Src.v7_data import INDEX_HASH, load_config

POD = "pod_fixture"
REV = "a" * 40
ID = "b" * 32
RUN = "formal_fixture"
TOKEN = "c" * 32


def permission(mode="train"):
    return handoff.issue(
        dict(id=POD, cost=2.0, status="RUNNING", locked=False, stop_at=time.time() + 1800),
        RUN,
        mode,
        REV,
        1.0,
    )


class Deployment(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / RUN

    def test_frozen_independent_routes(self):
        self.assertEqual(
            handoff.digest(Path("Configs/cinebrain_v7.json")),
            "f45ba33e5f13d93794629eaf4b223a9b7901bcdcc2864326b4e8ee7179e5a232",
        )
        self.assertEqual(
            handoff.digest(handoff.FROZEN),
            "6bb9ef8864d32d05c8522b16e35a91fba3a2b24dbd37fac5d3616387d5d5a7ab",
        )
        self.assertNotEqual(load_config()["output_root"], load_final()["output_root"])
        self.assertNotIn("epochs", load_config()["training"])

    def test_launch_without_authorization_and_no_v7_fallback(self):
        for mode in ("train", "resume", "finish", "v7", "unknown"):
            r = subprocess.run(["bash", "Scripts/runpod_final.sh", mode, RUN], capture_output=True)
            self.assertEqual(r.returncode, 2)
        r = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "Scripts.train_final",
                "--run",
                RUN,
                "--execute",
                "--verify-archives",
            ],
            capture_output=True,
        )
        self.assertEqual(r.returncode, 2)
        self.assertFalse((Path(load_final()["output_root"]) / RUN).exists())

    def test_bounded_permit(self):
        p = permission()

        def verify(q):
            return handoff.check_permit(q, RUN, "train", POD, REV, time.time())

        self.assertEqual(verify(p), p["stop_at"] - 60)
        for override in (
            dict(mode="resume"),
            dict(approved_usd=0.1),
            dict(usd_hour=0),
            dict(approved_usd=float("nan")),
            dict(stop_at=None),
            dict(issued=float("inf")),
            dict(run="elsewhere"),
            dict(pod="another"),
            dict(revision="old"),
            dict(stop_at=time.time() + 2),
            dict(route="v7"),
            dict(secret="fake"),
        ):
            with self.assertRaises(ValueError):
                verify(dict(p, **override))
        for status in ("EXITED", "TERMINATED", "STARTING"):
            with self.assertRaises(ValueError):
                handoff.issue(dict(status=status), RUN, "train", REV, 1)

    @patch.dict(os.environ, {"RUNPOD_API_KEY": "fixture-only", "RUNPOD_POD_ID": ""})
    @patch("Scripts.final_control.http.client.HTTPSConnection")
    def test_provider_only_get_no_leaks(self, https):
        c = https.return_value
        for state in ("RUNNING", "EXITED", "ERROR", "TERMINATED"):
            body = io.BytesIO(
                json.dumps(
                    dict(
                        id=POD,
                        status=state,
                        locked=False,
                        cost=0.77,
                        stopAt="2031-01-01T10:00:00Z",
                        env={"foo": "private"},
                    )
                ).encode()
            )
            body.status = 200
            c.getresponse.return_value = body
            result = control.confirm(dict(event="READY_TO_STOP", pod=POD))
            self.assertEqual(result["shutdown_verified"], state == "EXITED")
            self.assertNotIn("private", json.dumps(result))
            self.assertEqual(c.request.call_args.args, ("GET", "/v2/pods/" + POD))
        c.getresponse.return_value.status = 401
        with self.assertRaisesRegex(RuntimeError, "No shutdown confirmed"):
            control.pod_status(POD)
        self.assertTrue(all(call.args[0] == "GET" for call in c.request.call_args_list))

    def test_dependency_and_gpu_failures(self):
        with patch.object(ops.importlib, "import_module", side_effect=ImportError):
            _, issues = ops.dependencies()
            self.assertTrue(any("soundfile" in e for e in issues))
        with patch.object(
            ops.subprocess, "run", return_value=Mock(stdout="0, Test, 77, 1000, 32000\n")
        ):
            self.assertEqual(ops.gpu()[0]["utilization_pct"], 77)

    def test_checkpoint_byte_damage_fails_before_deserialization(self):
        c = load_final()
        meta = dict(
            format=FORMAT,
            run_id=ID,
            config_sha256=handoff.digest(handoff.FROZEN),
            index_hash=INDEX_HASH,
            initialization="fresh",
        )
        handoff.atomic(self.root / "run.json", meta)
        handoff.atomic(self.root / "config.json", c)
        state = dict(
            meta,
            epoch=1,
            step=675,
            steps_per_epoch=675,
            config=c,
            history=[dict(epoch=1, step=675)],
        )
        save_latest(self.root, state)
        self.assertEqual(load_state(self.root, c)["step"], 675)
        with (self.root / "latest.pt").open("ab") as f:
            f.write(b"x")
        with patch("torch.load", side_effect=AssertionError("unsafe read")):
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_state(self.root, c)

    def test_throughput_cost_and_warning_only(self):
        stats = ops.estimate(25, 125, 50, 3.6)
        self.assertEqual(stats["phase_eta_seconds"], 200)
        self.assertAlmostEqual(stats["phase_remaining_usd"], 0.2)
        p = permission()
        notify = ops.Progress(self.root, p)
        notify("training", 1, 270000, eeg_grad_norm=0)
        notify("training", 27000, 270000, corrupted_rms_ratio=0.002)
        notify("evaluation", 4, 5400, silent_clips=1)
        notify("evaluation", 8, 5400, generated_rms_ratio=0.5)
        self.assertEqual(handoff.load(self.root / "progress.json")["completed"], 8)
        self.assertEqual(len(next(self.root.glob("alerts-*")).read_text().splitlines()), 3)

    def test_failure_classification_and_deadline(self):
        for code, msg, reason in [
            (1, "CUDA out of memory", "OOM"),
            (-9, "", "WORKER_CRASH"),
            (1, "Nonfinite velocity loss", "NONFINITE"),
            (-signal.SIGALRM, "", "BUDGET_WINDOW_ENDED"),
        ]:
            self.assertEqual(ops.failure(code, msg), reason)
        with self.assertRaises(TimeoutError):
            ops.monitor(Mock(), self.root, permission(), time.time() - 1)

    @patch.dict(os.environ, {"RUNPOD_POD_ID": POD})
    def test_worker_crash_and_consumed_permit(self):
        inspect = dict(ready=True, device="cuda", persistent_workspace=True, revision=REV)
        p = permission()
        with (
            patch.object(ops.multiprocessing, "get_context") as context,
            patch.object(ops, "gpu", return_value=[]),
        ):
            proc = context.return_value.Process.return_value
            proc.exitcode = -9
            proc.is_alive.return_value = False
            with self.assertRaisesRegex(RuntimeError, "WORKER_CRASH"):
                ops.supervise(self.folder, p, "train", inspect)
            self.assertEqual(handoff.load(self.folder / "status.json")["state"], "WORKER_CRASH")
            self.assertFalse((self.folder / "completion.json").exists())
            with self.assertRaises(FileExistsError):
                ops.supervise(self.folder, p, "train", inspect)
            self.assertEqual(proc.start.call_count, 1)

    def test_inventory_no_follow_no_cleanup(self):
        p = self.root / "latest.pt"
        p.write_bytes(b"anchor")
        (self.root / "epoch_0020.pt").write_bytes(b"anchor")
        (self.root / "alias").symlink_to(p)
        (self.root / "snippet.pyc").write_bytes(b"regenerate")
        before = set(self.root.iterdir())
        result = volume_inventory(self.root, hash_duplicates=True)
        self.assertEqual(before, set(self.root.iterdir()))
        self.assertEqual(result["deleted_files"], 0)
        self.assertEqual(len(result["files"]), 3)
        self.assertEqual(sum("identical_to" in x for x in result["files"]), 1)
        self.assertGreater(result["capacity_bytes"], 0)
        self.assertTrue(all("dependencies" in x for x in result["files"]))

    def test_invalid_transfer_no_ready(self):
        p = permission()
        with patch.object(control.subprocess, "check_output", return_value=b'{"run":"wrong"}'):
            with self.assertRaises(ValueError):
                control.collect("pod", p, self.root, self.root / "inbox")
        self.assertFalse((self.root / "inbox").exists())


def fixture_report(folder, out, config, device, *, progress):
    out.mkdir(parents=True)
    audio = out / "generated.f32"
    audio.write_bytes(b"fixture")
    for name in ("metadata", "psd"):
        handoff.atomic(out / f"{name}.json", {"fixture": True})
    handoff.atomic(out / "config.json", config)
    report = dict(
        kind="v8-formal-evaluation",
        subjects=[6],
        index_sha256=INDEX_HASH,
        records=[dict(index=i, subject=6) for i in range(5400)],
        samples=dict(sha256=handoff.digest(audio)),
        backends=dict(weights=WEIGHTS),
        source=dict(
            run_id=ID,
            sha256=handoff.digest(folder / "latest.pt"),
            initialization="fresh",
            step=270000,
            epoch=400,
            branch="model_ema1",
        ),
        protocol=config["evaluation"],
        config_sha256=handoff.digest(handoff.FROZEN),
        metrics=dict(fad=1, lsd=1, sc=1, sig=1, bak=1, ovrl=1),
    )
    handoff.atomic(out / "report.json", report)
    progress("evaluation", 5400, 5400, generated_rms_ratio=0.0)


class Handoff(unittest.TestCase):
    @patch.dict(os.environ, {"RUNPOD_POD_ID": ""})
    @patch.object(handoff, "SAMPLES_BYTES", 7)
    def test_simulated_completion_failure_recovery_and_idempotent_signal(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            run = root / RUN
            run.mkdir()
            c = load_final()
            permit = permission()
            key = permit["id"]
            ev = "test_" + key
            handoff.atomic(run / f"permit-{key}.json", permit)
            handoff.atomic(run / f"preflight-{key}.json", dict(ready=True))
            handoff.atomic(run / f"telemetry-{key}.jsonl", dict(phase="test"))
            (run / f"console-{key}.log").write_text("fixture")
            handoff.atomic(run / "run.json", dict(run_id=ID))
            handoff.atomic(run / "config.json", c)
            raw = run / "latest.pt"
            raw.write_bytes(b"test fixture only")
            checkpoint = handoff.digest(raw)
            handoff.atomic(run / f"snapshot-{checkpoint}.json", dict(sha256=checkpoint))
            history = [
                dict(epoch=i, step=i * 675, session=TOKEN, train_l1=1, validation_ema1_l1=1)
                for i in range(1, 401)
            ]
            handoff.atomic(run / f"session-{TOKEN}.json", dict(start_epoch=0))
            with (run / f"epochs-{TOKEN}.jsonl").open("x") as f:
                for row in history:
                    print(json.dumps(row), file=f)
            # Simulated records only. Exercise all 270,000 sequence checks without ML updates.
            with (run / f"updates-{TOKEN}.jsonl").open("x") as f:
                for step in range(1, 270001):
                    f.write(
                        '{"step":%d,"epoch":%d,"loss":1,"lr":1,"grad_norm":1,"eeg_grad_norm":1,"decoder_grad_norm":1}\n'
                        % (step, (step - 1) // 675 + 1)
                    )
            with (
                patch("Src.final.FinalDataset"),
                patch("Src.final_training.train") as train,
                patch("Src.final_training.load_state", return_value=dict(history=history)),
                patch("Src.final_evaluation.evaluate", side_effect=fixture_report) as evaluate,
                patch("torch.cuda.empty_cache"),
            ):
                ops.pipeline(run, permit, "train", "cpu")
                self.assertEqual((train.call_count, evaluate.call_count), (1, 1))
                ops.pipeline(run, permission("finish"), "finish", "cpu")
                self.assertEqual((train.call_count, evaluate.call_count), (1, 2))
            decision = handoff.load(run / "evaluation" / ev / "acceptance.json")
            self.assertEqual(decision["status"], "BLOCKED")
            with patch.object(handoff, "verify_files", side_effect=OSError("disk failure")):
                with self.assertRaises(OSError):
                    handoff.publish(run, ev, permit, decision)
            self.assertFalse((run / "completion.json").exists())
            handoff.publish(run, ev, permit, decision)
            inbox = root / "inbox"

            def transfer(command, input, **kw):
                for name in input.splitlines():
                    dest = root / "download" / RUN / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(run / name, dest)

            with (
                patch.object(
                    control.subprocess,
                    "check_output",
                    return_value=(run / "completion.json").read_bytes(),
                ),
                patch.object(control.subprocess, "run", side_effect=transfer),
            ):
                first = control.collect("local-fixture", permit, root / "download", inbox)
            copy = root / "download" / RUN
            self.assertEqual(first, handoff.signal_ready(copy, inbox))
            self.assertEqual(len(list(inbox.iterdir())), 1)
            self.assertEqual(first["acceptance"], "BLOCKED")
            (copy / "latest.pt").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                handoff.signal_ready(copy, root / "other")
            self.assertFalse((root / "other").exists())
