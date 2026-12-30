"""Pilot safety, archived overfit_02 evidence and reduced CPU integration."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from Scripts.run_v7 import approved_overfit, main
from Scripts.v7_checkpoint_inventory import inventory
from Src.v7_data import load_config
from Src.v7_evaluation import compare_generation, summarize_generation
from Src.v7_pilot import CHECKPOINT_BUDGET, LOG_BUDGET, raw_rankings, storage_plan
from Src.v7_training import load_experiment, promotion, run_candidate
from Tests.test_v7 import Fixture, small


OVERFIT_02 = Path(__file__).resolve().parents[1] / "Results/cinebrain_v7/overfit_02"


class RecordedOverfitTests(unittest.TestCase):
    def test_genuine_report_matches_saved_plan_and_pinned_inputs(self):
        fresh = OVERFIT_02 / "fresh"
        config = load_config()
        config["overfit"] = {"pairs": 4, "updates": 200, "eval_every": 100}
        gate = approved_overfit(fresh / "report.json", config)
        hashes = {
            name: digest
            for digest, name in (
                row.split() for row in (OVERFIT_02 / "SHA256SUMS").read_text().splitlines()
            )
        }
        self.assertEqual(gate["report_sha256"], hashes["report.json"])
        self.assertEqual(gate["config_sha256"], hashes["config.json"])
        self.assertEqual(gate["evaluation_steps"], [0, 100, 200])
        self.assertTrue(gate["verified"] and gate["separation"])
        self.assertEqual(
            [(round(r["matched_sc"], 6), round(r["shuffled_sc"], 6)) for r in gate["final_checks"]],
            [(0.916329, 0.950331), (0.950336, 1.021501)],
        )

    def test_recompute_recorded_means_and_both_rms_aggregations(self):
        report = json.loads((OVERFIT_02 / "fresh/report.json").read_text())
        ids = report["evaluation_ids"]
        self.assertEqual(report["shuffled_ids"], ids[-1:] + ids[:-1])
        for row in report["history"]:
            for condition in ("matched", "shuffled"):
                original = row[condition]
                stats = summarize_generation(original["per_clip"])["mean"]
                for key, expected in original["mean"].items():
                    self.assertAlmostEqual(stats[key], expected, places=12)
                if row["step"] == 200 and condition == "matched":
                    self.assertAlmostEqual(stats["rms_recovery"], 0.756751880228664)
                    self.assertAlmostEqual(stats["rms_ratio"], 0.7475508075938453)

    def test_silent_targets_have_no_defined_ratio(self):
        values = summarize_generation(dict(rms=[1.0, 0.0], target_rms=[0.0, 0.0]))
        self.assertEqual(values["per_clip"]["rms_ratio"], [None, None])
        self.assertIsNone(values["mean"]["rms_ratio"])
        self.assertIsNone(values["mean"]["rms_recovery"])


def point(step, error, shuffled=5.0):
    def scores(value):
        return dict(mean=dict(lsd=value, sc=value, mae=value))

    return dict(step=step, matched=scores(error), shuffled=scores(shuffled))


class ApprovalTests(unittest.TestCase):
    """Synthetic approval and rejection cases independent of the archived run."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.cfg = load_config()
        self.cfg["overfit"].update(updates=200, eval_every=100)
        self.report = self.folder / "report.json"
        self.record = dict(
            stage="overfit",
            fresh=True,
            updates=200,
            seed=42,
            weights="model",
            separation=True,
            evaluation_ids=[[1, i, i] for i in range(4)],
            history=[point(0, 4), point(100, 2), point(200, 3)],
        )
        (self.folder / "config.json").write_text(json.dumps(self.cfg))
        self.report.write_text(json.dumps(self.record))

    def preflight(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(
                [
                    "train",
                    "--name",
                    "cpu_test",
                    "--overfit-report",
                    str(self.report),
                    "--checkpoint-root",
                    str(self.folder / "scratch"),
                ],
                stage="pilot",
            )
        return json.loads(output.getvalue())

    def test_saved_200_schedule_with_original_template(self):
        result = self.preflight()
        self.assertTrue(result["overfit"]["verified"])
        self.assertEqual(result["overfit"]["evaluation_steps"], [0, 100, 200])
        self.assertEqual(result["candidates"], ["cli", "unit", "uniform"])
        self.assertEqual(result["subjects"], [1, 2, 3, 4, 5])
        self.assertEqual(result["plan"]["updates"], 675)
        self.assertEqual(result["plan"]["eval_every"], 225)
        self.assertEqual(result["plan"]["validation_pairs"], 32)
        self.assertEqual(result["promotion_weights"], "model_ema1")
        self.assertFalse(result["execute"])
        self.assertFalse((self.folder / "scratch").exists())
        if result["validation_ids"] is not None:
            self.assertEqual(len(result["validation_ids"]), 32)
            self.assertEqual({r[0] for r in result["validation_ids"]}, {5})

    def test_no_schedule_or_config_bypass(self):
        with self.assertRaises(ValueError):
            approved_overfit(self.report, load_config())
        self.cfg["training"]["learning_rate"] *= 2
        (self.folder / "config.json").write_text(json.dumps(self.cfg))
        with self.assertRaises(ValueError):
            self.preflight()

    def test_reject_bad_gate_even_when_record_says_pass(self):
        for change in (
            {"updates": 40},
            {"seed": 7},
            {"weights": "model_ema1"},
            {"fresh": False},
            {"history": [point(0, 4), point(100, 2), point(200, 4)]},
            {"history": [point(0, 4), point(100, 2, 1), point(200, 2)]},
            {"history": [point(0, 4), point(75, 1), point(200, 2)]},
            {"evaluation_ids": [[6, i, i] for i in range(4)]},
            {"separation": False},
        ):
            with self.subTest(change=change):
                self.report.write_text(json.dumps(dict(self.record, **change)))
                with self.assertRaises(ValueError):
                    approved_overfit(self.report, self.cfg)


class StorageTests(unittest.TestCase):
    def test_plan_reserves_all_candidates_and_never_aliases_persistent(self):
        def volume(dev, size):
            return dict(device=dev, free_bytes=size, writable=True)

        needed = 3 * CHECKPOINT_BUDGET
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "persistent" / "pilot"
            scratch = Path(tmp) / "temp"
            for dev, available, count in [(1, needed, 0), (2, needed - 1, 0), (2, needed, 3)]:
                with patch(
                    "Src.v7_pilot._volume",
                    side_effect=[volume(1, LOG_BUDGET), volume(dev, available)],
                ):
                    plan = storage_plan(folder, scratch, ["cli", "unit", "uniform"])
                    self.assertEqual(plan["checkpoint_count"], count)
                    self.assertEqual(plan["temporary"]["required_bytes"], needed)
                    self.assertTrue(plan["persistent_ready"])
            self.assertFalse(scratch.exists())
            (scratch / folder.name).mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                storage_plan(folder, scratch, ["cli", "unit", "uniform"])

    def test_inventory_does_not_delete_or_load_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "outputs" / "cinebrain_v7" / "overfit_02" / "fresh"
            folder.mkdir(parents=True)
            for name in [
                "step_0050.pt",
                "step_0100.pt",
                "step_0150.pt",
                "step_0200.pt",
                "best.pt",
                "prediction.pt",
                "epoch_0003.pt",
                "epoch_0004.pt",
            ]:
                (folder / name).write_bytes(b"same bytes")
            (folder / "report.json").write_text(json.dumps({"history": [{"step": 50}]}))
            (folder / "selection.json").write_text(
                json.dumps({"checkpoint": str(folder / "epoch_0003.pt")})
            )
            log = folder / "evaluations.jsonl"
            log.write_text('{}\n{"weights": "epoch_0004.pt"}\n')
            before = {p: p.read_bytes() for p in folder.iterdir()}
            manifest = inventory(root, True)
            self.assertEqual(before, {p: p.read_bytes() for p in folder.iterdir()})
            self.assertEqual(manifest["duplicate_logical_bytes"], 10)
            self.assertEqual(
                [Path(r["path"]).name for r in manifest["files"] if r["status"] != "KEEP"],
                ["step_0150.pt"],
            )
            log.write_text('{"incomplete":')
            manifest = inventory(root, True)
            self.assertTrue(manifest["warnings"])
            self.assertTrue(all(r["status"] == "KEEP" for r in manifest["files"]))


class DualEvaluationTests(unittest.TestCase):
    def test_raw_ranks_are_separate_from_ema_promotion(self):
        def run(name, value, raw):
            def history(score):
                return [
                    point(0, 5),
                    point(225, score),
                    point(450, score),
                    point(675, score),
                ]

            return dict(
                candidate=name,
                evaluation_ids=[[5, 0, 0]],
                updates=675,
                history=history(value),
                raw_history=history(raw),
            )

        runs = [run("cli", 1, 3), run("unit", 2, 1), run("uniform", 3, 2)]
        self.assertEqual(promotion(runs), "cli")
        ranked = raw_rankings(runs)
        self.assertTrue(ranked["diagnostic_only"])
        self.assertEqual([x["rank"] for x in ranked["matched_rankings"][0]["sc"]], [1, 1, 1])
        self.assertEqual(ranked["matched_rankings"][-1]["sc"][0]["candidate"], "unit")
        self.assertEqual(promotion(runs), "cli")

    def test_identical_inputs_dual_history_and_final_reload(self):
        c = load_config()
        c["model"] = vars(small())
        c["solver"]["nodes"] = 3
        c["training"].update(batch_size=2, micro_batch_size=1, ema_sampling=2)
        c["pilot"].update(updates=2, eval_every=1, validation_pairs=2)
        train, val = Fixture(1), Fixture(5)
        fixed = []

        def capture(net, flow, eeg, audio, noise, nodes, micro):
            fixed.append([t.clone() for t in (eeg, audio, noise)])
            return compare_generation(net, flow, eeg, audio, noise, nodes, micro)

        with tempfile.TemporaryDirectory() as tmp:
            folder, scratch = Path(tmp) / "persistent", Path(tmp) / "temporary"
            with patch("Src.v7_training.compare_generation", side_effect=capture):
                run = run_candidate(
                    c,
                    "pilot",
                    "cli",
                    train,
                    val,
                    folder,
                    torch.device("cpu"),
                    checkpoint_dir=scratch,
                )
            self.assertEqual(len(fixed), 6)
            for inputs in fixed[1:]:
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(fixed[0], inputs)))
            self.assertFalse(list(folder.glob("*.pt")))
            self.assertEqual(len(list(folder.glob("generation*.json"))), 6)
            self.assertEqual(len((folder / "updates.jsonl").read_text().splitlines()), 2)
            self.assertEqual([p.name for p in scratch.iterdir()], ["step_0002.pt"])
            path = scratch / "step_0002.pt"
            saved = torch.load(path, weights_only=True, map_location="cpu")
            self.assertEqual(set(saved), {"model", "model_ema2", "config", "format", "step"})
            self.assertEqual(run["weights"], "model_ema2")
            self.assertNotEqual(run["history"][-1]["matched"], run["raw_history"][-1]["matched"])
            for branch, key in [("model", "raw_history"), ("model_ema2", "history")]:
                self.assertEqual([p["step"] for p in run[key]], [0, 1, 2])
                net, flow, step = load_experiment(path, branch, c)
                self.assertEqual(step, 2)
                scores = compare_generation(net, flow, *fixed[0], 3, 1)
                for condition in ("matched", "shuffled"):
                    self.assertEqual(scores[condition], run[key][-1][condition])
                    mean = scores[condition]["mean"]
                    self.assertEqual(mean["rms_recovery"], mean["rms"] / mean["target_rms"])
                    fields = scores[condition]["per_clip"]
                    self.assertTrue({"lsd", "sc", "mae", "rms_ratio"} <= fields.keys())
                    self.assertEqual(
                        fields["rms_ratio"][0], fields["rms"][0] / fields["target_rms"][0]
                    )
            with self.assertRaises(ValueError):
                load_experiment(path, "model_ema1", c)
