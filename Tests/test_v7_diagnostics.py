"""Diagnostic plumbing tests. Only the optional archive case uses actual pilot records."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest

import torch

from Scripts.analyze_v7_pilot import analyze, read_records, trends, verify_inputs
from Scripts.diagnose_v7 import inspect_retained, replay_delta, write_comparison
from Src.v7_data import check_index, load_config, transform
from Src.v7_diagnostics import TIMES, check_transform, cohort_ids, compare, probe, verify_loss
from Src.v7_flow import Flow
from Src.v7_model import NeuroSonicV7
from Src.v7_training import load_experiment
from Tests.test_v7 import small


class RecordTests(unittest.TestCase):
    def test_unexpected_or_modified_archive_fails_closed(self):
        with tempfile.TemporaryDirectory() as t:
            archive = Path(t) / "records.tar.gz"
            for name in ("../unexpected", "cli/report.json"):
                with tarfile.open(archive, "w:gz") as f:
                    item = tarfile.TarInfo(name)
                    item.size = 2
                    f.addfile(item, io.BytesIO(b"{}"))
                with self.assertRaises(ValueError):
                    read_records(archive)

    def test_missing_or_nonfinite_update_rejected(self):
        for values in ([dict(step=1)], [dict(step=i + 1, loss=float("nan")) for i in range(675)]):
            with self.assertRaises(ValueError):
                trends(values, load_config()["training"])

    @unittest.skipUnless(os.environ.get("NEUROSONIC_PILOT_RECORDS"), "Supply Pilot 01 records")
    def test_pinned_archive_replay(self):
        records = read_records(Path(os.environ["NEUROSONIC_PILOT_RECORDS"]))
        configs, ids = verify_inputs(records)
        summary, rows = analyze(records, audio=False)
        self.assertEqual(len(rows), 768)
        self.assertEqual(sum(c["updates"]["count"] for c in summary["candidates"].values()), 2025)
        self.assertIsNone(summary["decision"]["pilot_candidate"])
        self.assertAlmostEqual(
            summary["candidates"]["uniform"]["model"]["steps"]["675"]["matched"]["rms_recovery"],
            0.1596852,
        )
        index = check_index(configs["cli"]["dataset"])
        for n in (4, 32):
            positions, groups = cohort_ids(index, ids, n)
            self.assertEqual(positions, list(range(n)))
            self.assertEqual({r[0] for r in groups["train"]}, {1, 2, 3, 4})
            self.assertEqual([r[2] for r in groups["train"]], [r[2] for r in ids[:n]])
            self.assertEqual(groups["validation"], ids[:n])
        with self.assertRaises(ValueError):
            cohort_ids(index, [[6, 1, 1]] + ids[1:], 4)
        records["unit/config.json"]["flow"]["noise_scale"] = 0.3
        with self.assertRaises(ValueError):
            verify_inputs(records)

    @unittest.skipUnless(os.environ.get("NEUROSONIC_PILOT_RECORDS"), "Supply Pilot 01 records")
    def test_replay_prefix_excludes_only_the_changed_shuffle(self):
        records = read_records(Path(os.environ["NEUROSONIC_PILOT_RECORDS"]))
        report = records["unit/report.json"]
        original = report["raw_history"][-1]
        subset = {
            k: dict(per_clip={m: vs[:4] for m, vs in original[k]["per_clip"].items()})
            for k in ("matched", "shuffled")
        }
        subset["shuffled"]["per_clip"]["sc"][0] += 1
        subset["matched"]["per_clip"]["sc"][0] += 1
        drift = replay_delta(subset, report, "model")
        self.assertEqual(drift["shuffled"]["count"], 3)
        self.assertEqual(drift["shuffled"]["max_abs"]["sc"], 0)
        self.assertEqual(drift["matched"]["count"], 4)
        self.assertAlmostEqual(drift["matched"]["max_abs"]["sc"], 1)
        self.assertEqual(replay_delta(original, report, "model")["shuffled"]["count"], 32)


class ProbeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.c = load_config()
        self.c["model"] = vars(small())
        self.net = NeuroSonicV7(small()).eval()
        # A nonzero toy prediction makes the invariance checks meaningful.
        with torch.no_grad():
            self.net.model.final_layer.linear.weight.normal_(std=0.02)
            for block in self.net.model.blocks:
                block.adaLN_modulation[-1].weight.normal_(std=0.03)
        self.flow = Flow(**self.c["flow"])
        self.batch = (torch.randn(2, 2, 16), torch.randn(2, 1024), torch.randn(2, 1024))

    def test_denominator_and_zero_prediction_reference(self):
        eeg, x, unit = self.batch
        for time in TIMES:
            t = x.new_full((2,), time)
            loss, d = self.flow.loss(self.net, eeg, x, times=t, noise=unit, details=True)
            errors, null = verify_loss(loss, d, x, unit, self.flow, t[:, None])
            self.assertAlmostEqual(loss.item(), errors.mean().item(), places=5)
            if time <= 0.98:
                torch.testing.assert_close(null, x.abs().mean(-1) / (1 - time))
            else:
                torch.testing.assert_close(d["velocity"], (d["prediction"] - d["state"]) / 0.02)
                self.assertFalse(torch.allclose(null, x.abs().mean(-1) / (1 - time)))
            with self.assertRaises(AssertionError):
                verify_loss(loss + 1, d, x, unit, self.flow, t[:, None])

    def test_generation_cannot_see_replaced_target(self):
        e, x, n = self.batch
        _, a = probe(self.net, self.flow, (e, x, n), None, False, False, 1, 3)
        _, b = probe(self.net, self.flow, (e, x + 1, n), None, False, False, 1, 3)
        _, c = probe(self.net, self.flow, (e, x, -n), None, False, False, 1, 3)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))
        self.assertGreater(a.abs().max().item(), 0)
        for t in (0.0, 0.5):
            _, a = probe(self.net, self.flow, (e, x, n), t, False, False, 1, 3)
            _, b = probe(self.net, self.flow, (e, x + 1, n), t, False, False, 1, 3)
            self.assertEqual(torch.equal(a, b), t == 0)

    def test_precisions_gradient_and_condition_deltas_no_update(self):
        before = {k: v.detach().clone() for k, v in self.net.named_parameters()}
        row = compare(self.net, self.flow, self.batch, 0.25, 1, ["fp32", "bf16"], 1, 3)
        self.assertEqual(row["scale"], 1)
        self.assertEqual(self.flow.noise_scale, 0.3)
        for p, conditions in row["precisions"].items():
            self.assertEqual(set(conditions), {"matched", "shuffled", "zero"})
            self.assertGreater(conditions["matched"]["gradient_l2"]["eeg_first_weight"], 0)
            self.assertGreater(conditions["matched"]["gradient_l2"]["decoder_weight"], 0)
            self.assertTrue(any(conditions["shuffled"]["rms_change_from_matched"]))
            self.assertEqual("vs_fp32" in conditions["matched"], p == "bf16")
        for k, v in self.net.named_parameters():
            self.assertTrue(torch.equal(v, before[k]))
            self.assertIsNone(v.grad)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with (out / "toy.jsonl").open("x") as f:
                for split in ("train", "validation"):
                    print(json.dumps(dict(model="toy", split=split, **row)), file=f)
            write_comparison(out, {"toy": 2})
            with (out / "comparison.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 12)
            self.assertEqual(float(rows[-1]["velocity_mae_minus_train"]), 0)

    def test_normalization_floor_and_gain_cap(self):
        d = self.c["dataset"]
        raw = (torch.ones(2, 16), torch.full((1024,), 0.001))
        actual = transform(*raw, d)
        stats = check_transform(raw, actual, d)
        self.assertEqual(stats["channels_at_floor"], 2)
        self.assertEqual(stats["gain"], 20)
        with self.assertRaises(AssertionError):
            check_transform(raw, (actual[0], raw[1]), d)

    def test_retained_snapshot_identity_and_branch_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step_0675.pt"
            raw = self.net.state_dict()
            ema = {k: t * 0.5 for k, t in raw.items()}
            torch.save(
                dict(format="v7-pilot-weights", step=675, config=self.c, model=raw, model_ema1=ema),
                path,
            )
            size = path.stat().st_size
            digest = inspect_retained(path, self.c, size)
            for branch, expected in (("model", raw), ("model_ema1", ema)):
                net, flow, step = load_experiment(path, branch, self.c)
                self.assertEqual(step, 675)
                compare(net, flow, self.batch, 0, 0.3, ["fp32"], 2, 3)
                for k, tensor in net.state_dict().items():
                    self.assertTrue(torch.equal(tensor, expected[k]))
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
            with self.assertRaises(ValueError):
                inspect_retained(path, self.c, size + 1)
            with self.assertRaises(ValueError):
                inspect_retained(path, load_config(), size)


if __name__ == "__main__":
    unittest.main()
