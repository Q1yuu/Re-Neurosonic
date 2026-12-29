import json
from pathlib import Path
import unittest

from Src.v6_evaluation import compare, summarize_runs


class NumericalChecks(unittest.TestCase):
    def test_symmetric_limits_include_both_boundaries(self):
        for value, expected in [(37.107, True), (41.013, True), (37.1069, False),
                                (41.0131, False), (0., False)]:
            row = compare({"fad": value})["fad"]
            self.assertEqual(row["within_5pct_numeric_only"], expected)
        self.assertIsNone(compare({})["sig"]["within_5pct_numeric_only"])

    def test_historical_directional_flags_do_not_become_acceptance(self):
        root = Path(__file__).resolve().parents[1] / "Results/independent_reproduction"
        for version in ("v4", "v5"):
            old = json.loads((root / f"{version}_summary.json").read_text())
            result = compare(old["metrics"])
            self.assertEqual(len(result), 6)
            for k, row in result.items():
                self.assertEqual(row["target"], old["comparison"][k]["paper"])
                self.assertFalse(row["within_5pct_numeric_only"])
        self.assertTrue(old["comparison"]["sig"]["meets_directional_5pct_limit"])

    def test_one_run_has_no_repeat_sd_or_acceptance(self):
        r = dict(fad=39.06, lsd=14.24, sc=.64, sig=1.95, bak=1.64, ovrl=1.44)
        report = summarize_runs([r])
        self.assertEqual(report["protocol_status"], "BLOCKED")
        self.assertIsNone(report["accepted"])
        self.assertTrue(all(row["std"] is None for row in report["quality"].values()))

    def test_multiple_run_sd_and_clip_sd_are_distinct(self):
        r = dict(fad=1., lsd=1., sc=1., sig=1., bak=1., ovrl=1.)
        report = summarize_runs([r, dict(r, fad=3.)])
        self.assertEqual(report["quality"]["fad"]["mean"], 2.)
        self.assertAlmostEqual(report["quality"]["fad"]["std"], 2**.5)
        self.assertEqual(report["quality"]["sig"]["std"], 0.)

    def test_invalid_estimates_are_not_accepted(self):
        with self.assertRaises(ValueError):
            compare({"fad": float("nan")})
