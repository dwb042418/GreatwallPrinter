import json
import math
import unittest
from evaluation import metrics


class TestMetrics(unittest.TestCase):
    def test_auprc_perfect(self):
        y = [0, 0, 1, 1]
        s = [0.1, 0.2, 0.8, 0.9]
        self.assertAlmostEqual(1.0, metrics.auprc(y, s))

    def test_auprc_no_positive(self):
        self.assertIsNone(metrics.auprc([0, 0], [0.1, 0.2]))

    def test_wilson_11_of_11(self):
        lo = metrics.wilson_lower(11, 11)
        self.assertAlmostEqual(0.741, lo, delta=0.01)

    def test_tpr_at_fp_budget(self):
        y = [0] * 50 + [1] * 5
        s = [0.01 * i for i in range(50)] + [1.0] * 5
        r = metrics.tpr_at_fpr(y, s, 1.0, 1.0)
        self.assertEqual(1.0, r["tpr"])
        self.assertLessEqual(r["fp"], 1)

    def test_relaxing_fp_budget_never_lowers_tpr(self):
        # Regression: an unbounded budget used to return +inf, forcing TPR=0.
        y = [0] * 5 + [1] * 5
        s = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        tight = metrics.tpr_at_fpr(y, s, 1.0, 1.0)
        loose = metrics.tpr_at_fpr(y, s, 10.0, 1.0)
        self.assertGreaterEqual(loose["tpr"], tight["tpr"])
        self.assertEqual(1.0, loose["tpr"])
        self.assertLessEqual(loose["fp"], 10)
        for r in (tight, loose):
            self.assertTrue(math.isfinite(r["tau"]))

    def test_threshold_always_finite_or_none(self):
        y = [0, 0, 0, 1, 1]
        s = [0.1, 0.2, 0.3, 0.9, 1.0]
        for budget in (0.0, 1.0, 10.0, 100.0):
            tau = metrics.threshold_for_fp_budget(y, s, budget, 1.0)
            self.assertTrue(tau is None or math.isfinite(tau))
        no_benign = metrics.tpr_at_fpr([1, 1], [0.5, 0.9], 1.0, 1.0)
        self.assertIsNone(no_benign["tau"])
        self.assertIsNone(no_benign["tpr"])
        json.dumps(metrics.json_safe(no_benign), allow_nan=False)

    def test_json_safe_demotes_non_finite_values(self):
        out = metrics.json_safe({"tau": float("inf"),
                                "nested": [float("nan"), -float("inf"), 1.0]})
        json.dumps(out, allow_nan=False)
        self.assertIsNone(out["tau"])
        self.assertIsNone(out["nested"][0])
        self.assertIsNone(out["nested"][1])
        self.assertEqual(1.0, out["nested"][2])

    def test_kaplan_meier(self):
        km = metrics.kaplan_meier([1.0, 2.0, 3.0], [True, True, False])
        self.assertIsNotNone(km["median"])
        self.assertEqual(3, len(km["curve"]))

    def test_mcnemar(self):
        r = metrics.mcnemar([1, 0, 1, 0], [0, 1, 1, 0], [1, 1, 1, 1])
        self.assertIn("p", r)

    def test_claim_guard(self):
        self.assertFalse(metrics.guard_claims("we reach 100% accuracy")["ok"])
        self.assertTrue(metrics.guard_claims("TPR at 1 FP/h under our threat model")["ok"])

    def test_auprc_tie_invariance_and_constant_score(self):
        # All-zero constant predictor must equal positive prevalence regardless of order
        y1 = [0] * 70 + [1] * 30
        y2 = [1] * 30 + [0] * 70
        s = [0.0] * 100
        self.assertAlmostEqual(0.30, metrics.auprc(y1, s), places=9)
        self.assertAlmostEqual(0.30, metrics.auprc(y2, s), places=9)
        self.assertAlmostEqual(0.50, metrics.auroc(y1, s), places=9)
        self.assertAlmostEqual(0.50, metrics.auroc(y2, s), places=9)

    def test_fp_budget_strict_under_zero_ties(self):
        # Regression: 500 tied 0.0 benign scores used to return tau=0.0 -> FP=500, TPR=1.0
        y = [0] * 500 + [1] * 100
        s = [0.0] * 500 + [0.0] * 80 + [1.5] * 20
        r1 = metrics.tpr_at_fpr(y, s, 1.0, 1.0)
        r10 = metrics.tpr_at_fpr(y, s, 10.0, 1.0)
        self.assertLessEqual(r1["fp"], 1)
        self.assertLessEqual(r10["fp"], 10)
        self.assertAlmostEqual(0.20, r1["tpr"], places=9)
        self.assertGreaterEqual(r10["tpr"], r1["tpr"])

        # Constant all-zero detector must yield TPR=0, FP=0 under any binding budget
        r_zero = metrics.tpr_at_fpr([0] * 50 + [1] * 50, [0.0] * 100, 1.0, 1.0)
        self.assertEqual(0, r_zero["fp"])
        self.assertEqual(0.0, r_zero["tpr"])


if __name__ == "__main__":
    unittest.main()
