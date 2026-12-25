"""IsolationForest (L3) availability contract.

These tests deliberately skip on a bare stdlib Python: the core pipeline must
still work there, with L3 reported as `not_available`. Under the `eva` conda
environment they must actually execute and produce finite scores.
"""
import math
import unittest

from evaluation import baselines


def _libs():
    try:
        import numpy  # noqa: F401
        import sklearn  # noqa: F401
        return True
    except Exception:
        return False


class TestL3Availability(unittest.TestCase):
    @unittest.skipUnless(_libs(), "scikit-learn/numpy not installed")
    def test_reason_reports_calibration_window_count(self):
        reason = baselines.l3_unavailability_reason([{}] * 3)
        self.assertIn("3 benign calibration windows", reason)
        self.assertIn(str(baselines.L3_MIN_CAL_WINDOWS), reason)

    @unittest.skipUnless(_libs(), "scikit-learn/numpy not installed")
    def test_l3_runs_with_enough_calibration_windows(self):
        cal = [{k: float((i + j) % 9) for j, k in enumerate(baselines.FUSION_FEATURES)}
               for i in range(20)]
        test = cal[:5]
        scores = baselines.isolation_forest_scores(cal, test)
        self.assertIsNotNone(scores)
        self.assertEqual(len(test), len(scores))
        self.assertTrue(all(math.isfinite(v) for v in scores))
        out, reason = baselines.score_dataset(test + test, cal,
                                              baselines.fit_calibration(cal),
                                              "L3_isolation_forest")
        self.assertIsNone(reason)
        self.assertEqual(len(test) * 2, len(out))

    def test_l3_is_reported_not_available_on_too_few_windows(self):
        cal = [{"cpu_pct": 1.0} for _ in range(3)]
        scores = baselines.isolation_forest_scores(cal, cal)
        self.assertIsNone(scores)
        out, reason = baselines.score_dataset(
            cal, cal, baselines.fit_calibration(cal), "L3_isolation_forest")
        self.assertEqual([], out)
        self.assertIn("not_available:", reason)
        # The reason must be actionable, not a vague "missing or too few".
        self.assertNotIn("missing or too few", reason)


if __name__ == "__main__":
    unittest.main()
