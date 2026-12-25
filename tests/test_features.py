import math
import unittest
from evaluation.features import (js_divergence, permutation_entropy,
                                 to_rates, online_baseline)


class TestFeatures(unittest.TestCase):
    def test_js_bounded_and_symmetric(self):
        a = [1.0, 1.1, 0.9, 1.0, 1.2]
        b = [9.0, 9.1, 8.8, 9.2, 9.0]
        d1, d2 = js_divergence(a, b), js_divergence(b, a)
        self.assertAlmostEqual(d1, d2, places=9)
        self.assertGreaterEqual(d1, 0.0)
        self.assertLessEqual(d1, 1.0)
        self.assertLess(js_divergence(a, a), 0.2)

    def test_js_empty(self):
        self.assertIsNone(js_divergence([], [1, 2]))

    def test_permutation_entropy(self):
        self.assertEqual(0.0, permutation_entropy([5, 5, 5, 5, 5, 5]))
        h = permutation_entropy([1, 4, 2, 8, 3, 7, 5, 9, 6, 0])
        self.assertIsNotNone(h)
        self.assertGreater(h, 0.0)
        self.assertLessEqual(h, 1.0)

    def test_rates_are_per_second(self):
        rows = [
            {"local_recv_epoch_ns": "1000000000", "net_tx_bytes": "1000", "cpu_pct": "10"},
            {"local_recv_epoch_ns": "1500000000", "net_tx_bytes": "1500", "cpu_pct": "20"},
        ]
        out = to_rates(rows)
        self.assertEqual(2, len(out))
        self.assertEqual(1000.0, out[1]["net_tx_bytes_rate"])  # 500 bytes / 0.5 s

    def test_counter_reset_is_not_a_negative_rate(self):
        rows = [
            {"local_recv_epoch_ns": "1000000000", "net_tx_bytes": "1000"},
            {"local_recv_epoch_ns": "1500000000", "net_tx_bytes": "10"},
        ]
        out = to_rates(rows)
        self.assertIsNone(out[1]["net_tx_bytes_rate"])

    def test_online_baseline(self):
        b = online_baseline([1, 2, 3, 100], window=2)
        self.assertEqual(4, len(b))
        self.assertLess(b[-1], 100)


if __name__ == "__main__":
    unittest.main()
