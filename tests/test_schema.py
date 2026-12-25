import unittest
from labels.label_check import validate_segment
from tests.synthetic import segment


class TestSegmentSchema(unittest.TestCase):
    def test_valid_benign(self):
        self.assertEqual([], validate_segment(segment("D1_20261110_B01_r001", "D1", 1.0, 2.0)))

    def test_valid_attack(self):
        rec = segment("D1_20261110_A08_r001", "D1", 1.0, 2.0,
                      "cpu_saturation", "S7", "local_binary")
        self.assertEqual([], validate_segment(rec))

    def test_attack_requires_surface(self):
        rec = segment("D1_20261110_A08_r001", "D1", 1.0, 2.0,
                      "cpu_saturation", "S7", "local_binary")
        del rec["attack_surface"]
        self.assertTrue(any("attack_surface" in e for e in validate_segment(rec)))

    def test_benign_requires_load(self):
        rec = segment("D1_20261110_B01_r001", "D1", 1.0, 2.0)
        del rec["benign_load"]
        self.assertTrue(any("benign_load" in e for e in validate_segment(rec)))

    def test_unknown_field_rejected(self):
        rec = segment("D1_20261110_B01_r001", "D1", 1.0, 2.0)
        rec["s_print_gate"] = 1
        self.assertTrue(any("unknown field" in e for e in validate_segment(rec)))

    def test_bad_enum_and_interval(self):
        rec = segment("D1_20261110_B01_r001", "D1", 2.0, 1.0)
        rec["threat_class"] = ["mirai"]
        errs = validate_segment(rec)
        self.assertTrue(any("enum" in e for e in errs))
        self.assertTrue(any("t_end" in e for e in errs))

    def test_bad_run_id_pattern(self):
        rec = segment("bad-id", "D1", 1.0, 2.0)
        self.assertTrue(any("pattern" in e for e in validate_segment(rec)))


if __name__ == "__main__":
    unittest.main()
