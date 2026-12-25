import errno
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import labels.label_check as lc
import tools.marks as marks_mod
from tools.marks import FileLock, update_mark


class TestLabelPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old = lc.RUNS_DIR
        lc.RUNS_DIR = self.root

    def tearDown(self):
        lc.RUNS_DIR = self.old
        self.tmp.cleanup()

    def _run_dir(self, rid):
        run = self.root / rid
        for sub in ["host", "network", "probe", "files", "ground_truth", "labels", "aligned"]:
            (run / sub).mkdir(parents=True, exist_ok=True)
        return run

    def test_marks_to_valid_segment(self):
        rid = "D1_20261110_E2_A08_r001"
        run = self._run_dir(rid)
        t0, t1 = 1788491690000000000, 1788491720000000000
        update_mark(run / "marks.txt", "start", "SC_A01", now_ns=t0)
        update_mark(run / "marks.txt", "stop", "SC_A01", now_ns=t1)
        stage = {"label": "SC_A01", "scenario": "SC-A01",
                 "catalog_id": "A08", "lifecycle_stage": "S7",
                 "launch_confirmed_ns": t0}
        (run / "ground_truth" / "stages.jsonl").write_text(
            json.dumps(stage, ensure_ascii=False) + "\n", encoding="utf-8")
        report = lc.convert_run(rid)
        self.assertEqual(1, report["n_segments"])
        records, errs = lc.validate_file(run / "labels" / "segment_labels.json")
        self.assertEqual([], errs)
        self.assertEqual("cpu_saturation", records[0]["behavior_class"])
        self.assertEqual("S7", records[0]["lifecycle_stage"])
        self.assertEqual("local_binary", records[0]["attack_surface"])
        self.assertIn("dos", records[0]["threat_class"])
        self.assertAlmostEqual(t0 / 1e9, records[0]["t_start"], places=3)

    def test_s2_launch_burst_is_inside_window(self):
        rid = "D1_20261110_E2_A02_r001"
        run = self._run_dir(rid)
        t0, t1 = 1788491690000000000, 1788491720000000000
        launch = t0 - 500000000  # 0.5 s earlier than the mark
        update_mark(run / "marks.txt", "start", "NEW_A02", now_ns=t0)
        update_mark(run / "marks.txt", "stop", "NEW_A02", now_ns=t1)
        stage = {"label": "NEW_A02", "scenario": "NEW-A02",
                 "catalog_id": "A02", "lifecycle_stage": "S2",
                 "launch_confirmed_ns": launch,
                 "attacker_cmd_hash": "sha256:" + "a" * 64}
        (run / "ground_truth" / "stages.jsonl").write_text(
            json.dumps(stage, ensure_ascii=False) + "\n", encoding="utf-8")
        lc.convert_run(rid, include_launch=True)
        records, errs = lc.validate_file(run / "labels" / "segment_labels.json")
        self.assertEqual([], errs)
        self.assertAlmostEqual(launch / 1e9, records[0]["t_start"], places=3)
        self.assertEqual("initial_access", records[0]["behavior_class"])

    def test_unclosed_window_is_not_fabricated(self):
        rid = "D1_20261110_E2_B01_r001"
        run = self._run_dir(rid)
        update_mark(run / "marks.txt", "start", "B01", now_ns=1788491690000000000)
        (run / "ground_truth" / "stages.jsonl").write_text("", encoding="utf-8")
        report = lc.convert_run(rid)
        self.assertEqual(0, report["n_segments"])
        self.assertTrue(any("INCOMPLETE" in n for n in report["notes"] + report["problems"]))

    def test_posix_flock_tolerates_preexisting_lockfile(self):
        rid = "D1_20261110_E2_B01_r002"
        run = self._run_dir(rid)
        marks_path = run / "marks.txt"
        lock_path = run / "marks.txt.lock"
        # Simulate upstream experiment_marks.py leaving a 0-byte flock file behind.
        lock_path.write_text("", encoding="utf-8")

        calls = []

        def fake_flock(fd, op):
            calls.append(op)

        fake_fcntl = SimpleNamespace(LOCK_EX=2, LOCK_NB=4, LOCK_UN=8, flock=fake_flock)
        t0, t1 = 1788491690000000000, 1788491720000000000
        with patch.object(marks_mod, "fcntl", fake_fcntl):
            update_mark(marks_path, "start", "B01", now_ns=t0)
            update_mark(marks_path, "stop", "B01", now_ns=t1)

        self.assertTrue(lock_path.exists())
        self.assertEqual([6, 8, 6, 8], calls)
        parsed, notes = lc.load_marks(marks_path)
        self.assertEqual((t0, t1), parsed["B01"])
        self.assertEqual([], notes)

    def test_posix_flock_times_out_when_contended(self):
        marks_path = self.root / "marks.txt"

        def busy_flock(fd, op):
            raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")

        fake_fcntl = SimpleNamespace(LOCK_EX=2, LOCK_NB=4, LOCK_UN=8, flock=busy_flock)
        with patch.object(marks_mod, "fcntl", fake_fcntl):
            with self.assertRaisesRegex(TimeoutError, "lock held too long"):
                with FileLock(marks_path, timeout=0.05):
                    pass


if __name__ == "__main__":
    unittest.main()
