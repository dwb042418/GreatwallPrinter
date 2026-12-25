#!/usr/bin/env python3
"""Quantify the observer effect of the SSH streaming collector on net_tx_bytes.

Upstream docstring: streamed monitoring traffic is ~1 KB/s while idle background
is only 73 B/s, and it is counted INSIDE the measured net_tx_bytes. A static
"8.8 KB / 60 s" subtraction is invalid for unequal-length windows; we instead
measure the collector-on / collector-off rates and let align.py subtract a
rate-based estimate, cross-checked against the external N view.

    python collector/calibrate.py --on runs/<on-run> --off runs/<off-run>
    python collector/calibrate.py --on runs/<run> --from-marks

Output: outputs/collector_self_traffic.json (consumed by mirror/align.py).
Pure standard library.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bootstrap import ROOT, OUTPUTS_DIR, RUNS_DIR, dump_json, load_config, log, warn

CAL_FILE = OUTPUTS_DIR / "collector_self_traffic.json"
TIME_COLS = ["local_recv_epoch_ns", "epoch_ns", "epoch", "ts"]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _to_seconds(col, value):
    v = _num(value)
    if v is None:
        return None
    if col in ("local_recv_epoch_ns", "epoch_ns"):
        return v / 1e9
    return v  # already epoch seconds


def find_h_csvs(run_path):
    host = run_path / "host"
    return (sorted(host.glob("monitor_*_local_ns.csv"))
            or sorted(host.glob("monitor_*.csv"))
            or sorted(host.glob("proc_8tuple.csv")))


def find_h_csv(run_path):
    return next(iter(find_h_csvs(run_path)), None)


def read_tx_series(csv_path, t_start=None, t_end=None):
    """Return [(t_seconds, cumulative_tx_bytes)] across uninterrupted segments."""
    out = []
    with csv_path.open("r", encoding="ascii", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        header = None
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            if header is None:
                header = [c.strip() for c in row]
                continue
            if len(row) != len(header):
                continue
            rec = dict(zip(header, row))
            tcol = next((c for c in TIME_COLS if c in rec), None)
            if tcol is None or "net_tx_bytes" not in rec:
                continue
            t = _to_seconds(tcol, rec[tcol])
            tx = _num(rec["net_tx_bytes"])
            if t is None or tx is None:
                continue
            if t_start is not None and t < t_start:
                continue
            if t_end is not None and t >= t_end:
                continue
            out.append((t, tx))
    return out


def rate_bps(series):
    """Bytes/second from cumulative counters; handles counter resets and gaps."""
    rates = []
    for (t0, v0), (t1, v1) in zip(series, series[1:]):
        dt = t1 - t0
        if dt <= 0 or dt > 5.0:  # a >5 s hole is a stall / reconnect, not a rate sample
            continue
        dv = v1 - v0
        if dv < 0:  # device reboot / counter wrap
            continue
        rates.append(dv / dt)
    return rates


def marks_window(run_path, label):
    p = run_path / "marks.txt"
    if not p.is_file():
        return None
    lines = p.read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].startswith("# clock=local_epoch_ns"):
        return None
    for row in csv.reader(lines[1:]):
        if row and row[0] == label and len(row) >= 3 and row[2].strip():
            return int(row[1]) / 1e9, int(row[2]) / 1e9
    return None


def summarise(rates):
    if not rates:
        return {"n": 0, "median_bps": None, "mean_bps": None, "p95_bps": None}
    s = sorted(rates)
    return {
        "n": len(s),
        "median_bps": round(statistics.median(s), 3),
        "mean_bps": round(statistics.fmean(s), 3),
        "p95_bps": round(s[min(len(s) - 1, int(0.95 * len(s)))], 3),
    }


def estimate_self_bytes(elapsed_s, cal=None):
    """Rate-model estimate used by align.py. Returns 0.0 if not calibrated."""
    if cal is None:
        if not CAL_FILE.is_file():
            return 0.0
        cal = json.loads(CAL_FILE.read_text(encoding="utf-8"))
    rate = cal.get("self_tx_rate_bps")
    if rate is None or rate <= 0:
        return 0.0
    return max(0.0, rate) * max(0.0, elapsed_s)


def calibrate(on_run, off_run=None, from_marks=False, out=CAL_FILE):
    on_path = RUNS_DIR / on_run
    on_files = find_h_csvs(on_path)
    if not on_files:
        raise SystemExit(f"no host CSV under {on_path}/host; run the collector first")

    on_csv = on_files[0]
    if from_marks:
        on_w = marks_window(on_path, "collector_on")
        off_w = marks_window(on_path, "collector_off")
        if not on_w or not off_w:
            raise SystemExit("--from-marks needs collector_on / collector_off marks in marks.txt")
        on_series = [row for path in on_files for row in read_tx_series(path, *on_w)]
        off_series = [row for path in on_files for row in read_tx_series(path, *off_w)]
        off_csv, method = str(on_csv), "same-run marked windows"
    else:
        if not off_run:
            raise SystemExit("provide --off <run-id> or --from-marks")
        off_files = find_h_csvs(RUNS_DIR / off_run)
        if not off_files:
            raise SystemExit(f"no host CSV under {RUNS_DIR/off_run}/host")
        on_series = [row for path in on_files for row in read_tx_series(path)]
        off_series = [row for path in off_files for row in read_tx_series(path)]
        off_csv, method = str(off_files[0]), "two separate runs"

    on_r, off_r = rate_bps(on_series), rate_bps(off_series)
    s_on, s_off = summarise(on_r), summarise(off_r)
    if not on_r or not off_r:
        warn("one of the two states has no usable rate samples; self_tx_rate_bps stays null")
        self_rate = None
    else:
        self_rate = round(max(0.0, s_on["median_bps"] - s_off["median_bps"]), 3)

    result = {
        "version": "1.0",
        "method": method,
        "on_run": on_run,
        "off_run": off_run,
        "on_csv": str(on_csv),
        "off_csv": off_csv,
        "collector_on": s_on,
        "collector_off": s_off,
        "self_tx_rate_bps": self_rate,
        "idle_background_bps_reference": 73.0,
        "note": "Upstream reports ~1 KB/s streamed SSH vs 73 B/s idle background. "
                "This is a rate estimate, not a constant: reconnect bursts and TCP "
                "retransmissions vary. Cross-check against the N view in mirror/align.py; "
                "never subtract a fixed 8.8 KB from unequal-length windows.",
    }
    dump_json(out, result)
    log(f"self_tx_rate_bps={self_rate} -> {Path(out).relative_to(ROOT)}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--on", required=True, help="run id with collector enabled")
    ap.add_argument("--off", help="run id with collector disabled")
    ap.add_argument("--from-marks", action="store_true",
                    help="use collector_on / collector_off marked windows inside --on")
    ap.add_argument("--out", default=str(CAL_FILE))
    args = ap.parse_args()
    calibrate(args.on, args.off, args.from_marks, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
