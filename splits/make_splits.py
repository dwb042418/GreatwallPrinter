#!/usr/bin/env python3
"""Freeze the split protocol and the calibration constants before E7.

Rules (config/protocol.json fixed_2_split):
  * D2 is ALWAYS test, never calibration/train (whole-device held-out)
  * D1 day-1 benign-only runs -> calibration
  * D1 final observed day -> test (forward-in-time extrapolation)
  * remaining D1 runs -> train
  * windows are never randomly shuffled

Freezing writes outputs/calibration_frozen.json plus its sha256 inside
outputs/splits.json. score.py refuses to run if the hash no longer matches.

    python splits/make_splits.py
    python splits/make_splits.py --check
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bootstrap import (ROOT, RUNS_DIR, OUTPUTS_DIR, dump_json, load_config, log,
                       load_json, sha256_file, sha256_obj, utc_now_iso, warn)
from collector.calibrate import find_h_csvs, read_tx_series, rate_bps
from labels.label_check import validate_file

SPLITS_FILE = OUTPUTS_DIR / "splits.json"
FROZEN_FILE = OUTPUTS_DIR / "calibration_frozen.json"


def discover_runs():
    out = []
    for d in sorted(RUNS_DIR.iterdir()):
        if not d.is_dir():
            continue
        stimulus = d / "ground_truth" / "stimulus.json"
        if "_B01_" in d.name:
            inspection = d / "runlog" / "collection_status.json"
            if ((d / "runlog" / "operator_pause.json").is_file()
                    or (inspection.is_file() and load_json(inspection).get("status") != "completed")
                    or (stimulus.is_file() and load_json(stimulus).get("status") != "builtin-executed")):
                warn(f"{d.name}: incomplete B01 excluded from splits")
                continue
        elif stimulus.is_file():
            st = load_json(stimulus)
            if (st.get("status") in ("failed", "builtin-failed", "builtin-timeout", "blocked")
                    or (st.get("expected_pages") is not None and st.get("pages_observed") != st.get("expected_pages"))):
                warn(f"{d.name}: failed/timeout/blocked run excluded from splits")
                continue
        seg = d / "labels" / "segment_labels.json"
        if not seg.is_file():
            continue
        records, errs = validate_file(seg)
        if errs:
            warn(f"{d.name}: {len(errs)} schema errors; run label_check.py first")
            continue
        if not records:
            continue
        rid = d.name
        try:
            day_str = rid.split("_")[1]
            date = datetime.strptime(day_str, "%Y%m%d").date()
        except (IndexError, ValueError):
            date = None
        benign_only = all(r["behavior_class"] == "benign" for r in records)
        out.append({"run_id": rid, "device_id": records[0]["device_id"],
                    "date": date, "n_segments": len(records),
                    "benign_only": benign_only})
    return out


def estimate_tx_base(run_ids):
    rates = []
    for rid in run_ids:
        series = [row for path in find_h_csvs(RUNS_DIR / rid) for row in read_tx_series(path)]
        rates.extend(rate_bps(series))
    if not rates:
        return None
    import statistics
    return round(statistics.median(rates), 3)


def assign(runs, protocol):
    dated = [r for r in runs if r["date"]]
    # Day 1 is anchored per device, NOT to the earliest run overall.  The
    # held-out D2 is often collected weeks before the discovery device comes
    # online; a global minimum would then push every D1 run past day 1,
    # leaving `calibration` empty and tau undefined when the split is frozen.
    # D2's day is metadata only (it is always test), but keeping it a positive
    # per-device day keeps the "device x day" bootstrap strata well formed.
    anchors = {}
    for r in dated:
        dev = r["device_id"]
        if dev not in anchors or r["date"] < anchors[dev]:
            anchors[dev] = r["date"]
    first = anchors.get("D1") or min(anchors.values(), default=None)
    d1 = [r for r in dated if r["device_id"] == "D1"]
    last_d1_day = max(((r["date"] - first).days + 1 for r in d1), default=None) if first else None
    for r in runs:
        anchor = anchors.get(r["device_id"], first)
        day = ((r["date"] - anchor).days + 1) if (r["date"] and anchor) else None
        r["day"] = day
        if r["device_id"] == "D2":
            r["split"] = "test"
            r["reason"] = "D2 whole-device held-out"
        elif day == 1 and r["benign_only"]:
            r["split"] = "calibration"
            r["reason"] = "D1 day1 benign-only calibration"
        elif last_d1_day is not None and day == last_d1_day:
            r["split"] = "test"
            r["reason"] = "D1 final day, forward-in-time"
        else:
            r["split"] = "train"
            r["reason"] = "D1 earlier days"
    return runs


def build(protocol=None):
    if protocol is None:
        _, protocol, _ = load_config()
    runs = discover_runs()
    if not runs:
        raise SystemExit("no valid labelled runs found; run label_check.py first")
    runs = assign(runs, protocol)
    cal = [r["run_id"] for r in runs if r["split"] == "calibration"]
    if not cal:
        raise SystemExit("no valid D1 calibration runs; calibration files were not changed")
    tx_base = estimate_tx_base(cal)
    if tx_base is None:
        raise SystemExit("no valid D1 calibration rate samples; calibration files were not changed")
    frozen = {
        "version": "1.0",
        "frozen_at": utc_now_iso(),
        "protocol_version": protocol["protocol_version"],
        "calibration_runs": cal,
        "tx_base_bps": tx_base,
        "tau_source": "benign calibration 99.9 percentile (computed in evaluation/baselines.py)",
        "no_test_peeking": True,
        "note": "Frozen BEFORE E7 cross-device transfer. D2 data must never enter "
                "training or calibration. A static 8.8 KB / 60 s baseline is forbidden.",
    }
    dump_json(FROZEN_FILE, frozen)
    digest = sha256_file(FROZEN_FILE)
    payload = {
        "version": "1.0",
        "generated_at": utc_now_iso(),
        "protocol_version": protocol["protocol_version"],
        "frozen_sha256": digest,
        "frozen_file": FROZEN_FILE.relative_to(ROOT).as_posix(),
        "n_runs": len(runs),
        "counts": {s: sum(1 for r in runs if r["split"] == s)
                   for s in ("calibration", "train", "test")},
        "runs": [{k: (v.isoformat() if isinstance(v, datetime) else v)
                  for k, v in r.items() if k != "date"} for r in runs],
    }
    dump_json(SPLITS_FILE, payload)
    log(f"{len(runs)} runs -> calibration={payload['counts']['calibration']} "
        f"train={payload['counts']['train']} test={payload['counts']['test']}")
    log(f"frozen sha256={digest[:16]}...")
    return payload


def check():
    if not SPLITS_FILE.is_file():
        raise SystemExit("outputs/splits.json missing; run make_splits.py first")
    payload = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    current = sha256_file(ROOT / payload["frozen_file"])
    ok = current == payload["frozen_sha256"]
    print(json.dumps({"frozen_intact": ok, "expected": payload["frozen_sha256"],
                      "current": current}, indent=2))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="verify the frozen calibration hash")
    args = ap.parse_args()
    if args.check:
        return check()
    build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
