#!/usr/bin/env python3
"""Recompute the v5 E5 multi-view ablation directly from the raw Zenodo archive (`archive/runs/`)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_full_paper_experiments_v5 as v5
from bootstrap import load_config
from evaluation import features, score as ev_score

ARCH = ROOT / "archive" / "runs"
FROZEN = ROOT / "outputs" / "calibration_frozen.json"
EXT_SPLITS = ROOT / "outputs" / "eval_20261213_e7_with_b01_10h" / "splits.json"
DEFAULT_OUT = ROOT / "outputs" / "eval_20261213_full_suite_v5" / "table_e5_ablation_v5.csv"


def mask_views(ws: list[dict], keep_h: bool, keep_n: bool, keep_p: bool, keep_f: bool) -> list[dict]:
    out = []
    for s in ws:
        c = dict(s)
        if not keep_h:
            c["h_available"] = False
            c["js_cpu"] = 0.0
            c["js_tx"] = 0.0
        if not keep_n:
            c["n_flow_bytes"] = None
            for nk in v5.RICH_N_COLS:
                c[nk] = None
        if not keep_p:
            c["p_rtt_ms"] = None
        if not keep_f:
            c["f_sha_changed"] = 0.0
        out.append(c)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    _, protocol, _ = load_config()
    self_tx = float(json.loads(FROZEN.read_text(encoding="utf-8")).get("tx_base_bps") or 0.0)
    ext_payload = ev_score.load_splits(EXT_SPLITS)

    old_runs = features.RUNS_DIR
    features.RUNS_DIR = ARCH
    try:
        samples, _ = features.build_dataset(ext_payload["runs"], protocol, self_tx_bps=self_tx)
    finally:
        features.RUNS_DIR = old_runs

    run_windows, run_raw_ref = v5.enrich_samples_and_load_raw(samples, protocol, self_tx)

    d1_ref_idx = [
        i for i, s in enumerate(samples)
        if s["device_id"] == "D1" and s["split"] == "train" and s["y"] == 0 and s.get("h_available", True)
    ]
    d1_test_idx = [i for i, s in enumerate(samples) if s["device_id"] == "D1" and s["split"] == "test"]
    d2_day23_idx = [
        i for i, s in enumerate(samples)
        if s["device_id"] == "D2" and v5.run_date_from_id(s["run_id"]) in ("20261211", "20261213")
    ]
    d2_day1_op_rids = {
        s["run_id"] for s in samples
        if s["device_id"] == "D2" and v5.run_date_from_id(s["run_id"]) == "20261210"
        and s["y"] == 0 and s["run_id"] != "D2_20261210_B01_r003"
    }
    samples_d2_anchored = v5.recompute_js_dataset(samples, d2_day1_op_rids, None, run_windows, run_raw_ref, bins=16)
    d2_day1_op_idx = [
        i for i, s in enumerate(samples_d2_anchored)
        if s["device_id"] == "D2" and s["run_id"] in d2_day1_op_rids and s["y"] == 0 and s.get("h_available", True)
    ]

    d1_cal_p = v5.fit_l2p_calibration([samples[i] for i in d1_ref_idx], mw_horizon=6)
    d2_cal_p = v5.fit_l2p_calibration([samples_d2_anchored[i] for i in d2_day1_op_idx], mw_horizon=6)

    subsets = [
        ("H_only",            True,  False, False, False, True),
        ("N_coarse_bytes",    False, True,  False, False, False),
        ("N_rich_flows",      False, True,  False, False, True),
        ("P_only",            False, False, True,  False, True),
        ("F_only",            False, False, False, True,  True),
        ("CaseC_coarse",      False, True,  True,  True,  False),
        ("CaseC_rich",        False, True,  True,  True,  True),
        ("H+N_rich",          True,  True,  False, False, True),
        ("H+P",               True,  False, True,  False, True),
        ("H+N_rich+P+F_Full", True,  True,  True,  True,  True),
    ]
    rows = []
    for reg, ds, idxs, cal_p in [
        ("D1_test_day8",   samples,             d1_test_idx,  d1_cal_p),
        ("D2_day23_zs",    samples,             d2_day23_idx, d1_cal_p),
        ("D2_day23_recal", samples_d2_anchored, d2_day23_idx, d2_cal_p),
    ]:
        sub_base = [ds[i] for i in idxs]
        for name, kh, kn, kp, kf, use_rich in subsets:
            sub = mask_views(sub_base, kh, kn, kp, kf)
            sc = v5.score_l2p(sub, cal_p, use_rich_n=use_rich, use_mw=True, use_p90_pkt=True)
            res = v5.eval_scores(sub, sc, protocol, do_boot=False)
            rows.append({
                "regime": reg, "subset": name,
                "AUPRC": res["AUPRC"], "AUROC": res["AUROC"],
                "TPR@1FP/h": res["TPR@1FP/h"], "TPR@10FP/h": res["TPR@10FP/h"],
            })

    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["regime", "subset", "AUPRC", "AUROC", "TPR@1FP/h", "TPR@10FP/h"])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
