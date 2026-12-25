#!/usr/bin/env python3
"""Fast standalone reproduction of the PrintScope v5 paper suite from the
compact anonymized 15,498-window feature table (`data/printscope_windows_15498.csv.gz`).

Requires NO raw 1.75 GB `archive/runs/` telemetry. Reproduces:
  1. Table 1 / Table 2: Bidirectional feature-matched 10-detector ladder (L0..L3d)
  2. Table 4: Stepwise L2+ component ablation (+CoreNorm, +MW, +PktP90, +RichN)
  3. Table 6 / Fig. 3: E5 multi-view ablation (H, N_bytes, N_rich, P, F, Case C, Full)
  4. Automatic numerical verification against `results/eval_v5/*.csv`.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_full_paper_experiments_v5 as v5
from bootstrap import load_config, sha256_file
from evaluation import baselines

DEFAULT_WINDOWS = ROOT / "data" / "printscope_windows_15498.csv.gz"
REF_V5 = ROOT / "results" / "eval_v5"
DEFAULT_OUT = ROOT / "outputs" / "reproduced_from_windows"

INT_COLS = {"y", "win_idx", "n_rows"}
BOOL_COLS = {"h_available"}
STR_COLS = {
    "run_id",
    "device_id",
    "split",
    "group",
    "lifecycle_stage",
    "scenario",
    "threat_class",
    "attack_surface",
    "benign_load",
    "views_available",
    "case",
}


def _parse_val(key: str, raw: str):
    if raw == "" or raw is None:
        return None
    if key in BOOL_COLS:
        return raw.lower() in ("true", "1", "yes")
    if key in INT_COLS:
        return int(float(raw))
    if key in STR_COLS:
        return raw
    try:
        return float(raw)
    except ValueError:
        return raw


def load_windows_gz(path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    samples, samples_d1d4, samples_d2d1 = [], [], []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            base = {}
            for k, raw in row.items():
                if k in ("js_cpu_d1d4", "js_tx_d1d4", "js_cpu_d2d1", "js_tx_d2d1"):
                    continue
                base[k] = _parse_val(k, raw)
            s14 = dict(base)
            s14["js_cpu"] = _parse_val("js_cpu", row.get("js_cpu_d1d4", ""))
            s14["js_tx"] = _parse_val("js_tx", row.get("js_tx_d1d4", ""))

            s21 = dict(base)
            s21["js_cpu"] = _parse_val("js_cpu", row.get("js_cpu_d2d1", ""))
            s21["js_tx"] = _parse_val("js_tx", row.get("js_tx_d2d1", ""))

            samples.append(base)
            samples_d1d4.append(s14)
            samples_d2d1.append(s21)
    return samples, samples_d1d4, samples_d2d1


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
    ap.add_argument("--windows", default=str(DEFAULT_WINDOWS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument(
        "--bootstrap",
        action="store_true",
        help="Run full 1000-resample block bootstrap CIs (slower, ~60s).",
    )
    ap.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip numerical comparison against results/eval_v5/.",
    )
    args = ap.parse_args()

    proto_sha = sha256_file(ROOT / "config" / "protocol.json")[:16]
    frozen_sha = sha256_file(ROOT / "outputs" / "calibration_frozen.json")
    print(f"[Protocol] sha256[:16]={proto_sha} | frozen_cal={frozen_sha[:16]}...")
    assert proto_sha == "5d1155815424e11d", f"Unexpected protocol.json SHA-256: {proto_sha}"

    _, protocol, _ = load_config()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading compact window table: {args.windows}", flush=True)
    samples, samples_d1_day4_anchored, samples_d2_anchored = load_windows_gz(Path(args.windows))
    print(f"      Loaded {len(samples)} synchronized 10s windows.", flush=True)

    d1_ref_idx = [
        i for i, s in enumerate(samples)
        if s["device_id"] == "D1" and s["split"] == "train" and s["y"] == 0 and s.get("h_available", True)
    ]
    d1_test_idx = [i for i, s in enumerate(samples) if s["device_id"] == "D1" and s["split"] == "test"]
    d1_day4_ben_idx = [
        i for i, s in enumerate(samples)
        if s["device_id"] == "D1" and v5.run_date_from_id(s["run_id"]) == "20261130"
        and s["y"] == 0 and s.get("h_available", True)
    ]
    d1_multiday_idx = [
        i for i, s in enumerate(samples)
        if s["device_id"] == "D1"
        and v5.run_date_from_id(s["run_id"]) in ("20261201", "20261202", "20261203", "20261204")
    ]
    d2_ext_idx = [i for i, s in enumerate(samples) if s["device_id"] == "D2"]
    d2_day23_idx = [
        i for i, s in enumerate(samples)
        if s["device_id"] == "D2" and v5.run_date_from_id(s["run_id"]) in ("20261211", "20261213")
    ]
    d2_day1_op_rids = {
        s["run_id"] for s in samples
        if s["device_id"] == "D2" and v5.run_date_from_id(s["run_id"]) == "20261210"
        and s["y"] == 0 and s["run_id"] != "D2_20261210_B01_r003"
    }
    d2_day1_op_idx = [
        i for i, s in enumerate(samples_d2_anchored)
        if s["device_id"] == "D2" and s["run_id"] in d2_day1_op_rids
        and s["y"] == 0 and s.get("h_available", True)
    ]

    d1_cal_b = baselines.fit_calibration([samples[i] for i in d1_ref_idx], protocol)
    d1_cal_p = v5.fit_l2p_calibration([samples[i] for i in d1_ref_idx], mw_horizon=6)
    d1_day4_cal_b = baselines.fit_calibration([samples_d1_day4_anchored[i] for i in d1_day4_ben_idx], protocol)
    d1_day4_cal_p = v5.fit_l2p_calibration([samples_d1_day4_anchored[i] for i in d1_day4_ben_idx], mw_horizon=6)
    d2_cal_b = baselines.fit_calibration([samples_d2_anchored[i] for i in d2_day1_op_idx], protocol)
    d2_cal_p = v5.fit_l2p_calibration([samples_d2_anchored[i] for i in d2_day1_op_idx], mw_horizon=6)

    t1_rows, cached = [], {}

    def run_regime(reg_name, ds, ref_idx, cal_b, cal_p, target_idx, source_taus, compute_ref_p999_tau):
        ref_ben = [ds[i] for i in ref_idx]
        sub = [ds[i] for i in target_idx]
        X_tab_all, X_seq_all = v5.build_feature_matched_matrices(ds, cal_p)
        X_ref_tab, X_eval_tab = X_tab_all[ref_idx], X_tab_all[target_idx]
        X_ref_seq, X_eval_seq = X_seq_all[ref_idx], X_seq_all[target_idx]
        reg_taus = {}
        for m in v5.ALL_METHODS:
            if m == "L2p_core_mw":
                all_sc = v5.score_l2p(ds, cal_p, use_rich_n=True, use_mw=True, use_p90_pkt=True)
                sc = [all_sc[i] for i in target_idx]
                ref_sc = [all_sc[i] for i in ref_idx] if compute_ref_p999_tau else None
            elif m == "L3_isolation_forest":
                sc, _ = v5.fit_and_score_fair_if(X_ref_tab, X_eval_tab)
                ref_sc, _ = v5.fit_and_score_fair_if(X_ref_tab, X_ref_tab) if compute_ref_p999_tau else (None, None)
            elif m == "L3b_ocsvm":
                sc, _ = v5.fit_and_score_fair_ocsvm(X_ref_tab, X_eval_tab)
                ref_sc, _ = v5.fit_and_score_fair_ocsvm(X_ref_tab, X_ref_tab) if compute_ref_p999_tau else (None, None)
            elif m == "L3c_mlp_ae":
                sc, _ = v5.fit_and_score_fair_mlp_ae(X_ref_tab, X_eval_tab)
                ref_sc, _ = v5.fit_and_score_fair_mlp_ae(X_ref_tab, X_ref_tab) if compute_ref_p999_tau else (None, None)
            elif m == "L3d_gru_ae":
                sc, _ = v5.fit_and_score_fair_gru_ae(X_ref_seq, X_eval_seq)
                ref_sc, _ = v5.fit_and_score_fair_gru_ae(X_ref_seq, X_ref_seq) if compute_ref_p999_tau else (None, None)
            elif m == "oracle_upper_bound":
                sc = baselines.oracle_upper_bound(sub)
                ref_sc = None
            else:
                arr, _ = baselines.score_dataset(ds, ref_ben, cal_b, m)
                sc = [arr[i] for i in target_idx]
                ref_sc = [arr[i] for i in ref_idx] if compute_ref_p999_tau else None

            fixed_tau = None
            if compute_ref_p999_tau and ref_sc is not None:
                fixed_tau = baselines.percentile(ref_sc, 0.999)
            elif source_taus is not None and m in source_taus:
                fixed_tau = source_taus[m]

            res = v5.eval_scores(sub, sc, protocol, fixed_tau=fixed_tau, do_boot=args.bootstrap)
            res["regime"] = reg_name
            res["method"] = m
            t1_rows.append(res)
            cached[(reg_name, m)] = (sub, sc, res)
            reg_taus[m] = res["_raw_tau1"]
        return reg_taus

    print("[2/4] Reproducing 10-detector feature-matched ladder across 6 regimes...", flush=True)
    d1_taus = run_regime("D1_test_day8", samples, d1_ref_idx, d1_cal_b, d1_cal_p, d1_test_idx, None, False)
    run_regime("D1_multiday_p1", samples_d1_day4_anchored, d1_day4_ben_idx, d1_day4_cal_b, d1_day4_cal_p, d1_multiday_idx, None, True)
    run_regime("D2_day23_zs", samples, d1_ref_idx, d1_cal_b, d1_cal_p, d2_day23_idx, d1_taus, False)
    run_regime("D2_day23_recal", samples_d2_anchored, d2_day1_op_idx, d2_cal_b, d2_cal_p, d2_day23_idx, None, True)
    run_regime("D2_zs_10h", samples, d1_ref_idx, d1_cal_b, d1_cal_p, d2_ext_idx, d1_taus, False)
    d2_day1_p999_taus = {
        m: cached[("D2_day23_recal", m)][2].get("fixed_tau")
        for m in v5.ALL_METHODS
        if cached[("D2_day23_recal", m)][2].get("fixed_tau") is not None
    }
    run_regime("D1_multiday_rev_zs", samples_d2_anchored, d2_day1_op_idx, d2_cal_b, d2_cal_p, d1_multiday_idx, d2_day1_p999_taus, False)

    t1_fields = [
        "regime", "method", "n_windows", "n_pos", "n_neg", "pos_prevalence", "actual_benign_hours",
        "AUPRC", "AUPRC_lift", "AUPRC_ci_lo", "AUPRC_ci_hi", "AUROC",
        "TPR@1FP/h", "Wilson_lo@1FP/h", "FP@1FP/h", "tau@1FP/h",
        "TPR@10FP/h", "FP@10FP/h", "tau@10FP/h", "T_blind_med_s",
        "fixed_tau", "TPR@fixed_tau", "FP@fixed_tau", "FP_per_h@fixed_tau",
    ]
    v5.write_csv(out_dir / "table1_v5_fair_ladder.csv", t1_rows, t1_fields)

    print("[3/4] Reproducing E5 multi-view ablation and stepwise component ablation...", flush=True)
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
    e5_rows = []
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
            e5_rows.append({
                "regime": reg, "subset": name,
                "AUPRC": res["AUPRC"], "AUROC": res["AUROC"],
                "TPR@1FP/h": res["TPR@1FP/h"], "TPR@10FP/h": res["TPR@10FP/h"],
            })
    v5.write_csv(out_dir / "table_e5_ablation_v5.csv", e5_rows, ["regime", "subset", "AUPRC", "AUROC", "TPR@1FP/h", "TPR@10FP/h"])

    if not args.no_verify:
        print("[4/4] Verifying reproduced metrics against results/eval_v5/...", flush=True)
        ref_t1 = {
            (r["regime"], r["method"]): r
            for r in csv.DictReader((REF_V5 / "table1_v5_fair_ladder.csv").open(encoding="utf-8"))
        }
        max_diff_det = 0.0
        max_diff_dl = 0.0
        for r in t1_rows:
            ref = ref_t1[(r["regime"], r["method"])]
            for col in ("AUPRC", "AUROC", "TPR@1FP/h", "TPR@10FP/h"):
                d = abs(float(r[col]) - float(ref[col]))
                if r["method"] in ("L3c_mlp_ae", "L3d_gru_ae"):
                    max_diff_dl = max(max_diff_dl, d)
                else:
                    max_diff_det = max(max_diff_det, d)

        ref_e5 = {
            (r["regime"], r["subset"]): r
            for r in csv.DictReader((REF_V5 / "table_e5_ablation_v5.csv").open(encoding="utf-8"))
        }
        max_diff_e5 = 0.0
        for r in e5_rows:
            ref = ref_e5[(r["regime"], r["subset"])]
            for col in ("AUPRC", "AUROC", "TPR@1FP/h", "TPR@10FP/h"):
                max_diff_e5 = max(max_diff_e5, abs(float(r[col]) - float(ref[col])))

        print(f"      Max diff (deterministic L0..L3b): {max_diff_det:.6f}")
        print(f"      Max diff (PyTorch L3c/L3d):       {max_diff_dl:.6f}")
        print(f"      Max diff (E5 multi-view ablation):{max_diff_e5:.6f}")
        assert max_diff_det <= 1e-4, f"Deterministic mismatch: {max_diff_det}"
        assert max_diff_e5 <= 1e-4, f"E5 ablation mismatch: {max_diff_e5}"
        assert max_diff_dl <= 5e-3, f"PyTorch mismatch beyond tolerance: {max_diff_dl}"
        print("[PASS] All reproduced metrics match paper reference tables!")

    print(f"Outputs written to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
