#!/usr/bin/env python3
"""Run-level statistical inference (paired permutation tests, run-level cluster
bootstrap 95% CIs, calibration-threshold bootstrap CIs) and low-prevalence
(1% and 0.1%) base-rate reweighted precision/AUPRC & FP/day analysis.

Runs strictly on the frozen 15,498-window benchmark table (`data/printscope_windows_15498.csv.gz`)
and `results/eval_v5/table1_v5_fair_ladder.csv` with zero hardware re-collection.
"""
from __future__ import annotations

import csv
import gzip
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bootstrap import dump_json, load_config
from evaluation import baselines, metrics

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

RICH_N_COLS = [
    "n_non_svc_flows",
    "n_non_svc_dports",
    "n_short_non_svc",
    "n_udp_non_mdns",
    "n_iat_var",
]
L2P_CORE_AXES = [
    "active_cores",
    "cpu_user_per_core",
    "cpu_user_frac",
    "procs_running",
    "tx_pkt_len_p90",
    "tcp_active",
    "conn_synsent",
    "disk_wr_rate",
]
L2P_FLOORS = {
    "active_cores": 0.06,
    "cpu_user_per_core": 10.0,
    "cpu_user_frac": 0.06,
    "procs_running": 0.30,
    "mean_tx_pkt_len_s": 10.0,
    "tx_pkt_len_p90": 20.0,
    "tcp_active": 1.0,
    "conn_synsent": 0.25,
    "disk_wr_rate": 2.0,
    "p_rtt_ms": 20.0,
    "n_flow_bytes": 500000.0,
    "n_non_svc_flows": 1.0,
    "n_non_svc_dports": 1.0,
    "n_short_non_svc": 1.0,
    "n_udp_non_mdns": 1.0,
    "n_iat_var": 0.05,
    "js_cpu": 0.15,
    "js_tx": 0.15,
}
INT_COLS = {"y", "win_idx", "n_rows"}
BOOL_COLS = {"h_available"}
STR_COLS = {
    "run_id", "device_id", "split", "group", "lifecycle_stage",
    "scenario", "threat_class", "attack_surface", "benign_load",
    "views_available", "case",
}


def run_date_from_id(run_id: str) -> str:
    parts = run_id.split("_")
    return parts[1] if len(parts) >= 2 else ""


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


def load_windows_gz(path: Path):
    samples, s14_all, s21_all = [], [], []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            base = {
                k: _parse_val(k, raw)
                for k, raw in row.items()
                if k not in ("js_cpu_d1d4", "js_tx_d1d4", "js_cpu_d2d1", "js_tx_d2d1")
            }
            s14 = dict(base)
            s14["js_cpu"] = _parse_val("js_cpu", row.get("js_cpu_d1d4", ""))
            s14["js_tx"] = _parse_val("js_tx", row.get("js_tx_d1d4", ""))
            s21 = dict(base)
            s21["js_cpu"] = _parse_val("js_cpu", row.get("js_cpu_d2d1", ""))
            s21["js_tx"] = _parse_val("js_tx", row.get("js_tx_d2d1", ""))
            samples.append(base)
            s14_all.append(s14)
            s21_all.append(s21)
    return samples, s14_all, s21_all


def fit_l2p_calibration(cal_samples: list[dict], mw_horizon: int = 6, p: float = 0.999) -> dict:
    med, q, scale = {}, {}, {}
    cols = L2P_CORE_AXES + ["mean_tx_pkt_len_s", "p_rtt_ms", "n_flow_bytes", "js_cpu", "js_tx"] + RICH_N_COLS
    for k in cols:
        vals = baselines._finite_vals(cal_samples, k)
        m = statistics.median(vals) if vals else 0.0
        qv = baselines.percentile(vals, p) if vals else L2P_FLOORS.get(k, 1.0)
        med[k], q[k] = m, qv
        scale[k] = max(qv - m, L2P_FLOORS.get(k, 1.0))
    by_run = defaultdict(list)
    for s in cal_samples:
        by_run[s["run_id"]].append(s)
    roll_med, roll_scale = {}, {}
    for rk, flr in [("active_cores", 0.04), ("cpu_user_per_core", 6.0), ("cpu_user_frac", 0.04)]:
        rvals = []
        for ws in by_run.values():
            arr = [baselines._v(w, rk) for w in ws]
            for i in range(len(arr)):
                rvals.append(statistics.fmean(arr[max(0, i - mw_horizon + 1):i + 1]))
        rm = statistics.median(rvals) if rvals else med.get(rk, 0.0)
        rq = baselines.percentile(rvals, p) if rvals else (rm + flr)
        roll_med[rk] = rm
        roll_scale[rk] = max(rq - rm, flr)
    return {"med": med, "q": q, "scale": scale, "roll_med": roll_med, "roll_scale": roll_scale, "mw_horizon": mw_horizon}


def score_l2p(samples: list[dict], cal_p: dict) -> list[float]:
    med, scale, rmed, rscale = cal_p["med"], cal_p["scale"], cal_p["roll_med"], cal_p["roll_scale"]
    H = int(cal_p.get("mw_horizon", 6))
    by_run = defaultdict(list)
    for idx, s in enumerate(samples):
        by_run[s["run_id"]].append(idx)
    out = [0.0] * len(samples)
    for idxs in by_run.values():
        hac, hcu, hcf = [], [], []
        for idx in idxs:
            s = samples[idx]
            ha = s.get("h_available", True)
            zs = []
            if ha:
                for k in L2P_CORE_AXES:
                    v = s.get(k)
                    zs.append(max(0.0, (float(v) - med[k]) / max(scale[k], 1e-9)) if (v is not None and math.isfinite(float(v))) else 0.0)
            pr = s.get("p_rtt_ms")
            if pr is not None and math.isfinite(float(pr)):
                zs.append((0.4 if ha else 1.0) * max(0.0, (float(pr) - med["p_rtt_ms"]) / max(scale["p_rtt_ms"], 1e-9)))
            w_n = 0.85 if ha else 1.0
            for nk in ("n_non_svc_dports", "n_short_non_svc", "n_udp_non_mdns"):
                nv = s.get(nk)
                if nv is not None and math.isfinite(float(nv)):
                    zs.append(w_n * max(0.0, (float(nv) - med[nk]) / max(scale[nk], 1e-9)))
            iv = s.get("n_iat_var")
            if iv is not None and math.isfinite(float(iv)):
                zs.append((0.25 if ha else 0.6) * max(0.0, (float(iv) - med["n_iat_var"]) / max(scale["n_iat_var"], 1e-9)))
            if baselines._v(s, "f_sha_changed") > 0.0:
                zs.append(3.0)
            m_z = max(zs) if zs else 0.0
            rms_z = math.sqrt(sum(z * z for z in zs) / max(1, len(zs)))
            js_term = 0.35 * (baselines._v(s, "js_cpu") + baselines._v(s, "js_tx")) if ha else 0.0
            mw_term = 0.0
            if ha and H >= 2:
                hac.append(baselines._v(s, "active_cores"))
                hcu.append(baselines._v(s, "cpu_user_per_core"))
                hcf.append(baselines._v(s, "cpu_user_frac"))
                if len(hac) > H:
                    hac.pop(0); hcu.pop(0); hcf.pop(0)
                if len(hac) >= min(3, H):
                    z1 = max(0.0, (statistics.fmean(hac) - rmed["active_cores"]) / max(rscale["active_cores"], 1e-9))
                    z2 = max(0.0, (statistics.fmean(hcu) - rmed["cpu_user_per_core"]) / max(rscale["cpu_user_per_core"], 1e-9))
                    z3 = max(0.0, (statistics.fmean(hcf) - rmed["cpu_user_frac"]) / max(rscale["cpu_user_frac"], 1e-9))
                    mw_term = 0.45 * math.log1p(max(z1, z2, z3))
            out[idx] = math.log1p(m_z) + 0.50 * math.log1p(rms_z) + js_term + mw_term
    return out


def build_feature_matched_tab(samples: list[dict], cal_p: dict) -> np.ndarray:
    med, scale, rmed, rscale = cal_p["med"], cal_p["scale"], cal_p["roll_med"], cal_p["roll_scale"]
    H = int(cal_p.get("mw_horizon", 6))
    by_run = defaultdict(list)
    for idx, s in enumerate(samples):
        by_run[s["run_id"]].append(idx)
    X = np.zeros((len(samples), 13), dtype=np.float32)
    for idxs in by_run.values():
        hac, hcu, hcf = [], [], []
        for idx in idxs:
            s = samples[idx]
            ha = s.get("h_available", True)
            v12 = []
            for k in L2P_CORE_AXES:
                v = s.get(k) if ha else None
                v12.append(min(25.0, max(0.0, (float(v) - med[k]) / max(scale[k], 1e-9))) if (v is not None and math.isfinite(float(v))) else 0.0)
            v12.append(min(25.0, baselines._v(s, "js_cpu") if ha else 0.0))
            for nk in ("n_non_svc_dports", "n_short_non_svc", "n_udp_non_mdns"):
                nv = s.get(nk)
                v12.append(min(25.0, max(0.0, (float(nv) - med[nk]) / max(scale[nk], 1e-9))) if (nv is not None and math.isfinite(float(nv))) else 0.0)
            p_mw = 0.0
            if ha:
                hac.append(baselines._v(s, "active_cores"))
                hcu.append(baselines._v(s, "cpu_user_per_core"))
                hcf.append(baselines._v(s, "cpu_user_frac"))
                if len(hac) > H:
                    hac.pop(0); hcu.pop(0); hcf.pop(0)
                if len(hac) >= min(3, H):
                    z1 = max(0.0, (statistics.fmean(hac) - rmed["active_cores"]) / max(rscale["active_cores"], 1e-9))
                    z2 = max(0.0, (statistics.fmean(hcu) - rmed["cpu_user_per_core"]) / max(rscale["cpu_user_per_core"], 1e-9))
                    z3 = max(0.0, (statistics.fmean(hcf) - rmed["cpu_user_frac"]) / max(rscale["cpu_user_frac"], 1e-9))
                    p_mw = min(25.0, max(z1, z2, z3))
            X[idx, :12] = v12
            X[idx, 12] = p_mw
    return X


def run_level_paired_permutation(samples, scores_a, tau_a, scores_b, tau_b, n_perm=20000, seed=20261110):
    by_run = defaultdict(list)
    for s, sa, sb in zip(samples, scores_a, scores_b):
        if s["y"] != 1:
            continue
        da = 1.0 if (tau_a is not None and sa >= tau_a) else 0.0
        db = 1.0 if (tau_b is not None and sb >= tau_b) else 0.0
        by_run[s["run_id"]].append((da, db))
    rids = sorted(by_run.keys())
    rec_a = [statistics.fmean(x[0] for x in by_run[r]) for r in rids]
    rec_b = [statistics.fmean(x[1] for x in by_run[r]) for r in rids]
    diffs = [a - b for a, b in zip(rec_a, rec_b)]
    n_runs = len(rids)
    wins_a = sum(1 for d in diffs if d > 1e-12)
    wins_b = sum(1 for d in diffs if d < -1e-12)
    ties = n_runs - wins_a - wins_b
    obs_diff = statistics.fmean(diffs) if diffs else 0.0
    n_disc = wins_a + wins_b
    sign_p = 1.0 if n_disc == 0 else min(1.0, 2.0 * sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(min(wins_a, wins_b) + 1)))
    rng = np.random.default_rng(seed)
    d_arr = np.asarray(diffs, dtype=np.float64)
    if np.allclose(d_arr, 0.0):
        perm_p = 1.0
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n_runs))
        perm_means = (signs * d_arr).mean(axis=1)
        perm_p = float((int(np.sum(np.abs(perm_means) >= abs(obs_diff) - 1e-12)) + 1) / (n_perm + 1))
    return {
        "n_attack_runs": n_runs,
        "mean_run_recall_A": round(statistics.fmean(rec_a), 4),
        "mean_run_recall_B": round(statistics.fmean(rec_b), 4),
        "mean_diff_A_minus_B": round(obs_diff, 4),
        "wins_A": wins_a,
        "wins_B": wins_b,
        "ties": ties,
        "perm_p_two_sided": round(perm_p, 6),
        "sign_p_exact": round(sign_p, 6),
    }


def run_level_cluster_bootstrap_ci(samples, scores, n_boot=2000, seed=20261110):
    ben_runs, atk_runs = defaultdict(list), defaultdict(list)
    for s, sc in zip(samples, scores):
        if s["y"] == 0:
            ben_runs[s["run_id"]].append((0, sc, s["t_end"] - s["t_start"]))
        else:
            atk_runs[s["run_id"]].append((1, sc, s["t_end"] - s["t_start"]))
    ben_keys, atk_keys = sorted(ben_runs.keys()), sorted(atk_runs.keys())
    rng = random.Random(seed)
    aps, rocs, t1s, t10s = [], [], [], []
    for _ in range(n_boot):
        y_b, sc_b = [], []
        hrs = 0.0
        for rk in rng.choices(ben_keys, k=len(ben_keys)):
            for yi, v, dt in ben_runs[rk]:
                y_b.append(yi); sc_b.append(v); hrs += dt
        for rk in rng.choices(atk_keys, k=len(atk_keys)):
            for yi, v, _ in atk_runs[rk]:
                y_b.append(yi); sc_b.append(v)
        h_eff = max(1.0, hrs / 3600.0)
        aps.append(metrics.auprc(y_b, sc_b))
        rocs.append(metrics.auroc(y_b, sc_b))
        t1s.append(metrics.tpr_at_fpr(y_b, sc_b, 1.0, h_eff)["tpr"])
        t10s.append(metrics.tpr_at_fpr(y_b, sc_b, 10.0, h_eff)["tpr"])

    def ci95(arr):
        a = sorted(arr)
        return [round(a[int(0.025 * len(a))], 4), round(a[int(0.975 * len(a))], 4)]

    return {
        "n_benign_runs": len(ben_keys),
        "n_attack_runs": len(atk_keys),
        "AUPRC_run_ci95": ci95(aps),
        "AUROC_run_ci95": ci95(rocs),
        "TPR1_run_ci95": ci95(t1s),
        "TPR10_run_ci95": ci95(t10s),
    }


def cal_threshold_bootstrap(ref_samples, ref_scores, eval_samples, eval_scores, q=0.999, n_boot=1000, seed=20261110):
    by_run = defaultdict(list)
    for s, sc in zip(ref_samples, ref_scores):
        by_run[s["run_id"]].append(sc)
    rids = sorted(by_run.keys())
    rng = random.Random(seed)
    eval_pos = [sc for s, sc in zip(eval_samples, eval_scores) if s["y"] == 1]
    eval_neg = [sc for s, sc in zip(eval_samples, eval_scores) if s["y"] == 0]
    hrs = sum(s["t_end"] - s["t_start"] for s in eval_samples if s["y"] == 0) / 3600.0
    taus, tprs, fps = [], [], []
    for _ in range(n_boot):
        pool = [v for r in rng.choices(rids, k=len(rids)) for v in by_run[r]]
        tau = baselines.percentile(pool, q)
        taus.append(tau)
        tprs.append(sum(1 for v in eval_pos if v >= tau) / max(1, len(eval_pos)))
        fps.append(sum(1 for v in eval_neg if v >= tau) / max(hrs, 1e-6))
    taus.sort(); tprs.sort(); fps.sort()
    return {
        "n_cal_runs": len(rids),
        "tau_ci95": [round(taus[int(0.025 * n_boot)], 4), round(taus[int(0.975 * n_boot)], 4)],
        "TPR_at_tau_ci95": [round(tprs[int(0.025 * n_boot)], 4), round(tprs[int(0.975 * n_boot)], 4)],
        "FP_per_h_at_tau_ci95": [round(fps[int(0.025 * n_boot)], 2), round(fps[int(0.975 * n_boot)], 2)],
    }


def low_prior_from_table1(ref_csv: Path) -> list[dict]:
    """Exact closed-form low-prevalence (1% and 0.1%) precision and FP/day across ALL
    10 detectors directly from verified table1_v5_fair_ladder.csv operating points."""
    rows = []
    with ref_csv.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            reg = r["regime"]
            if reg not in ("D1_multiday_p1", "D2_day23_zs", "D2_day23_recal", "D2_zs_10h"):
                continue
            n_neg = int(r["n_neg"])
            hrs = float(r["actual_benign_hours"])
            for bud, tcol, fpcol in [(1.0, "TPR@1FP/h", "FP@1FP/h"), (10.0, "TPR@10FP/h", "FP@10FP/h")]:
                tpr = float(r[tcol])
                fp = int(r[fpcol])
                fpr = fp / max(1, n_neg)
                fp_day = (fp / max(hrs, 1e-6)) * 24.0
                rec = {
                    "regime": reg,
                    "budget_fp_h": bud,
                    "method": r["method"],
                    "TPR": round(tpr, 4),
                    "FPR": round(fpr, 5),
                    "FP_per_day": round(fp_day, 1),
                }
                for pi, lbl in [(0.01, "Prec_pi_1pct"), (0.001, "Prec_pi_0.1pct")]:
                    d = pi * tpr + (1.0 - pi) * fpr
                    rec[lbl] = round((pi * tpr / d) if d > 0 else 0.0, 4)
                rows.append(rec)
    return rows


def main() -> int:
    _, protocol, _ = load_config()
    ref_csv = ROOT / "results" / "eval_v5" / "table1_v5_fair_ladder.csv"
    ref_lut = {(r["regime"], r["method"]): r for r in csv.DictReader(ref_csv.open(encoding="utf-8"))}

    samples, samples_d1d4, samples_d2d1 = load_windows_gz(ROOT / "data" / "printscope_windows_15498.csv.gz")

    d1_ref_idx = [i for i, s in enumerate(samples) if s["device_id"] == "D1" and s["split"] == "train" and s["y"] == 0 and s.get("h_available", True)]
    d1_day4_ben_idx = [i for i, s in enumerate(samples) if s["device_id"] == "D1" and run_date_from_id(s["run_id"]) == "20261130" and s["y"] == 0 and s.get("h_available", True)]
    d1_multiday_idx = [i for i, s in enumerate(samples) if s["device_id"] == "D1" and run_date_from_id(s["run_id"]) in ("20261201", "20261202", "20261203", "20261204")]
    d2_ext_idx = [i for i, s in enumerate(samples) if s["device_id"] == "D2"]
    d2_day23_idx = [i for i, s in enumerate(samples) if s["device_id"] == "D2" and run_date_from_id(s["run_id"]) in ("20261211", "20261213")]
    d2_day1_op_rids = {
        s["run_id"] for s in samples
        if s["device_id"] == "D2" and run_date_from_id(s["run_id"]) == "20261210"
        and s["y"] == 0 and s["run_id"] != "D2_20261210_B01_r003"
    }
    d2_day1_op_idx = [i for i, s in enumerate(samples_d2d1) if s["device_id"] == "D2" and s["run_id"] in d2_day1_op_rids and s["y"] == 0 and s.get("h_available", True)]

    d1_cal_b = baselines.fit_calibration([samples[i] for i in d1_ref_idx], protocol)
    d1_cal_p = fit_l2p_calibration([samples[i] for i in d1_ref_idx], mw_horizon=6)
    d1_day4_cal_b = baselines.fit_calibration([samples_d1d4[i] for i in d1_day4_ben_idx], protocol)
    d1_day4_cal_p = fit_l2p_calibration([samples_d1d4[i] for i in d1_day4_ben_idx], mw_horizon=6)
    d2_cal_b = baselines.fit_calibration([samples_d2d1[i] for i in d2_day1_op_idx], protocol)
    d2_cal_p = fit_l2p_calibration([samples_d2d1[i] for i in d2_day1_op_idx], mw_horizon=6)

    cached, ref_cached = {}, {}
    det_methods = ["L2_js_fusion", "L2p_core_mw", "L3b_ocsvm"]

    for reg_name, ds, ref_idx, cal_b, cal_p, target_idx in [
        ("D1_multiday_p1", samples_d1d4, d1_day4_ben_idx, d1_day4_cal_b, d1_day4_cal_p, d1_multiday_idx),
        ("D2_day23_zs", samples, d1_ref_idx, d1_cal_b, d1_cal_p, d2_day23_idx),
        ("D2_day23_recal", samples_d2d1, d2_day1_op_idx, d2_cal_b, d2_cal_p, d2_day23_idx),
        ("D2_zs_10h", samples, d1_ref_idx, d1_cal_b, d1_cal_p, d2_ext_idx),
        ("D1_multiday_rev_zs", samples_d2d1, d2_day1_op_idx, d2_cal_b, d2_cal_p, d1_multiday_idx),
    ]:
        ref_ben = [ds[i] for i in ref_idx]
        sub = [ds[i] for i in target_idx]
        X_all = build_feature_matched_tab(ds, cal_p)
        Xr, Xe = X_all[ref_idx], X_all[target_idx]
        for m in det_methods:
            if m == "L2p_core_mw":
                all_sc = score_l2p(ds, cal_p)
                sc = [all_sc[i] for i in target_idx]
                rsc = [all_sc[i] for i in ref_idx]
            elif m == "L3b_ocsvm":
                scaler = StandardScaler()
                Xrs = scaler.fit_transform(Xr)
                clf = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(Xrs)
                sc = (-clf.decision_function(scaler.transform(Xe))).tolist()
                rsc = (-clf.decision_function(Xrs)).tolist()
            else:
                arr, _ = baselines.score_dataset(ds, ref_ben, cal_b, m)
                sc = [arr[i] for i in target_idx]
                rsc = [arr[i] for i in ref_idx]
            y = [s["y"] for s in sub]
            hrs = sum(s["t_end"] - s["t_start"] for s in sub if s["y"] == 0) / 3600.0
            h_eff = max(1.0, hrs)
            t1 = metrics.tpr_at_fpr(y, sc, 1.0, h_eff)
            t10 = metrics.tpr_at_fpr(y, sc, 10.0, h_eff)
            ap = round(metrics.auprc(y, sc), 4)
            ref_ap = float(ref_lut[(reg_name, m)]["AUPRC"])
            assert abs(ap - ref_ap) <= 1e-4, f"Mismatch {reg_name} {m}: {ap} vs {ref_ap}"
            cached[(reg_name, m)] = (sub, sc, t1["tau"], t10["tau"])
            ref_cached[(reg_name, m)] = (ref_ben, rsc)

    print("[PASS] Verified 0.0000 AUPRC parity across L2, L2+, OC-SVM against table1_v5_fair_ladder.csv!")

    # 1. Run-level paired permutation tests
    perm_tests = {}
    print("\n=== 1. RUN-LEVEL PAIRED PERMUTATION TESTS (Independent Attack Runs) ===")
    for name, reg, mA, mB, idx_tau in [
        ("D2_ZS_L2p_vs_L2@1",     "D2_day23_zs",        "L2p_core_mw", "L2_js_fusion", 2),
        ("D2_ZS_L2p_vs_L2@10",    "D2_day23_zs",        "L2p_core_mw", "L2_js_fusion", 3),
        ("D2_ZS_L2p_vs_OCSVM@1",  "D2_day23_zs",        "L2p_core_mw", "L3b_ocsvm",    2),
        ("D2_Rec_L2p_vs_L2@10",   "D2_day23_recal",     "L2p_core_mw", "L2_js_fusion", 3),
        ("D2_Rec_OCSVM_vs_L2p@1", "D2_day23_recal",     "L3b_ocsvm",   "L2p_core_mw",  2),
        ("D1_P1_L2p_vs_L2@1",     "D1_multiday_p1",     "L2p_core_mw", "L2_js_fusion", 2),
        ("D1_RevZS_L2p_vs_L2@1",  "D1_multiday_rev_zs", "L2p_core_mw", "L2_js_fusion", 2),
        ("D2_10h_L2p_vs_L2@1",    "D2_zs_10h",          "L2p_core_mw", "L2_js_fusion", 2),
    ]:
        subA, scA, t1A, t10A = cached[(reg, mA)]
        _, scB, t1B, t10B = cached[(reg, mB)]
        tauA = t1A if idx_tau == 2 else t10A
        tauB = t1B if idx_tau == 2 else t10B
        res = run_level_paired_permutation(subA, scA, tauA, scB, tauB)
        perm_tests[name] = res
        print(f"  {name:24s} | n={res['n_attack_runs']:3d} runs | {res['mean_run_recall_A']:.3f} vs {res['mean_run_recall_B']:.3f} (diff={res['mean_diff_A_minus_B']:+.3f}) | W/L/T={res['wins_A']}/{res['wins_B']}/{res['ties']} | perm_p={res['perm_p_two_sided']:.5f} | sign_p={res['sign_p_exact']:.5f}")

    # 2. Run-level cluster bootstrap 95% CIs
    cluster_cis = {}
    print("\n=== 2. RUN-LEVEL CLUSTER BOOTSTRAP 95% CIs ===")
    for reg in ("D1_multiday_p1", "D2_day23_zs", "D2_day23_recal", "D1_multiday_rev_zs"):
        print(f"  --- {reg} ---")
        for m in det_methods:
            sub, sc, _, _ = cached[(reg, m)]
            ci = run_level_cluster_bootstrap_ci(sub, sc, n_boot=2000)
            cluster_cis[f"{reg}__{m}"] = ci
            print(f"    {m:14s} | ben={ci['n_benign_runs']:2d}, atk={ci['n_attack_runs']:3d} | AP={ci['AUPRC_run_ci95']} | ROC={ci['AUROC_run_ci95']} | @1={ci['TPR1_run_ci95']} | @10={ci['TPR10_run_ci95']}")

    # 3. Calibration-set threshold bootstrap CI (D2 Day-1 -> Day 2-3)
    cal_cis = {}
    print("\n=== 3. CALIBRATION THRESHOLD BOOTSTRAP (D2 Day-1 -> Day 2-3, q=0.999) ===")
    for m in det_methods:
        rsub, rsc = ref_cached[("D2_day23_recal", m)]
        esub, esc, _, _ = cached[("D2_day23_recal", m)]
        cci = cal_threshold_bootstrap(rsub, rsc, esub, esc, q=0.999, n_boot=1000)
        cal_cis[m] = cci
        print(f"  {m:14s} | cal_runs={cci['n_cal_runs']} | tau_CI={cci['tau_ci95']} | TPR_CI={cci['TPR_at_tau_ci95']} | FP/h_CI={cci['FP_per_h_at_tau_ci95']}")

    # 4. Low-prevalence reweighted Precision & FP/day across ALL 10 models
    prior_rows = low_prior_from_table1(ref_csv)
    print("\n=== 4. LOW-PREVALENCE REWEIGHTED PRECISION & FP/DAY (ALL MODELS) ===")
    for reg, bud in [("D2_zs_10h", 1.0), ("D2_day23_recal", 1.0), ("D2_day23_recal", 10.0), ("D1_multiday_p1", 1.0)]:
        print(f"  --- {reg} @ {bud:.0f} FP/h ---")
        for row in [r for r in prior_rows if r["regime"] == reg and r["budget_fp_h"] == bud and r["method"] in ("L2_js_fusion", "L2p_core_mw", "L3b_ocsvm", "L3c_mlp_ae", "L3d_gru_ae")]:
            print(f"    {row['method']:14s} | TPR={row['TPR']:.3f} FPR={row['FPR']:.4f} FP/d={row['FP_per_day']:5.1f} | Prec(1%)={row['Prec_pi_1pct']:.3f} | Prec(0.1%)={row['Prec_pi_0.1pct']:.3f}")

    out_json = ROOT / "results" / "eval_v5" / "run_level_stats_and_priors_v5.json"
    dump_json(out_json, {
        "paired_permutation_tests": perm_tests,
        "run_level_cluster_bootstrap_95ci": cluster_cis,
        "calibration_threshold_bootstrap_95ci": cal_cis,
        "low_prevalence_reweighted": prior_rows,
    })
    out_csv = ROOT / "results" / "eval_v5" / "table_low_prevalence_v5.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prior_rows[0].keys()))
        w.writeheader()
        w.writerows(prior_rows)
    print(f"\n[OK] Saved {out_json} and {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
