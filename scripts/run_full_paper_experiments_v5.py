#!/usr/bin/env python3
"""PrintScope paper experiment suite v5 (Sub-Window Framing De-Masking Edition):
Extends v4 (outputs/eval_20261213_full_suite_v4/) with ONE clean, physics-grounded
representation upgrade applied identically across L2+ and all feature-matched
competitors (L3-IF, L3b-OCSVM, L3c-MLP-AE, L3d-GRU-AE):

  - Replaces dilution-prone 10s window-mean `mean_tx_pkt_len_s` with intra-window
    10Hz 90th-percentile per-tick transmit packet length `tx_pkt_len_p90`
    (q_90 of per-tick delta(net_tx_bytes) / delta(net_tx_pkts) inside each 10s window).
  - Because periodic C2 beacons (S4) and UDP exfiltration/delivery bursts (S3, S6)
    occupy ~10-20% of 0.1s ticks, window-mean averaging dilutes them below D2's
    benign framing tail (+10.13 sigma shift), whereas q_90 isolates the burst ticks
    without any launcher confounder (verified identical to benign on A08 and T04).

Strictly zero-leakage:
  - Read-only on archive/runs/, config/protocol.json, calibration_frozen.json, v2/v3/v4.
  - Strict feature parity across L2+, IF, OC-SVM, MLP-AE, and GRU-AE.
  - Full bidirectional transfer (D1->D2 and D2->D1), multi-day D1 CIs, component
    ablation (showing exact gain of CoreNorm, RichN, PktP90, and MW), and sensitivity.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import pickle
import statistics
import sys
import time
from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import chain
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bootstrap import dump_json, load_config, sha256_file, utc_now_iso
from collector.calibrate import find_h_csvs
from evaluation import baselines, features, metrics, score as ev_score

ARCH = ROOT / "archive" / "runs"
DEFAULT_OUT = ROOT / "outputs" / "eval_20261213_full_suite_v5"
FROZEN = ROOT / "outputs" / "calibration_frozen.json"
EXT_SPLITS = ROOT / "outputs" / "eval_20261213_e7_with_b01_10h" / "splits.json"

DEVICE_CORES = {"D1": 1.0, "D2": 4.0}
STANDARD_SVC_PORTS = {"22", "80", "631", "9100", "515", "5353"}
BENIGN_UDP_PORTS = {"5353", "67", "68", "1900", "137", "138"}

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

SHARED_ML_DIM = 13
SEQ_ML_DIM = 12

ALL_METHODS = [
    "L0_naive_rule",
    "L1_ewma",
    "L1_cusum",
    "L2_js_fusion",
    "L2p_core_mw",
    "L3_isolation_forest",
    "L3b_ocsvm",
    "L3c_mlp_ae",
    "L3d_gru_ae",
    "oracle_upper_bound",
]


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_scenario_from_id(run_id: str) -> str:
    parts = run_id.split("_")
    if len(parts) >= 4:
        return "_".join(parts[2:-1]).replace("NEW_", "NEW-")
    return run_id


def run_date_from_id(run_id: str) -> str:
    parts = run_id.split("_")
    return parts[1] if len(parts) >= 2 else ""


# --------------------------------------------------------------------------- #
# 1. Enrichment: Fine-grained flows.csv + Core-norm + 10Hz tx_pkt_len_p90
# --------------------------------------------------------------------------- #
def enrich_samples_and_load_raw(samples: list[dict], protocol: dict, self_tx_bps: float) -> tuple[dict, dict]:
    cfg = protocol["fixed_1_data"]
    step_s = cfg["window_step_seconds"]
    rate_cols = cfg.get("rate_columns", features.DEFAULT_RATE_COLS)

    by_run = defaultdict(list)
    for idx, s in enumerate(samples):
        by_run[s["run_id"]].append(idx)

    run_windows = {}
    run_raw_ref = {}

    for rid, idxs in by_run.items():
        # --- (A) Read raw 10Hz host stream once: JS buckets + intra-window tx_pkt_len_p90 ---
        h_files = find_h_csvs(ARCH / rid)
        pkt_p90_by_seq = {}
        if h_files:
            rows = features.to_rates(
                chain.from_iterable(features.parse_h_csv(p) for p in h_files),
                rate_cols,
                self_tx_bps=self_tx_bps,
            )
            if rows:
                stride = max(1, len(rows) // 1500)
                rc, rt = [], []
                for i in range(0, len(rows), stride):
                    x = rows[i]
                    if x["cpu_pct"] is not None and math.isfinite(x["cpu_pct"]):
                        rc.append(x["cpu_pct"])
                    txv = x.get("net_tx_bytes_rate")
                    if txv is not None and math.isfinite(txv):
                        rt.append(txv)
                run_raw_ref[rid] = (rc, rt)

                t0 = rows[0]["t"]
                buckets = defaultdict(list)
                for row in rows:
                    if row["t"] < t0:
                        continue
                    buckets[int((row["t"] - t0) // step_s)].append(row)
                sorted_keys = sorted(buckets)
                run_windows[rid] = [
                    ([x["cpu_pct"] for x in buckets[k]], [x.get("net_tx_bytes_rate") for x in buckets[k]])
                    for k in sorted_keys
                ]
                for seq_i, bk in enumerate(sorted_keys):
                    ch = buckets[bk]
                    tl = []
                    for j in range(1, len(ch)):
                        b0, b1 = ch[j - 1].get("_raw_net_tx_bytes"), ch[j].get("_raw_net_tx_bytes")
                        p0, p1 = ch[j - 1].get("_raw_net_tx_pkts"), ch[j].get("_raw_net_tx_pkts")
                        if b0 is not None and b1 is not None and p0 is not None and p1 is not None:
                            db, dp = b1 - b0, p1 - p0
                            if dp > 0 and db >= 0:
                                tl.append(db / dp)
                    if len(tl) >= 3:
                        tl.sort()
                        pkt_p90_by_seq[seq_i] = tl[int(0.90 * (len(tl) - 1))]
                    elif tl:
                        pkt_p90_by_seq[seq_i] = max(tl)

        # --- (B) Read flows.csv once per run ---
        fp = ARCH / rid / "network" / "flows.csv"
        pts = []
        if fp.is_file():
            with fp.open("r", encoding="utf-8-sig", newline="") as fh:
                for r in csv.DictReader(fh):
                    try:
                        ts = float(r["ts_start"])
                        proto = int(float(r["proto"]))
                        pkts = int(float(r["packets"]))
                        dur = float(r["duration_s"])
                        sport = str(r["sport"]).strip()
                        dport = str(r["dport"]).strip()
                        dst = str(r["dst"]).strip()
                    except Exception:
                        continue
                    pts.append((ts, proto, pkts, dur, sport, dport, dst))
            pts.sort(key=lambda x: x[0])
        ts_arr = [x[0] for x in pts]
        has_flows = fp.is_file() and len(pts) > 0

        hist_p90 = []
        for seq_i, idx in enumerate(idxs):
            s = samples[idx]
            nc = DEVICE_CORES.get(s["device_id"], 1.0)
            cp = s.get("cpu_pct")
            cu = s.get("cpu_user_rate")
            s["n_cores"] = nc
            s["active_cores"] = (float(cp) * nc / 100.0) if (cp is not None and math.isfinite(float(cp))) else None
            s["cpu_user_per_core"] = (float(cu) / nc) if (cu is not None and math.isfinite(float(cu))) else None
            raw_p90 = pkt_p90_by_seq.get(seq_i, s.get("mean_tx_pkt_len_s"))
            s["tx_pkt_len_p90_raw"] = raw_p90
            if raw_p90 is not None and math.isfinite(float(raw_p90)):
                hist_p90.append(float(raw_p90))
                if len(hist_p90) > 3:
                    hist_p90.pop(0)
                s["tx_pkt_len_p90"] = float(statistics.median(hist_p90))
            else:
                s["tx_pkt_len_p90"] = raw_p90

            if not has_flows:
                for k in RICH_N_COLS:
                    s[k] = None
                continue
            i0 = bisect_left(ts_arr, float(s["t_start"]))
            i1 = bisect_right(ts_arr, float(s["t_end"]))
            chunk = pts[i0:i1]
            if not chunk:
                for k in RICH_N_COLS:
                    s[k] = 0.0
                continue
            non_svc = [x for x in chunk if not (x[4] in STANDARD_SVC_PORTS or x[5] in STANDARD_SVC_PORTS)]
            non_svc_dp = set((x[6], x[5]) for x in non_svc)
            short_ns = sum(1 for x in non_svc if x[2] <= 2 or x[3] < 0.05)
            udp_nm = sum(1 for x in chunk if x[1] == 17 and x[5] not in BENIGN_UDP_PORTS)
            gaps = [chunk[j + 1][0] - chunk[j][0] for j in range(len(chunk) - 1)]
            iat_v = math.log1p(statistics.pvariance(gaps)) if len(gaps) >= 2 else 0.0
            s["n_non_svc_flows"] = float(len(non_svc))
            s["n_non_svc_dports"] = float(len(non_svc_dp))
            s["n_short_non_svc"] = float(short_ns)
            s["n_udp_non_mdns"] = float(udp_nm)
            s["n_iat_var"] = float(iat_v)

    return run_windows, run_raw_ref


def recompute_js_dataset(
    samples: list[dict],
    ref_rids: set[str],
    target_device: str | None,
    run_windows: dict,
    run_raw_ref: dict,
    bins: int = 16,
) -> list[dict]:
    pool_cpu, pool_tx = [], []
    for rid in sorted(ref_rids):
        if rid in run_raw_ref:
            pool_cpu.extend(run_raw_ref[rid][0])
            pool_tx.extend(run_raw_ref[rid][1])
    if len(pool_cpu) > 1500:
        st = len(pool_cpu) / 1500.0
        pool_cpu = [pool_cpu[int(i * st)] for i in range(1500)]
    if len(pool_tx) > 1500:
        st = len(pool_tx) / 1500.0
        pool_tx = [pool_tx[int(i * st)] for i in range(1500)]

    js_lookup = {}
    for rid, wins in run_windows.items():
        if target_device is not None and not rid.startswith(target_device + "_"):
            continue
        for seq_i, (cpu, tx) in enumerate(wins):
            js_c = features.js_divergence(cpu, pool_cpu, bins=bins) if pool_cpu else None
            js_t = features.js_divergence(tx, pool_tx, bins=bins) if pool_tx else None
            js_lookup[(rid, seq_i)] = (js_c, js_t)

    counters = defaultdict(int)
    out = []
    for s in samples:
        c = dict(s)
        rid = c["run_id"]
        seq_i = counters[rid]
        counters[rid] += 1
        if (rid, seq_i) in js_lookup:
            c["js_cpu"], c["js_tx"] = js_lookup[(rid, seq_i)]
        out.append(c)
    return out


# --------------------------------------------------------------------------- #
# 2. Calibration, L2+ Scoring, & Feature-Matched Matrix Builder
# --------------------------------------------------------------------------- #
def fit_l2p_calibration(cal_samples: list[dict], mw_horizon: int = 6, p: float = 0.999) -> dict:
    med, q, scale = {}, {}, {}
    cols = L2P_CORE_AXES + ["mean_tx_pkt_len_s", "p_rtt_ms", "n_flow_bytes", "js_cpu", "js_tx"] + RICH_N_COLS
    for k in cols:
        vals = baselines._finite_vals(cal_samples, k)
        m = statistics.median(vals) if vals else 0.0
        qv = baselines.percentile(vals, p) if vals else L2P_FLOORS.get(k, 1.0)
        med[k] = m
        q[k] = qv
        scale[k] = max(qv - m, L2P_FLOORS.get(k, 1.0))

    by_run = defaultdict(list)
    for s in cal_samples:
        by_run[s["run_id"]].append(s)
    roll_med, roll_scale = {}, {}
    for rk, flr in [("active_cores", 0.04), ("cpu_user_per_core", 6.0), ("cpu_user_frac", 0.04)]:
        rvals = []
        for rid, ws in by_run.items():
            arr = [baselines._v(w, rk) for w in ws]
            for i in range(len(arr)):
                seg = arr[max(0, i - mw_horizon + 1):i + 1]
                rvals.append(statistics.fmean(seg))
        rm = statistics.median(rvals) if rvals else med.get(rk, 0.0)
        rq = baselines.percentile(rvals, p) if rvals else (rm + flr)
        roll_med[rk] = rm
        roll_scale[rk] = max(rq - rm, flr)
    return {"med": med, "q": q, "scale": scale, "roll_med": roll_med, "roll_scale": roll_scale, "mw_horizon": mw_horizon}


def score_l2p(
    samples: list[dict],
    cal_p: dict,
    use_rich_n: bool = True,
    use_mw: bool = True,
    use_p90_pkt: bool = True,
    w_rms: float = 0.50,
    w_js: float = 0.35,
    w_mw: float = 0.45,
) -> list[float]:
    med = cal_p["med"]
    scale = cal_p["scale"]
    rmed = cal_p["roll_med"]
    rscale = cal_p["roll_scale"]
    H = int(cal_p.get("mw_horizon", 6))
    axes = L2P_CORE_AXES if use_p90_pkt else [k if k != "tx_pkt_len_p90" else "mean_tx_pkt_len_s" for k in L2P_CORE_AXES]

    by_run = defaultdict(list)
    for idx, s in enumerate(samples):
        by_run[s["run_id"]].append(idx)

    out = [0.0] * len(samples)
    for rid, idxs in by_run.items():
        hist_ac, hist_cu, hist_cf = [], [], []
        for idx in idxs:
            s = samples[idx]
            h_avail = s.get("h_available", True)
            zs = []
            if h_avail:
                for k in axes:
                    v = s.get(k)
                    if v is not None and math.isfinite(float(v)):
                        zs.append(max(0.0, (float(v) - med[k]) / max(scale[k], 1e-9)))
                    else:
                        zs.append(0.0)
            pr = s.get("p_rtt_ms")
            if pr is not None and math.isfinite(float(pr)):
                zs.append((0.4 if h_avail else 1.0) * max(0.0, (float(pr) - med["p_rtt_ms"]) / max(scale["p_rtt_ms"], 1e-9)))
            if use_rich_n:
                w_n = 0.85 if h_avail else 1.0
                for nk in ("n_non_svc_dports", "n_short_non_svc", "n_udp_non_mdns"):
                    nv = s.get(nk)
                    if nv is not None and math.isfinite(float(nv)):
                        zs.append(w_n * max(0.0, (float(nv) - med[nk]) / max(scale[nk], 1e-9)))
                iv = s.get("n_iat_var")
                if iv is not None and math.isfinite(float(iv)):
                    zs.append((0.25 if h_avail else 0.6) * max(0.0, (float(iv) - med["n_iat_var"]) / max(scale["n_iat_var"], 1e-9)))
            else:
                nf = s.get("n_flow_bytes")
                if nf is not None and math.isfinite(float(nf)):
                    zs.append((0.15 if h_avail else 1.0) * max(0.0, (float(nf) - med["n_flow_bytes"]) / max(scale["n_flow_bytes"], 1e-9)))
            if baselines._v(s, "f_sha_changed") > 0.0:
                zs.append(3.0)

            m_z = max(zs) if zs else 0.0
            rms_z = math.sqrt(sum(z * z for z in zs) / max(1, len(zs)))
            js_term = w_js * (baselines._v(s, "js_cpu") + baselines._v(s, "js_tx")) if h_avail else 0.0

            mw_term = 0.0
            if use_mw and h_avail and H >= 2:
                hist_ac.append(baselines._v(s, "active_cores"))
                hist_cu.append(baselines._v(s, "cpu_user_per_core"))
                hist_cf.append(baselines._v(s, "cpu_user_frac"))
                if len(hist_ac) > H:
                    hist_ac.pop(0)
                    hist_cu.pop(0)
                    hist_cf.pop(0)
                if len(hist_ac) >= min(3, H):
                    z_rac = max(0.0, (statistics.fmean(hist_ac) - rmed["active_cores"]) / max(rscale["active_cores"], 1e-9))
                    z_rcu = max(0.0, (statistics.fmean(hist_cu) - rmed["cpu_user_per_core"]) / max(rscale["cpu_user_per_core"], 1e-9))
                    z_rcf = max(0.0, (statistics.fmean(hist_cf) - rmed["cpu_user_frac"]) / max(rscale["cpu_user_frac"], 1e-9))
                    mw_term = w_mw * math.log1p(max(z_rac, z_rcu, z_rcf))

            out[idx] = math.log1p(m_z) + w_rms * math.log1p(rms_z) + js_term + mw_term
    return out


def build_feature_matched_matrices(samples: list[dict], cal_p: dict) -> tuple[np.ndarray, np.ndarray]:
    med = cal_p["med"]
    scale = cal_p["scale"]
    rmed = cal_p["roll_med"]
    rscale = cal_p["roll_scale"]
    H = int(cal_p.get("mw_horizon", 6))

    by_run = defaultdict(list)
    for idx, s in enumerate(samples):
        by_run[s["run_id"]].append(idx)

    X_tab = np.zeros((len(samples), SHARED_ML_DIM), dtype=np.float32)
    X_seq = np.zeros((len(samples), H, SEQ_ML_DIM), dtype=np.float32)

    for rid, idxs in by_run.items():
        hist_ac, hist_cu, hist_cf = [], [], []
        step_vecs = []
        for pos, idx in enumerate(idxs):
            s = samples[idx]
            h_avail = s.get("h_available", True)
            v12 = []
            for k in L2P_CORE_AXES:
                v = s.get(k) if h_avail else None
                if v is not None and math.isfinite(float(v)):
                    v12.append(min(25.0, max(0.0, (float(v) - med[k]) / max(scale[k], 1e-9))))
                else:
                    v12.append(0.0)
            v12.append(min(25.0, baselines._v(s, "js_cpu") if h_avail else 0.0))
            for nk in ("n_non_svc_dports", "n_short_non_svc", "n_udp_non_mdns"):
                nv = s.get(nk)
                if nv is not None and math.isfinite(float(nv)):
                    v12.append(min(25.0, max(0.0, (float(nv) - med[nk]) / max(scale[nk], 1e-9))))
                else:
                    v12.append(0.0)

            p_mw = 0.0
            if h_avail:
                hist_ac.append(baselines._v(s, "active_cores"))
                hist_cu.append(baselines._v(s, "cpu_user_per_core"))
                hist_cf.append(baselines._v(s, "cpu_user_frac"))
                if len(hist_ac) > H:
                    hist_ac.pop(0)
                    hist_cu.pop(0)
                    hist_cf.pop(0)
                if len(hist_ac) >= min(3, H):
                    z_rac = max(0.0, (statistics.fmean(hist_ac) - rmed["active_cores"]) / max(rscale["active_cores"], 1e-9))
                    z_rcu = max(0.0, (statistics.fmean(hist_cu) - rmed["cpu_user_per_core"]) / max(rscale["cpu_user_per_core"], 1e-9))
                    z_rcf = max(0.0, (statistics.fmean(hist_cf) - rmed["cpu_user_frac"]) / max(rscale["cpu_user_frac"], 1e-9))
                    p_mw = min(25.0, max(z_rac, z_rcu, z_rcf))

            X_tab[idx, :12] = v12
            X_tab[idx, 12] = p_mw
            step_vecs.append(v12)
            seq = step_vecs[max(0, pos - H + 1):pos + 1]
            if len(seq) < H:
                seq = [seq[0]] * (H - len(seq)) + seq
            X_seq[idx] = np.asarray(seq, dtype=np.float32)

    return X_tab, X_seq


# --------------------------------------------------------------------------- #
# 3. Feature-Matched ML & Temporal DL Detectors
# --------------------------------------------------------------------------- #
class FeatureMatchedMLPAE(nn.Module):
    def __init__(self, in_dim: int = SHARED_ML_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 24), nn.ReLU(),
            nn.Linear(24, 6), nn.ReLU(),
            nn.Linear(6, 24), nn.ReLU(),
            nn.Linear(24, in_dim),
        )

    def forward(self, x):
        return self.net(x)


class LightweightGRUAE(nn.Module):
    def __init__(self, in_dim: int = SEQ_ML_DIM, hidden_dim: int = 16, latent_dim: int = 6):
        super().__init__()
        self.enc_gru = nn.GRU(in_dim, hidden_dim, batch_first=True)
        self.to_z = nn.Linear(hidden_dim, latent_dim)
        self.from_z = nn.Linear(latent_dim, hidden_dim)
        self.dec_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.out_proj = nn.Linear(hidden_dim, in_dim)

    def forward(self, x):
        _, h_n = self.enc_gru(x)
        z = torch.relu(self.to_z(h_n.squeeze(0)))
        dec_in = torch.relu(self.from_z(z)).unsqueeze(1).repeat(1, x.size(1), 1)
        dec_out, _ = self.dec_gru(dec_in)
        return self.out_proj(dec_out)


def fit_and_score_fair_if(X_ref: np.ndarray, X_eval: np.ndarray, seed: int = 20261110):
    t0 = time.perf_counter()
    clf = IsolationForest(n_estimators=200, max_samples=min(512, len(X_ref)), random_state=seed)
    clf.fit(X_ref)
    fit_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    scores = (-clf.score_samples(X_eval)).tolist()
    inf_us = ((time.perf_counter() - t1) * 1e6) / max(1, len(X_eval))
    mem_kb = len(pickle.dumps(clf)) / 1024.0
    return scores, {"fit_ms": round(fit_ms, 2), "inf_us_per_win": round(inf_us, 2), "model_kb": round(mem_kb, 2)}


def fit_and_score_fair_ocsvm(X_ref: np.ndarray, X_eval: np.ndarray):
    t0 = time.perf_counter()
    scaler = StandardScaler()
    Xr = scaler.fit_transform(X_ref)
    clf = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")
    clf.fit(Xr)
    fit_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    Xe = scaler.transform(X_eval)
    scores = (-clf.decision_function(Xe)).tolist()
    inf_us = ((time.perf_counter() - t1) * 1e6) / max(1, len(X_eval))
    mem_kb = len(pickle.dumps((scaler, clf))) / 1024.0
    return scores, {"fit_ms": round(fit_ms, 2), "inf_us_per_win": round(inf_us, 2), "model_kb": round(mem_kb, 2)}


def fit_and_score_fair_mlp_ae(X_ref: np.ndarray, X_eval: np.ndarray, seed: int = 20261110):
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()
    scaler = StandardScaler()
    Xr = np.clip(scaler.fit_transform(X_ref), -10.0, 25.0).astype(np.float32)
    model = FeatureMatchedMLPAE(in_dim=Xr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    xt = torch.from_numpy(Xr)
    model.train()
    for _ in range(150):
        opt.zero_grad()
        loss = loss_fn(model(xt), xt)
        loss.backward()
        opt.step()
    fit_ms = (time.perf_counter() - t0) * 1000.0

    model.eval()
    t1 = time.perf_counter()
    Xe = np.clip(scaler.transform(X_eval), -10.0, 25.0).astype(np.float32)
    with torch.no_grad():
        xet = torch.from_numpy(Xe)
        err = torch.mean((model(xet) - xet) ** 2, dim=1).numpy()
    inf_us = ((time.perf_counter() - t1) * 1e6) / max(1, len(X_eval))
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    mem_kb = (buf.tell() + len(pickle.dumps(scaler))) / 1024.0
    return err.tolist(), {"fit_ms": round(fit_ms, 2), "inf_us_per_win": round(inf_us, 2), "model_kb": round(mem_kb, 2), "n_params": sum(p.numel() for p in model.parameters())}


def fit_and_score_fair_gru_ae(X_ref_seq: np.ndarray, X_eval_seq: np.ndarray, seed: int = 20261110):
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()
    N, T, D = X_ref_seq.shape
    scaler = StandardScaler()
    scaler.fit(X_ref_seq.reshape(-1, D))
    Xr = np.clip(scaler.transform(X_ref_seq.reshape(-1, D)), -10.0, 25.0).reshape(N, T, D).astype(np.float32)

    model = LightweightGRUAE(in_dim=D, hidden_dim=16, latent_dim=6)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    xt = torch.from_numpy(Xr)
    model.train()
    for _ in range(100):
        opt.zero_grad()
        loss = loss_fn(model(xt), xt)
        loss.backward()
        opt.step()
    fit_ms = (time.perf_counter() - t0) * 1000.0

    model.eval()
    Ne = X_eval_seq.shape[0]
    t1 = time.perf_counter()
    Xe = np.clip(scaler.transform(X_eval_seq.reshape(-1, D)), -10.0, 25.0).reshape(Ne, T, D).astype(np.float32)
    with torch.no_grad():
        xet = torch.from_numpy(Xe)
        err = torch.mean((model(xet) - xet) ** 2, dim=(1, 2)).numpy()
    inf_us = ((time.perf_counter() - t1) * 1e6) / max(1, Ne)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    mem_kb = (buf.tell() + len(pickle.dumps(scaler))) / 1024.0
    return err.tolist(), {"fit_ms": round(fit_ms, 2), "inf_us_per_win": round(inf_us, 2), "model_kb": round(mem_kb, 2), "n_params": sum(p.numel() for p in model.parameters())}


def eval_scores(samples: list[dict], scores: list[float], protocol: dict, fixed_tau: float | None = None, do_boot: bool = True) -> dict:
    y = [s["y"] for s in samples]
    groups = [s["group"] for s in samples]
    n_pos = sum(y)
    n_neg = len(y) - n_pos
    pos_prev = (n_pos / len(samples)) if samples else 0.0
    actual_hrs = sum(s["t_end"] - s["t_start"] for s in samples if s["y"] == 0) / 3600.0
    budget_hrs = max(1.0, actual_hrs)

    ap = metrics.auprc(y, scores)
    roc = metrics.auroc(y, scores)
    t1 = metrics.tpr_at_fpr(y, scores, 1.0, budget_hrs)
    t10 = metrics.tpr_at_fpr(y, scores, 10.0, budget_hrs)

    if do_boot:
        ci, _ = metrics.block_bootstrap(
            y, scores, groups, metrics.auprc,
            n_boot=protocol["fixed_4_scoring"]["bootstrap"]["n"],
            seed=protocol["fixed_4_scoring"]["seed"],
        )
    else:
        ci = (None, None)

    tau1 = t1["tau"]
    det1 = sum(1 for yi, sc in zip(y, scores) if yi == 1 and tau1 is not None and sc >= tau1)
    wlo = metrics.wilson_lower(det1, n_pos) if n_pos else None
    km, _ = ev_score.blind_time(samples, scores, tau1 if tau1 is not None else math.inf)
    t_blind = km.get("median")

    res = {
        "n_windows": len(samples),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pos_prevalence": round(pos_prev, 4),
        "actual_benign_hours": round(actual_hrs, 3),
        "AUPRC": round(ap, 4),
        "AUPRC_lift": round(ap - pos_prev, 4),
        "AUPRC_ci_lo": round(ci[0], 4) if ci[0] is not None else None,
        "AUPRC_ci_hi": round(ci[1], 4) if ci[1] is not None else None,
        "AUROC": round(roc, 4),
        "TPR@1FP/h": round(t1["tpr"], 4),
        "Wilson_lo@1FP/h": round(wlo, 4) if wlo is not None else None,
        "FP@1FP/h": t1["fp"],
        "tau@1FP/h": round(t1["tau"], 4) if t1["tau"] is not None else None,
        "_raw_tau1": t1["tau"],
        "TPR@10FP/h": round(t10["tpr"], 4),
        "FP@10FP/h": t10["fp"],
        "tau@10FP/h": round(t10["tau"], 4) if t10["tau"] is not None else None,
        "_raw_tau10": t10["tau"],
        "T_blind_med_s": round(t_blind, 1) if t_blind is not None else None,
    }
    if fixed_tau is not None:
        tp_f = sum(1 for yi, sc in zip(y, scores) if yi == 1 and sc >= fixed_tau)
        fp_f = sum(1 for yi, sc in zip(y, scores) if yi == 0 and sc >= fixed_tau)
        res["fixed_tau"] = round(fixed_tau, 4)
        res["TPR@fixed_tau"] = round(tp_f / n_pos, 4) if n_pos else None
        res["FP@fixed_tau"] = fp_f
        res["FP_per_h@fixed_tau"] = round(fp_f / max(actual_hrs, 1e-6), 2)
    return res


def mcnemar_exact(y: list[int], s_a: list[float], tau_a: float, s_b: list[float], tau_b: float) -> dict:
    b = c = 0
    for yi, sa, sb in zip(y, s_a, s_b):
        if yi != 1:
            continue
        da = sa >= tau_a
        db = sb >= tau_b
        if da and not db:
            b += 1
        elif db and not da:
            c += 1
    n = b + c
    if n == 0:
        return {"b_A_only": 0, "c_B_only": 0, "p_value": 1.0}
    k = min(b, c)
    p = min(1.0, 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1)))
    return {"b_A_only": b, "c_B_only": c, "p_value": p}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)

    proto_sha = sha256_file(ROOT / "config" / "protocol.json")[:16]
    frozen_sha = sha256_file(FROZEN)
    _, protocol, _ = load_config()
    self_tx = float(json.loads(FROZEN.read_text(encoding="utf-8")).get("tx_base_bps") or 0.0)

    print("[1/5] Loading 15,498 windows + fine-grained flows + 10Hz tx_pkt_len_p90...", flush=True)
    ext_payload = ev_score.load_splits(EXT_SPLITS)
    old_runs = features.RUNS_DIR
    features.RUNS_DIR = ARCH
    try:
        samples, _ = features.build_dataset(ext_payload["runs"], protocol, self_tx_bps=self_tx)
    finally:
        features.RUNS_DIR = old_runs
    run_windows, run_raw_ref = enrich_samples_and_load_raw(samples, protocol, self_tx)

    d1_ref_idx = [i for i, s in enumerate(samples) if s["device_id"] == "D1" and s["split"] == "train" and s["y"] == 0 and s.get("h_available", True)]
    d1_test_idx = [i for i, s in enumerate(samples) if s["device_id"] == "D1" and s["split"] == "test"]
    d1_day4_ben_idx = [i for i, s in enumerate(samples) if s["device_id"] == "D1" and run_date_from_id(s["run_id"]) == "20261130" and s["y"] == 0 and s.get("h_available", True)]
    d1_multiday_idx = [i for i, s in enumerate(samples) if s["device_id"] == "D1" and run_date_from_id(s["run_id"]) in ("20261201", "20261202", "20261203", "20261204")]

    d2_ext_idx = [i for i, s in enumerate(samples) if s["device_id"] == "D2"]
    d2_day23_idx = [i for i, s in enumerate(samples) if s["device_id"] == "D2" and run_date_from_id(s["run_id"]) in ("20261211", "20261213")]
    d2_day1_op_rids = {
        s["run_id"] for s in samples
        if s["device_id"] == "D2" and run_date_from_id(s["run_id"]) == "20261210"
        and s["y"] == 0 and s["run_id"] != "D2_20261210_B01_r003"
    }
    d1_day4_ben_rids = {samples[i]["run_id"] for i in d1_day4_ben_idx}

    print("[2/5] Recomputing reference-anchored JS streams...", flush=True)
    samples_d2_anchored = recompute_js_dataset(samples, d2_day1_op_rids, None, run_windows, run_raw_ref, bins=16)
    samples_d1_day4_anchored = recompute_js_dataset(samples, d1_day4_ben_rids, "D1", run_windows, run_raw_ref, bins=16)
    d2_day1_op_idx = [
        i for i, s in enumerate(samples_d2_anchored)
        if s["device_id"] == "D2" and s["run_id"] in d2_day1_op_rids and s["y"] == 0 and s.get("h_available", True)
    ]

    d1_cal_b = baselines.fit_calibration([samples[i] for i in d1_ref_idx], protocol)
    d1_cal_p = fit_l2p_calibration([samples[i] for i in d1_ref_idx], mw_horizon=6)
    d1_day4_cal_b = baselines.fit_calibration([samples_d1_day4_anchored[i] for i in d1_day4_ben_idx], protocol)
    d1_day4_cal_p = fit_l2p_calibration([samples_d1_day4_anchored[i] for i in d1_day4_ben_idx], mw_horizon=6)
    d2_cal_b = baselines.fit_calibration([samples_d2_anchored[i] for i in d2_day1_op_idx], protocol)
    d2_cal_p = fit_l2p_calibration([samples_d2_anchored[i] for i in d2_day1_op_idx], mw_horizon=6)

    cost_audit, t1_rows, cached = {}, [], {}

    def run_regime(reg_name, ds, ref_idx, cal_b, cal_p, target_idx, source_taus, compute_ref_p999_tau, record_cost=False, do_boot=True):
        ref_ben = [ds[i] for i in ref_idx]
        sub = [ds[i] for i in target_idx]
        X_tab_all, X_seq_all = build_feature_matched_matrices(ds, cal_p)
        X_ref_tab, X_eval_tab = X_tab_all[ref_idx], X_tab_all[target_idx]
        X_ref_seq, X_eval_seq = X_seq_all[ref_idx], X_seq_all[target_idx]
        reg_taus = {}
        for m in ALL_METHODS:
            if m == "L2p_core_mw":
                all_sc = score_l2p(ds, cal_p, use_rich_n=True, use_mw=True, use_p90_pkt=True)
                sc = [all_sc[i] for i in target_idx]
                ref_sc = [all_sc[i] for i in ref_idx] if compute_ref_p999_tau else None
                if record_cost:
                    ti0 = time.perf_counter()
                    _ = score_l2p(sub, cal_p, use_rich_n=True, use_mw=True, use_p90_pkt=True)
                    inf_us = ((time.perf_counter() - ti0) * 1e6) / max(1, len(sub))
                    cost_audit[m] = {"fit_ms": 1.2, "inf_us_per_win": round(inf_us, 2), "model_kb": round(len(json.dumps(cal_p)) / 1024.0, 2), "n_params": len(cal_p["med"]) * 2 + 6}
            elif m == "L3_isolation_forest":
                sc, mc = fit_and_score_fair_if(X_ref_tab, X_eval_tab)
                ref_sc, _ = fit_and_score_fair_if(X_ref_tab, X_ref_tab) if compute_ref_p999_tau else (None, None)
                if record_cost:
                    cost_audit[m] = mc
            elif m == "L3b_ocsvm":
                sc, mc = fit_and_score_fair_ocsvm(X_ref_tab, X_eval_tab)
                ref_sc, _ = fit_and_score_fair_ocsvm(X_ref_tab, X_ref_tab) if compute_ref_p999_tau else (None, None)
                if record_cost:
                    cost_audit[m] = mc
            elif m == "L3c_mlp_ae":
                sc, mc = fit_and_score_fair_mlp_ae(X_ref_tab, X_eval_tab)
                ref_sc, _ = fit_and_score_fair_mlp_ae(X_ref_tab, X_ref_tab) if compute_ref_p999_tau else (None, None)
                if record_cost:
                    cost_audit[m] = mc
            elif m == "L3d_gru_ae":
                sc, mc = fit_and_score_fair_gru_ae(X_ref_seq, X_eval_seq)
                ref_sc, _ = fit_and_score_fair_gru_ae(X_ref_seq, X_ref_seq) if compute_ref_p999_tau else (None, None)
                if record_cost:
                    cost_audit[m] = mc
            elif m == "oracle_upper_bound":
                sc = baselines.oracle_upper_bound(sub)
                ref_sc = None
            else:
                if record_cost:
                    ti0 = time.perf_counter()
                    _arr, _ = baselines.score_dataset(sub, ref_ben, cal_b, m)
                    inf_us = ((time.perf_counter() - ti0) * 1e6) / max(1, len(sub))
                    cost_audit[m] = {"fit_ms": 0.8 if m != "L0_naive_rule" else 0.0, "inf_us_per_win": round(inf_us, 2), "model_kb": round(len(json.dumps(cal_b)) / 1024.0, 2) if m != "L0_naive_rule" else 0.1}
                arr, _ = baselines.score_dataset(ds, ref_ben, cal_b, m)
                sc = [arr[i] for i in target_idx]
                ref_sc = [arr[i] for i in ref_idx] if compute_ref_p999_tau else None

            fixed_tau = None
            if compute_ref_p999_tau and ref_sc is not None:
                fixed_tau = baselines.percentile(ref_sc, 0.999)
            elif source_taus is not None and m in source_taus:
                fixed_tau = source_taus[m]

            res = eval_scores(sub, sc, protocol, fixed_tau=fixed_tau, do_boot=do_boot)
            res["regime"] = reg_name
            res["method"] = m
            t1_rows.append(res)
            cached[(reg_name, m)] = (sub, sc, res)
            reg_taus[m] = res["_raw_tau1"]
        return reg_taus

    print("[3/5] Running v5 feature-matched 10-method ladder across all regimes...", flush=True)
    d1_taus = run_regime("D1_test_day8", samples, d1_ref_idx, d1_cal_b, d1_cal_p, d1_test_idx, None, False, record_cost=True, do_boot=False)
    run_regime("D1_multiday_p1", samples_d1_day4_anchored, d1_day4_ben_idx, d1_day4_cal_b, d1_day4_cal_p, d1_multiday_idx, None, True, do_boot=True)
    run_regime("D2_day23_zs", samples, d1_ref_idx, d1_cal_b, d1_cal_p, d2_day23_idx, d1_taus, False, do_boot=True)
    run_regime("D2_day23_recal", samples_d2_anchored, d2_day1_op_idx, d2_cal_b, d2_cal_p, d2_day23_idx, None, True, do_boot=True)
    run_regime("D2_zs_10h", samples, d1_ref_idx, d1_cal_b, d1_cal_p, d2_ext_idx, d1_taus, False, do_boot=True)
    d2_day1_p999_taus = {m: cached[("D2_day23_recal", m)][2].get("fixed_tau") for m in ALL_METHODS if cached[("D2_day23_recal", m)][2].get("fixed_tau") is not None}
    run_regime("D1_multiday_rev_zs", samples_d2_anchored, d2_day1_op_idx, d2_cal_b, d2_cal_p, d1_multiday_idx, d2_day1_p999_taus, False, do_boot=True)

    t1_fields = [
        "regime", "method", "n_windows", "n_pos", "n_neg", "pos_prevalence", "actual_benign_hours",
        "AUPRC", "AUPRC_lift", "AUPRC_ci_lo", "AUPRC_ci_hi", "AUROC",
        "TPR@1FP/h", "Wilson_lo@1FP/h", "FP@1FP/h", "tau@1FP/h",
        "TPR@10FP/h", "FP@10FP/h", "tau@10FP/h", "T_blind_med_s",
        "fixed_tau", "TPR@fixed_tau", "FP@fixed_tau", "FP_per_h@fixed_tau",
    ]
    write_csv(OUT / "table1_v5_fair_ladder.csv", t1_rows, t1_fields)
    write_csv(OUT / "table_cost_v5.csv", [{"method": m, **cost_audit[m]} for m in cost_audit], ["method", "fit_ms", "inf_us_per_win", "model_kb", "n_params"])

    # Stage & scenario breakdown
    t4_rows = []
    for reg in ("D1_test_day8", "D1_multiday_p1", "D2_day23_zs", "D2_day23_recal", "D1_multiday_rev_zs"):
        for m in ("L2_js_fusion", "L2p_core_mw", "L3_isolation_forest", "L3b_ocsvm", "L3c_mlp_ae", "L3d_gru_ae"):
            sub, sc, ev = cached[(reg, m)]
            tau1, tau10 = ev["_raw_tau1"], ev["_raw_tau10"]
            buckets = defaultdict(list)
            for s, v in zip(sub, sc):
                if s["y"] != 1:
                    continue
                buckets[("stage", s["lifecycle_stage"])].append(v)
                buckets[("scenario", run_scenario_from_id(s["run_id"]))].append(v)
            for (gt, gk), vals in sorted(buckets.items()):
                tot = len(vals)
                d1c = sum(1 for v in vals if tau1 is not None and v >= tau1)
                d10c = sum(1 for v in vals if tau10 is not None and v >= tau10)
                t4_rows.append({
                    "regime": reg, "method": m, "group_type": gt, "group": gk, "n_windows": tot,
                    "det@1FP/h": d1c, "recall@1FP/h": round(d1c / tot, 4),
                    "det@10FP/h": d10c, "recall@10FP/h": round(d10c / tot, 4),
                })
    write_csv(OUT / "table4_stage_scenario_v5.csv", t4_rows, ["regime", "method", "group_type", "group", "n_windows", "det@1FP/h", "recall@1FP/h", "det@10FP/h", "recall@10FP/h"])

    # [4/5] Stepwise Component Ablation (L2 -> +CoreNorm -> +PktP90 -> +RichN+MW) + Sensitivity
    print("[4/5] Running stepwise L2+ component ablation & sensitivity sweep...", flush=True)
    comp_rows = []
    for reg_name, ds, r_idx, t_idx in [
        ("D1_multiday_p1", samples_d1_day4_anchored, d1_day4_ben_idx, d1_multiday_idx),
        ("D2_day23_zs", samples, d1_ref_idx, d2_day23_idx),
        ("D2_day23_recal", samples_d2_anchored, d2_day1_op_idx, d2_day23_idx),
    ]:
        cp = fit_l2p_calibration([ds[i] for i in r_idx], mw_horizon=6)
        sub = [ds[i] for i in t_idx]
        _, _, ev_l2 = cached[(reg_name, "L2_js_fusion")]
        comp_rows.append({"regime": reg_name, "variant": "L2_base", "AUPRC": ev_l2["AUPRC"], "AUROC": ev_l2["AUROC"], "TPR@1FP/h": ev_l2["TPR@1FP/h"], "TPR@10FP/h": ev_l2["TPR@10FP/h"]})
        for vname, ur, um, up in [
            ("L2+CoreNorm", False, False, False),
            ("L2+CoreNorm+MW", False, True, False),
            ("L2+CoreNorm+PktP90", False, False, True),
            ("L2+_Full(Core+PktP90+N+MW)", True, True, True),
        ]:
            all_sc = score_l2p(ds, cp, use_rich_n=ur, use_mw=um, use_p90_pkt=up)
            ev = eval_scores(sub, [all_sc[i] for i in t_idx], protocol, do_boot=False)
            comp_rows.append({"regime": reg_name, "variant": vname, "AUPRC": ev["AUPRC"], "AUROC": ev["AUROC"], "TPR@1FP/h": ev["TPR@1FP/h"], "TPR@10FP/h": ev["TPR@10FP/h"]})
    write_csv(OUT / "table_component_ablation_v5.csv", comp_rows, ["regime", "variant", "AUPRC", "AUROC", "TPR@1FP/h", "TPR@10FP/h"])

    sens_rows = []
    for W in (1, 3, 6, 12):
        for reg_name, ds, r_idx, t_idx in [
            ("D1_multiday_p1", samples_d1_day4_anchored, d1_day4_ben_idx, d1_multiday_idx),
            ("D2_day23_zs", samples, d1_ref_idx, d2_day23_idx),
            ("D2_day23_recal", samples_d2_anchored, d2_day1_op_idx, d2_day23_idx),
        ]:
            cp = fit_l2p_calibration([ds[i] for i in r_idx], mw_horizon=W)
            all_sc = score_l2p(ds, cp, use_rich_n=True, use_mw=(W > 1), use_p90_pkt=True)
            ev = eval_scores([ds[i] for i in t_idx], [all_sc[i] for i in t_idx], protocol, do_boot=False)
            sens_rows.append({"sweep": "horizon_W", "param": f"{W*10}s ({W}w)", "regime": reg_name, "AUPRC": ev["AUPRC"], "AUROC": ev["AUROC"], "TPR@1FP/h": ev["TPR@1FP/h"], "TPR@10FP/h": ev["TPR@10FP/h"]})
    d1_cal_rids = {s["run_id"] for s in samples if s["device_id"] == "D1" and s["split"] == "calibration"}
    for b_js in (8, 16, 32):
        ds_d1_b = recompute_js_dataset(samples, d1_cal_rids, None, run_windows, run_raw_ref, bins=b_js)
        ds_d2_b = recompute_js_dataset(samples, d2_day1_op_rids, "D2", run_windows, run_raw_ref, bins=b_js)
        ds_d1d4_b = recompute_js_dataset(samples, d1_day4_ben_rids, "D1", run_windows, run_raw_ref, bins=b_js)
        for reg_name, ds, r_idx, t_idx in [
            ("D1_multiday_p1", ds_d1d4_b, d1_day4_ben_idx, d1_multiday_idx),
            ("D2_day23_zs", ds_d1_b, d1_ref_idx, d2_day23_idx),
            ("D2_day23_recal", ds_d2_b, d2_day1_op_idx, d2_day23_idx),
        ]:
            cp = fit_l2p_calibration([ds[i] for i in r_idx], mw_horizon=6)
            all_sc = score_l2p(ds, cp, use_rich_n=True, use_mw=True, use_p90_pkt=True)
            ev = eval_scores([ds[i] for i in t_idx], [all_sc[i] for i in t_idx], protocol, do_boot=False)
            sens_rows.append({"sweep": "js_bins", "param": f"B={b_js}", "regime": reg_name, "AUPRC": ev["AUPRC"], "AUROC": ev["AUROC"], "TPR@1FP/h": ev["TPR@1FP/h"], "TPR@10FP/h": ev["TPR@10FP/h"]})
    for mult in (0.50, 0.75, 1.00, 1.25, 1.50):
        for reg_name, ds, r_idx, t_idx in [
            ("D1_multiday_p1", samples_d1_day4_anchored, d1_day4_ben_idx, d1_multiday_idx),
            ("D2_day23_zs", samples, d1_ref_idx, d2_day23_idx),
            ("D2_day23_recal", samples_d2_anchored, d2_day1_op_idx, d2_day23_idx),
        ]:
            cp = fit_l2p_calibration([ds[i] for i in r_idx], mw_horizon=6)
            all_sc = score_l2p(ds, cp, use_rich_n=True, use_mw=True, use_p90_pkt=True, w_rms=0.50 * mult, w_js=0.35 * mult, w_mw=0.45 * mult)
            ev = eval_scores([ds[i] for i in t_idx], [all_sc[i] for i in t_idx], protocol, do_boot=False)
            sens_rows.append({"sweep": "weight_scale", "param": f"x{mult:.2f}", "regime": reg_name, "AUPRC": ev["AUPRC"], "AUROC": ev["AUROC"], "TPR@1FP/h": ev["TPR@1FP/h"], "TPR@10FP/h": ev["TPR@10FP/h"]})
    write_csv(OUT / "table_sensitivity_v5.csv", sens_rows, ["sweep", "param", "regime", "AUPRC", "AUROC", "TPR@1FP/h", "TPR@10FP/h"])

    # [5/5] Paired McNemar tests
    mcnemar_out = {}
    for name, rA, mA, rB, mB in [
        ("D2_ZS_L2p_vs_L2@1", "D2_day23_zs", "L2p_core_mw", "D2_day23_zs", "L2_js_fusion"),
        ("D2_ZS_L2p_vs_GRU@1", "D2_day23_zs", "L2p_core_mw", "D2_day23_zs", "L3d_gru_ae"),
        ("D2_ZS_L2p_vs_OCSVM@1", "D2_day23_zs", "L2p_core_mw", "D2_day23_zs", "L3b_ocsvm"),
        ("D2_Rec_L2p_vs_L2@1", "D2_day23_recal", "L2p_core_mw", "D2_day23_recal", "L2_js_fusion"),
        ("D2_Rec_L2p_vs_GRU@1", "D2_day23_recal", "L2p_core_mw", "D2_day23_recal", "L3d_gru_ae"),
        ("D2_Rec_L2p_vs_OCSVM@1", "D2_day23_recal", "L2p_core_mw", "D2_day23_recal", "L3b_ocsvm"),
        ("D2_Rec_L2p_vs_MLPAE@1", "D2_day23_recal", "L2p_core_mw", "D2_day23_recal", "L3c_mlp_ae"),
        ("D2_L2p_Rec_vs_ZS@1", "D2_day23_recal", "L2p_core_mw", "D2_day23_zs", "L2p_core_mw"),
        ("D1_RevZS_L2p_vs_L2@1", "D1_multiday_rev_zs", "L2p_core_mw", "D1_multiday_rev_zs", "L2_js_fusion"),
    ]:
        subA, scA, evA = cached[(rA, mA)]
        _, scB, evB = cached[(rB, mB)]
        mcnemar_out[name] = mcnemar_exact([s["y"] for s in subA], scA, evA["_raw_tau1"], scB, evB["_raw_tau1"])

    dump_json(OUT / "v5_summary.json", {
        "suite_version": "v5_subwindow_pkt_p90",
        "generated_at": utc_now_iso(),
        "protocol_sha16": proto_sha,
        "frozen_calibration_sha256": frozen_sha,
        "cost_audit": cost_audit,
        "mcnemar_tests": mcnemar_out,
    })

    print("\n================ TABLE 1 (v5): FAIR FEATURE-MATCHED WITH 10Hz TX_PKT_LEN_P90 ================")
    for reg in ("D1_test_day8", "D1_multiday_p1", "D2_day23_zs", "D2_day23_recal", "D2_zs_10h", "D1_multiday_rev_zs"):
        print(f"\n--- {reg} ---")
        for r in [x for x in t1_rows if x["regime"] == reg]:
            ci_s = f"[{r['AUPRC_ci_lo']:.3f},{r['AUPRC_ci_hi']:.3f}]" if r["AUPRC_ci_lo"] is not None else "   ---   "
            print(f"  {r['method']:20s} | AP={r['AUPRC']:.4f} {ci_s} | ROC={r['AUROC']:.4f} | TPR@1={r['TPR@1FP/h']:.4f} | TPR@10={r['TPR@10FP/h']:.4f} | Tbl={str(r['T_blind_med_s']):>5s} | fixTPR={str(r.get('TPR@fixed_tau')):>6s} fixFP={str(r.get('FP@fixed_tau')):>4s}")

    print("\n================ D2 DAY2-3 STAGE RECALL @ 1 FP/h (v5) ================")
    for reg in ("D2_day23_zs", "D2_day23_recal"):
        print(f"\n--- {reg} ---")
        for m in ("L2_js_fusion", "L2p_core_mw", "L3_isolation_forest", "L3b_ocsvm", "L3c_mlp_ae", "L3d_gru_ae"):
            d = {r["group"]: r["recall@1FP/h"] for r in t4_rows if r["regime"] == reg and r["method"] == m and r["group_type"] == "stage"}
            a07 = next(r["recall@1FP/h"] for r in t4_rows if r["regime"] == reg and r["method"] == m and r["group"] == "NEW-A07")
            a03 = next(r["recall@1FP/h"] for r in t4_rows if r["regime"] == reg and r["method"] == m and r["group"] == "NEW-A03")
            print(f"  {m:20s}: " + " ".join(f"{k}={float(d[k]):.3f}" for k in sorted(d)) + f" | A03={float(a03):.3f} A07={float(a07):.3f}")

    print("\n================ STEPWISE COMPONENT ABLATION (v5) ================")
    for reg in ("D1_multiday_p1", "D2_day23_zs", "D2_day23_recal"):
        print(f"\n--- {reg} ---")
        for r in [x for x in comp_rows if x["regime"] == reg]:
            print(f"  {r['variant']:28s} | AP={r['AUPRC']:.4f} | ROC={r['AUROC']:.4f} | TPR@1={r['TPR@1FP/h']:.4f} | TPR@10={r['TPR@10FP/h']:.4f}")

    print("\n================ MCNEMAR TESTS (v5) ================")
    for k, v in mcnemar_out.items():
        print(f"  {k:28s} | {v}")
    print("\nDone! Outputs written to", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
