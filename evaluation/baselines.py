#!/usr/bin/env python3
"""Baseline ladder for the unified evaluation protocol.

L0 naive rule      - the control every fusion method must beat
L1 EWMA / CUSUM    - classical change detection
L2 JS fusion       - bounded divergence fusion, NO multiplicative semantic gate
L3 IsolationForest - optional sklearn enhancement (marked not_available if absent)
oracle upper bound - deliberately label-informed; only used to argue that a
                     blind stage is not "our model is weak"

The old ablation_eval.py is NOT reused: it divides KL by ln(N_BINS) (KL has no
such upper bound), keeps the s_print multiplicative gate (8/8 misses), and
parses the obsolete 8-column schema by column position.

Pure standard library except for the optional sklearn branch.
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict

try:
    from .features import FEATURE_NAMES
except ImportError:  # executed as a top-level script
    from features import FEATURE_NAMES

ORTHOGONAL_AXES = [
    "cpu_pct", "cpu_user_rate", "cpu_user_frac", "procs_running",
    "mean_tx_pkt_len_s", "tcp_active", "conn_synsent", "disk_wr_rate",
]
FUSION_FEATURES = ORTHOGONAL_AXES + ["js_cpu", "js_tx"]
FUSION_WEIGHTS = {
    "cpu_pct": 1.0, "cpu_user_rate": 1.0, "cpu_user_frac": 1.0,
    "procs_running": 1.0, "mean_tx_pkt_len_s": 1.0, "tcp_active": 1.0,
    "conn_synsent": 1.0, "disk_wr_rate": 0.6, "js_cpu": 0.35, "js_tx": 0.35,
}
AXIS_FLOORS = {
    "cpu_pct": 6.0,
    "cpu_user_rate": 10.0,
    "cpu_user_frac": 0.06,
    "procs_running": 0.30,
    "mean_tx_pkt_len_s": 10.0,
    "tcp_active": 1.0,
    "conn_synsent": 0.25,
    "disk_wr_rate": 2.0,
    "js_cpu": 0.15,
    "js_tx": 0.15,
    "n_flow_bytes": 500000.0,
    "p_rtt_ms": 20.0,
    "f_sha_changed": 0.5,
}
L3_AXES = [
    "cpu_pct", "cpu_user_rate", "cpu_user_frac", "procs_running",
    "mean_tx_pkt_len_s", "tcp_active", "conn_synsent", "js_cpu",
]
CPU_RULE = 25.0
TX_RULE_BPS = 100 * 1024 / 60.0


def _v(s, k):
    v = s.get(k)
    return 0.0 if v is None or (isinstance(v, float) and not math.isfinite(v)) else float(v)


def _finite_vals(samples, k):
    out = []
    for s in samples:
        v = s.get(k)
        if v is not None and math.isfinite(float(v)):
            out.append(float(v))
    return out


def percentile(values, p):
    vals = sorted(v for v in values if v is not None and math.isfinite(v))
    if not vals:
        return 1.0
    idx = min(len(vals) - 1, max(0, int(round(p * (len(vals) - 1)))))
    return max(vals[idx], 1e-9)


def fit_calibration(cal_samples, protocol=None, p=0.999):
    """Thresholds come from BENIGN reference windows only. Never from test data."""
    q, med, scale = {}, {}, {}
    for k in FUSION_FEATURES + ["n_flow_bytes", "p_rtt_ms", "f_sha_changed"]:
        vals = _finite_vals(cal_samples, k)
        m = statistics.median(vals) if vals else 0.0
        qv = percentile(vals, p) if vals else AXIS_FLOORS.get(k, 1.0)
        med[k] = m
        q[k] = qv
        scale[k] = max(qv - m, AXIS_FLOORS.get(k, 1.0))
    cpu_vals = _finite_vals(cal_samples, "cpu_pct")
    cpu_sd = max(statistics.pstdev(cpu_vals), 1.0) if len(cpu_vals) > 1 else 1.0
    cpu_q99 = percentile(cpu_vals, 0.99) if cpu_vals else (med.get("cpu_pct", 0.0) + 5.0)
    tau = percentile([l0_score(s) for s in cal_samples], p) if cal_samples else 1.0
    return {
        "version": "1.1",
        "p": p,
        "n_calibration_windows": len(cal_samples),
        "q": q,
        "med": med,
        "scale": scale,
        "cpu_sd": cpu_sd,
        "cpu_q99": cpu_q99,
        "tau_l0": tau,
        "cpu_rule": CPU_RULE,
        "tx_rule_bps": TX_RULE_BPS,
        "note": "q_c is the benign 99.9 percentile; scale is floored per physical axis "
                "to prevent near-zero calibration blowups; tau is derived, never hand-set. "
                "paper_state is NOT a gate.",
    }


# --------------------------------------------------------------------------- #
# individual detectors
# --------------------------------------------------------------------------- #
def l0_score(s):
    """Naive rule, returned as a continuous score so AUPRC is well defined."""
    return max(_v(s, "cpu_pct") / CPU_RULE, _v(s, "tx_rate_bps") / TX_RULE_BPS)


def _group_series(samples, key):
    out = defaultdict(list)
    for s in samples:
        out[s["run_id"]].append(_v(s, key))
    return out


def ewma_scores(samples, alpha=0.3, calibration=None):
    """Single-stream CPU EWMA anchored to the benign calibration baseline."""
    series = _group_series(samples, "cpu_pct")
    lookup = {}
    if calibration is not None and "med" in calibration:
        c_med = float(calibration["med"].get("cpu_pct", 0.0))
        c_sd = max(float(calibration.get("cpu_sd", 1.0)), 1.0)
        for run, vals in series.items():
            e = c_med
            for i, x in enumerate(vals):
                e = alpha * x + (1.0 - alpha) * e
                lookup[(run, i)] = max(0.0, e - c_med) / c_sd
        return _ordered(samples, lookup)
    tx_series = _group_series(samples, "tx_rate_bps")
    for run, vals in series.items():
        e = None
        for i, x in enumerate(vals):
            e = x if e is None else alpha * x + (1.0 - alpha) * e
            dev = abs(x - e) / 25.0
            tx = tx_series[run][i] if i < len(tx_series.get(run, [])) else 0.0
            lookup[(run, i)] = max(dev, tx / TX_RULE_BPS)
    return _ordered(samples, lookup)


def cusum_scores(samples, k=None, h=5.0, calibration=None):
    """One-sided upper CUSUM on CPU anchored to benign calibration mean/sd/q99."""
    series = _group_series(samples, "cpu_pct")
    lookup = {}
    if calibration is not None and "med" in calibration:
        c_med = float(calibration["med"].get("cpu_pct", 0.0))
        c_sd = max(float(calibration.get("cpu_sd", 1.0)), 1.0)
        c_q99 = float(calibration.get("cpu_q99", c_med + 5.0))
        k_eff = float(k) if k is not None else max(1.0, (c_q99 - c_med) / c_sd)
        for run, vals in series.items():
            pos = 0.0
            for i, x in enumerate(vals):
                z = (x - c_med) / c_sd
                pos = max(0.0, pos + z - k_eff)
                lookup[(run, i)] = pos
        return _ordered(samples, lookup)
    k_eff = 0.5 if k is None else float(k)
    for run, vals in series.items():
        mean = statistics.fmean(vals) if vals else 0.0
        scale = max(1.0, statistics.pstdev(vals) if len(vals) > 1 else 1.0)
        pos = 0.0
        for i, x in enumerate(vals):
            z = (x - mean) / scale
            pos = max(0.0, pos + z - k_eff)
            lookup[(run, i)] = min(pos / h, 3.0)
    return _ordered(samples, lookup)


def _ordered(samples, lookup):
    counters = defaultdict(int)
    out = []
    for s in samples:
        i = counters[s["run_id"]]
        counters[s["run_id"]] += 1
        out.append(lookup.get((s["run_id"], i), 0.0))
    return out


def _excess_vector(s, calibration, cols):
    med = calibration.get("med", {})
    q = calibration.get("q", {})
    scales = calibration.get("scale", {})
    out = []
    for k in cols:
        v = s.get(k)
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            out.append(0.0)
            continue
        m = float(med.get(k, 0.0))
        sc = float(scales.get(k, max(float(q.get(k, 1.0)) - m, AXIS_FLOORS.get(k, 1.0))))
        out.append(max(0.0, (float(v) - m) / max(sc, 1e-9)))
    return out


def js_fusion_scores(samples, calibration):
    """Bounded Jensen-Shannon + orthogonal benign-q99.9 excess fusion.

    Preserves extreme single-axis anomalies (e.g. outbound TCP scan or UDP
    packet-length shift) via max + RMS excess, while keeping bounded JS
    divergence additive and never gating on paper_state.
    """
    med = calibration.get("med", {})
    q = calibration.get("q", {})
    scales = calibration.get("scale", {})
    scores = []
    for s in samples:
        h_avail = s.get("h_available", True)
        zs = _excess_vector(s, calibration, ORTHOGONAL_AXES) if h_avail else []
        # External-view evidence is additive, never multiplicative.
        pr = s.get("p_rtt_ms")
        if pr is not None and math.isfinite(float(pr)):
            m = float(med.get("p_rtt_ms", 0.0))
            sc = float(scales.get("p_rtt_ms", max(float(q.get("p_rtt_ms", 20.0)) - m, AXIS_FLOORS["p_rtt_ms"])))
            zs.append((0.4 if h_avail else 1.0) * max(0.0, (float(pr) - m) / max(sc, 1e-9)))
        nf = s.get("n_flow_bytes")
        if nf is not None and math.isfinite(float(nf)):
            m = float(med.get("n_flow_bytes", 0.0))
            sc = float(scales.get("n_flow_bytes", max(float(q.get("n_flow_bytes", 500000.0)) - m, AXIS_FLOORS["n_flow_bytes"])))
            zs.append((0.15 if h_avail else 1.0) * max(0.0, (float(nf) - m) / max(sc, 1e-9)))
        if _v(s, "f_sha_changed") > 0.0:
            zs.append(3.0)
        m_z = max(zs) if zs else 0.0
        rms_z = math.sqrt(sum(z * z for z in zs) / max(1, len(zs)))
        js_term = 0.35 * (_v(s, "js_cpu") + _v(s, "js_tx")) if h_avail else 0.0
        scores.append(math.log1p(m_z) + 0.5 * math.log1p(rms_z) + js_term)
    return scores


L3_MIN_CAL_WINDOWS = 10  # frozen protocol: refuse to fit on a handful of windows


def l3_unavailability_reason(cal_samples):
    """Explain *why* L3 is unavailable; never collapse distinct causes."""
    try:
        import sklearn.ensemble  # noqa: F401
        import numpy  # noqa: F401
    except Exception as exc:
        return f"scikit-learn/numpy unavailable ({type(exc).__name__}: {exc})"
    if len(cal_samples) < L3_MIN_CAL_WINDOWS:
        return (f"only {len(cal_samples)} benign calibration windows "
                f"(>= {L3_MIN_CAL_WINDOWS} required by the frozen protocol)")
    return "IsolationForest fit failed"


def isolation_forest_scores(cal_samples, samples, calibration=None):
    """Optional. Returns None when sklearn/numpy is absent or calibration is
    too small; score_dataset then reports an explicit not_available status
    instead of silently substituting another method."""
    try:
        from sklearn.ensemble import IsolationForest
        import numpy as np
    except Exception:
        return None
    if len(cal_samples) < L3_MIN_CAL_WINDOWS:
        return None

    cal = calibration if calibration is not None else fit_calibration(cal_samples)
    if len(cal_samples) > 2000:
        stride = len(cal_samples) / 2000.0
        fit_rows = [cal_samples[int(i * stride)] for i in range(2000)]
    else:
        fit_rows = cal_samples

    ex_cols = [k for k in L3_AXES if k != "js_cpu"]

    def mat(rows):
        out = []
        for s in rows:
            vs = [min(25.0, z) for z in _excess_vector(s, cal, ex_cols)]
            vs.append(_v(s, "js_cpu"))
            out.append(vs)
        return np.array(out, dtype=float)

    try:
        X = mat(fit_rows)
        if X.shape[0] < L3_MIN_CAL_WINDOWS or X.shape[1] == 0:
            return None
        model = IsolationForest(n_estimators=200,
                                max_samples=min(512, X.shape[0]),
                                contamination="auto",
                                random_state=20261110)
        model.fit(X)
        return [float(-x) for x in model.score_samples(mat(samples))]
    except Exception:
        return None


def oracle_upper_bound(samples):
    """Label-informed optimistic bound: NOT a deployable detector.

    Fits the exact benign 99.9th-percentile envelope on the evaluation set
    itself and selects every orthogonal axis where at least one attack class
    exceeds the benign 95th percentile. If even this cannot flag a stage, the
    blind spot is in the signal, not the model.
    """
    attackers = [s for s in samples if s["y"] == 1]
    benign = [s for s in samples if s["y"] == 0]
    if not attackers or not benign:
        return [0.0] * len(samples)
    cand_cols = ORTHOGONAL_AXES + ["tx_rate_bps", "p_rtt_ms", "f_sha_changed"]
    ben_med, ben_scale, ben_q95 = {}, {}, {}
    for k in cand_cols:
        bv = _finite_vals(benign, k)
        if not bv:
            continue
        m = statistics.median(bv)
        q999 = percentile(bv, 0.999)
        q95 = percentile(bv, 0.95)
        fl = AXIS_FLOORS.get(k, max(0.15, abs(m) * 0.1))
        ben_med[k] = m
        ben_scale[k] = max(q999 - m, fl)
        ben_q95[k] = q95
    by_beh = defaultdict(list)
    for s in attackers:
        by_beh[s.get("behavior_class", "attack")].append(s)
    useful = []
    for k in ben_med:
        for rs in by_beh.values():
            av = _finite_vals(rs, k)
            if av and statistics.median(av) > ben_q95[k]:
                useful.append(k)
                break
    if not useful:
        useful = list(ben_med.keys())
    if not useful:
        return [0.0] * len(samples)
    scores = []
    for s in samples:
        zs = []
        for k in useful:
            v = s.get(k)
            if v is not None and math.isfinite(float(v)):
                zs.append(max(0.0, (float(v) - ben_med[k]) / max(ben_scale[k], 1e-9)))
        m_z = max(zs) if zs else 0.0
        rms_z = math.sqrt(sum(z * z for z in zs) / max(1, len(zs)))
        js_term = 0.35 * (_v(s, "js_cpu") + _v(s, "js_tx"))
        scores.append(math.log1p(m_z) + 0.5 * math.log1p(rms_z) + js_term)
    return scores


METHODS = ["L0_naive_rule", "L1_ewma", "L1_cusum", "L2_js_fusion",
           "L3_isolation_forest", "oracle_upper_bound"]


def score_dataset(samples, cal_samples, calibration, method):
    """Return (scores, availability). availability is None when runnable."""
    if method == "L0_naive_rule":
        return [l0_score(s) for s in samples], None
    if method == "L1_ewma":
        return ewma_scores(samples, calibration=calibration), None
    if method == "L1_cusum":
        return cusum_scores(samples, calibration=calibration), None
    if method == "L2_js_fusion":
        return js_fusion_scores(samples, calibration), None
    if method == "L3_isolation_forest":
        scores = isolation_forest_scores(cal_samples, samples, calibration=calibration)
        if scores is None:
            return [], "not_available: " + l3_unavailability_reason(cal_samples)
        return scores, None
    if method == "oracle_upper_bound":
        return oracle_upper_bound(samples), None
    raise ValueError(f"unknown method {method}")
