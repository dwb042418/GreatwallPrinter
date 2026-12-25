#!/usr/bin/env python3
"""Window feature extraction for the 49-column g-print host stream.

Methodological fixes carried over from the paper review:
  * cumulative counters are converted to PER-SECOND rates (never subtract a
    fixed "8.8 KB / 60 s" from unequal-length windows);
  * the baseline is an ONLINE sliding distribution, not a single idle constant;
  * divergence is Jensen-Shannon (bounded [0, ln2]); KL has NO ln(B) upper
    bound and 1e-9 smoothing produces meaningless spikes -> forbidden here;
  * paper_state is an optional feature only, NEVER a multiplicative gate;
  * missing values stay None, never 0.

Pure standard library. `build_dataset()` is the entry used by score.py.
"""
from __future__ import annotations

import csv
from itertools import chain
import json
import math
import statistics
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bootstrap import ROOT, RUNS_DIR, load_config, load_json, warn
from collector.calibrate import find_h_csvs

TIME_NS = "local_recv_epoch_ns"
DEFAULT_RATE_COLS = [
    "net_rx_bytes", "net_rx_pkts", "net_tx_bytes", "net_tx_pkts",
    "intr", "ctxt", "disk_rd_ios", "disk_wr_ios", "disk_rd_bytes", "disk_wr_bytes",
    "cpu_user", "cpu_sys", "cpu_iowait", "cpu_softirq", "tcp_active", "tcp_attemptfails",
]
EXTRA_CUMULATIVE_COLS = ["cpu_user", "cpu_sys", "cpu_iowait", "cpu_softirq", "tcp_active", "tcp_attemptfails"]
DYNAMIC_INTEGRITY_ITEMS = {"PROCS", "TCP", "ALL"}
FEATURE_NAMES = [
    "cpu_pct", "cpu_user_rate", "cpu_user_frac", "cpu_iowait", "cpu_softirq", "mem_used_pct",
    "tx_rate_bps", "rx_rate_bps", "tx_pkts_rate", "rx_pkts_rate",
    "mean_tx_pkt_len", "mean_tx_pkt_len_s", "disk_wr_rate", "tcp_active", "tcp_attemptfails",
    "conn_synsent", "procs_running", "perm_entropy_cpu", "js_cpu", "js_tx",
    "n_flow_bytes", "p_rtt_ms", "f_sha_changed",
]


# --------------------------------------------------------------------------- #
# parsing / rate conversion
# --------------------------------------------------------------------------- #
def parse_h_csv(path):
    """Yield dict rows; '#'-prefixed marker lines from stream_collect are skipped."""
    with Path(path).open("r", encoding="ascii", errors="replace", newline="") as fh:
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
            yield dict(zip(header, row))


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _time_s(rec):
    if TIME_NS in rec:
        v = _f(rec[TIME_NS])
        return None if v is None else v / 1e9
    for c in ("epoch_ns", "epoch", "ts"):
        if c in rec:
            v = _f(rec[c])
            if v is not None:
                return v / 1e9 if c == "epoch_ns" else v
    return None


def to_rates(rows, rate_cols=DEFAULT_RATE_COLS, max_gap_s=5.0, self_tx_bps=0.0):
    """Turn cumulative counters into per-second rates; return list of dicts."""
    eff_rate_cols = list(dict.fromkeys(list(rate_cols) + EXTRA_CUMULATIVE_COLS))
    out = []
    prev_t, prev = None, None
    for rec in rows:
        t = _time_s(rec)
        if t is None:
            continue
        cur = {c: _f(rec.get(c)) for c in eff_rate_cols}
        cpu_v = _f(rec.get("cpu_pct"))
        if cpu_v is not None and cpu_v < 0:
            cpu_v = None
        inst = {
            "t": t,
            "cpu_pct": cpu_v,
            "cpu_iowait": _f(rec.get("cpu_iowait")),
            "cpu_softirq": _f(rec.get("cpu_softirq")),
            "mem_used_pct": _f(rec.get("mem_used_pct")) if "mem_used_pct" in rec else _mem_used(rec),
            "tcp_active": _f(rec.get("tcp_active")),
            "tcp_attemptfails": _f(rec.get("tcp_attemptfails")),
            "conn_synsent": _f(rec.get("conn_synsent")),
            "procs_running": _f(rec.get("procs_running")),
            "_raw_net_tx_bytes": cur.get("net_tx_bytes"),
            "_raw_net_tx_pkts": cur.get("net_tx_pkts"),
            "_raw_cpu_user": cur.get("cpu_user"),
            "_raw_cpu_sys": cur.get("cpu_sys"),
            "_raw_tcp_active": cur.get("tcp_active"),
            "_raw_disk_wr_ios": cur.get("disk_wr_ios"),
        }
        rates = {}
        if prev_t is not None and prev is not None and 0 < t - prev_t <= max_gap_s:
            dt = t - prev_t
            for c in eff_rate_cols:
                a, b = prev.get(c), cur.get(c)
                rates[c + "_rate"] = None if (a is None or b is None or b < a) else (b - a) / dt
        else:
            rates = {c + "_rate": None for c in eff_rate_cols}
        # observer-effect correction (rate model, cross-checked in align.py)
        tx = rates.get("net_tx_bytes_rate")
        rates["net_tx_bytes_rate_raw"] = tx
        if tx is not None and self_tx_bps:
            rates["net_tx_bytes_rate"] = max(0.0, tx - self_tx_bps)
        inst.update(rates)
        out.append(inst)
        prev_t, prev = t, cur
    return out


def _mem_used(rec):
    total, avail = _f(rec.get("mem_total")), _f(rec.get("mem_avail") or rec.get("mem_free"))
    if total and avail is not None and total > 0:
        return 100.0 * (1.0 - avail / total)
    return None


# --------------------------------------------------------------------------- #
# divergence and entropy
# --------------------------------------------------------------------------- #
def _histogram(values, bins=16, lo=None, hi=None):
    vals = [v for v in values if v is not None and math.isfinite(v)]
    if not vals:
        return None
    lo = min(vals) if lo is None else lo
    hi = max(vals) if hi is None else hi
    if hi <= lo:
        hi = lo + 1.0
    counts = [0] * bins
    for v in vals:
        idx = min(bins - 1, max(0, int((v - lo) / (hi - lo) * bins)))
        counts[idx] += 1
    n = sum(counts)
    return [c / n for c in counts]


def js_divergence(p_values, q_values, bins=16, epsilon=1e-6):
    """Bounded normalised Jensen-Shannon divergence in [0, 1]. Returns None on empty input."""
    p_clean = [v for v in p_values if v is not None and math.isfinite(v)]
    q_clean = [v for v in q_values if v is not None and math.isfinite(v)]
    if not p_clean or not q_clean:
        return None
    lo = min(min(p_clean), min(q_clean))
    hi = max(max(p_clean), max(q_clean))
    p = _histogram(p_clean, bins, lo=lo, hi=hi)
    q = _histogram(q_clean, bins, lo=lo, hi=hi)
    if p is None or q is None:
        return None
    p = [(1 - epsilon) * x + epsilon / bins for x in p]
    q = [(1 - epsilon) * x + epsilon / bins for x in q]
    m = [(a + b) / 2.0 for a, b in zip(p, q)]
    def kl(a, b):
        return sum(x * math.log(x / y) for x, y in zip(a, b) if x > 0)
    value = 0.5 * kl(p, m) + 0.5 * kl(q, m)
    return max(0.0, min(1.0, value / math.log(2.0)))  # normalised to [0,1]


def permutation_entropy(values, order=3):
    """Normalised permutation entropy in [0,1]. Direction is NOT assumed."""
    vals = [v for v in values if v is not None]
    if len(vals) <= order:
        return None
    patterns = defaultdict(int)
    for i in range(len(vals) - order + 1):
        seq = vals[i:i + order]
        ranked = tuple(sorted(range(order), key=lambda k: seq[k]))
        patterns[ranked] += 1
    n = sum(patterns.values())
    h = -sum((c / n) * math.log(c / n) for c in patterns.values() if c)
    return h / math.log(math.factorial(order)) if math.factorial(order) > 1 else 0.0


def online_baseline(values, window=1800):
    """Sliding-median baseline over the trailing `window` samples (not a constant)."""
    out = []
    buf = []
    for v in values:
        if v is not None:
            buf.append(v)
        if len(buf) > window:
            buf.pop(0)
        out.append(statistics.median(buf) if buf else None)
    return out


def _agg(values, fn=statistics.fmean):
    clean = [v for v in values if v is not None and math.isfinite(v)]
    return fn(clean) if clean else None


# --------------------------------------------------------------------------- #
# labelling and dataset construction
# --------------------------------------------------------------------------- #
def load_segments(run_path):
    p = run_path / "labels" / "segment_labels.json"
    if not p.is_file():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    return data.get("segments", []) if isinstance(data, dict) else data


def day_index(run_id, first_day):
    try:
        d = datetime.strptime(run_id.split("_")[1], "%Y%m%d").date()
        return (d - first_day).days + 1
    except (IndexError, ValueError):
        return None


def window_label(t0, t1, segments):
    """A window is positive iff it overlaps an attack segment (half-open)."""
    hits = [s for s in segments
            if s.get("behavior_class") != "benign"
            and float(s["t_start"]) < t1 and float(s["t_end"]) > t0]
    if not hits:
        return 0, "benign", "B", "none"
    h = min(hits, key=lambda s: float(s["t_start"]))
    return 1, h.get("behavior_class", "unknown"), h.get("lifecycle_stage", "?"), h.get("run_id", "")


def external_view_table(run_path):
    """Optional N/P/F values from align.py, keyed by H timestamp."""
    p = run_path / "aligned" / "timeline.csv"
    if not p.is_file():
        return [], []
    with p.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    times = []
    for r in rows:
        try:
            times.append(float(r["h_ts"]))
        except (KeyError, ValueError):
            times.append(float("inf"))
    return times, rows


def static_integrity_changes(run_path):
    """Return (has_integrity_file, change_timestamps) for static F-view items only.

    Volatile process/socket snapshots (PROCS/TCP/ALL) change every poll even
    during benign idle runs; static items (INITD/KEYS/CRON/...) capture real
    filesystem/persistence tampering.
    """
    p = run_path / "files" / "integrity.csv"
    if not p.is_file():
        return False, []
    seen = {}
    changes = []
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            item = (row.get("item") or "").strip()
            if not item or item in DYNAMIC_INTEGRITY_ITEMS:
                continue
            if row.get("ok", "1") != "1":
                continue
            sha = row.get("sha256")
            ts = _f(row.get("ts"))
            if not sha or ts is None:
                continue
            prev = seen.get(item)
            if prev is not None and sha != prev:
                changes.append(ts)
            seen[item] = sha
    changes.sort()
    return True, changes


def _load_probe_rtts(run_path):
    """Load reachable P-view probe RTT samples sorted by timestamp."""
    p = run_path / "probe" / "rtt.csv"
    if not p.is_file():
        return [], []
    pts = []
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("reachable", "1") != "1":
                continue
            ts = _f(row.get("ts"))
            rtt = _f(row.get("rtt_ms"))
            if ts is not None and rtt is not None and math.isfinite(rtt):
                pts.append((ts, rtt))
    pts.sort(key=lambda x: x[0])
    return [x[0] for x in pts], [x[1] for x in pts]


def _load_flow_bytes(run_path):
    """Load N-view flow byte totals sorted by flow start timestamp."""
    p = run_path / "network" / "flows.csv"
    if not p.is_file():
        return [], []
    pts = []
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            ts = _f(row.get("ts_start"))
            b = _f(row.get("bytes"))
            if ts is not None and b is not None and math.isfinite(b):
                pts.append((ts, b))
    pts.sort(key=lambda x: x[0])
    return [x[0] for x in pts], [x[1] for x in pts]


def _window_delta_rate(chunk, raw_key):
    """Exact counter delta and per-second rate across the window (immune to per-tick dt jitter)."""
    pts = [(x["t"], x[raw_key]) for x in chunk if x.get(raw_key) is not None]
    if len(pts) < 2:
        return None, None
    dt = pts[-1][0] - pts[0][0]
    dv = pts[-1][1] - pts[0][1]
    if dt <= 0 or dv < 0:
        return None, None
    return dv / dt, dv


def _ext_window_agg(times, rows, a, b, key, fn=statistics.fmean):
    """Aggregate external aligned timeline column over the full window [a, b]."""
    if not times:
        return None
    i0 = bisect_left(times, a)
    i1 = bisect_right(times, b)
    vals = []
    for j in range(i0, i1):
        v = _f(rows[j].get(key))
        if v is not None and math.isfinite(v):
            vals.append(v)
    return fn(vals) if vals else None


def _ext_value(times, rows, t, key, default=None):
    if not times:
        return default
    i = bisect_left(times, t)
    cands = [j for j in (i - 1, i) if 0 <= j < len(rows)]
    if not cands:
        return default
    j = min(cands, key=lambda k: abs(times[k] - t))
    v = _f(rows[j].get(key))
    return default if v is None else v


def h_csv_header(path):
    """First non-comment CSV row = actual column set of this run."""
    with Path(path).open("r", encoding="ascii", errors="replace", newline="") as fh:
        for row in csv.reader(fh):
            if row and not row[0].startswith("#"):
                return [c.strip() for c in row]
    return []


def column_coverage(header, colspec=None):
    """Report Case-B style partial host streams without silently zero-filling."""
    if colspec is None:
        colspec = load_json(ROOT / "labels" / "gprint_columns.json")
    expected = colspec.get("columns", [])
    specific = colspec.get("device_specific_columns", [])
    present = set(header)
    return {
        "n_columns": len(header),
        "n_expected": len(expected),
        "missing_expected": [c for c in expected if c not in present],
        "missing_device_specific": [c for c in specific if c not in present],
        "case_b_partial": bool([c for c in specific if c not in present]),
    }


def _external_only_windows(run_path, run_id, rec, segments, cfg, first_day):
    """Case C: no H stream -> window the external-view timeline itself.

    H-derived features stay None (never 0). ``h_available=False`` lets score.py
    flag these windows as a view ablation instead of mixing them silently into
    the four-view baseline table.
    """
    times, rows = external_view_table(run_path)
    finite = sorted((t, j) for j, t in enumerate(times)
                    if t is not None and math.isfinite(t))
    if not finite:
        return []
    win_s = cfg["window_seconds"]
    step_s = cfg["window_step_seconds"]
    t0 = finite[0][0]
    buckets = defaultdict(list)
    for t, j in finite:
        buckets[int((t - t0) // step_s)].append(rows[j])
    dev = rec.get("device_id", run_id.split("_")[0])
    h_keys = [k for k in FEATURE_NAMES
              if k not in ("n_flow_bytes", "p_rtt_ms", "f_sha_changed")]
    out = []
    for idx in sorted(buckets):
        chunk = buckets[idx]
        a = t0 + idx * step_s
        b = a + win_s
        y, behavior, stage, _ = window_label(a, b, segments)
        sample = {
            "run_id": run_id, "device_id": dev,
            "day": day_index(run_id, first_day),
            "group": f"{dev}_day{day_index(run_id, first_day)}",
            "split": rec["split"], "t_start": a, "t_end": b,
            "y": y, "behavior_class": behavior, "lifecycle_stage": stage,
            "h_available": False, "views": ["N", "P", "F"],
        }
        for k in h_keys:
            sample[k] = None
        for k in ("n_flow_bytes", "p_rtt_ms", "f_sha_changed"):
            sample[k] = _agg([_f(r.get(k)) for r in chunk])
        out.append(sample)
    return out


def build_dataset(runs, protocol=None, self_tx_bps=0.0):
    """Return (samples, meta). One sample = one fixed-size time window.

    `runs` is a list of dicts: {run_id, split, device_id}. Split authority is
    outputs/splits.json, never the initial value inside segment_labels.json.
    """
    if protocol is None:
        _, protocol, _ = load_config()
    cfg = protocol["fixed_1_data"]
    win_s = cfg["window_seconds"]
    step_s = cfg["window_step_seconds"]
    rate_cols = cfg.get("rate_columns", DEFAULT_RATE_COLS)

    all_dates = []
    for r in runs:
        try:
            all_dates.append(datetime.strptime(r["run_id"].split("_")[1], "%Y%m%d").date())
        except (IndexError, ValueError):
            pass
    first_day = min(all_dates) if all_dates else datetime.now().date()

    # Pass 1 (calibration runs only): build subsampled benign Day-1 reference
    # distributions for bounded Jensen-Shannon divergence (never touches test).
    cal_cpu_ref, cal_tx_ref = [], []
    cal_rows_cache = {}
    for r in runs:
        if r.get("split") != "calibration":
            continue
        run_id = r["run_id"]
        h_files = find_h_csvs(RUNS_DIR / run_id)
        if not h_files:
            continue
        c_rows = to_rates(chain.from_iterable(parse_h_csv(path) for path in h_files),
                          rate_cols, self_tx_bps=self_tx_bps)
        cal_rows_cache[run_id] = c_rows
        stride = max(1, len(c_rows) // 1500)
        for i, x in enumerate(c_rows):
            if i % stride == 0:
                if x["cpu_pct"] is not None and math.isfinite(x["cpu_pct"]):
                    cal_cpu_ref.append(x["cpu_pct"])
                txv = x.get("net_tx_bytes_rate")
                if txv is not None and math.isfinite(txv):
                    cal_tx_ref.append(txv)

    samples, meta = [], {"runs": len(runs), "windows": 0, "missing_h": [],
                         "no_labels": [], "no_h_runs": [], "column_coverage": {}}
    colspec = load_json(ROOT / "labels" / "gprint_columns.json")
    for r in runs:
        run_id = r["run_id"]
        run_path = RUNS_DIR / run_id
        h_files = find_h_csvs(run_path)
        segments = load_segments(run_path)
        if not segments:
            meta["no_labels"].append(run_id)

        if not h_files:
            # Case C: D2 cannot be rooted. Keep the run instead of dropping it.
            ext = _external_only_windows(run_path, run_id, r, segments, cfg, first_day)
            if not ext:
                meta["missing_h"].append(run_id)
                continue
            meta["no_h_runs"].append(run_id)
            samples.extend(ext)
            continue

        cov = column_coverage(h_csv_header(h_files[0]), colspec)
        meta["column_coverage"][run_id] = cov
        if cov["case_b_partial"]:
            warn(f"{run_id}: {len(cov['missing_device_specific'])} device-specific "
                 "firmware columns absent (Case B); values stay null, never 0")
        if run_id in cal_rows_cache:
            rows = cal_rows_cache.pop(run_id)
        else:
            rows = to_rates(chain.from_iterable(parse_h_csv(path) for path in h_files),
                            rate_cols, self_tx_bps=self_tx_bps)
        if not rows:
            meta["missing_h"].append(run_id)
            continue
        ext_times, ext_rows = external_view_table(run_path)
        has_f_csv, f_change_ts = static_integrity_changes(run_path)
        p_ts, p_rtts = _load_probe_rtts(run_path)
        n_ts, n_bytes = _load_flow_bytes(run_path)

        # group rows into non-overlapping step-aligned windows
        t0 = rows[0]["t"]
        buckets = defaultdict(list)
        for row in rows:
            if row["t"] < t0:
                continue
            idx = int((row["t"] - t0) // step_s)
            buckets[idx].append(row)

        hist_limit = 300
        hist_cpu, hist_tx = [], []
        prev_txlen = None
        for idx in sorted(buckets):
            chunk = buckets[idx]
            a = t0 + idx * step_s
            b = a + win_s
            y, behavior, stage, _ = window_label(a, b, segments)
            cpu = [x["cpu_pct"] for x in chunk]
            tx = [x.get("net_tx_bytes_rate") for x in chunk]
            tx_raw = [x.get("net_tx_bytes_rate_raw") for x in chunk]
            rx = [x.get("net_rx_bytes_rate") for x in chunk]
            txp = [x.get("net_tx_pkts_rate") for x in chunk]
            rxp = [x.get("net_rx_pkts_rate") for x in chunk]
            disk = [x.get("disk_wr_ios_rate") for x in chunk]
            iow = [x.get("cpu_iowait_rate") for x in chunk]
            sirq = [x.get("cpu_softirq_rate") for x in chunk]
            tcp_a = [x.get("tcp_active_rate") for x in chunk]
            tcp_f = [x.get("tcp_attemptfails_rate") for x in chunk]

            if cal_cpu_ref:
                js_c = js_divergence(cpu, cal_cpu_ref)
            else:
                base_cpu = hist_cpu if len(hist_cpu) >= 10 else online_baseline(cpu, window=max(10, int(1800 / step_s)))
                js_c = js_divergence(cpu, base_cpu)
            if cal_tx_ref:
                js_t = js_divergence(tx, cal_tx_ref)
            else:
                base_tx = hist_tx if len(hist_tx) >= 10 else online_baseline(tx, window=max(10, int(1800 / step_s)))
                js_t = js_divergence(tx, base_tx)
            if not cal_cpu_ref or not cal_tx_ref:
                hist_cpu.extend(v for v in cpu if v is not None and math.isfinite(v))
                hist_tx.extend(v for v in tx if v is not None and math.isfinite(v))
                if len(hist_cpu) > hist_limit:
                    del hist_cpu[:-hist_limit]
                if len(hist_tx) > hist_limit:
                    del hist_tx[:-hist_limit]

            # Exact window-span counter deltas (immune to per-tick dt jitter)
            tx_b_r, tx_b_d = _window_delta_rate(chunk, "_raw_net_tx_bytes")
            tx_p_r, tx_p_d = _window_delta_rate(chunk, "_raw_net_tx_pkts")
            cu_r, cu_d = _window_delta_rate(chunk, "_raw_cpu_user")
            cs_r, cs_d = _window_delta_rate(chunk, "_raw_cpu_sys")
            tcpa_r, _ = _window_delta_rate(chunk, "_raw_tcp_active")
            disk_r, _ = _window_delta_rate(chunk, "_raw_disk_wr_ios")

            mean_tx = max(0.0, tx_b_r - self_tx_bps) if tx_b_r is not None else _agg(tx)
            mean_tx_raw = tx_b_r if tx_b_r is not None else _agg(tx_raw)
            mean_txp = tx_p_r if tx_p_r is not None else _agg(txp)
            if tx_b_d is not None and tx_p_d and tx_p_d > 0:
                tx_pkt_len = tx_b_d / tx_p_d
            elif mean_tx_raw and mean_txp:
                tx_pkt_len = mean_tx_raw / mean_txp
            else:
                tx_pkt_len = None
            if tx_pkt_len is not None:
                tx_pkt_len_s = tx_pkt_len if prev_txlen is None else (0.5 * tx_pkt_len + 0.5 * prev_txlen)
                prev_txlen = tx_pkt_len
            else:
                tx_pkt_len_s = None
            cpu_user_frac = (cu_d / (cu_d + cs_d)) if (cu_d is not None and cs_d is not None and (cu_d + cs_d) > 0) else None

            # Full-window [a, b] external views (fallback to aligned timeline window agg)
            if p_ts:
                pi0, pi1 = bisect_left(p_ts, a), bisect_right(p_ts, b)
                p_val = statistics.fmean(p_rtts[pi0:pi1]) if pi1 > pi0 else None
            else:
                p_val = _ext_window_agg(ext_times, ext_rows, a, b, "p_rtt_ms")
            if n_ts:
                ni0, ni1 = bisect_left(n_ts, a), bisect_right(n_ts, b)
                n_val = float(sum(n_bytes[ni0:ni1])) if ni1 > ni0 else 0.0
            else:
                n_val = _ext_window_agg(ext_times, ext_rows, a, b, "n_flow_bytes")
            if has_f_csv:
                f_val = 1.0 if any(a <= ts <= b for ts in f_change_ts) else 0.0
            else:
                f_val = _ext_window_agg(ext_times, ext_rows, a, b, "f_sha_changed", fn=max)

            sample = {
                "run_id": run_id,
                "device_id": r.get("device_id", run_id.split("_")[0]),
                "day": day_index(run_id, first_day),
                "group": f"{r.get('device_id', run_id.split('_')[0])}_day{day_index(run_id, first_day)}",
                "split": r["split"],
                "t_start": a, "t_end": b,
                "y": y, "behavior_class": behavior, "lifecycle_stage": stage,
                "h_available": True, "views": ["H", "N", "P", "F"],
                "cpu_pct": _agg(cpu),
                "cpu_user_rate": cu_r,
                "cpu_user_frac": cpu_user_frac,
                "cpu_iowait": _agg(iow),
                "cpu_softirq": _agg(sirq),
                "mem_used_pct": _agg([x["mem_used_pct"] for x in chunk]),
                "tx_rate_bps": mean_tx, "rx_rate_bps": _agg(rx),
                "tx_pkts_rate": mean_txp, "rx_pkts_rate": _agg(rxp),
                "mean_tx_pkt_len": tx_pkt_len,
                "mean_tx_pkt_len_s": tx_pkt_len_s,
                "disk_wr_rate": disk_r if disk_r is not None else _agg(disk),
                "tcp_active": tcpa_r if tcpa_r is not None else _agg(tcp_a),
                "tcp_attemptfails": _agg(tcp_f),
                "conn_synsent": _agg([x["conn_synsent"] for x in chunk]),
                "procs_running": _agg([x["procs_running"] for x in chunk]),
                "perm_entropy_cpu": permutation_entropy(cpu),
                "js_cpu": js_c,
                "js_tx": js_t,
                "n_flow_bytes": n_val,
                "p_rtt_ms": p_val,
                "f_sha_changed": f_val,
            }
            samples.append(sample)
    meta["windows"] = len(samples)
    return samples, meta
