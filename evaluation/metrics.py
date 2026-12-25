#!/usr/bin/env python3
"""Metrics for the A-case protocol. Pure standard library.

Why these metrics: 11 in-sample segments cannot support "accuracy=100%" or
"AUC=1.000". We report AUPRC, TPR at a fixed false-alarm budget, detection
delay, and uncertainty (Wilson lower bound + block bootstrap). Windows from the
same device/day are correlated, so bootstrap resamples whole blocks, never
individual windows.
"""
from __future__ import annotations

import math
import random
import statistics
from bisect import bisect_left, bisect_right
from collections import defaultdict


def auprc(y, scores):
    """Average precision (exact step-wise area under the PR curve, tie-invariant).

    Matches ``sklearn.metrics.average_precision_score``: all samples sharing an
    identical score are aggregated at that single threshold rather than broken
    arbitrarily by input order.
    """
    pairs = sorted(zip(scores, y), key=lambda p: -p[0])
    total_pos = sum(1 for _, lab in pairs if lab == 1)
    if total_pos == 0:
        return None
    tp = fp = 0
    area = 0.0
    prev_recall = 0.0
    n = len(pairs)
    i = 0
    while i < n:
        s = pairs[i][0]
        d_pos = d_neg = 0
        while i < n and pairs[i][0] == s:
            if pairs[i][1] == 1:
                d_pos += 1
            else:
                d_neg += 1
            i += 1
        tp += d_pos
        fp += d_neg
        if d_pos > 0:
            recall = tp / total_pos
            precision = tp / (tp + fp)
            area += precision * (recall - prev_recall)
            prev_recall = recall
    return area


def auroc(y, scores):
    """Exact AUROC via Mann-Whitney U with midranks for ties (prevalence-invariant)."""
    pairs = sorted(zip(scores, y), key=lambda p: p[0])
    n_pos = sum(1 for _, lab in pairs if lab == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rank_sum = 0.0
    n = len(pairs)
    i = 0
    while i < n:
        s = pairs[i][0]
        j = i
        d_pos = 0
        while j < n and pairs[j][0] == s:
            if pairs[j][1] == 1:
                d_pos += 1
            j += 1
        # 1-indexed average rank across [i+1, j]
        avg_rank = 0.5 * ((i + 1) + j)
        rank_sum += d_pos * avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _sort_benign(y, scores):
    return sorted(s for s, lab in zip(scores, y) if lab == 0)


def threshold_for_fp_budget(y, scores, fp_per_hour, total_hours):
    """Pick a threshold so observed benign false alarms strictly satisfy <= floor(fp_per_hour * total_hours).

    Monotonicity contract: relaxing the false-alarm budget must never lower
    TPR. With `allowed >= len(benign)` the budget is not binding, so the
    threshold drops below every observed score (alarm on everything) instead
    of jumping to +inf, which would silently force TPR to 0.

    Tie-safety contract: when benign scores tie at the boundary value `cand`
    (e.g. many 0.0 scores after clamping), picking `tau = cand` with `s >= tau`
    would trigger all tied benign windows and massively violate the FP budget.
    In that case `tau` is raised strictly above `cand` (while staying below the
    next distinct benign score if one exists), guaranteeing `FP <= allowed`
    and preserving monotonicity across budgets.

    Returns None when no threshold is definable (no benign windows, or a
    non-positive observation duration). Never returns +/-inf, because summaries
    must be strict JSON (json.dumps default allow_nan=True writes `Infinity`,
    which most JSON parsers reject).
    """
    benign = _sort_benign(y, scores)
    if not benign or total_hours <= 0:
        return None
    allowed = max(0, int(math.floor(fp_per_hour * total_hours)))
    if allowed >= len(benign):
        finite = [s for s in scores if isinstance(s, (int, float)) and math.isfinite(s)]
        return (min(finite) if finite else 0.0) - 1e-9
    if allowed == 0:
        return benign[-1] + 1e-9
    # benign scores are ascending; check whether ties at `cand` would overflow `allowed`
    cand = benign[len(benign) - allowed]
    first_idx = bisect_left(benign, cand)
    if len(benign) - first_idx <= allowed:
        return cand
    next_idx = bisect_right(benign, cand)
    if next_idx >= len(benign):
        return benign[-1] + 1e-9
    step = min(1e-9, 0.5 * (benign[next_idx] - cand))
    tau = cand + step
    return tau if tau > cand else benign[next_idx]


def tpr_at_fpr(y, scores, fp_per_hour=1.0, total_hours=1.0):
    tau = threshold_for_fp_budget(y, scores, fp_per_hour, total_hours)
    pos = sum(1 for lab in y if lab == 1)
    if pos == 0 or tau is None:
        reason = "no positive windows" if pos == 0 else "threshold undefined (no benign windows or zero observation time)"
        return {"tau": tau, "tpr": None, "fp": 0, "n_pos": pos, "reason": reason}
    tp = sum(1 for s, lab in zip(scores, y) if lab == 1 and s >= tau)
    fp = sum(1 for s, lab in zip(scores, y) if lab == 0 and s >= tau)
    return {"tau": tau, "tpr": tp / pos, "fp": fp, "n_pos": pos, "reason": None}


def json_safe(obj):
    """Recursively map NaN / +/-Inf to None so every artifact is strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def wilson_lower(k, n, z=1.96):
    """Wilson 95% lower bound. 11/11 -> ~0.741, not 1.000."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - margin) / denom)


def ttd(events, alerts, max_delay=None):
    """Time-to-detect per event. Unmatched events are censored (None)."""
    out = []
    for e in sorted(events):
        hits = [a - e for a in alerts if a >= e and (max_delay is None or a - e <= max_delay)]
        out.append(min(hits) if hits else None)
    return out


def kaplan_meier(durations, observed):
    """Simple KM estimator; returns median (None if not reached) and curve points."""
    items = sorted(zip(durations, observed))
    n = len(items)
    if n == 0:
        return {"median": None, "curve": []}
    surv, at_risk, curve, median = 1.0, n, [], None
    i = 0
    while i < n:
        t = items[i][0]
        d = 0
        while i < n and items[i][0] == t:
            d += 1 if items[i][1] else 0
            i += 1
        if at_risk > 0:
            surv *= (1 - d / at_risk)
        at_risk = n - i  # after consuming all items at time t
        curve.append([t, surv])
        if median is None and surv <= 0.5:
            median = t
    return {"median": median, "curve": curve}


def block_bootstrap(y, scores, groups, fn, n_boot=1000, seed=20261110, alpha=0.05):
    """Resample whole (device x day) blocks; returns [lo, hi] or [None, None]."""
    blocks = defaultdict(list)
    for i, g in enumerate(groups):
        blocks[g].append(i)
    keys = list(blocks)
    if len(keys) < 2:
        return [None, None], "too few independent blocks (<2); CI not reported"
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        pick = [blocks[k] for k in rng.choices(keys, k=len(keys))]
        idx = [i for part in pick for i in part]
        yy = [y[i] for i in idx]
        ss = [scores[i] for i in idx]
        if sum(yy) == 0 or sum(yy) == len(yy):
            continue
        v = fn(yy, ss)
        if v is not None and math.isfinite(v):
            vals.append(v)
    if len(vals) < 20:
        return [None, None], "insufficient valid bootstrap replicates"
    vals.sort()
    lo = vals[int(alpha / 2 * len(vals))]
    hi = vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]
    return [lo, hi], f"{len(vals)} valid replicates over {len(keys)} blocks"


def mcnemar(pred_a, pred_b, y):
    """Exact binomial McNemar test on discordant pairs."""
    b = sum(1 for a, bb, lab in zip(pred_a, pred_b, y) if lab == 1 and a == 1 and bb == 0)
    c = sum(1 for a, bb, lab in zip(pred_a, pred_b, y) if lab == 1 and a == 0 and bb == 1)
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p": None}
    k = min(b, c)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return {"b": b, "c": c, "p": p}


def guard_claims(text):
    """Reject overclaim strings from any generated summary."""
    forbidden = ["100%", "AUC=1.000", "perfect detection", "accuracy = 1.0"]
    hits = [f for f in forbidden if f.lower() in text.lower()]
    return {"ok": not hits, "hits": hits}
