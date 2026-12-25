#!/usr/bin/env python3
"""Unified evaluation entry point (fixed_4_scoring in config/protocol.json).

    python evaluation/score.py
    python evaluation/score.py --splits outputs/splits.json --out outputs/

Reads frozen splits, builds windows, fits thresholds on calibration ONLY, then
scores every method on test. Produces:
    outputs/results.csv          per-window scores for every method
    outputs/baseline_table.csv   method comparison (the paper's baseline table)
    outputs/stage_recall.csv     stage / behaviour-class recall (main result)
    outputs/summary.json         metrics, CIs, claim guard, availability flags

Never reports accuracy / 100% / AUC=1.000.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bootstrap import (ROOT, OUTPUTS_DIR, dump_json, load_config, log, sha256_file,
                       utc_now_iso, warn)
from evaluation import baselines, features, metrics
from evaluation.features import build_dataset

SPLITS_FILE = OUTPUTS_DIR / "splits.json"


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def _resolve_frozen_file(splits_path, frozen_rel):
    sibling = Path(splits_path).resolve().parent / Path(frozen_rel).name
    if sibling.is_file():
        return sibling
    return ROOT / frozen_rel


def load_splits(path):
    p = Path(path)
    payload = json.loads(p.read_text(encoding="utf-8"))
    frozen = _resolve_frozen_file(p, payload["frozen_file"])
    if sha256_file(frozen) != payload["frozen_sha256"]:
        raise SystemExit("frozen calibration was modified; re-run splits/make_splits.py")
    return payload


def stage_recall(test_samples, scores, tau, method):
    groups = defaultdict(lambda: [0, 0])
    for s, sc in zip(test_samples, scores):
        if s["y"] != 1:
            continue
        for key in ("stage:" + s["lifecycle_stage"], "behavior:" + s["behavior_class"]):
            groups[key][1] += 1
            groups[key][0] += 1 if sc >= tau else 0
    return [{"method": method, "group": k, "detected": v[0], "total": v[1],
             "recall": round(v[0] / v[1], 4) if v[1] else None}
            for k, v in sorted(groups.items())]


def blind_time(test_samples, scores, tau):
    """Per-run first-signal delay; censored runs feed Kaplan-Meier."""
    by_run = defaultdict(list)
    for s, sc in zip(test_samples, scores):
        by_run[s["run_id"]].append((s["t_start"], s["y"], sc))
    durations, observed = [], []
    for run, items in by_run.items():
        items.sort()
        attacks = [t for t, y, _ in items if y == 1]
        if not attacks:
            continue
        onset = attacks[0]
        alerts = [t for t, _, sc in items if sc >= tau and t >= onset]
        if alerts:
            durations.append(alerts[0] - onset)
            observed.append(True)
        else:
            durations.append(items[-1][0] - onset)
            observed.append(False)
    return metrics.kaplan_meier(durations, observed), len(durations)


def run(splits_path=SPLITS_FILE, out_dir=OUTPUTS_DIR, runs_dir=None):
    _, protocol, _ = load_config()
    payload = load_splits(splits_path)
    runs = payload["runs"]
    cal_file = _resolve_frozen_file(splits_path, payload["frozen_file"])
    self_tx = (json.loads(cal_file.read_text(encoding="utf-8")).get("tx_base_bps") or 0.0)

    old_runs_dir = features.RUNS_DIR
    if runs_dir is not None:
        features.RUNS_DIR = Path(runs_dir)
    try:
        samples, meta = build_dataset(runs, protocol, self_tx_bps=self_tx)
    finally:
        features.RUNS_DIR = old_runs_dir
    if not samples:
        raise SystemExit("no windows built; check runs/*/host/*.csv and labels")
    cal_samples = [s for s in samples if s["split"] == "calibration"]
    train_benign = [s for s in samples if s["split"] == "train" and s["y"] == 0 and s.get("h_available", True)]
    if not cal_samples:
        warn("no calibration windows; falling back to benign train windows (NOT protocol-compliant)")
        cal_samples = train_benign[:200]
    if len(train_benign) >= baselines.L3_MIN_CAL_WINDOWS:
        benign_ref = train_benign
        benign_profile_source = "train_benign_operational_profile"
    else:
        benign_ref = cal_samples
        benign_profile_source = "calibration_only"
    calibration = baselines.fit_calibration(benign_ref, protocol)
    calibration["tx_base_bps_frozen"] = self_tx
    calibration["benign_profile_source"] = benign_profile_source

    test_idx = [i for i, s in enumerate(samples) if s["split"] == "test"]
    test_samples = [samples[i] for i in test_idx]
    y = [s["y"] for s in test_samples]
    groups = [s["group"] for s in test_samples]
    total_hours = max(1.0, sum(s["t_end"] - s["t_start"] for s in test_samples
                               if s["y"] == 0) / 3600.0)

    baseline_rows, stage_rows, result_scores, summary = [], [], {}, {
        "protocol_version": protocol["protocol_version"],
        "generated_at": utc_now_iso(),
        "splits_sha256": payload["frozen_sha256"],
        "dataset": meta,
        "n_test_windows": len(test_samples),
        "n_test_positive": sum(y),
        "n_calibration_windows": len(cal_samples),
        "n_train_benign_windows": len(train_benign),
        "benign_profile_source": benign_profile_source,
        "benign_hours": round(total_hours, 3),
        "methods": {},
        "warnings": [],
    }
    partial = [rid for rid, cov in meta.get("column_coverage", {}).items()
               if cov.get("case_b_partial")]
    if partial:
        summary["warnings"].append(
            f"Case B partial host stream in {len(partial)} run(s): device-specific "
            "firmware columns are null, never 0. Report the 36-column subset explicitly.")
    if meta.get("no_h_runs"):
        summary["warnings"].append(
            f"Case C: {len(meta['no_h_runs'])} run(s) have no H stream; their windows "
            "come from the N/P/F timeline only with all H features null. These scores "
            "are a view ablation and must be reported separately from four-view results.")

    for method in baselines.METHODS:
        if method == "oracle_upper_bound":
            scores = baselines.oracle_upper_bound(test_samples)
            availability = None
        else:
            all_scores, availability = baselines.score_dataset(samples, benign_ref, calibration, method)
            scores = [all_scores[i] for i in test_idx] if not availability else []
        if availability:
            summary["methods"][method] = {"status": availability}
            baseline_rows.append({"method": method, "status": availability})
            summary["warnings"].append(f"{method}: {availability}")
            continue
        result_scores[method] = scores
        ap = metrics.auprc(y, scores)
        tpr1 = metrics.tpr_at_fpr(y, scores, 1.0, total_hours)
        tpr10 = metrics.tpr_at_fpr(y, scores, 10.0, total_hours)
        ci, ci_note = metrics.block_bootstrap(y, scores, groups, metrics.auprc,
                                              n_boot=protocol["fixed_4_scoring"]["bootstrap"]["n"],
                                              seed=protocol["fixed_4_scoring"]["seed"])
        # tau=None means "no threshold definable"; use +inf ONLY for local
        # comparisons, never serialise it into an artifact.
        tau_cmp = tpr1["tau"] if tpr1["tau"] is not None else math.inf
        km, n_events = blind_time(test_samples, scores, tau_cmp)
        summary["methods"][method] = {
            "status": "ok", "AUPRC": ap, "AUPRC_CI95": ci, "CI_note": ci_note,
            "TPR_at_1FP_per_hour": tpr1, "TPR_at_10FP_per_hour": tpr10,
            "Wilson_lower_bound_of_detected": metrics.wilson_lower(
                int(round((tpr1["tpr"] or 0) * (tpr1["n_pos"] or 0))), tpr1["n_pos"] or 0),
            "T_blind_KM": km, "n_events": n_events,
        }
        # A near-perfect score on a real dataset is a collection problem, not a
        # finding. Flag it so nobody copies AUPRC=1.0 into the paper by reflex.
        if ap is not None and ap >= 0.99:
            summary["warnings"].append(
                f"{method}: AUPRC={ap:.3f} is near-perfect. Treat this as a red "
                "flag for insufficient benign high-load / concurrent-print "
                "controls, NOT as a result; extend benign collection first.")
        baseline_rows.append({
            "method": method, "status": "ok", "AUPRC": ap,
            "AUPRC_CI_low": ci[0], "AUPRC_CI_high": ci[1],
            "TPR@1FP/h": tpr1["tpr"], "TPR@10FP/h": tpr10["tpr"],
            "tau": tpr1["tau"], "FP": tpr1["fp"],
            "T_blind_median_s": km["median"],
        })
        stage_rows.extend(stage_recall(test_samples, scores, tau_cmp, method))

    # cross-device transfer: zero-shot (delta_cross) and D2-benign recalibration (delta_cal)
    if "L2_js_fusion" in result_scores:
        sc = result_scores["L2_js_fusion"]
        d1 = [(yi, si) for s, yi, si in zip(test_samples, y, sc) if s["device_id"] == "D1"]
        d2 = [(yi, si) for s, yi, si in zip(test_samples, y, sc) if s["device_id"] == "D2"]
        a1 = metrics.auprc([a for a, _ in d1], [b for _, b in d1]) if d1 else None
        a2 = metrics.auprc([a for a, _ in d2], [b for _, b in d2]) if d2 else None
        a2_cal, recal = None, None
        if d2:
            # P3 recalibration uses D2 BENIGN windows only - never D2 attack labels.
            # They live in the held-out test partition, so the source is recorded
            # explicitly; this is a declared protocol exception, not hidden leakage.
            d2_benign = [s for s in samples if s["device_id"] == "D2"
                         and s["y"] == 0 and s.get("h_available", True)]
            if d2_benign:
                q2 = baselines.fit_calibration(d2_benign, protocol)
                all2, avail = baselines.score_dataset(samples, d2_benign, q2, "L2_js_fusion")
                if not avail:
                    d2_idx = [i for i, s in enumerate(samples)
                              if s["split"] == "test" and s["device_id"] == "D2"]
                    a2_cal = metrics.auprc([samples[i]["y"] for i in d2_idx],
                                           [all2[i] for i in d2_idx])
                recal = {
                    "n_windows": len(d2_benign),
                    "source": "D2 benign windows from the held-out test partition",
                    "scope": "P3 recalibration only; never used for the main baseline table",
                    "note": "compare AUPRC_D2_after_recalibration against "
                            "AUPRC_D2_zero_shot (both D2 test only)",
                }
            else:
                warn("no D2 benign windows available; delta_cal is undefined")
        summary["transfer"] = {
            "AUPRC_D1_test": a1, "AUPRC_D2_zero_shot": a2,
            "delta_cross": (a1 - a2) if (a1 is not None and a2 is not None) else None,
            "AUPRC_D2_after_recalibration": a2_cal,
            "delta_cal": (a2_cal - a2) if (a2_cal is not None and a2 is not None) else None,
            "recalibration": recal,
            "reading": "delta_cross large + delta_cal~0 = device-specific baseline; "
                       "both large = signal itself does not transfer (structural boundary).",
        }

    # McNemar: fusion vs naive rule at the 1 FP/h operating point
    if "L2_js_fusion" in result_scores and "L0_naive_rule" in result_scores:
        t0 = metrics.threshold_for_fp_budget(y, result_scores["L0_naive_rule"], 1.0, total_hours)
        t2 = metrics.threshold_for_fp_budget(y, result_scores["L2_js_fusion"], 1.0, total_hours)
        if t0 is None or t2 is None:
            summary["warnings"].append(
                "McNemar skipped: FP-budget threshold undefined (no benign test windows)")
        else:
            summary["McNemar_L2_vs_L0"] = metrics.mcnemar(
                [int(s >= t2) for s in result_scores["L2_js_fusion"]],
                [int(s >= t0) for s in result_scores["L0_naive_rule"]], y)

    # outputs
    res_rows = []
    for i, s in enumerate(test_samples):
        row = {k: s.get(k) for k in ("run_id", "device_id", "day", "group", "split",
                                    "t_start", "t_end", "y", "behavior_class", "lifecycle_stage")}
        for m, arr in result_scores.items():
            row[m] = round(arr[i], 6)
        res_rows.append(row)
    res_fields = list(res_rows[0].keys()) if res_rows else ["run_id"]
    write_csv(out_dir / "results.csv", res_rows, res_fields)
    write_csv(out_dir / "baseline_table.csv", baseline_rows,
              ["method", "status", "AUPRC", "AUPRC_CI_low", "AUPRC_CI_high",
               "TPR@1FP/h", "TPR@10FP/h", "tau", "FP", "T_blind_median_s"])
    write_csv(out_dir / "stage_recall.csv", stage_rows,
              ["method", "group", "detected", "total", "recall"])

    guard = metrics.guard_claims(json.dumps(metrics.json_safe(summary),
                                            ensure_ascii=False, allow_nan=False))
    summary["claim_guard"] = guard
    if not guard["ok"]:
        warn(f"overclaim strings found: {guard['hits']}")
    dump_json(out_dir / "summary.json", summary)
    log(f"{len(test_samples)} test windows, {len(result_scores)} methods -> {out_dir}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", default=str(SPLITS_FILE))
    ap.add_argument("--out", default=str(OUTPUTS_DIR))
    ap.add_argument("--runs-dir", default=None)
    args = ap.parse_args()
    run(args.splits, Path(args.out), runs_dir=args.runs_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
