#!/usr/bin/env python3
"""marks.txt + stages.jsonl  ->  schema-validated segment_labels.json

This is the ONLY place where raw marks become four-axis labels:
    lifecycle_stage | behavior_class | attack_surface | threat_class (+ tamper_flag)

Design rules (from the A-case protocol):
  * grouping key is behaviour_class, never exploit_id
  * attack commands never enter the dataset, only sha256 digests
  * missing measurements are null, never 0
  * incomplete windows are reported, never fabricated
  * S2 launch burst stays INSIDE the window (the upstream LAUNCH_SETTLE=2 removed it)

Pure standard library. Usage:
    python labels/label_check.py --run D1_20261110_E2_A08_r001
    python labels/label_check.py --check runs/<id>/labels/segment_labels.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bootstrap import (ROOT, LABELS_DIR, RUNS_DIR, dump_json, load_config,
                       load_csv, load_json, log, utc_now_iso, warn)

SCHEMA = load_json(LABELS_DIR / "segment_labels.schema.json")
CLOCK_HEADER = "# clock=local_epoch_ns interval=[start,end)"
RUN_ID_RE = re.compile(SCHEMA["properties"]["run_id"]["pattern"])
VIEW_DIRS = {"H": "host", "N": "network", "P": "probe", "F": "files", "G": "ground_truth"}


# --------------------------------------------------------------------------- #
# schema validation (self-contained; jsonschema is an optional enhancement)
# --------------------------------------------------------------------------- #
def _type_ok(value, typ):
    names = typ if isinstance(typ, list) else [typ]
    table = {
        "string": lambda v: isinstance(v, str),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "array": lambda v: isinstance(v, list),
        "object": lambda v: isinstance(v, dict),
        "null": lambda v: v is None,
    }
    return any(table[t](value) for t in names)


def validate_segment(rec, schema=SCHEMA):
    """Return a list of human-readable errors; [] means valid."""
    errs = []
    props = schema["properties"]
    for key in schema.get("required", []):
        if key not in rec:
            errs.append(f"missing required field: {key}")
    for key, value in rec.items():
        if key not in props:
            if schema.get("additionalProperties", True) is False:
                errs.append(f"unknown field: {key}")
            continue
        spec = props[key]
        if "type" in spec and not _type_ok(value, spec["type"]):
            errs.append(f"{key}: wrong type {type(value).__name__}, want {spec['type']}")
            continue
        if "enum" in spec and value not in spec["enum"]:
            errs.append(f"{key}: {value!r} not in enum")
        if "pattern" in spec and isinstance(value, str):
            if not re.search(spec["pattern"], value):
                errs.append(f"{key}: {value!r} violates pattern {spec['pattern']}")
        if "minimum" in spec and isinstance(value, (int, float)) and value < spec["minimum"]:
            errs.append(f"{key}: below minimum")
        if spec.get("type") == "array":
            items = spec.get("items", {})
            if spec.get("uniqueItems") and len(set(map(str, value))) != len(value):
                errs.append(f"{key}: duplicate items")
            if "enum" in items:
                for v in value:
                    if v not in items["enum"]:
                        errs.append(f"{key}: item {v!r} not in item enum")
            if "minItems" in spec and len(value) < spec["minItems"]:
                errs.append(f"{key}: fewer than minItems")
        if "anyOf" in spec and value is not None:
            sub = spec["anyOf"][1]
            for k, v in value.items():
                if k not in sub.get("properties", {}):
                    errs.append(f"{key}.{k}: not allowed")
                elif "enum" in sub["properties"][k] and v not in sub["properties"][k]["enum"]:
                    errs.append(f"{key}.{k}: {v!r} not in enum")

    # allOf conditionals
    bc = rec.get("behavior_class")
    if bc == "benign" and "benign_load" not in rec:
        errs.append("allOf: benign segments require benign_load")
    if bc is not None and bc != "benign" and "attack_surface" not in rec:
        errs.append("allOf: attack segments require attack_surface")
    if "t_start" in rec and "t_end" in rec:
        if isinstance(rec["t_start"], (int, float)) and isinstance(rec["t_end"], (int, float)):
            if rec["t_end"] <= rec["t_start"]:
                errs.append("t_end must be > t_start (half-open interval [start,end))")
    if bc == "benign" and rec.get("lifecycle_stage") != "B":
        errs.append("benign segment must use lifecycle_stage B")
    return errs


def validate_file(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    records = data if isinstance(data, list) else data.get("segments", [])
    errs = []
    for i, rec in enumerate(records):
        for e in validate_segment(rec):
            errs.append(f"segment[{i}]: {e}")
    return records, errs


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
def load_marks(path):
    """Parse upstream marks.txt (nanosecond, 3-column CSV, half-open intervals)."""
    if not path.is_file():
        return {}, ["marks.txt missing (optional if stages.jsonl carries timestamps)"]
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or not lines[0].startswith(CLOCK_HEADER):
        return {}, ["marks.txt uses the obsolete second-level clock; upstream rejects it too"]
    out, notes = {}, []
    for row in csv.reader(lines[1:]):
        if not row or not row[0].strip():
            continue
        label = row[0].strip()
        try:
            start = int(row[1])
            end = int(row[2]) if len(row) > 2 and row[2].strip() else None
        except (ValueError, IndexError):
            notes.append(f"marks row {label!r}: unparsable timestamp, skipped")
            continue
        if end is None:
            notes.append(f"marks row {label!r}: unclosed window -> INCOMPLETE, not fabricated")
            continue
        if end <= start:
            notes.append(f"marks row {label!r}: clock went backwards, skipped")
            continue
        out[label] = (start, end)
    return out, notes


def load_stages(path):
    if not path.is_file():
        return [], ["stages.jsonl missing"]
    out, notes = [], []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            notes.append(f"stages.jsonl line {lineno}: {exc}")
    return out, notes


def scenario_index():
    rows = load_csv(LABELS_DIR / "scenario_map.csv")
    return {r["scenario"]: r for r in rows}


def catalog_index():
    rows = load_csv(LABELS_DIR / "attack_catalog.csv")
    return {r["id"]: r for r in rows}


def digest(text):
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# conversion
# --------------------------------------------------------------------------- #
def infer_views(run_path, expected):
    present = []
    for view, sub in VIEW_DIRS.items():
        d = run_path / sub
        if d.is_dir() and any(p.is_file() and p.stat().st_size > 0 for p in d.iterdir()):
            present.append(view)
    missing = [v for v in expected if v not in present]
    return present or list(expected), missing


def infer_collector_alive(run_path):
    hb = run_path / "host" / "heartbeat.jsonl"
    if not hb.is_file():
        return True, "assumed (no heartbeat.jsonl; verify manually)"
    gaps = 0
    for line in hb.read_text(encoding="utf-8", errors="replace").splitlines():
        if "gap" in line.lower() or "stall" in line.lower():
            gaps += 1
    return gaps == 0, f"heartbeat gaps={gaps}"


def build_segment(run_id, stage, marks, smap, cat, devices, expected_views,
                  run_path, include_launch):
    rid_parts = run_id.split("_")
    device_id = rid_parts[0]
    scenario = stage.get("scenario") or stage.get("label") or ""
    sm = smap.get(scenario, {})
    cid = stage.get("catalog_id") or sm.get("catalog_id") or ""
    crow = cat.get(cid, {})

    label_key = stage.get("label") or scenario
    t_start_ns, t_end_ns = None, None
    if label_key in marks:
        t_start_ns, t_end_ns = marks[label_key]
    if "t_start_ns" in stage:
        t_start_ns = int(stage["t_start_ns"])
    if "t_end_ns" in stage:
        t_end_ns = int(stage["t_end_ns"])

    # B2 fix: the initial-access launch burst must stay inside the S2 window.
    if include_launch and stage.get("lifecycle_stage") == "S2" and stage.get("launch_confirmed_ns"):
        launch = int(stage["launch_confirmed_ns"])
        if t_start_ns is None or launch < t_start_ns:
            t_start_ns = launch

    if t_start_ns is None or t_end_ns is None or t_end_ns <= t_start_ns:
        return None, ["missing or invalid time window -> INCOMPLETE (not fabricated)"]

    behavior = stage.get("behavior_class") or sm.get("behavior_class") or crow.get("behavior_class")
    lifecycle = stage.get("lifecycle_stage") or sm.get("lifecycle_stage") or crow.get("stage")
    lifecycle_note = ""
    if behavior == "benign":
        lifecycle = "B"
    elif isinstance(lifecycle, str) and "/" in lifecycle:
        allowed = set(SCHEMA["properties"]["lifecycle_stage"]["enum"])
        primary = next((part.strip() for part in lifecycle.split("/") if part.strip() in allowed), None)
        if primary:
            lifecycle_note = f"catalog_stages={lifecycle}"
            lifecycle = primary

    surface = stage.get("attack_surface") or sm.get("attack_surface") or crow.get("attack_surface")
    if behavior == "benign":
        surface = None
    elif not surface:
        surface = "network_protocol"

    tc_raw = stage.get("threat_class") or sm.get("threat_class") or crow.get("threat_class") or ""
    if isinstance(tc_raw, str):
        threat = [x for x in tc_raw.split(";") if x]
    else:
        threat = list(tc_raw)
    if behavior == "benign":
        threat = ["benign"]

    benign_load = None
    if behavior == "benign":
        kind = (stage.get("benign_load") or {}).get("kind") or sm.get("benign_load") or crow.get("subtype")
        if not kind or kind == "null":
            kind = "idle"
        benign_load = {"kind": kind, "pages": None, "dpi": None,
                       "size_bytes": None, "clients": None}

    views, missing_views = infer_views(run_path, expected_views)
    alive, alive_note = infer_collector_alive(run_path)

    rec = {
        "run_id": run_id,
        "device_id": device_id,
        "model": devices["devices"][device_id].get("model"),
        "firmware": devices["devices"][device_id].get("firmware"),
        "kernel": devices["devices"][device_id].get("kernel"),
        "day": stage.get("day"),
        "scenario": scenario,
        "exploit_id": stage.get("exploit_id") or scenario,
        "attack_surface": surface,
        "threat_class": threat,
        "behavior_class": behavior,
        "lifecycle_stage": lifecycle,
        "t_start": t_start_ns / 1e9,
        "t_end": t_end_ns / 1e9,
        "clock_source": stage.get("clock_source", "mirror-pc-ptp"),
        "ntp_offset_ms": stage.get("ntp_offset_ms"),
        "views_available": views,
        "benign_load": benign_load,
        "paper_state": stage.get("paper_state"),
        "attacker_cmd_hash": stage.get("attacker_cmd_hash") or digest("benign" if behavior == "benign" else scenario or "none"),
        "collector_alive": alive,
        "tamper_flag": stage.get("tamper_flag") or sm.get("tamper_flag") or "none",
        "split": "test" if device_id == "D2" else "train",
        "notes": "; ".join(x for x in [stage.get("notes", ""),
                                       lifecycle_note,
                                       f"missing views: {','.join(missing_views)}" if missing_views else "",
                                       alive_note] if x),
    }
    # drop optional nulls that the schema would still accept but that add noise
    for k in ["model", "firmware", "kernel", "day", "ntp_offset_ms", "paper_state", "notes"]:
        if rec[k] is None or rec[k] == "":
            del rec[k]
    return rec, []


def convert_run(run_id, *, include_launch=True, strict=False):
    devices, _, paths = load_config()
    run_path = RUNS_DIR / run_id
    if not run_path.is_dir():
        raise SystemExit(f"run directory not found: {run_path}")
    if not RUN_ID_RE.match(run_id):
        raise SystemExit(f"run_id violates schema pattern: {run_id}")

    dev_id = run_id.split("_")[0]
    expected = devices["devices"][dev_id].get("views", ["H", "N", "P", "F"])
    marks, mark_notes = load_marks(run_path / "marks.txt")
    stages, stage_notes = load_stages(run_path / "ground_truth" / "stages.jsonl")
    smap, cat = scenario_index(), catalog_index()

    # If no stages.jsonl, synthesise stage records from marks (labels must be scenario ids).
    if not stages and marks:
        stages = [{"label": k, "scenario": k, "t_start_ns": v[0], "t_end_ns": v[1]}
                  for k, v in marks.items()]
        stage_notes.append("no stages.jsonl; derived from marks.txt labels (labels MUST be SC-*/NEW-* ids)")

    segments, problems = [], []
    for st in stages:
        rec, errs = build_segment(run_id, st, marks, smap, cat, devices, expected,
                                  run_path, include_launch)
        problems.extend(errs)
        if rec is None:
            continue
        verrs = validate_segment(rec)
        if verrs:
            problems.extend(f"{rec.get('scenario')}: {e}" for e in verrs)
            if strict:
                continue
        segments.append(rec)

    report = {
        "run_id": run_id,
        "generated_at": utc_now_iso(),
        "n_marks": len(marks),
        "n_stages": len(stages),
        "n_segments": len(segments),
        "include_launch_window": include_launch,
        "notes": mark_notes + stage_notes,
        "problems": problems,
        "schema_id": SCHEMA.get("$id"),
        "split_note": "split here is an initial value; only outputs/splits.json has evaluation authority",
    }
    out = run_path / "labels" / "segment_labels.json"
    dump_json(out, {"run_id": run_id, "segments": segments})
    dump_json(run_path / "labels" / "label_report.json", report)
    try:
        shown = str(out.relative_to(ROOT))
    except ValueError:
        shown = str(out)
    log(f"{run_id}: {len(segments)} segments -> {shown}")
    if problems:
        warn(f"{run_id}: {len(problems)} problems, see label_report.json")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", help="run id, e.g. D1_20261110_E2_A08_r001")
    ap.add_argument("--check", help="validate an existing segment_labels.json and exit")
    ap.add_argument("--no-launch", action="store_true", help="exclude S2 launch burst (NOT recommended)")
    ap.add_argument("--strict", action="store_true", help="drop invalid segments instead of reporting them")
    args = ap.parse_args()

    if args.check:
        records, errs = validate_file(args.check)
        for e in errs:
            print("ERROR", e)
        print(f"checked {len(records)} segments, {len(errs)} errors")
        return 1 if errs else 0
    if not args.run:
        ap.error("provide --run or --check")
    report = convert_run(args.run, include_launch=not args.no_launch, strict=args.strict)
    return 1 if report["problems"] and args.strict else 0


if __name__ == "__main__":
    sys.exit(main())
