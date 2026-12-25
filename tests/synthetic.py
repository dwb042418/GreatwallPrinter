"""Synthetic run builder for tests. Never used for real data."""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from bootstrap import ROOT, load_json

COLS = load_json(ROOT / "labels" / "gprint_columns.json")["columns"]


def write_h_csv(path, t0=1788491690.0, n=300, cpu=12.0, tx_bps=73.0, seed=1, step=0.1):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    with path.open("w", encoding="ascii", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        tx_cum, rx_cum = 100000.0, 200000.0
        for i in range(n):
            t = t0 + i * step
            c = max(0.0, cpu + rng.uniform(-2.0, 2.0))
            tx_cum += tx_bps * step
            rx_cum += 60.0 * step
            rec = {
                "epoch": int(t), "cpu_pct": round(c, 2),
                "cpu_user": round(c * 0.6, 2), "cpu_sys": round(c * 0.3, 2),
                "cpu_idle": round(100 - c, 2), "cpu_iowait": 0.5, "cpu_softirq": 0.4,
                "intr": 1000 + i, "ctxt": 2000 + i, "procs_running": 1,
                "mem_total": 131072, "mem_free": 40000, "mem_avail": 60000, "mem_cached": 20000,
                "net_rx_bytes": int(rx_cum), "net_rx_pkts": i,
                "net_tx_bytes": int(tx_cum), "net_tx_pkts": i,
                "tcp_active": 1, "tcp_passive": 0, "tcp_attemptfails": 0,
                "tcp_currestab": 2, "tcp_retrans": 0, "tcp_outrsts": 0,
                "disk_rd_ios": i, "disk_wr_ios": i // 2,
                "disk_rd_bytes": i * 512, "disk_wr_bytes": i * 128,
                "busy": "FALSE", "toner": -1, "drum": -1,
                "local_recv_epoch_ns": int(t * 1e9),
                "local_recv_monotonic_ns": i * 100000000,
            }
            w.writerow([rec.get(c, "") for c in COLS])


def segment(run_id, device, t0, t1, behavior="benign", stage="B", surface=None):
    rec = {
        "run_id": run_id, "device_id": device,
        "behavior_class": behavior, "lifecycle_stage": stage,
        "t_start": t0, "t_end": t1,
        "views_available": ["H", "N", "P", "F", "G"],
        "attacker_cmd_hash": "sha256:" + "0" * 64,
        "collector_alive": True, "tamper_flag": "none", "split": "train",
        "scenario": "TEST", "exploit_id": "TEST",
        "threat_class": ["benign"] if behavior == "benign" else ["dos"],
        "clock_source": "mirror-pc-ptp",
    }
    if behavior == "benign":
        rec["benign_load"] = {"kind": "idle", "pages": None, "dpi": None,
                              "size_bytes": None, "clients": None}
    else:
        rec["attack_surface"] = surface or "local_binary"
    return rec


def write_run(root, run_id, *, cpu=12.0, tx_bps=73.0, behavior="benign",
              stage="B", surface=None, t0=1788491690.0, n=300, seed=1):
    run = Path(root) / run_id
    for sub in ["host", "network", "probe", "files", "ground_truth", "labels", "aligned"]:
        (run / sub).mkdir(parents=True, exist_ok=True)
    write_h_csv(run / "host" / "monitor_test_local_ns.csv", t0, n, cpu, tx_bps, seed)
    seg = segment(run_id, run_id.split("_")[0], t0, t0 + n * 0.1, behavior, stage, surface)
    (run / "labels" / "segment_labels.json").write_text(
        json.dumps({"run_id": run_id, "segments": [seg]}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return run
