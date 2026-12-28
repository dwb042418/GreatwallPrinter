# PrintScope: Physics-Grounded Cross-Architecture Intrusion Detection Benchmark for Commercial Multifunction Printers

This repository provides the official, leakage-free **evaluation protocol**, **frozen calibration and split manifests**, **anonymized 15,498-window benchmark table**, **10-detector feature-matched ladder (`L0`–`L3d`)**, **unit test suite**, and **figure/table reproduction scripts** accompanying the *PrintScope* paper.

---

## Key Highlights

- **Dual-Architecture Physical MFP Corpus**: 362 synchronized runs (43.05 h, 15,498 10 s windows) captured across two commercial Linux multifunction printers with disjoint hardware architectures:
  - **D1 (`discovery`, Case A)**: Single-core MIPS32, Linux 4.4.94, 49 host columns (36 common `/proc` + 11 firmware state + 2 local timestamps).
  - **D2 (`held_out`, Case B)**: Quad-core aarch64, Linux 4.9.170, 38 host columns (11 firmware columns preserved as explicit `null`, never zero-imputed).
- **Four Synchronized Telemetry Views**: Host (`H`, 10 Hz `/proc` + firmware state), Network (`N`, passive flow telemetry), Active Probe (`P`, HTTP/IPP/SNMP RTT), and File Integrity (`F`, static rootfs SHA-256).
- **Five-Fixed Anti-Leakage Protocol (`config/protocol.json`)**:
  - Observer self-traffic subtraction (`tx_base_bps` frozen prior to attack injection)
  - Strict chronological & whole-device holdout splits (`P1`, `P2`, `P3`, and reverse `P2-rev`)
  - Tie-safe operational false-positive budget thresholding (`TPR@1FP/h`, `TPR@10FP/h`)
  - Block-bootstrap 95% confidence intervals & paired exact McNemar tests
- **Physics-Grounded Feature Parity (`v5`)**: Core-count alignment (`active_cores`, `cpu_user_per_core`), intra-window 10 Hz 90th-percentile transmit framing (`tx_pkt_len_p90`, 3-window causal median), fine-grained non-service flow cues, bounded 16-bin JS divergence, and causal 60 s persistence — supplied identically to `L2+`, Isolation Forest (`L3`), OC-SVM (`L3b`), MLP-AE (`L3c`), and causal GRU-AE (`L3d`).

---

## Integrity Verification (Frozen Manifests)

Before running any experiment, verify that the two cryptographically frozen manifests match the paper digests verbatim:

| Artifact | Path | Expected SHA-256 |
| :--- | :--- | :--- |
| Protocol Specification | `config/protocol.json` | prefix `5d1155815424e11d` |
| Frozen Observer Baseline | `outputs/calibration_frozen.json` | `e4f92adebd9e61f06efb309773a5fd38bde3aa0be3889853748a0f06d2eb39df` |

```bash
python -c "from bootstrap import sha256_file; from pathlib import Path; print('protocol:', sha256_file(Path('config/protocol.json'))[:16]); print('frozen:  ', sha256_file(Path('outputs/calibration_frozen.json')))"
```

---

## Repository Layout

```text
.
├── bootstrap.py                         # Configuration loader & SHA-256 helpers
├── config/
│   ├── protocol.json                    # Frozen five-fixed evaluation protocol (READ-ONLY)
│   ├── devices.json                     # Anonymized device topology (RFC 5737 IPs)
│   └── paths.json                       # Relative path configuration
├── collector/
│   └── calibrate.py                     # Observer baseline estimation & H-view discovery
├── splits/
│   └── make_splits.py                   # Chronological & device-holdout split generator
├── labels/
│   ├── scenario_map.csv                 # 19 benign, lifecycle (S1-S7), & evasion (T01-T04) scenarios
│   ├── attack_catalog.csv               # Behavioral primitive catalog (observational metadata only)
│   ├── gprint_columns.json              # 49-column Case A / 38-column Case B schema
│   ├── gprint_field_map.csv             # Cross-architecture field alignment map
│   ├── segment_labels.schema.json       # JSON Schema for nanosecond ground-truth intervals
│   └── label_check.py                   # Strict schema & timestamp validator
├── evaluation/
│   ├── features.py                      # 10 s windowing, observer subtraction, JS divergence
│   ├── baselines.py                     # L0-L2 calibrated baselines & oracle upper bound
│   ├── metrics.py                       # Tie-safe AUPRC, AUROC, TPR@FP/h, Wilson CI, block bootstrap
│   └── score.py                         # Kaplan-Meier T_blind & protocol evaluation engine
├── outputs/
│   ├── calibration_frozen.json          # Frozen observer TX_base & baseline parameters
│   └── eval_20261213_e7_with_b01_10h/
│       └── splits.json                  # Frozen 362-run chronological & device split manifest
├── data/
│   └── printscope_windows_15498.csv.gz  # Anonymized 15,498-window feature table (~2 MB)
├── results/
│   ├── eval_v5/                         # Verified v5 paper tables & McNemar summary JSON
│   └── eval_v2_ref/                     # Benign FP attribution & cross-arch axis shift tables
├── scripts/
│   ├── reproduce_from_windows.py        # Fast standalone reproduction from data/ (~15 s, no raw archive needed)
│   ├── run_level_stats_and_priors.py    # Run-level paired permutation tests, cluster CIs, & low-prior precision
│   ├── generate_paper_figures.py        # Reproduces all 7 paper figures (PDF + 300 DPI PNG)
│   ├── run_full_paper_experiments_v5.py # Full end-to-end reproduction from raw Zenodo archive
│   └── run_e5_ablation_v5.py            # Full raw-archive E5 multi-view ablation
└── tests/                               # Unit tests for metrics, baselines, features, labels, & schema
```

---

## Quickstart

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the Unit Test Suite

```bash
python -m unittest discover -s tests -v
```

(Or `pytest -q` if `pytest` is installed.)

### 3. Fast Paper Table Reproduction (No Raw Archive Required, ~15 s)

Reproduces the complete `L0`–`L3d` bidirectional feature-matched ladder (all 6 evaluation regimes) and E5 multi-view ablation directly from `data/printscope_windows_15498.csv.gz`, and automatically verifies numerical agreement against `results/eval_v5/`:

```bash
python scripts/reproduce_from_windows.py
python scripts/run_level_stats_and_priors.py
```

Add `--bootstrap` to `reproduce_from_windows.py` to recompute 1,000-resample day-block bootstrap 95% confidence intervals. `run_level_stats_and_priors.py` computes 20,000-resample run-level paired permutation tests, 2,000-replicate run-level cluster bootstrap CIs, calibration-run threshold CIs, and low-prevalence (`1%`, `0.1%`) precision & FP/day tables.

### 4. Reproduce All 7 Paper Figures

```bash
python scripts/generate_paper_figures.py --out figures_out
```

Generates both publication-ready vector `.pdf` and 300 DPI `.png` files (`fig0_framework` through `fig6_sensitivity`).

---

## Reproducing from the Raw 1.75 GB Telemetry Archive (Zenodo)

Because the raw 10 Hz host CSV streams (`1.04 GB`) and flow summaries exceed GitHub's repository size limit, the full raw archive (`archive/runs/`) is distributed separately via Zenodo (link to be added upon de-anonymization / archival deposit). To rerun the entire pipeline from raw 10 Hz telemetry:

1. Extract the Zenodo archive so that run directories reside at `archive/runs/<run_id>/`.
2. Run the complete v5 benchmark suite (including JS bin sweeps, component ablation, sensitivity sweeps, and paired McNemar tests):
   ```bash
   python scripts/run_full_paper_experiments_v5.py --out outputs/reproduced_raw_v5
   python scripts/run_e5_ablation_v5.py --out outputs/reproduced_raw_v5/table_e5_ablation_v5.csv
   ```

---

## Summary of Main Results (`results/eval_v5/table1_v5_fair_ladder.csv`)

| Method | Size (KB) | D1 Multi-Day P1 AUPRC | D1→D2 ZS (P2) AUPRC / TPR@1 | D1→D2 Recal (P3) AUPRC / TPR@1 | D2→D1 Rev-ZS AUPRC / TPR@1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `L0_naive_rule` | 0.10 | 0.654 | 0.779 / 0.145 | 0.779 / 0.145 | 0.654 / 0.148 |
| `L1_ewma` | 0.45 | 0.788 | 0.858 / 0.258 | 0.903 / 0.569 | 0.833 / 0.369 |
| `L1_cusum` | 0.45 | 0.692 | 0.802 / 0.236 | 0.855 / 0.471 | 0.822 / 0.371 |
| `L2_js_fusion` | 0.45 | 0.819 | 0.880 / 0.289 | 0.880 / 0.254 | 0.805 / 0.228 |
| **`L2p_core_mw` (`L2+`)** | **1.89** | **0.884** | **0.955 / 0.625** | **0.958 / 0.620** | **0.916 / 0.528** |
| `L3_isolation_forest` | 2,163.9 | 0.882 | 0.918 / 0.320 | 0.946 / 0.538 | 0.910 / 0.440 |
| `L3b_ocsvm` | 53.75 | 0.896 | 0.959 / 0.594 | 0.961 / 0.677 | 0.909 / 0.479 |
| `L3c_mlp_ae` | 9.61 | 0.889 | 0.951 / 0.562 | 0.957 / 0.622 | 0.912 / 0.506 |
| **`L3d_gru_ae`** | **27.94** | **0.899** | **0.964 / 0.706** | **0.966 / 0.688** | **0.922 / 0.573** |

---

## Ethical & Safety Red Lines

To prevent misuse while preserving full scientific reproducibility:

1. **No Exploit or Attack Payloads**: All device-side stimulus scripts, compiled binaries, and SSH provisioning helpers are intentionally excluded. Only observational metadata (`labels/attack_catalog.csv`, `labels/scenario_map.csv`) and benign/telemetry features are released.
2. **Network & Hardware Sanitization**: All internal laboratory IP addresses have been replaced with RFC 5737 documentation addresses (`192.0.2.0/24`), device serial numbers and hostnames have been stripped, and raw packet captures (`.pcap`) are excluded from this repository.

---

## License

This artifact is released under the MIT License. See [LICENSE](LICENSE) for details.
