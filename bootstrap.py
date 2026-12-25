"""Shared bootstrap for every entry point in the Detection repository.

Zero third-party dependencies. All entry points do:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from bootstrap import ROOT, load_config, ...
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "config"
LABELS_DIR = ROOT / "labels"
RUNS_DIR = ROOT / "runs"
OUTPUTS_DIR = ROOT / "outputs"
COLLECTOR_DIR = ROOT / "collector"
GPRINT_DIR = COLLECTOR_DIR / "gprint"
GPRINT_SCRIPTS = GPRINT_DIR / "exp_print" / "scripts"


def load_json(path, default=None):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.is_file():
        if default is not None:
            return default
        raise FileNotFoundError(f"required file missing: {p}")
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def strict_json(obj):
    """Map NaN / +/-Inf to None. Python's json.dumps would otherwise emit
    `NaN` / `Infinity`, which are NOT valid JSON and break Zenodo/CSV tooling.
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [strict_json(v) for v in obj]
    return obj


def dump_json(path, obj, *, sort_keys=False):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(strict_json(obj), fh, ensure_ascii=False, indent=2,
                  sort_keys=sort_keys, allow_nan=False)
        fh.write("\n")
    return p


def load_config():
    """Return (devices, protocol, paths)."""
    return (
        load_json(CONFIG_DIR / "devices.json"),
        load_json(CONFIG_DIR / "protocol.json"),
        load_json(CONFIG_DIR / "paths.json"),
    )


def gprint_columns():
    """Authoritative 49-column order from monitor_daemon.sh HEADER."""
    return load_json(LABELS_DIR / "gprint_columns.json")["columns"]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(raw)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def epoch_ns() -> int:
    import time
    return time.time_ns()


def run_dir(run_id: str) -> Path:
    return RUNS_DIR / run_id


def ensure_layout():
    for d in ["config", "labels", "stimuli/private", "splits", "evaluation",
              "scripts", "tools", "runs", "outputs", "collector/mirror", "collector/device"]:
        (ROOT / d).mkdir(parents=True, exist_ok=True)


def log(msg: str):
    print(f"[detection] {msg}", file=sys.stdout, flush=True)


def warn(msg: str):
    print(f"[detection][WARN] {msg}", file=sys.stderr, flush=True)


def load_csv(path):
    import csv
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def optional_import(name):
    """Return module or None. Used for numpy / sklearn / jsonschema enhancements."""
    try:
        return __import__(name)
    except Exception:
        return None


def bash_executable():
    """Return a usable bash for subprocess, or None.

    On Windows, CreateProcess searches System32 *before* PATH, so a bare
    ``"bash"`` resolves to C:\\Windows\\System32\\bash.exe (a WSL shim) even
    when a real Git Bash is first in PATH. That shim may be blocked by policy
    and its UTF-16 diagnostics break ``text=True`` decoding. Always pass an
    absolute path when one can be found. On Linux this is a no-op.
    """
    import shutil
    found = shutil.which("bash")
    if os.name != "nt":
        return found
    if found and "system32" not in str(found).lower():
        return str(Path(found).resolve())
    for cand in (os.environ.get("PORTABLEGIT_BASH"),):
        if cand and Path(cand).is_file():
            return str(Path(cand).resolve())
    return found


def shell_output(raw):
    """Decode subprocess output without letting a non-UTF-8 codepage crash us."""
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def printer_host(device_id: str, *, strict: bool = False, devices: dict | None = None):
    """Return ``(host, problems)`` for a device and guard the D2 cross-device hazard.

    When ``D2.host`` is missing, every vendored script falls back to
    ``root@print`` (D1). A stimulus would then be delivered to D1 while its
    ``run_id`` claims D2 -- the discovery device gets contaminated and the
    whole-device held-out split (and ``delta_cross``) becomes worthless.
    ``strict=True`` is used by all ``--execute`` entry points and refuses to run.

    ``devices`` can be supplied by tests so this stays pure and does not need
    to touch the real config file.
    """
    if devices is None:
        devices, _, _ = load_config()
    cfg = devices.get("devices", {})
    d = cfg.get(device_id)
    if d is None:
        raise KeyError(f"unknown device {device_id!r}; edit config/devices.json first")
    host = d.get("host")
    d1_host = (cfg.get("D1") or {}).get("host")
    problems: list[str] = []
    if (not isinstance(host, str) or not host.strip()
            or "<" in host or "E0" in host or " " in host.strip()):
        problems.append(
            f"{device_id}.host is not configured in config/devices.json "
            f"(run E0 first: python scripts/e0_inventory.py probe --device {device_id} "
            f"--host root@<{device_id}_IP> --write)")
    if device_id != "D1" and isinstance(host, str) and host and host == d1_host:
        problems.append(
            f"{device_id}.host equals D1.host ({host!r}); a held-out device "
            "must have its own address")
    if problems and strict:
        raise SystemExit(
            "[execution refused] " + " ; ".join(problems)
            + "\nRefusing to run: the stimulus would hit the wrong printer and "
              "D2's held-out test partition would be corrupted. "
              "Complete E0 and fill config/devices.json first.")
    return (host if not problems else None), problems


def device_env(device_id: str, *, stimulus: str | None = None) -> dict:
    """Environment variables used to parameterise the vendored g-print scripts.

    Always overwrite (or clear) PRINTER_HOST / PRINTER_QUEUE instead of
    inheriting a stale value from the parent shell -- an inherited
    ``PRINTER_HOST=root@print`` would silently redirect a D2 run to D1.
    """
    devices, _, _ = load_config()
    d = devices["devices"].get(device_id)
    if d is None:
        raise KeyError(f"unknown device {device_id!r}; edit config/devices.json first")
    host, _ = printer_host(device_id, devices=devices)
    env = dict(os.environ)
    env["PRINTER_ID"] = device_id
    env["PRINTER_ROLE"] = d.get("role", "")
    if d.get("case"):
        env["PRINTER_CASE"] = str(d["case"])
    else:
        env.pop("PRINTER_CASE", None)
    if "aarch64" in str(d.get("kernel") or "").lower():
        env.setdefault("REMOTE_BIN", "/tmp/detection_payload")
    if host:
        env["PRINTER_HOST"] = host
    else:
        env.pop("PRINTER_HOST", None)
    queue = d.get("b01_queue") if stimulus == "B01" else None
    if queue or d.get("queue"):
        env["PRINTER_QUEUE"] = queue or d["queue"]
    else:
        env.pop("PRINTER_QUEUE", None)
    if queue and d.get("b01_queue_uri"):
        env["PRINTER_QUEUE_URI"] = d["b01_queue_uri"]
    else:
        env.pop("PRINTER_QUEUE_URI", None)
    return env
