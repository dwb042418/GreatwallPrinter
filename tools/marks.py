#!/usr/bin/env python3
"""Cross-platform replacement for upstream experiment_marks.py.

The upstream version imports fcntl and therefore cannot run on Windows. This
module keeps the EXACT same file format:

    # clock=local_epoch_ns interval=[start,end)
    <label>,<start_ns>,<end_ns>

so extract_local.py / label_check.py can consume it unchanged. On Linux you may
keep using the upstream mark.sh; on Windows use this.

    python tools/marks.py runs/<id>/marks.txt start S2_initial_access
    python tools/marks.py runs/<id>/marks.txt stop  S2_initial_access
    python tools/marks.py runs/<id>/marks.txt show
"""
from __future__ import annotations

import argparse
import csv
import errno
import os
import re
import sys
import time
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

CLOCK_HEADER = "# clock=local_epoch_ns interval=[start,end)\n"
LABEL_RE = re.compile(r"[A-Za-z0-9_-]+")


class FileLock:
    """Cross-platform lock compatible with upstream experiment_marks.py.

    On POSIX, uses fcntl.flock() on ``<path>.lock`` without unlinking it —
    matching upstream experiment_marks.py so both entry points can share the
    same marks.txt without leaving a stale lock file that blocks O_EXCL.
    On Windows (no fcntl), falls back to O_CREAT|O_EXCL lock files.
    """

    def __init__(self, path, timeout=10.0):
        self.path = Path(str(path) + ".lock")
        self.timeout = timeout
        self.acquired = False
        self._fh = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.timeout
        if fcntl is not None:
            fh = self.path.open("a", encoding="utf-8")
            try:
                while True:
                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        self._fh = fh
                        self.acquired = True
                        return self
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                            raise
                        if time.monotonic() > deadline:
                            raise TimeoutError(f"lock held too long: {self.path}")
                        time.sleep(0.02)
            except BaseException:
                fh.close()
                raise
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                self.acquired = True
                return self
            except FileExistsError:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"lock held too long: {self.path}")
                time.sleep(0.02)

    def __exit__(self, *exc):
        if self._fh is not None:
            try:
                if self.acquired and fcntl is not None:
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None
                self.acquired = False
            return False
        if self.acquired:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            self.acquired = False
        return False


def _read_rows(path):
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if text and not text.startswith(CLOCK_HEADER):
        raise ValueError("旧 marks 使用设备秒级时间，不能混用；请另存后重打标记")
    return list(csv.reader(text.splitlines()[1:])) if text else []


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        fh.write(CLOCK_HEADER)
        csv.writer(fh, lineterminator="\n").writerows(rows)
    os.replace(tmp, path)


def update_mark(path, action, label, now_ns=None):
    path = Path(path)
    if action not in ("start", "stop"):
        raise ValueError("action must be start or stop")
    if not LABEL_RE.fullmatch(label or ""):
        raise ValueError("标签只允许字母、数字、下划线和连字符")
    now_ns = time.time_ns() if now_ns is None else int(now_ns)
    with FileLock(path):
        rows = _read_rows(path)
        if action == "start":
            if any(r and r[0] == label for r in rows):
                raise ValueError(f"标签已存在: {label}，请使用新的实验标签")
            rows.append([label, str(now_ns), ""])
        else:
            open_rows = [r for r in rows if r and r[0] == label and (len(r) < 3 or not r[2])]
            if len(open_rows) != 1:
                raise ValueError(f"未找到唯一的未结束标签: {label}")
            if now_ns <= int(open_rows[0][1]):
                raise ValueError("本地时钟倒退，不能结束此窗口；检查时钟并重跑该段")
            open_rows[0][2] = str(now_ns)
        _write_rows(path, rows)
    return now_ns


def show(path):
    path = Path(path)
    print(path.read_text(encoding="utf-8") if path.exists() else "(空)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("marks_file")
    ap.add_argument("action", choices=["start", "stop", "show"])
    ap.add_argument("label", nargs="?", default="")
    args = ap.parse_args()
    try:
        if args.action == "show":
            show(args.marks_file)
        else:
            ns = update_mark(args.marks_file, args.action, args.label)
            print(f"[marks] {args.action} {args.label} local_epoch_ns={ns}")
    except (ValueError, TimeoutError) as exc:
        print(f"[marks] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
