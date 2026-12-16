"""Run one background job at a time (training, analysis, evaluation) so the UI stays responsive."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time

import psutil

from .config import ROOT

JOBS = ROOT / "jobs"
STATE = JOBS / "current.json"


def current() -> dict | None:
    if not STATE.exists():
        return None
    s = json.loads(STATE.read_text())
    try:
        s["alive"] = psutil.Process(s["pid"]).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        s["alive"] = False
    rc_file = JOBS / (s["id"] + ".exit")
    s["returncode"] = int(rc_file.read_text()) if rc_file.exists() else (None if s["alive"] else -1)
    return s


def start(module: str, args: list[str], label: str) -> dict:
    cur = current()
    if cur and cur["alive"]:
        raise RuntimeError(f"A job is already running: {cur['label']}")
    JOBS.mkdir(exist_ok=True)
    job_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{module.split('.')[-1]}"
    log = JOBS / f"{job_id}.log"
    cmd = [sys.executable, "-u", "-m", "lowlight._runner", str(JOBS / f"{job_id}.exit"), module, *args]
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=log.open("w", encoding="utf-8"), stderr=subprocess.STDOUT,
                         creationflags=flags, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    s = {"id": job_id, "pid": p.pid, "cmd": cmd, "log": str(log), "label": label, "started": time.time()}
    STATE.write_text(json.dumps(s))
    return s


def stop() -> None:
    cur = current()
    if cur and cur["alive"]:
        parent = psutil.Process(cur["pid"])
        for c in parent.children(recursive=True):
            c.kill()
        parent.kill()


def log_tail(s: dict, n: int = 30) -> str:
    try:
        text = open(s["log"], encoding="utf-8", errors="replace").read()
    except FileNotFoundError:
        return ""
    text = ANSI.sub("", text)
    # progress bars use \r; keep only the last state of each line
    lines = [l.split("\r")[-1].rstrip() for l in text.split("\n")]
    lines = [l for l in lines if l]
    return "\n".join(lines[-n:])


def progress(s: dict) -> str:
    """Last progress-bar state, e.g. the current epoch line."""
    try:
        text = ANSI.sub("", open(s["log"], encoding="utf-8", errors="replace").read())
    except FileNotFoundError:
        return ""
    parts = [p.strip() for p in text.replace("\n", "\r").split("\r") if p.strip()]
    return parts[-1] if parts else ""


ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
