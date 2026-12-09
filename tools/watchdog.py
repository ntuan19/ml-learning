#!/usr/bin/env python3
"""Resource watchdog for parallel authoring runs on one Mac.

Every 10 s, only for Python processes descended from a Claude Code process:
  - kill any process above PER_PROC_GB of resident memory;
  - if system memory in use (active + wired + compressed) exceeds MAX_USED_GB,
    kill the largest one;
  - if free disk on the home volume drops below MIN_DISK_GB, empty SCRATCH.
Everything is logged to LOG. Create STOP_FILE to make it exit.

    python tools/watchdog.py            # run in the foreground
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import time
from datetime import datetime

PER_PROC_GB = 3.0
MAX_USED_GB = 30.0
MIN_DISK_GB = 10.0
SCRATCH = "/private/tmp/ml-scratch"
LOG = "/tmp/ml-watchdog.log"
STOP_FILE = "/tmp/ml-watchdog.stop"


def log(msg: str) -> None:
    with open(LOG, "a") as f:
        f.write(f"{datetime.now():%H:%M:%S} {msg}\n")


def used_gb() -> float:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))

    def pages(label: str) -> int:
        m = re.search(label + r":\s+(\d+)", out)
        return int(m.group(1)) if m else 0

    return (pages("Pages active") + pages("Pages wired down") + pages("Pages occupied by compressor")) * page / 2**30


def processes() -> dict[int, tuple[int, float, str]]:
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss=,command="], capture_output=True, text=True).stdout
    procs = {}
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            pid, ppid, rss_kb, cmd = int(parts[0]), int(parts[1]), int(parts[2]), parts[3]
            procs[pid] = (ppid, rss_kb / 2**20, cmd)
    return procs


def agent_pythons(procs) -> list[tuple[float, int, str]]:
    """Python processes with a Claude Code ancestor, largest first."""
    found = []
    for pid, (ppid, rss, cmd) in procs.items():
        exe = os.path.basename(cmd.split()[0]).lower()
        if "python" not in exe or pid == os.getpid():
            continue
        p, hops = ppid, 0
        while p in procs and p > 1 and hops < 50:
            if "claude" in procs[p][2].lower():
                found.append((rss, pid, cmd[:150]))
                break
            p, hops = procs[p][0], hops + 1
    return sorted(found, reverse=True)


def kill(pid: int, why: str, cmd: str) -> None:
    log(f"KILL {pid} ({why}): {cmd}")
    try:
        os.kill(pid, signal.SIGTERM)
        time.sleep(3)
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def main() -> None:
    log(f"start: per-process {PER_PROC_GB} GB, system {MAX_USED_GB} GB, disk floor {MIN_DISK_GB} GB")
    tick = 0
    while not os.path.exists(STOP_FILE):
        pys = agent_pythons(processes())
        for rss, pid, cmd in pys:
            if rss > PER_PROC_GB:
                kill(pid, f"{rss:.1f} GB > {PER_PROC_GB} GB per process", cmd)
        used = used_gb()
        if used > MAX_USED_GB and pys:
            rss, pid, cmd = pys[0]
            kill(pid, f"system {used:.1f} GB > {MAX_USED_GB} GB; largest agent python {rss:.1f} GB", cmd)
        free = shutil.disk_usage(os.path.expanduser("~")).free / 2**30
        if free < MIN_DISK_GB and os.path.isdir(SCRATCH):
            log(f"DISK {free:.1f} GB free < {MIN_DISK_GB} GB: emptying {SCRATCH}")
            shutil.rmtree(SCRATCH, ignore_errors=True)
            os.makedirs(SCRATCH, exist_ok=True)
        if tick % 30 == 0:
            log(f"status: used {used:.1f} GB, disk free {free:.1f} GB, agent pythons {len(pys)}"
                + (f", largest {pys[0][0]:.1f} GB" if pys else ""))
        tick += 1
        time.sleep(10)
    log("stop file found, exiting")


if __name__ == "__main__":
    main()
