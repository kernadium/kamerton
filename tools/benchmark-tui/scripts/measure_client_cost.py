"""Measure what the TUI's harness traffic costs this host: one command, and the follow stream.

Run from the repository root against any existing state, pinned outside a live measurement:

    taskset -c 16-31 .venv/bin/python -B tools/benchmark-tui/scripts/measure_client_cost.py \
        build/benchmark/tui-fixtures/<recording>

The numbers are diagnostic observations of this host, not a neutrality proof; the proof is
MEAS-001's alternating pairs with the TUI attached and detached.
"""

from __future__ import annotations

import argparse
import os
import resource
import signal
import subprocess
import time
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
HARNESS = [
    "env",
    "PYTHONPATH=tools/test-harness/src:canonical-reference/src",
    ".venv/bin/python",
    "-B",
    "-m",
    "kamerton_benchmark",
]


def children_cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def process_cpu_seconds(process_id: int) -> float:
    # proc(5): fields 14 and 15 of /proc/PID/stat are user and system time in clock ticks.
    fields = Path(f"/proc/{process_id}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state_root")
    parser.add_argument("--commands", type=int, default=10)
    parser.add_argument("--follow-seconds", type=float, default=60.0)
    arguments = parser.parse_args()
    location = ["--repository-root", ".", "--state-root", arguments.state_root]
    before = children_cpu_seconds()
    started = time.monotonic()
    for _command in range(arguments.commands):
        subprocess.run(
            [*HARNESS, "queue", "list", "--json", *location],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
        )
    cpu = (children_cpu_seconds() - before) / arguments.commands
    wall = (time.monotonic() - started) / arguments.commands
    print(f"queue list --json: {cpu:.2f} CPU s and {wall:.2f} wall s per command")
    follow = subprocess.Popen(
        [*HARNESS, "watch", "--jsonl", "--follow", *location],
        cwd=REPOSITORY_ROOT,
        stdout=subprocess.DEVNULL,
    )
    time.sleep(arguments.follow_seconds)
    # `env` replaces itself with the interpreter, so this process is the watch loop itself.
    used = process_cpu_seconds(follow.pid)
    follow.send_signal(signal.SIGINT)
    share = used / arguments.follow_seconds * 100
    print(
        f"watch --jsonl --follow: {used:.2f} CPU s in {arguments.follow_seconds:.0f} s "
        f"({share:.1f} % of one core); exit {follow.wait(timeout=30)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
