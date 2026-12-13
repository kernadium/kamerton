"""Shared subprocess helpers for GPU counter proof and control tests (CPU-only)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from kamerton_build import execution, gpu_authority, gpu_slots
from kamerton_build.gpu_authority import DECLARED, GpuAuthority, GpuPlan
from kamerton_quality.gate_registry import APPROVED_BUDGETS, QualityComponent

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT
from tools.quality.tests.build_frontdoor.gpu_authority_support import (
    HELPER_LIFETIME_SECONDS,
    STARTED_HELPERS,
)

# Lightweight worker script run inside `python -m kamerton_build.gpu_authority run`.
CLI_WORKER = """
import json, os, signal, sys, threading, time
from pathlib import Path

worker_id, started_dir, release_file, event_log, trap_term = sys.argv[1:6]
if trap_term == "1":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

def end_after_lifetime():
    time.sleep(float(os.environ.get("HELPER_LIFETIME_SECONDS", "120")))
    os._exit(9)

threading.Thread(target=end_after_lifetime, daemon=True).start()

info = {
    "id": worker_id,
    "pid": os.getpid(),
    "mode": os.environ.get("KAMERTON_GPU_RUN_MODE"),
    "slot": os.environ.get("KAMERTON_GPU_SLOT"),
    "solo_rerun": os.environ.get("KAMERTON_GPU_SOLO_RERUN"),
}
start_path = Path(started_dir) / f"{worker_id}.json"
tmp = start_path.with_suffix(".tmp")
tmp.write_text(json.dumps(info), encoding="utf-8")
tmp.replace(start_path)

with open(event_log, "a", encoding="utf-8") as fh:
    fh.write(f"start {worker_id} {os.getpid()} {time.monotonic():.6f}\\n")
    fh.flush()

release = Path(release_file)
while not release.exists():
    time.sleep(0.01)

with open(event_log, "a", encoding="utf-8") as fh:
    fh.write(f"end {worker_id} {os.getpid()} {time.monotonic():.6f}\\n")
    fh.flush()
"""

# Direct GpuAuthority launcher that spawns a child holding inherited lock descriptors.
RAW_LAUNCHER = """
import os, subprocess, sys, time
from pathlib import Path
from kamerton_build.gpu_authority import DECLARED, GpuAuthority, Job

lock_path, max_slots, worker_pid_file, release_file = sys.argv[1:5]
authority = GpuAuthority(
    Path(lock_path),
    poll_seconds=0.02,
    max_slots=int(max_slots),
    memory_reserve_bytes=lambda: 1,
    read_mem_available_bytes=lambda: 1024,
)
worker_code = (
    "import os, pathlib, sys, time\\n"
    "pid_path, rel_path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])\\n"
    "tmp = pid_path.with_suffix('.tmp')\\n"
    "tmp.write_text(str(os.getpid()), encoding='ascii')\\n"
    "tmp.replace(pid_path)\\n"
    "while not rel_path.exists():\\n"
    "    time.sleep(0.01)\\n"
)

def run_worker(lease):
    proc = subprocess.Popen(
        [sys.executable, "-c", worker_code, worker_pid_file, release_file],
        pass_fds=lease.descriptors,
        start_new_session=True,
    )
    return proc.wait()

raise SystemExit(authority.run(Job(DECLARED, "raw-launcher", "worker"), run_worker))
"""

# External holder speaking the gpu-run lock protocol (LOCK_EX or LOCK_SH + slot-i.lock).
EXTERNAL_PROTOCOL_HOLDER = """
import fcntl, json, os, sys, time
from pathlib import Path

lock_path, mode, slot_num, ready_file, release_file = sys.argv[1:6]
lock = Path(lock_path)
gpu_fd = os.open(lock, os.O_RDWR)
slot_fd = None
if mode == "exclusive":
    fcntl.flock(gpu_fd, fcntl.LOCK_EX)
else:
    sdir = lock.parent / "gpu-slots"
    sdir.mkdir(parents=True, exist_ok=True)
    adm = os.open(sdir / "admission.lock", os.O_CREAT | os.O_RDWR, 0o666)
    fcntl.flock(adm, fcntl.LOCK_EX)
    try:
        fcntl.flock(gpu_fd, fcntl.LOCK_SH)
        slot_fd = os.open(sdir / f"slot-{slot_num}.lock", os.O_CREAT | os.O_RDWR, 0o666)
        fcntl.flock(slot_fd, fcntl.LOCK_EX)
        meta = {"pid": os.getpid(), "lane": "external-train", "engine": "mojo", "mem_gib": 10}
        (sdir / f"slot-{slot_num}.meta").write_text(json.dumps(meta), encoding="utf-8")
    finally:
        os.close(adm)

Path(ready_file).write_text("ready", encoding="utf-8")
while not Path(release_file).exists():
    time.sleep(0.01)

if slot_fd is not None:
    os.close(slot_fd)
os.close(gpu_fd)
"""


def cli_env(
    lock: Path,
    *,
    max_slots: str | None = None,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Environment for GPU counter CLI subprocesses with minimal memory reserve for tests."""
    env = {
        **os.environ,
        gpu_authority.SWITCH: str(lock),
        gpu_slots.MEMORY_RESERVE_SWITCH: "1",
        "HELPER_LIFETIME_SECONDS": str(HELPER_LIFETIME_SECONDS),
    }
    if max_slots is None:
        env.pop(gpu_authority.MAX_SLOTS_SWITCH, None)
    else:
        env[gpu_authority.MAX_SLOTS_SWITCH] = max_slots
    if extra:
        env.update(extra)
    return env


def spawn_helper(argv: list[str], env: Mapping[str, str]) -> subprocess.Popen[bytes]:
    """Start a tracked helper subprocess with closed DEVNULL streams."""
    proc = subprocess.Popen(
        argv,
        cwd=ROOT,
        env=dict(env),
        stderr=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        start_new_session=True,
    )
    STARTED_HELPERS.append(proc)
    return proc


def spawn_cli_worker(
    lock: Path,
    worker_id: str,
    paths: tuple[Path, Path, Path],
    *,
    max_slots: str | None = "2",
    flags: tuple[bool, bool] = (False, False),
) -> subprocess.Popen[bytes]:
    """Launch one worker through `python -m kamerton_build.gpu_authority run`."""
    started_dir, release_file, event_log = paths
    exclusive, trap_term = flags
    argv = [
        sys.executable,
        "-m",
        "kamerton_build.gpu_authority",
        "run",
        "--lane",
        worker_id,
        *(("--exclusive",) if exclusive else ()),
        "--",
        sys.executable,
        "-c",
        CLI_WORKER,
        worker_id,
        str(started_dir),
        str(release_file),
        str(event_log),
        "1" if trap_term else "0",
    ]
    return spawn_helper(argv, cli_env(lock, max_slots=max_slots))


def started_ids(started_dir: Path) -> dict[str, dict[str, object]]:
    """Read metadata files written by started CLI workers."""
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(started_dir.glob("*.json"))
    }


def peak_concurrency(event_log: Path) -> int:
    """Compute maximum simultaneous active workers from a start/end event log."""
    active, peak = 0, 0
    for line in event_log.read_text(encoding="utf-8").splitlines():
        kind = line.split()[0]
        active += 1 if kind == "start" else -1
        peak = max(peak, active)
    return peak


def pid_alive(pid: int) -> bool:
    """Whether pid still exists and is not dead/zombie."""
    return gpu_slots.process_starttime(pid) is not None


OVERLAP_HOLDER_SCRIPT = (
    "import pathlib, sys, time\n"
    "pathlib.Path(sys.argv[1]).write_text('ready')\n"
    "deadline = time.monotonic() + 10.0\n"
    "while not pathlib.Path(sys.argv[2]).exists() and time.monotonic() < deadline:\n"
    "    time.sleep(0.01)\n"
    "time.sleep(0.05)\n"
)

OVERLAP_FLAKY_SCRIPT = (
    "import pathlib, sys, time\n"
    "ready, marker = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])\n"
    "deadline = time.monotonic() + 10.0\n"
    "while not ready.exists() and time.monotonic() < deadline:\n"
    "    time.sleep(0.01)\n"
    "if not marker.exists():\n"
    "    marker.write_text('failed-once')\n"
    "    raise SystemExit(1)\n"
    "if len(sys.argv) > 3:\n"
    "    pathlib.Path(sys.argv[3]).write_text('solo-ran')\n"
)

OVERLAP_ALWAYS_FAIL_SCRIPT = (
    "import pathlib, sys, time\n"
    "deadline = time.monotonic() + 10.0\n"
    "while not pathlib.Path(sys.argv[1]).exists() and time.monotonic() < deadline:\n"
    "    time.sleep(0.01)\n"
    "pathlib.Path(sys.argv[2]).write_text('ran')\n"
    "raise SystemExit(4)\n"
)


def overlap_pair_components(
    authority: GpuAuthority, r1_argv: tuple[str, ...], r2_argv: tuple[str, ...]
) -> tuple[list[QualityComponent], execution.NativeOptions]:
    """Build a two-component overlapping GPU native_rows fixture sharing one authority."""
    c1 = QualityComponent(
        "cpp_hip", "compiled", Path("src/cpp/hip"), {"test": (r1_argv,)}, APPROVED_BUDGETS
    )
    c2 = QualityComponent(
        "cpp_kokkos", "compiled", Path("src/cpp/kokkos"), {"test": (r2_argv,)}, APPROVED_BUDGETS
    )
    plan = GpuPlan(
        authority,
        {("cpp_hip", "test"): {r1_argv: DECLARED}, ("cpp_kokkos", "test"): {r2_argv: DECLARED}},
    )
    return [c1, c2], execution.NativeOptions(comparison_ref="main", gpu=plan)
