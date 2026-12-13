"""Existing bounded fake worker processes and synthetic exchange-clock helpers."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO, cast

import pytest
from kamerton_benchmark.jsonio import JsonObject
from kamerton_benchmark.supervision import worker, worker_monitor


def _execute_script(root: Path, name: str, source: str, *, timeout_ms: int) -> JsonObject:
    executable = _write_executable(root / f"engine-{name}", source)
    bundle = root / f"bundle-{name}"
    work = bundle / "work"
    work.mkdir(parents=True)
    executable_fd = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    bundle_fd = os.open(bundle, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        return worker._execute(
            executable_fd,
            bundle_fd,
            {
                "kind": "execute",
                "timeout_milliseconds": timeout_ms,
                "work_directory": "work",
                "operation": "capabilities",
                "measure": True,
                "engine_id": "dotnet_educational",
                "observe_utilization": False,
            },
        )
    finally:
        os.close(executable_fd)
        os.close(bundle_fd)


def _write_executable(path: Path, source: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{source}", encoding="utf-8")
    path.chmod(0o755)
    return path


def _blocked_exchange_client(
    process: subprocess.Popen[bytes], root: Path, monkeypatch: pytest.MonkeyPatch
) -> worker.WorkerClient:
    client = worker.WorkerClient.__new__(worker.WorkerClient)
    client._process = process
    client._input = cast(BinaryIO, process.stdin)
    client._output = cast(BinaryIO, process.stdout)
    client._bundle_root = root
    client._stopped_for_fault = False
    clock = [0.0]

    def advance() -> float:
        clock[0] += 1
        return clock[0]

    # Only the parent reader's clock is synthetic; adopter/cleanup clocks stay real.
    monkeypatch.setattr(worker_monitor, "time", SimpleNamespace(monotonic=advance))
    return client


def _launch_blocked_counter_process(
    fifo: Path, pid_file: Path, descriptor: int
) -> subprocess.Popen[bytes]:
    child_source = (
        "import os,signal,time; os.setsid(); "
        "signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)"
    )
    fake_worker = (
        "import os,subprocess,sys,time\n"
        "from pathlib import Path\n"
        "from kamerton_benchmark.supervision.process_supervision import counter_text\n"
        f"child=subprocess.Popen([sys.executable,'-c',{child_source!r}])\n"
        f"Path({os.fspath(pid_file)!r}).write_text(str(child.pid))\n"
        "time.sleep(0.1)\n"
        "os.write(1,b'{\"ready\":true}\\n')\n"
        f"counter_text(Path({os.fspath(fifo)!r}))\n"
    )
    driver = (
        "import subprocess,sys\n"
        "from kamerton_benchmark.supervision import worker_monitor as monitor\n"
        "launch=subprocess.Popen\n"
        "monitor.subprocess.Popen=lambda _argv,**kwargs: "
        f"launch([sys.executable,'-c',{fake_worker!r}],**kwargs)\n"
        f"raise SystemExit(monitor.supervise({descriptor},'unused',{descriptor},({descriptor},)))\n"
    )
    return subprocess.Popen(
        [sys.executable, "-c", driver],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(descriptor,),
    )
