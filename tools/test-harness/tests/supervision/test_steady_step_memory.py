"""Tests for external steady-step OS VmHWM (clear_refs=5) and per-process DRM fdinfo memory."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from kamerton_benchmark import cli
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.machine import gpu_memory_probe
from kamerton_benchmark.machine.gpu_memory_probe import run_gpu_memory_probe
from kamerton_benchmark.machine.steady_step_memory import (
    MAXIMUM_SCORED_SESSIONS,
    SteadyStepMemoryObserver,
    aggregate_session_memory,
    read_process_drm_memory,
    read_process_high_water,
    reset_process_high_water,
)

_EXPECTED_CLIENTS = 2
_POLL_INTERVAL_NS = 50_000_000
_EXPECTED_DEFAULT_POLL_INTERVAL_NS = 100_000_000
_EXPECTED_GPU_SAMPLES = 3
_PEAK_SESSION_INDEX = 5
_SCORED_SESSION_COUNT = 8


def _write_fake_pid(
    proc_root: Path,
    pid: int,
    *,
    vmhwm_kb: int | None = 65536,
    fdinfo: dict[str, str] | None = None,
    create_clear_refs: bool = True,
) -> Path:
    pid_dir = proc_root / str(pid)
    pid_dir.mkdir(parents=True, exist_ok=True)
    if create_clear_refs:
        (pid_dir / "clear_refs").write_text("", encoding="ascii")
    status_lines = ["Name:\tfake-engine", "State:\tS (sleeping)"]
    if vmhwm_kb is not None:
        status_lines.append(f"VmHWM:\t{vmhwm_kb:8d} kB")
    (pid_dir / "status").write_text("\n".join(status_lines) + "\n", encoding="ascii")
    fd_dir = pid_dir / "fdinfo"
    fd_dir.mkdir(exist_ok=True)
    for name, body in (fdinfo or {}).items():
        (fd_dir / name).write_text(body, encoding="ascii")
    return pid_dir


def _drm_fdinfo(client_id: str, vram: str, gtt: str = "0 KiB") -> str:
    return (
        "pos:\t0\n"
        "flags:\t02000002\n"
        "drm-driver:\tamdgpu\n"
        f"drm-client-id:\t{client_id}\n"
        f"drm-memory-vram:\t{vram}\n"
        f"drm-memory-gtt:\t{gtt}\n"
    )


def test_should_reset_clear_refs_and_read_vmhwm_when_owned_pids_are_live(tmp_path: Path) -> None:
    # Given: two owned fake processes with writable clear_refs and distinct VmHWM values
    pid_one = _write_fake_pid(tmp_path, 1001, vmhwm_kb=4096)
    pid_two = _write_fake_pid(tmp_path, 1002, vmhwm_kb=12288)

    # When: clear_refs=5 reset and VmHWM reads run across owned PIDs (with one exited PID)
    applied, reason = reset_process_high_water({1001, 1002, 9999}, proc_root=tmp_path)
    peak, hwm_reason = read_process_high_water({1001, 1002, 9999}, proc_root=tmp_path)

    # Then: 5 is written to each live clear_refs and VmHWM is summed across live owned PIDs
    assert applied is True
    assert reason is None
    assert (pid_one / "clear_refs").read_text(encoding="ascii") == "5\n"
    assert (pid_two / "clear_refs").read_text(encoding="ascii") == "5\n"
    assert peak == (4096 + 12288) * 1024
    assert hwm_reason is None


def test_should_report_explicit_reason_and_never_zero_when_vmhwm_or_clear_refs_unavailable(
    tmp_path: Path,
) -> None:
    # Given: an empty PID set, a PID lacking VmHWM, a zero VmHWM PID, and a blocked clear_refs
    _write_fake_pid(tmp_path, 2001, vmhwm_kb=None, create_clear_refs=False)
    _write_fake_pid(tmp_path, 2002, vmhwm_kb=0)
    blocked = _write_fake_pid(tmp_path, 2003, vmhwm_kb=2048, create_clear_refs=False)
    (blocked / "clear_refs").mkdir()

    # When: resetting clear_refs and reading VmHWM across each unavailable case
    empty_reset = reset_process_high_water(set(), proc_root=tmp_path)
    empty_read = read_process_high_water(set(), proc_root=tmp_path)
    missing_reset = reset_process_high_water({2001}, proc_root=tmp_path)
    missing_read = read_process_high_water({2001}, proc_root=tmp_path)
    zero_read = read_process_high_water({2002}, proc_root=tmp_path)
    blocked_reset = reset_process_high_water({2003}, proc_root=tmp_path)

    # Then: every failure reports its explicit reason and never substitutes zero bytes
    assert empty_reset == (False, "no_owned_process_for_clear_refs")
    assert empty_read == (None, "no_owned_process_for_vmhwm")
    assert missing_reset == (False, "no_live_process_for_clear_refs")
    assert missing_read == (None, "proc_status_vmhwm_unreadable")
    assert zero_read == (None, "proc_status_vmhwm_unavailable")
    assert blocked_reset == (False, "proc_clear_refs_write_failed")


def test_should_deduplicate_drm_clients_when_fds_and_pids_share_client_ids(
    tmp_path: Path,
) -> None:
    # Given: two owned PIDs sharing client 42 across duplicated fds plus distinct client 77
    _write_fake_pid(
        tmp_path,
        3001,
        fdinfo={
            "3": "pos:\t0\nflags:\t02\n",
            "4": _drm_fdinfo("42", "512 MiB", "64 MiB"),
            "5": _drm_fdinfo("42", "512 MiB", "64 MiB"),
        },
    )
    _write_fake_pid(
        tmp_path,
        3002,
        fdinfo={
            "7": _drm_fdinfo("42", "512 MiB", "64 MiB"),
            "8": _drm_fdinfo("77", "256 MiB", "1024 KiB"),
        },
    )

    # When: per-process DRM fdinfo memory is sampled across both owned PIDs
    sample = read_process_drm_memory({3001, 3002}, proc_root=tmp_path)

    # Then: client 42 is counted once and added to client 77 with exact VRAM/GTT breakdown
    expected_vram = (512 + 256) * 1024**2
    expected_gtt = 64 * 1024**2 + 1024 * 1024
    assert sample.reason is None
    assert sample.client_count == _EXPECTED_CLIENTS
    assert sample.vram_bytes == expected_vram
    assert sample.gtt_bytes == expected_gtt
    assert sample.total_bytes == expected_vram + expected_gtt


def test_should_refuse_drm_fdinfo_when_counters_are_missing_zero_or_malformed(
    tmp_path: Path,
) -> None:
    # Given: processes with no DRM fds, zero DRM memory, or DRM memory missing drm-client-id
    _write_fake_pid(tmp_path, 4001, fdinfo={"3": "pos:\t0\nflags:\t02\n"})
    _write_fake_pid(tmp_path, 4002, fdinfo={"4": _drm_fdinfo("11", "0 KiB", "0 KiB")})
    _write_fake_pid(tmp_path, 4003, fdinfo={"5": "drm-memory-vram:\t16 MiB\n"})

    # When: reading per-process DRM memory across all three defective processes
    no_drm = read_process_drm_memory({4001}, proc_root=tmp_path)
    zero_drm = read_process_drm_memory({4002}, proc_root=tmp_path)
    no_client = read_process_drm_memory({4003}, proc_root=tmp_path)

    # Then: every malformed or zero counter reports None with its explicit reason
    assert no_drm.total_bytes is None
    assert no_drm.reason == "no_drm_fdinfo_memory_counters_observed"
    assert zero_drm.total_bytes is None
    assert zero_drm.reason == "drm_fdinfo_reported_zero_bytes"
    assert no_client.total_bytes is None
    assert no_client.reason == "proc_fdinfo_drm_counter_malformed"


def test_should_enforce_cadence_and_separate_memory_when_observing_steady_run(
    tmp_path: Path,
) -> None:
    # Given: a GPU-route observer with a controllable monotonic clock and a fake engine PID
    now_ns = [1_000_000_000]
    pid_dir = _write_fake_pid(
        tmp_path,
        5001,
        vmhwm_kb=8192,
        fdinfo={"4": _drm_fdinfo("9", "100 MiB", "10 MiB")},
    )
    with pytest.raises(BenchmarkError):
        SteadyStepMemoryObserver(
            observe_gpu=True,
            proc_root=tmp_path,
            polling_interval_ns=_EXPECTED_DEFAULT_POLL_INTERVAL_NS + 1,
        )

    observer = SteadyStepMemoryObserver(
        observe_gpu=True,
        proc_root=tmp_path,
        polling_interval_ns=_POLL_INTERVAL_NS,
        clock_ns=lambda: now_ns[0],
    )
    # When: RUN begins (no pre-RUN GPU poll), polls inside RUN, spikes at +60ms, and ends
    observer.begin_measured_run({5001})
    assert require_object(observer.document()["gpu_memory"], "gpu")["sample_count"] == 0
    observer.poll_measured_run({5001})  # First in-RUN poll captures 110 MiB baseline
    now_ns[0] += 20_000_000
    (pid_dir / "fdinfo" / "4").write_text(_drm_fdinfo("9", "500 MiB", "20 MiB"), encoding="ascii")
    observer.poll_measured_run({5001})  # Skipped: inside 50 ms cadence
    now_ns[0] += 40_000_000
    observer.poll_measured_run({5001})  # Taken: captures 520 MiB spike
    (pid_dir / "fdinfo" / "4").write_text(_drm_fdinfo("9", "120 MiB", "10 MiB"), encoding="ascii")
    (pid_dir / "status").write_text("Name:\tfake\nVmHWM:\t   16384 kB\n", encoding="ascii")
    observer.end_measured_run({5001})

    # Then: main VmHWM and GPU peak are separate, never summed, and reflect the mid-RUN peak
    doc = observer.document()
    assert doc["measurement_origin"] == "external_harness_os_and_driver"
    assert doc["figures_summed"] is False
    main = require_object(doc["main_memory"], "main_memory")
    gpu = require_object(doc["gpu_memory"], "gpu_memory")
    assert main["status"] == "observed"
    assert main["value_bytes"] == 16384 * 1024
    assert main["clear_refs_reset_applied"] is True
    assert main["scope"] == "steady_step_post_warmup_vmhwm_after_clear_refs_reset"
    assert main["reason"] is None
    assert gpu["status"] == "observed"
    assert gpu["value_bytes"] == 520 * 1024**2
    assert gpu["vram_bytes"] == 500 * 1024**2
    assert gpu["gtt_bytes"] == 20 * 1024**2
    assert gpu["polling_interval_ns"] == _POLL_INTERVAL_NS
    assert gpu["final_poll_attempted"] is True
    assert gpu["sample_count"] == _EXPECTED_GPU_SAMPLES
    assert gpu["scope"] == "per_process_drm_fdinfo_sampled_held_memory_including_runtime_pool"
    assert gpu["reason"] is None


def test_should_aggregate_eight_sessions_when_peaks_vary_or_fail_closed(
    tmp_path: Path,
) -> None:
    # Given: eight scored sessions with distinct per-session peaks
    sessions: list[JsonObject] = []
    for index in range(_SCORED_SESSION_COUNT):
        pid = 6000 + index
        vram_mib = 100 + index * 10 if index != _PEAK_SESSION_INDEX else 250
        gtt_mib = 50 if index != _PEAK_SESSION_INDEX else 10
        _write_fake_pid(
            tmp_path,
            pid,
            vmhwm_kb=4096 + index * 512,
            fdinfo={"4": _drm_fdinfo(str(pid), f"{vram_mib} MiB", f"{gtt_mib} MiB")},
        )
        observer = SteadyStepMemoryObserver(observe_gpu=True, proc_root=tmp_path)
        observer.begin_measured_run({pid})
        observer.end_measured_run({pid})
        sessions.append(observer.document())

    # When: aggregated across all eight sessions
    summary = aggregate_session_memory(sessions, is_gpu_route=True)
    main = require_object(summary["main_memory"], "main")
    gpu = require_object(summary["gpu_memory"], "gpu")

    # Then: largest across all 8 is reported separately, with vram + gtt == value_bytes
    assert summary["figures_summed"] is False
    assert main["status"] == "observed"
    assert main["value_bytes"] == (4096 + 7 * 512) * 1024
    assert len(require_array(main["per_session_bytes"], "per_session_bytes")) == (
        _SCORED_SESSION_COUNT
    )
    assert gpu["status"] == "observed"
    assert gpu["value_bytes"] == 260 * 1024**2
    assert gpu["vram_bytes"] == 250 * 1024**2
    assert gpu["gtt_bytes"] == 10 * 1024**2
    assert gpu["reason"] is None

    # And: if any session is unknown (even with clear_refs/final_poll true), fail closed to unknown
    partial = [dict(item) for item in sessions[:2]]
    failed_main = dict(require_object(partial[1]["main_memory"], "main"))
    failed_main.update({"status": "unknown", "value_bytes": None, "reason": "vmhwm_read_failed"})
    failed_gpu = dict(require_object(partial[1]["gpu_memory"], "gpu"))
    failed_gpu.update(
        {
            "status": "unknown",
            "value_bytes": None,
            "vram_bytes": None,
            "gtt_bytes": None,
            "polling_interval_ns": _EXPECTED_DEFAULT_POLL_INTERVAL_NS,
            "reason": "fdinfo_unavailable",
        }
    )
    ok_gpu = dict(require_object(partial[0]["gpu_memory"], "gpu"))
    ok_gpu["polling_interval_ns"] = _POLL_INTERVAL_NS
    partial[0]["gpu_memory"] = ok_gpu
    partial[1]["main_memory"] = failed_main
    partial[1]["gpu_memory"] = failed_gpu
    partial_agg = aggregate_session_memory(partial, is_gpu_route=True)
    p_main = require_object(partial_agg["main_memory"], "main")
    p_gpu = require_object(partial_agg["gpu_memory"], "gpu")
    assert p_main["status"] == "unknown" and p_main["value_bytes"] is None
    assert p_main["reason"] == "vmhwm_read_failed"
    assert p_gpu["status"] == "unknown" and p_gpu["value_bytes"] is None
    assert p_gpu["polling_interval_ns"] == _EXPECTED_DEFAULT_POLL_INTERVAL_NS
    assert p_gpu["reason"] == "fdinfo_unavailable"

    with pytest.raises(BenchmarkError) as err_many:
        aggregate_session_memory([sessions[0]] * (MAXIMUM_SCORED_SESSIONS + 1), is_gpu_route=False)
    assert err_many.value.code == "BENCH_MEMORY_OBSERVATION"


def test_should_verify_gpu_probe_when_known_allocation_moves_memory(tmp_path: Path) -> None:
    # Given: a fake GPU process whose DRM fdinfo rises by 2 GiB and VmHWM rises by 16 MiB
    pid_dir = _write_fake_pid(
        tmp_path,
        7001,
        vmhwm_kb=32768,
        fdinfo={"4": _drm_fdinfo("3", "0 KiB", "0 KiB")},
    )
    two_gib = 2 * 1024**3

    def allocate_and_hold() -> None:
        (pid_dir / "fdinfo" / "4").write_text(_drm_fdinfo("3", "2 GiB", "0 KiB"), encoding="ascii")
        (pid_dir / "status").write_text("Name:\tfake\nVmHWM:\t   49152 kB\n", encoding="ascii")

    # When: the standalone known-allocation probe runs
    probe = run_gpu_memory_probe({7001}, two_gib, allocate_and_hold, proc_root=tmp_path)

    # Then: clear_refs was reset before reading VmHWM, GPU rise is verified, main rise recorded
    assert (pid_dir / "clear_refs").read_text(encoding="ascii") == "5\n"
    assert probe["clear_refs_reset_applied"] is True
    assert probe["clear_refs_reason"] is None
    assert probe["gpu_counter_verified"] is True
    assert probe["gpu_delta_bytes"] == two_gib
    assert probe["gpu_vram_delta_bytes"] == two_gib
    assert probe["gpu_gtt_delta_bytes"] == 0
    assert probe["minimum_rise_ratio"] == "0.8500"
    assert probe["maximum_rise_ratio"] == "1.2500"
    assert probe["gpu_reason"] is None
    assert probe["main_delta_bytes"] == 16384 * 1024
    assert probe["main_memory_moved"] is True
    assert probe["main_reason"] is None

    # And: if clear_refs fails, probe preserves its exact reason and never masks main-memory delta
    blocked = _write_fake_pid(
        tmp_path,
        7002,
        vmhwm_kb=32768,
        fdinfo={"4": _drm_fdinfo("4", "0 KiB", "0 KiB")},
        create_clear_refs=False,
    )
    (blocked / "clear_refs").mkdir()
    blocked_probe = run_gpu_memory_probe({7002}, two_gib, lambda: None, proc_root=tmp_path)
    assert blocked_probe["clear_refs_reset_applied"] is False
    assert blocked_probe["clear_refs_reason"] == "proc_clear_refs_write_failed"
    assert blocked_probe["main_before_bytes"] is None
    assert blocked_probe["main_after_bytes"] is None
    assert blocked_probe["main_delta_bytes"] is None
    assert blocked_probe["main_memory_moved"] is False
    assert blocked_probe["main_reason"] == "proc_clear_refs_write_failed"

    # And: a probe below minimum_rise_ratio OR above maximum_rise_ratio fails with exact reason
    stalled = run_gpu_memory_probe({7001}, two_gib, lambda: None, proc_root=tmp_path)
    assert stalled["gpu_counter_verified"] is False
    assert stalled["gpu_delta_bytes"] == 0
    assert stalled["gpu_reason"] == "gpu_delta_below_expected"
    assert stalled["main_memory_moved"] is False

    def over_allocate() -> None:
        (pid_dir / "fdinfo" / "4").write_text(_drm_fdinfo("3", "5 GiB", "0 KiB"), encoding="ascii")

    overshot = run_gpu_memory_probe({7001}, two_gib, over_allocate, proc_root=tmp_path)
    assert overshot["gpu_counter_verified"] is False
    assert overshot["gpu_delta_bytes"] == 3 * 1024**3
    assert overshot["gpu_reason"] == "gpu_delta_above_expected"


def test_should_expose_probe_gpu_memory_cli_when_invoked_through_command_envelope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a fake /proc tree for this PID and an injectable allocator simulating a 3 GiB default
    pid = os.getpid()
    pid_dir = _write_fake_pid(
        tmp_path, pid, vmhwm_kb=32768, fdinfo={"4": _drm_fdinfo("9", "64 MiB", "0 KiB")}
    )
    should_move = [True]

    @contextmanager
    def fake_allocator(allocation_bytes: int) -> Iterator[Callable[[], None]]:
        def hold() -> None:
            if should_move[0]:
                new_mib = 64 + allocation_bytes // (1024**2)
                (pid_dir / "fdinfo" / "4").write_text(
                    _drm_fdinfo("9", f"{new_mib} MiB", "0 KiB"), encoding="ascii"
                )

        yield hold

    monkeypatch.setattr(gpu_memory_probe, "_DEFAULT_PROC_ROOT", tmp_path)
    monkeypatch.setattr(gpu_memory_probe, "_hip_device_allocation", fake_allocator)
    repo_root = Path(__file__).resolve().parents[4]

    # When: invoking kamerton-benchmark probe-gpu-memory --json with default size and stalled GPU
    exit_code = cli.main(["probe-gpu-memory", "--repository-root", str(repo_root), "--json"])
    envelope = json.loads(capsys.readouterr().out)
    should_move[0] = False
    fail_exit = cli.main(["probe-gpu-memory", "--repository-root", str(repo_root), "--json"])
    fail_envelope = json.loads(capsys.readouterr().out)

    # Then: default 3 GiB verified probe returns exit 0; unverified probe fails with exit 1
    assert exit_code == 0
    validate_public_document(repo_root, "command-envelope.schema.json", envelope)
    assert envelope["command"] == "probe-gpu-memory"
    assert envelope["status"] == "success"
    data = require_object(envelope["data"], "probe data")
    assert data["kind"] == "gpu_memory_probe"
    assert data["expected_allocation_bytes"] == 3072 << 20
    assert data["clear_refs_reset_applied"] is True
    assert data["clear_refs_reason"] is None
    assert data["main_reason"] is None
    assert data["gpu_counter_verified"] is True
    assert data["gpu_delta_bytes"] == 3072 << 20
    assert data["gpu_reason"] is None

    assert fail_exit == 1
    assert fail_envelope["command"] == "probe-gpu-memory"
    assert fail_envelope["status"] == "error"
    assert fail_envelope["data"] is None
    errors = require_array(fail_envelope["errors"], "errors")
    assert require_object(errors[0], "error")["code"] == "BENCH_MEMORY_PROBE"
    assert "gpu_delta_below_expected" in str(require_object(errors[0], "error")["message"])


def test_should_require_valid_rocm_path_when_resolving_hip_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: ROCM_PATH unset, valid, or malformed (no default SDK or loader fallback)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv("rocm_path", raising=False)
    fake_rocm = tmp_path / "custom-rocm"
    fake_rocm.mkdir()

    # When: resolving libamdhip64.so with ROCM_PATH unset, valid, and malformed
    with pytest.raises(BenchmarkError) as err_unset:
        gpu_memory_probe._hip_library_path()
    monkeypatch.setenv("ROCM_PATH", str(fake_rocm))
    resolved = gpu_memory_probe._hip_library_path()

    # Then: unset ROCM_PATH refuses fail-closed, valid ROCM_PATH resolves exact SDK path
    assert err_unset.value.code == "BENCH_MEMORY_PROBE"
    assert str(err_unset.value) == (
        "ROCM_PATH is not set; point ROCM_PATH to the ROCm SDK directory"
    )
    assert resolved == str(fake_rocm.resolve() / "lib" / "libamdhip64.so")
    for env_key, env_value in (
        ("ROCM_PATH", "relative/rocm"),
        ("ROCM_PATH", str(tmp_path / "missing-rocm")),
        ("rocm_path", str(fake_rocm)),
    ):
        monkeypatch.delenv("ROCM_PATH", raising=False)
        monkeypatch.delenv("rocm_path", raising=False)
        monkeypatch.setenv(env_key, env_value)
        with pytest.raises(BenchmarkError) as err_rocm:
            gpu_memory_probe._hip_library_path()
        assert err_rocm.value.code == "BENCH_MEMORY_PROBE"


def test_should_reset_real_clear_refs_and_read_vmhwm_when_running_on_linux() -> None:
    # Given: the live Linux test process PID
    pid = os.getpid()
    # When: clear_refs=5 and VmHWM observation run against /proc/<pid>
    applied, reason = reset_process_high_water({pid})
    peak, hwm_reason = read_process_high_water({pid})
    # Then: Linux /proc supports clear_refs=5 and reports a positive VmHWM
    assert applied is True
    assert reason is None
    assert peak is not None and peak > 0
    assert hwm_reason is None
