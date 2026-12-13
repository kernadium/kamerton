"""Tests for worktree/slot cache isolation and per-invocation Triton cache isolation (CPU-only)."""

from __future__ import annotations

import runpy
import shutil
from pathlib import Path

import pytest
from kamerton_build import execution, native_rows, process_environment
from kamerton_build.gpu_authority import GpuAuthority, GpuPlan, Lease
from kamerton_quality import execution_resources, gate_registry, integrated_gpu_authority
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import coverage_environment, coverage_environment_hosts
from kamerton_quality.gate_execution import GateRow
from kamerton_quality.gate_registry import APPROVED_BUDGETS, QualityComponent

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT
from tools.quality.tests.build_frontdoor.gpu_authority_support import shared_lock


def test_should_isolate_xdg_and_comgr_caches_per_worktree_when_building_gate_environments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: ambient caller XDG_CACHE_HOME and two distinct worktrees.
    ambient_cache = tmp_path / "ambient-home-cache"
    ambient_cache.mkdir()
    monkeypatch.setenv("XDG_CACHE_HOME", str(ambient_cache))
    monkeypatch.delenv("KAMERTON_GPU_SLOT", raising=False)
    wt_a, wt_b = tmp_path / "wt-a", tmp_path / "wt-b"
    wt_a.mkdir()
    wt_b.mkdir()
    # When: native gate and ordinary registered gate environments are constructed.
    env_a = native_rows.child_environment(wt_a, {})
    env_b = native_rows.child_environment(wt_b, {})
    row = GateRow(
        QualityComponent("cpp_hip", "compiled", Path("src/cpp/hip"), {}, APPROVED_BUDGETS),
        "test",
        0,
        ("ctest",),
    )
    ord_a = gate_registry._ordinary_row_environment(wt_a, row, {"PATH": "/bin"})
    ord_b = gate_registry._ordinary_row_environment(wt_b, row, {"PATH": "/bin"})
    # Then: worktrees get disjoint checkout-local XDG and COMGR caches, never ambient HOME/.cache.
    assert env_a["XDG_CACHE_HOME"] == str(wt_a / "build/cache/xdg")
    assert env_b["XDG_CACHE_HOME"] == str(wt_b / "build/cache/xdg")
    assert env_a["AMD_COMGR_CACHE_DIR"] == str(wt_a / "build/cache/xdg/comgr")
    assert env_b["AMD_COMGR_CACHE_DIR"] == str(wt_b / "build/cache/xdg/comgr")
    assert ord_a["XDG_CACHE_HOME"] == str(wt_a.resolve() / "build/cache/xdg")
    assert ord_b["XDG_CACHE_HOME"] == str(wt_b.resolve() / "build/cache/xdg")
    assert Path(ord_a["AMD_COMGR_CACHE_DIR"]).is_dir()
    assert str(ambient_cache) not in {env_a["XDG_CACHE_HOME"], ord_a["XDG_CACHE_HOME"]}
    # And: host reentry execution.environment keeps caller XDG_CACHE_HOME for shared tools.
    assert execution.environment(root=wt_a)["XDG_CACHE_HOME"] == str(ambient_cache)


def test_should_separate_xdg_and_comgr_caches_per_gpu_slot_when_slots_overlap_in_one_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: one worktree running two concurrent GPU slots (slot 1 and slot 2).
    monkeypatch.delenv("KAMERTON_GPU_SLOT", raising=False)
    wt = tmp_path / "wt"
    wt.mkdir()
    # When: building native child environments per slot and applying an active shared lease.
    slot1 = native_rows.child_environment(wt, {}, slot=1)
    slot2 = native_rows.child_environment(wt, {}, slot=2)
    override = native_rows.child_environment(wt, {"XDG_CACHE_HOME": "/explicit/cache"}, slot=1)
    monkeypatch.setenv("KAMERTON_GPU_SLOT", "3")
    from_env = native_rows.child_environment(wt, {})
    lock = shared_lock(tmp_path)
    plan = GpuPlan(GpuAuthority(lock, max_slots=2), {})
    lease_two = Lease(descriptor=9, time_limit_seconds=60.0, mode="shared", slot=2)
    base_cache = process_environment.isolated_cache_environment(wt, create=False)
    with integrated_gpu_authority.using_plan(plan):
        token = integrated_gpu_authority._LEASE.set(lease_two)
        try:
            _argv, integrated_env, _route = integrated_gpu_authority.apply_to_launch(
                ("ctest",),
                {**base_cache, "PATH": "/bin"},
                execution_resources.StreamRoute(),
                cwd=wt,
            )
            _argv, closed_env, _route = integrated_gpu_authority.apply_to_launch(
                ("pytest",),
                {"PATH": "/bin"},
                execution_resources.StreamRoute(),
                cwd=wt,
            )
        finally:
            integrated_gpu_authority._LEASE.reset(token)
    # Then: every concurrent GPU slot gets a disjoint XDG and COMGR cache, while overrides win.
    assert slot1["XDG_CACHE_HOME"] == str(wt / "build/cache/xdg/slot-1")
    assert slot2["XDG_CACHE_HOME"] == str(wt / "build/cache/xdg/slot-2")
    assert slot1["AMD_COMGR_CACHE_DIR"] == str(wt / "build/cache/xdg/slot-1/comgr")
    assert slot2["AMD_COMGR_CACHE_DIR"] == str(wt / "build/cache/xdg/slot-2/comgr")
    assert override["XDG_CACHE_HOME"] == "/explicit/cache"
    assert from_env["XDG_CACHE_HOME"] == str(wt / "build/cache/xdg/slot-3")
    assert integrated_env["XDG_CACHE_HOME"] == str(wt / "build/cache/xdg/slot-2")
    assert integrated_env["AMD_COMGR_CACHE_DIR"] == str(wt / "build/cache/xdg/slot-2/comgr")
    assert closed_env["XDG_CACHE_HOME"] == str(wt / "build/cache/xdg/slot-2")
    assert closed_env["AMD_COMGR_CACHE_DIR"] == str(wt / "build/cache/xdg/slot-2/comgr")
    assert Path(integrated_env["AMD_COMGR_CACHE_DIR"]).is_dir()


def test_should_allocate_disjoint_empty_triton_caches_when_runs_overlap_in_same_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: one worktree and two concurrent Triton test preparations plus shared-path cleanup.
    compiler = tmp_path / "fake-clang"
    compiler.write_bytes(b"fake")
    monkeypatch.setattr(coverage_environment_hosts, "triton_c_compiler", lambda _root: compiler)
    monkeypatch.setattr(
        coverage_environment, "stage_test_git_executable", lambda *_args, **_kwargs: None
    )
    closed = {"PATH": "", "TMPDIR": str(tmp_path)}
    monkeypatch.setattr(
        coverage_observations, "_closed_test_environment", lambda *_args, **_kwargs: closed
    )
    command = (
        "env",
        "TRITON_CACHE_DIR=build/coverage/python_triton/triton-cache",
        ".venv/bin/python",
        "-m",
        "pytest",
    )
    # When: two invocations prepare in the same worktree (both coverage/gate and native_rows paths).
    _, child_one = coverage_observations.ordinary_test_command(
        tmp_path, command, coverage=False, prepare=True
    )
    _, child_two = coverage_observations.ordinary_test_command(
        tmp_path, command, coverage=False, prepare=True
    )
    argv_one, native_one = process_environment.prepare_per_run_triton_cache(tmp_path, list(command))
    argv_two, native_two = process_environment.prepare_per_run_triton_cache(tmp_path, list(command))
    # Simulate another process removing the static shared cache path concurrently.
    static_cache = tmp_path / "build/coverage/python_triton/triton-cache"
    static_cache.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(static_cache)
    # Then: all four per-invocation caches are distinct, empty, under python_triton/, and intact.
    caches = [
        Path(child_one["TRITON_CACHE_DIR"]),
        Path(child_two["TRITON_CACHE_DIR"]),
        native_one,
        native_two,
    ]
    assert all(
        cache is not None and cache.is_dir() and not any(cache.iterdir()) for cache in caches
    )
    assert len({str(cache) for cache in caches}) == len(caches)
    assert f"TRITON_CACHE_DIR={native_one}" in argv_one
    assert f"TRITON_CACHE_DIR={native_two}" in argv_two
    assert child_one["CC"] == compiler.as_posix() and child_two["CC"] == compiler.as_posix()
    # And: prepare=False stays exact for COV-001 reuse comparison.
    _, compared = coverage_observations.ordinary_test_command(
        tmp_path, command, coverage=False, prepare=False
    )
    assert compared == coverage_environment.python_triton_child(tmp_path, closed, prepare=False)
    # And: Triton's session helper accepts each empty cache and refuses a non-empty explicit one.
    support = runpy.run_path(
        str(ROOT / "src/python/triton/tests/runtime/session_environment_test_support.py")
    )
    prepare_triton_cache = support["prepare_triton_cache"]
    accepted, owned = prepare_triton_cache({"TRITON_CACHE_DIR": child_one["TRITON_CACHE_DIR"]})
    assert accepted == Path(child_one["TRITON_CACHE_DIR"]) and owned is False
    (Path(child_one["TRITON_CACHE_DIR"]) / "warm.bin").write_bytes(b"warm")
    with pytest.raises(pytest.UsageError, match="not an empty directory"):
        prepare_triton_cache({"TRITON_CACHE_DIR": child_one["TRITON_CACHE_DIR"]})
