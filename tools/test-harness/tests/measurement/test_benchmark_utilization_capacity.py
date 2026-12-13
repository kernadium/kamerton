"""Synthetic inherited Linux CPU-capacity and cgroup boundary controls."""

from __future__ import annotations

import os
from fractions import Fraction
from pathlib import Path

import pytest
from kamerton_benchmark.supervision import process_supervision as supervision


@pytest.mark.parametrize(
    "leaf,root,expected",
    [
        pytest.param("max 100", "max 100", Fraction(2), id="affinity_limit"),
        pytest.param("100 100", "50 100", Fraction(1, 2), id="ancestor_quota_limit"),
        pytest.param("25 100", "max 100", Fraction(1, 4), id="leaf_quota_limit"),
        pytest.param("max 0", "max 100", None, id="invalid_period"),
        pytest.param("x 100", "max 100", None, id="invalid_quota"),
        pytest.param("0 100", "max 100", None, id="zero_quota"),
        pytest.param("-1 100", "max 100", None, id="negative_quota"),
    ],
)
def test_should_bound_effective_cpus_when_hierarchical_quotas_are_declared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, leaf: str, root: str, expected: Fraction | None
) -> None:
    # Given: a fake unified-cgroup hierarchy and explicit inherited affinity.
    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    (proc / "self").mkdir(parents=True)
    (proc / "self/cgroup").write_text("0::/leaf\n")
    (cgroup / "leaf").mkdir(parents=True)
    (cgroup / "cpu.max").write_text(root)
    (cgroup / "leaf/cpu.max").write_text(leaf)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {3, 7})
    # When: the existing supported Linux paths are read without a hardware probe.
    actual = supervision.effective_cpu_capacity(proc, cgroup)
    # Then: the tightest ancestor or affinity bounds capacity; malformed quotas refuse a value.
    assert actual == ((3, 7), expected)


@pytest.mark.parametrize(
    "membership",
    [
        pytest.param("0::/../escape", id="escaping"),
        pytest.param("1:cpu:/leaf", id="cgroup_v1"),
        pytest.param("0::/missing", id="missing"),
        pytest.param("0::/leaf\n1:cpu:/leaf", id="hybrid"),
    ],
)
def test_should_leave_capacity_unassessable_when_cgroup_layout_is_unsupported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, membership: str
) -> None:
    # Given: an unsupported, missing, or escaping synthetic cgroup membership.
    (tmp_path / "proc/self").mkdir(parents=True)
    (tmp_path / "proc/self/cgroup").write_text(membership)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {3})
    # When: denominator discovery encounters it.
    actual = supervision.effective_cpu_capacity(tmp_path / "proc", tmp_path / "cgroup")
    # Then: host CPU count is never silently substituted.
    assert actual == ((3,), None)


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("valid_root_absence", id="valid_root_absence"),
        pytest.param("missing_nonroot", id="missing_nonroot"),
        pytest.param("missing_controller", id="missing_controller"),
        pytest.param("root_permission", id="root_permission"),
    ],
)
def test_should_recognize_nonroot_cpu_max_when_kernel_root_has_no_quota_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    # Given: the kernel-shaped unified hierarchy, with cpu.max only on its child.
    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    (proc / "self").mkdir(parents=True)
    (proc / "self/cgroup").write_text("0::/leaf")
    (cgroup / "leaf").mkdir(parents=True)
    (cgroup / "cgroup.controllers").write_text(
        "cpu memory" if fault != "missing_controller" else "memory"
    )
    if fault != "missing_nonroot":
        (cgroup / "leaf/cpu.max").write_text("50 100")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {3, 7})
    if fault == "root_permission":
        reader = supervision.counter_text

        def refused(path: Path) -> str:
            if path == cgroup / "cpu.max":
                raise PermissionError("synthetic denial")
            return reader(path)

        monkeypatch.setattr(supervision, "counter_text", refused)
    # When: every visible ancestor contributes its actual supported constraint.
    actual = supervision.effective_cpu_capacity(proc, cgroup)
    # Then: root absence is lawful, but missing/denied constraints are never ignored.
    assert actual == ((3, 7), Fraction(1, 2) if fault == "valid_root_absence" else None)
