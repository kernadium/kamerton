"""Same-run GPU forward comparison matches across symlinked and resolved sysfs device paths."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import JsonObject, require_object
from kamerton_benchmark.learning.route_discovery import decision_digests
from kamerton_benchmark.machine.machine_identity import (
    add_run_identity,
    observe_machine_identity,
)
from kamerton_benchmark.time_budget.measurement_selection import authenticated_meas
from kamerton_benchmark.training_timing.forward_skip import (
    UNAVAILABLE_RUN_IDENTITY,
    ForwardConditionSpec,
    build_forward_pass_condition,
    public_forward_comparison_from_record,
    resolve_forward_pass_condition,
)
from kamerton_benchmark.training_timing.training_profiles import load_training_profile

from training_timing.test_forward_pass_training_skip import (
    _LIMIT_SECONDS,
    _OVER_LIMIT_NS,
    _route_entry,
    _write_forward_bundle,
    _write_forward_summary,
)
from training_timing.training_plan_support import REPOSITORY_ROOT

_ROUTE_ID = "pytorch_rocm_bf16"
_FORWARD_PLAN_ID = f"{_ROUTE_ID}-forward-session"
_NETWORK_PROFILE = "benchmarks/profiles/network-2-batch16384.json"
_TRAINING_PROFILE = Path("benchmarks/profiles/training-network-2-batch16384-adamw32.json")
_COMMIT = "38" * 20
_WITHIN_LIMIT_NS = "154600000"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")


def _fake_gpu_host(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    """Create fake /proc and /sys with a real PCI GPU dir, a DRM symlink, and a second GPU dir."""
    proc_root = tmp_path / "proc"
    sys_root = tmp_path / "sys"
    _write(proc_root / "cpuinfo", "processor\t: 0\nmodel name\t: Test CPU 9000\n\n")
    _write(sys_root / "devices/system/cpu/cpu0/topology/thread_siblings_list", "0\n")
    real_device = sys_root / "devices/pci0000:00/0000:00:08.1/0000:c3:00.0"
    other_device = sys_root / "devices/pci0000:00/0000:00:08.1/0000:c4:00.0"
    for device_dir, pci_device_id in ((real_device, "0x1586"), (other_device, "0x1587")):
        for name, value in (
            ("vendor", "0x1002"),
            ("device", pci_device_id),
            ("subsystem_vendor", "0x103c"),
            ("subsystem_device", "0x8d01"),
            ("revision", "0xd1"),
        ):
            _write(device_dir / name, value + "\n")
    _write(
        sys_root / "class/kfd/kfd/topology/nodes/1/properties",
        "cpu_cores_count 0\nsimd_count 80\ngfx_target_version 110501\n"
        "vendor_id 4098\ndevice_id 5510\nlocation_id 49920\ndomain 0\n",
    )
    symlink_device = sys_root / "class/drm/card1/device"
    symlink_device.parent.mkdir(parents=True, exist_ok=True)
    symlink_device.symlink_to("../../../devices/pci0000:00/0000:00:08.1/0000:c3:00.0")
    return proc_root, sys_root, symlink_device, real_device, other_device


def _session_start_machine(resolved_device: Path, *, sys_root: Path, proc_root: Path) -> JsonObject:
    boundary: JsonObject = {
        "gpu": {"applicable": True, "resolved_device_identity": str(resolved_device.resolve())}
    }
    add_run_identity(
        boundary,
        REPOSITORY_ROOT,
        "python_pytorch",
        lambda _root, _engine, gpu_path: {
            "machine": observe_machine_identity(gpu_path, sys_root=sys_root, proc_root=proc_root),
            "source_checkout": {"status": "observed", "commit": _COMMIT},
        },
    )
    return require_object(boundary["machine"], "session-start machine")


def _stage_forward_summary(root: Path, *, machine: JsonObject, median_ns: str) -> Path:
    profile_dest = root / _NETWORK_PROFILE
    profile_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPOSITORY_ROOT / _NETWORK_PROFILE, profile_dest)
    bundle_rel = "build/benchmark/fwd-b16k/results/bundle-b16k"
    _write_forward_bundle(
        root / bundle_rel,
        plan_id=f"{_FORWARD_PLAN_ID}-diagnostic_network_2_batch16384_existing_2a_streams",
        median_ns=median_ns,
        check_outcome="within_tolerance",
        identity=(_COMMIT, machine, True),
    )
    return _write_forward_summary(
        root,
        root / "build/benchmark/fwd-b16k/routes-summary.json",
        workload_profile=_NETWORK_PROFILE,
        routes=[
            _route_entry(
                _ROUTE_ID,
                status="succeeded",
                bundle_rel=bundle_rel,
                median_ns=median_ns,
                check_outcome="within_tolerance",
            )
        ],
    )


@pytest.mark.parametrize(
    ("median_ns", "expected_decision", "expected_status"),
    [
        pytest.param(_WITHIN_LIMIT_NS, "attempt_training", "within_limit", id="within-limit"),
        pytest.param(str(_OVER_LIMIT_NS), "skip_training", "exceeded_limit", id="exceeded-limit"),
    ],
)
def test_should_give_available_forward_comparison_when_gpu_paths_match(
    tmp_path: Path,
    median_ns: str,
    expected_decision: str,
    expected_status: str,
) -> None:
    # Given: a training plan from a DRM symlink and a same-run forward bundle from its PCI path.
    proc_root, sys_root, symlink_device, real_device, _other_device = _fake_gpu_host(tmp_path)
    root = tmp_path / "repo"
    policy = authenticated_meas(REPOSITORY_ROOT, decision_digests(REPOSITORY_ROOT))
    profile = load_training_profile(REPOSITORY_ROOT, _TRAINING_PROFILE)
    plan_machine = observe_machine_identity(
        str(symlink_device), sys_root=sys_root, proc_root=proc_root
    )
    condition = build_forward_pass_condition(
        policy,
        ForwardConditionSpec(
            route_id=_ROUTE_ID,
            forward_plan_id=_FORWARD_PLAN_ID,
            profile=profile,
            source_commit=_COMMIT,
            machine_identity=plan_machine,
        ),
    )
    forward_machine = _session_start_machine(real_device, sys_root=sys_root, proc_root=proc_root)
    summary_path = _stage_forward_summary(root, machine=forward_machine, median_ns=median_ns)

    # When: resolving the training point's forward-pass condition against that forward summary.
    resolution = resolve_forward_pass_condition(root, condition, (summary_path,))

    # Then: the comparison is available (never unavailable/mismatch) and applies the 600 s rule.
    assert resolution.decision == expected_decision
    assert resolution.forward_comparison["status"] == expected_status
    assert resolution.forward_comparison["forward_pass_median_ns"] == median_ns
    assert resolution.forward_comparison["forward_pass_limit_seconds"] == _LIMIT_SECONDS
    assert resolution.forward_evidence is not None
    assert resolution.forward_evidence["answer_check_outcome"] == "within_tolerance"
    assert public_forward_comparison_from_record(resolution.forward_comparison) is None


def test_should_keep_forward_comparison_unavailable_when_gpu_bundle_comes_from_another_device(
    tmp_path: Path,
) -> None:
    # Given: a training plan for card1 (0000:c3:00.0) and a forward bundle recorded on 0000:c4:00.0.
    proc_root, sys_root, symlink_device, _real_device, other_device = _fake_gpu_host(tmp_path)
    root = tmp_path / "repo"
    policy = authenticated_meas(REPOSITORY_ROOT, decision_digests(REPOSITORY_ROOT))
    profile = load_training_profile(REPOSITORY_ROOT, _TRAINING_PROFILE)
    plan_machine = observe_machine_identity(
        str(symlink_device), sys_root=sys_root, proc_root=proc_root
    )
    condition = build_forward_pass_condition(
        policy,
        ForwardConditionSpec(
            route_id=_ROUTE_ID,
            forward_plan_id=_FORWARD_PLAN_ID,
            profile=profile,
            source_commit=_COMMIT,
            machine_identity=plan_machine,
        ),
    )
    other_machine = _session_start_machine(other_device, sys_root=sys_root, proc_root=proc_root)
    summary_path = _stage_forward_summary(
        root, machine=other_machine, median_ns=str(_OVER_LIMIT_NS)
    )

    # When: resolving the training point's forward-pass condition against the other GPU's summary.
    resolution = resolve_forward_pass_condition(root, condition, (summary_path,))

    # Then: training is attempted and the comparison stays unavailable with a run-identity mismatch.
    assert resolution.decision == "attempt_training"
    assert resolution.forward_evidence is None
    assert resolution.forward_comparison["status"] == "unavailable"
    assert resolution.forward_comparison["reason_code"] == UNAVAILABLE_RUN_IDENTITY
