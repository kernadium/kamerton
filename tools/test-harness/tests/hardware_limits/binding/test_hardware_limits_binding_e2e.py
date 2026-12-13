"""End-to-end production-loader single-guard binding tests for probes and device specs."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import jsonschema
import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, load_json, require_object
from kamerton_benchmark.publication.public_rows.bundle_ceiling import (
    BundleExportContext,
    CeilingInputs,
    forward_machine_reference_from_bundle,
)
from kamerton_benchmark.publication.public_rows.routes import resolve_public_route

from hardware_limits.hardware_limits_e2e_support import (
    NETWORK_2,
    ROOT,
    STRIX_REL,
    observe_real_session_start,
    stage_fake_sys_and_proc,
    stage_gpu_bundle,
    stage_verified_cpu_selection,
    stage_verified_gpu_selection,
)


def _set_power_profile(raw: JsonObject, value: JsonObject) -> None:
    start = require_object(raw["session_start"], "session_start")
    require_object(start["host"], "host")["power_profile"] = deepcopy(value)
    require_object(start["power_policy"], "policy")["power_profile"] = deepcopy(value)


def _apply_gpu_policy_mutation(mutation: str, raw: JsonObject) -> bool:
    start = require_object(raw["session_start"], "session_start")
    if mutation == "absent-policy":
        del start["power_policy"]
    elif mutation == "malformed-policy":
        start["power_policy"] = {"power_profile": "not-an-object"}
    elif mutation == "unassessable-policy":
        require_object(start["power_policy"], "policy")["mains"] = {"status": "offline"}
    elif mutation == "wrong-boot-id":
        require_object(start["power_policy"], "policy")["host_boot_id_sha256"] = "f" * 64
    elif mutation == "absent-power-profile":
        _set_power_profile(raw, {"status": "unavailable"})
    elif mutation == "wrong-power-profile":
        _set_power_profile(raw, {"status": "observed", "value": "balanced"})
    else:
        return False
    return True


def _apply_gpu_binding_mutation(mutation: str, raw: JsonObject, report: JsonObject) -> None:
    if _apply_gpu_policy_mutation(mutation, raw):
        return
    start = require_object(raw["session_start"], "session_start")
    machine = require_object(report["machine"], "machine")
    gpu_info = require_object(machine["gpu"], "gpu")
    cpu_overrides = {
        "wrong-apu-cpu-model-385": ["AMD RYZEN AI MAX 385 w/ Radeon 8050S"],
        "substring-apu-cpu-model-3950": ["AMD RYZEN AI MAX+ PRO 3950 w/ Radeon 8060S"],
        "prefixed-apu-cpu-model": ["Clone AMD RYZEN AI MAX+ PRO 395"],
    }
    if mutation in cpu_overrides:
        machine["cpu_model_names"] = list(cpu_overrides[mutation])
    elif mutation == "wrong-pci-bus-id":
        other_bus = "/sys/devices/pci0000:00/0000:03:00.0"
        gpu_info["device_path"] = other_bus
        require_object(start["gpu"], "start_gpu")["resolved_device_identity"] = other_bus
        require_object(gpu_info["architecture_target"], "target")["pci_bus_id"] = "0000:03:00.0"
    elif mutation == "wrong-gfx-target":
        target = require_object(gpu_info["architecture_target"], "target")
        target["value"] = "gfx1100"
        target["gfx_target_version"] = 110000
    elif mutation == "missing-observed-gpu-target":
        del gpu_info["architecture_target"]
    elif mutation == "ambiguous-kfd-target":
        gpu_info["architecture_target"] = {
            "status": "unassessable",
            "value": None,
            "source": "/sys/class/kfd/kfd/topology/nodes",
            "basis": "kfd_topology_pci_location_match",
            "pci_bus_id": "0000:c3:00.0",
            "gfx_target_version": None,
            "reason": "ambiguous KFD topology GPU nodes matched the resolved PCI location",
        }
    elif mutation == "mismatched-target-pci":
        require_object(gpu_info["architecture_target"], "target")["pci_bus_id"] = "0000:03:00.0"
    elif mutation == "raw-report-gpu-mismatch":
        report["machine"] = deepcopy(machine)
        other = require_object(require_object(report["machine"], "m")["gpu"], "g")
        require_object(other["architecture_target"], "t")["value"] = "gfx1100"
    elif mutation == "wrong-pci-device-id":
        require_object(gpu_info["identity_files"], "ids")["device"] = {
            "status": "observed",
            "value": "0x1599",
        }


@pytest.mark.parametrize(
    ("mutation", "expect_probe_reason", "expect_spec_refusal"),
    [
        pytest.param("exact-match", None, None, id="exact-match"),
        pytest.param("absent-policy", "lacks observed power policy", None, id="absent-policy"),
        pytest.param("malformed-policy", "power_policy is malformed", None, id="malformed-policy"),
        pytest.param(
            "unassessable-policy", "power_policy is unassessable", None, id="unassessable-policy"
        ),
        pytest.param("wrong-boot-id", "boot identity differs", None, id="wrong-boot-id"),
        pytest.param(
            "absent-power-profile",
            "lacks observed power profile",
            None,
            id="absent-power-profile",
        ),
        pytest.param(
            "wrong-power-profile", "power profile differs", None, id="wrong-power-profile"
        ),
        pytest.param("wrong-pci-bus-id", "PCI bus identity differs", None, id="wrong-pci-bus-id"),
        pytest.param(
            "wrong-gfx-target",
            None,
            "hardware specification GPU target differs",
            id="wrong-gfx-target",
        ),
        pytest.param(
            "missing-observed-gpu-target",
            None,
            "lacks observed GPU target identity",
            id="missing-observed-gpu-target",
        ),
        pytest.param(
            "ambiguous-kfd-target",
            None,
            "ambiguous KFD topology GPU nodes",
            id="ambiguous-kfd-target",
        ),
        pytest.param(
            "mismatched-target-pci",
            None,
            "GPU target PCI location differs",
            id="mismatched-target-pci",
        ),
        pytest.param(
            "raw-report-gpu-mismatch",
            None,
            "differs between raw and report",
            id="raw-report-gpu-mismatch",
        ),
        pytest.param(
            "wrong-apu-cpu-model-385",
            None,
            "hardware specification CPU identity differs",
            id="wrong-apu-cpu-model-385",
        ),
        pytest.param(
            "substring-apu-cpu-model-3950",
            None,
            "hardware specification CPU identity differs",
            id="substring-apu-cpu-model-3950",
        ),
        pytest.param(
            "prefixed-apu-cpu-model",
            None,
            "hardware specification CPU identity differs",
            id="prefixed-apu-cpu-model",
        ),
        pytest.param(
            "wrong-pci-device-id",
            None,
            "hardware specification GPU PCI identity differs",
            id="wrong-pci-device-id",
        ),
    ],
)
def test_should_enforce_each_gpu_binding_guard_when_loaded_through_production_path(
    tmp_path: Path,
    mutation: str,
    expect_probe_reason: str | None,
    expect_spec_refusal: str | None,
) -> None:
    # Given: real observe_fitness session_start, verified ROCm probe selection, and strix-halo.json.
    sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
    repo_root, selection_path = stage_verified_gpu_selection(tmp_path, sys_root, proc_root)
    bundle, raw, report = stage_gpu_bundle(tmp_path, sys_root, proc_root, gpu_device)
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    _apply_gpu_binding_mutation(mutation, raw, report)
    # When: deriving forward machine_reference through the real production loader (no monkeypatch).
    if expect_spec_refusal is not None:
        with pytest.raises(BenchmarkError, match=expect_spec_refusal) as refusal:
            forward_machine_reference_from_bundle(
                BundleExportContext(repo_root, bundle, raw, report, route),
                median_ns="1950000",
                inputs=CeilingInputs(selection_path, STRIX_REL),
            )
        assert refusal.value.code == "BENCH_PUBLIC_RESULT"
        return
    result = forward_machine_reference_from_bundle(
        BundleExportContext(repo_root, bundle, raw, report, route),
        median_ns="1950000",
        inputs=CeilingInputs(selection_path, STRIX_REL),
    )
    # Then: every single guard refuses fail-closed with its distinct reason on planted mismatches.
    assert result is not None
    assert result["device_id"] == "strix-halo"
    assert require_object(result["fp16_context"], "fp16")["peak_tflops"] == "60"
    meas = require_object(result["measured_reference"], "measured")
    if expect_probe_reason is not None:
        assert meas["status"] == "not_measured"
        assert expect_probe_reason in str(meas["reason"])
    else:
        assert meas["status"] == "partial" and meas["bound_by"] == "memory bandwidth"


@pytest.mark.parametrize(
    ("mutation", "expect_probe_reason", "expect_spec_refusal"),
    [
        pytest.param("exact-match", None, None, id="cpu-exact-match"),
        pytest.param("absent-policy", "lacks observed power policy", None, id="cpu-absent-policy"),
        pytest.param(
            "malformed-policy", "power_policy is malformed", None, id="cpu-malformed-policy"
        ),
        pytest.param("wrong-boot-id", "boot identity differs", None, id="cpu-wrong-boot-id"),
        pytest.param(
            "wrong-power-profile", "power profile differs", None, id="cpu-wrong-power-profile"
        ),
        pytest.param(
            "wrong-cpu-model",
            None,
            "hardware specification CPU identity differs",
            id="cpu-wrong-model",
        ),
    ],
)
def test_should_enforce_each_cpu_binding_guard_when_loaded_through_production_path(
    tmp_path: Path,
    mutation: str,
    expect_probe_reason: str | None,
    expect_spec_refusal: str | None,
) -> None:
    # Given: real observe_fitness session_start, verified CPU probe selection, and strix-halo.json.
    sys_root, proc_root, _gpu_device = stage_fake_sys_and_proc(tmp_path)
    repo_root, selection_path = stage_verified_cpu_selection(tmp_path, sys_root, proc_root)
    bundle = tmp_path / "cpu-bundle"
    bundle.mkdir()
    profile_doc = {"model_configuration": NETWORK_2, "workload_configuration": {"batch_size": 1}}
    (bundle / "profile.json").write_text(json.dumps(profile_doc), encoding="utf-8")
    session_start, machine = observe_real_session_start(
        tmp_path,
        sys_root,
        proc_root,
        execution={"target_id": "cpu", "engine_id": "rust_educational"},
        gpu_device=None,
    )
    raw: JsonObject = {"binding": {}, "session_start": session_start}
    report: JsonObject = {
        "report_kind": "benchmark",
        "requested_execution": {"device_id": "cpu"},
        "machine": machine,
    }
    start = require_object(raw["session_start"], "session_start")
    if mutation == "absent-policy":
        del start["power_policy"]
    elif mutation == "malformed-policy":
        start["power_policy"] = "not-a-dict"
    elif mutation == "wrong-boot-id":
        require_object(start["power_policy"], "policy")["host_boot_id_sha256"] = "e" * 64
    elif mutation == "wrong-power-profile":
        _set_power_profile(raw, {"status": "observed", "value": "balanced"})
    elif mutation == "wrong-cpu-model":
        require_object(report["machine"], "machine")["cpu_model_names"] = [
            "Intel(R) Xeon(R) Gold 6430"
        ]
    route = resolve_public_route(ROOT, "rust-educational-forward-session")
    # When: deriving forward machine_reference through the real production loader (no monkeypatch).
    if expect_spec_refusal is not None:
        with pytest.raises(BenchmarkError, match=expect_spec_refusal) as refusal:
            forward_machine_reference_from_bundle(
                BundleExportContext(repo_root, bundle, raw, report, route),
                median_ns="18500000",
                inputs=CeilingInputs(selection_path, STRIX_REL),
            )
        assert refusal.value.code == "BENCH_PUBLIC_RESULT"
        return
    result = forward_machine_reference_from_bundle(
        BundleExportContext(repo_root, bundle, raw, report, route),
        median_ns="18500000",
        inputs=CeilingInputs(selection_path, STRIX_REL),
    )
    # Then: matching real power_policy + CPU model binds; each planted mismatch fails closed.
    assert result is not None
    assert result["device_id"] == "strix-halo"
    meas = require_object(result["measured_reference"], "measured")
    if expect_probe_reason is not None:
        assert meas["status"] == "not_measured"
        assert expect_probe_reason in str(meas["reason"])
    else:
        assert meas["status"] == "partial" and meas["bound_by"] == "memory bandwidth"


def test_should_bind_gpu_probe_and_validate_schema_when_optional_gpu_policy_files_are_absent(
    tmp_path: Path,
) -> None:
    # Given: a GPU sysfs tree missing pp_power_profile_mode and hwmon power1_cap (iGPU layout).
    sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
    (gpu_device / "pp_power_profile_mode").unlink()
    (gpu_device / "hwmon/hwmon0/power1_cap").unlink()
    repo_root, selection_path = stage_verified_gpu_selection(tmp_path, sys_root, proc_root)
    bundle, raw, report = stage_gpu_bundle(tmp_path, sys_root, proc_root, gpu_device)
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    schema = load_json(ROOT / "benchmarks/schemas/command-envelope.schema.json", "envelope schema")
    policy_schema = {
        "$schema": schema["$schema"],
        "$defs": schema["$defs"],
        "$ref": "#/$defs/sessionPowerPolicy",
    }
    validator = jsonschema.Draft202012Validator(policy_schema)
    session_policy = require_object(
        require_object(raw["session_start"], "session_start")["power_policy"], "power_policy"
    )
    # When: schema validation and production GPU machine-reference binding both run.
    validator.validate(session_policy)
    result = forward_machine_reference_from_bundle(
        BundleExportContext(repo_root, bundle, raw, report, route),
        median_ns="1950000",
        inputs=CeilingInputs(selection_path, STRIX_REL),
    )
    bad_absent_value = deepcopy(session_policy)
    bad_absent_value["gpu_policies"] = [
        {"status": "absent", "value": "unexpected", "source": "/sys/gpu/pp_power_profile_mode"}
    ]
    bad_observed_null = deepcopy(session_policy)
    bad_observed_null["gpu_policies"] = [
        {"status": "observed", "value": None, "source": "/sys/gpu/level"},
        {"status": "absent", "value": None, "source": "/sys/gpu/pp_power_profile_mode"},
    ]
    bad_observed_blank = deepcopy(session_policy)
    bad_observed_blank["gpu_policies"] = [
        {"status": "observed", "value": "  ", "source": "/sys/gpu/level"},
    ]
    good_observed_zero = deepcopy(session_policy)
    good_observed_zero["gpu_policies"] = [
        {"status": "observed", "value": 0, "source": "/sys/gpu/hwmon/hwmon0/power1_cap"},
        {"status": "absent", "value": None, "source": "/sys/gpu/pp_power_profile_mode"},
    ]
    bad_cpu_absent = deepcopy(session_policy)
    bad_cpu_absent["cpu_policies"] = [
        {"status": "absent", "value": None, "source": "/sys/cpu/scaling_governor"}
    ]
    # Then: absent GPU policy rows validate and bind; invalid absent/observed rows are refused.
    assert result is not None
    meas = require_object(result["measured_reference"], "measured")
    assert meas["status"] == "partial" and meas["bound_by"] == "memory bandwidth"
    validator.validate(good_observed_zero)
    assert list(validator.iter_errors(bad_absent_value))
    assert list(validator.iter_errors(bad_observed_null))
    assert list(validator.iter_errors(bad_observed_blank))
    assert list(validator.iter_errors(bad_cpu_absent))
