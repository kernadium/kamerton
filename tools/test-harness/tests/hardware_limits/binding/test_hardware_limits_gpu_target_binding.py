"""End-to-end GPU target, probe-architecture, and hardware-input presence binding tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_object
from kamerton_benchmark.publication.public_rows.bundle_ceiling import (
    BundleExportContext,
    CeilingInputs,
    forward_machine_reference_from_bundle,
    forward_machine_reference_with_binding,
)
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    public_forward_result_row,
)
from kamerton_benchmark.publication.public_rows.routes import resolve_public_route
from publication.test_public_result_bundle_export import (
    _controlled_bundle_documents,
    _install_bundle_fixture,
)

from hardware_limits.hardware_limits_e2e_support import (
    NETWORK_2,
    ROOT,
    STRIX_REL,
    observe_real_session_start,
    stage_exportable_repo,
    stage_fake_sys_and_proc,
    stage_gpu_bundle,
    stage_verified_gpu_selection,
)

_FWD_B1_PROFILE = "diagnostic_network_2_batch1_existing_2a_streams"


@pytest.mark.parametrize(
    ("plan_device_id", "route_plan_id"),
    [
        pytest.param("gpu0", "pytorch_rocm_bf16", id="pytorch-gpu0"),
        pytest.param("hip_device_0", "rust-cubecl-hip-forward-session", id="cubecl-hip-device-0"),
        pytest.param("hip_gpu0", "python-jax-gpu-forward-session", id="jax-hip-gpu0"),
        pytest.param("gfx1151", "cpp-hip-forward-session", id="cpp-hip-gfx1151"),
    ],
)
def test_should_bind_any_gpu_route_alias_when_kfd_target_is_observed(
    tmp_path: Path, plan_device_id: str, route_plan_id: str
) -> None:
    # Given: a GPU bundle whose plan alias is non-gfx (or gfx) while KFD topology observes gfx1151.
    sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
    repo_root, selection_path = stage_verified_gpu_selection(
        tmp_path, sys_root, proc_root, datatype="bf16"
    )
    bundle, raw, report = stage_gpu_bundle(tmp_path, sys_root, proc_root, gpu_device)
    require_object(report["requested_execution"], "exec")["device_id"] = plan_device_id
    route = resolve_public_route(ROOT, route_plan_id)

    # When: binding both device spec and GPU roof probe selection.
    ref, binding = forward_machine_reference_with_binding(
        BundleExportContext(repo_root, bundle, raw, report, route),
        median_ns="1950000",
        inputs=CeilingInputs(selection_path, STRIX_REL),
    )

    # Then: observed KFD target binds strix-halo and the GPU roof probe regardless of plan alias.
    assert ref is not None and binding is not None
    assert ref["device_id"] == "strix-halo"
    assert binding.device_id == "strix-halo"
    meas = require_object(ref["measured_reference"], "measured")
    assert meas["status"] == "measured"


def test_should_omit_keep_or_refuse_reference_when_hardware_inputs_vary(tmp_path: Path) -> None:
    # Given: a verified GPU bundle and real staged strix-halo spec and probe selection.
    sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
    repo_root, selection_path = stage_verified_gpu_selection(tmp_path, sys_root, proc_root)
    bundle, raw, report = stage_gpu_bundle(tmp_path, sys_root, proc_root, gpu_device)
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    ctx = BundleExportContext(repo_root, bundle, raw, report, route)

    # When: (1) no hardware inputs, (2) device spec only (no probe), (3) limits without device spec.
    omitted_ref, omitted_bind = forward_machine_reference_with_binding(
        ctx, median_ns="1950000", inputs=CeilingInputs(None, None)
    )
    device_only_ref, device_only_bind = forward_machine_reference_with_binding(
        ctx, median_ns="1950000", inputs=CeilingInputs(None, STRIX_REL)
    )
    with pytest.raises(BenchmarkError, match="requires a bound hardware device") as limits_only_err:
        forward_machine_reference_with_binding(
            ctx, median_ns="1950000", inputs=CeilingInputs(selection_path, None)
        )

    # Then: absent inputs omit reference; device-only keeps device with not_measured roof;
    # limits without a bound device refuse fail-closed rather than emitting device_id=null.
    assert omitted_ref is None and omitted_bind is None
    assert device_only_ref is not None and device_only_bind is not None
    assert device_only_ref["device_id"] == "strix-halo"
    assert device_only_bind.device_id == "strix-halo" and device_only_bind.cache_bytes is None
    meas = require_object(device_only_ref["measured_reference"], "measured")
    assert meas["status"] == "not_measured" and isinstance(meas["reason"], str) and meas["reason"]
    assert limits_only_err.value.code == "BENCH_PUBLIC_RESULT"


@pytest.mark.parametrize(
    ("kfd_state", "expect_refusal"),
    [
        pytest.param("unique-kfd", None, id="pci-only-spec-with-unique-kfd"),
        pytest.param(
            "missing-kfd", "lacks observed GPU target identity", id="pci-only-spec-missing-kfd"
        ),
        pytest.param(
            "ambiguous-kfd",
            "ambiguous KFD topology GPU nodes",
            id="pci-only-spec-ambiguous-kfd",
        ),
    ],
)
def test_should_require_observed_gpu_target_when_spec_has_only_pci_ids(
    tmp_path: Path, kfd_state: str, expect_refusal: str | None
) -> None:
    # Given: a PCI-only device spec (architecture.target = null, matching PCI vendor/device IDs)
    # and a GPU bundle whose KFD target is uniquely observed, missing, or ambiguous.
    sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
    repo_root, _selection_path = stage_verified_gpu_selection(tmp_path, sys_root, proc_root)
    spec_path = repo_root / STRIX_REL
    spec_doc = json.loads(spec_path.read_text(encoding="utf-8"))
    spec_doc["architecture"]["target"] = None
    spec_path.write_text(json.dumps(spec_doc), encoding="utf-8")
    bundle, raw, report = stage_gpu_bundle(tmp_path, sys_root, proc_root, gpu_device)
    _apply_gpu_target_case(require_object(report["machine"], "machine"), kfd_state)
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    ctx = BundleExportContext(repo_root, bundle, raw, report, route)

    # When: binding the PCI-only hardware device specification.
    if expect_refusal is not None:
        with pytest.raises(BenchmarkError, match=expect_refusal) as refusal:
            forward_machine_reference_with_binding(
                ctx, median_ns="1950000", inputs=CeilingInputs(None, STRIX_REL)
            )
        # Then: matching PCI IDs alone never bind without a valid unique observed GPU target.
        assert refusal.value.code == "BENCH_PUBLIC_RESULT"
        return

    ref, binding = forward_machine_reference_with_binding(
        ctx, median_ns="1950000", inputs=CeilingInputs(None, STRIX_REL)
    )
    assert ref is not None and binding is not None and ref["device_id"] == "strix-halo"


@pytest.mark.parametrize(
    ("probe_architecture", "expect_probe_reason"),
    [
        pytest.param("gfx1151:sramecc+:xnack-", None, id="probe-arch-target-features-match"),
        pytest.param(
            "   ", "probe lacks GPU architecture identity", id="probe-arch-missing-whitespace"
        ),
        pytest.param(
            ":xnack-", "probe lacks GPU architecture identity", id="probe-arch-missing-base"
        ),
        pytest.param(
            "gfx1100",
            "probe GPU architecture differs from measured bundle",
            id="probe-arch-differs",
        ),
        pytest.param(
            "gfx1100:sramecc+:xnack-",
            "probe GPU architecture differs from measured bundle",
            id="probe-arch-target-features-differ",
        ),
    ],
)
def test_should_enforce_probe_gpu_architecture_guard_when_device_binds(
    tmp_path: Path, probe_architecture: str, expect_probe_reason: str | None
) -> None:
    # Given: a GPU bundle that binds strix-halo (observed KFD gfx1151) and a verified ROCm probe
    # whose gcnArchName either matches after target-feature stripping, is blank, or differs.
    sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
    repo_root, selection_path = stage_verified_gpu_selection(
        tmp_path, sys_root, proc_root, gpu_architecture=probe_architecture
    )
    bundle, raw, report = stage_gpu_bundle(tmp_path, sys_root, proc_root, gpu_device)
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")

    # When: deriving forward machine_reference through the real production loader.
    result = forward_machine_reference_from_bundle(
        BundleExportContext(repo_root, bundle, raw, report, route),
        median_ns="1950000",
        inputs=CeilingInputs(selection_path, STRIX_REL),
    )

    # Then: the device binds in every case; matching base architecture binds the probe while
    # missing or differing probe architectures keep measured_reference not_measured with reason.
    assert result is not None
    assert result["device_id"] == "strix-halo"
    meas = require_object(result["measured_reference"], "measured")
    if expect_probe_reason is not None:
        assert meas["status"] == "not_measured"
        assert expect_probe_reason in str(meas["reason"])
    else:
        assert meas["status"] == "partial" and meas["bound_by"] == "memory bandwidth"


def _apply_gpu_target_case(machine: JsonObject, case: str) -> None:
    gpu_info = require_object(machine["gpu"], "gpu")
    if case in {"missing-gpu-target", "missing-kfd"}:
        del gpu_info["architecture_target"]
    elif case in {"ambiguous-gpu-target", "ambiguous-kfd"}:
        gpu_info["architecture_target"] = {
            "status": "unassessable",
            "value": None,
            "source": "/sys/class/kfd/kfd/topology/nodes",
            "basis": "kfd_topology_pci_location_match",
            "pci_bus_id": "0000:c3:00.0",
            "gfx_target_version": None,
            "reason": "ambiguous KFD topology GPU nodes matched the resolved PCI location",
        }
    elif case == "mismatched-gpu-target":
        target = require_object(gpu_info["architecture_target"], "target")
        target["value"] = "gfx1100"
        target["gfx_target_version"] = 110000


@pytest.mark.parametrize(
    ("case", "expect_refusal"),
    [
        pytest.param("no-hardware-inputs", None, id="omit-without-inputs"),
        pytest.param("bound-device-no-probe", None, id="bound-device-without-probe"),
        pytest.param(
            "missing-gpu-target", "lacks observed GPU target identity", id="missing-target"
        ),
        pytest.param(
            "ambiguous-gpu-target", "ambiguous KFD topology GPU nodes", id="ambiguous-target"
        ),
        pytest.param(
            "mismatched-gpu-target",
            "hardware specification GPU target differs",
            id="mismatched-target",
        ),
    ],
)
def test_should_export_or_refuse_public_row_when_hardware_binding_varies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    expect_refusal: str | None,
) -> None:
    # Given: a verified GPU forward bundle with raw.json/report.json on disk.
    sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
    repo_root, _ = stage_verified_gpu_selection(tmp_path, sys_root, proc_root, datatype="bf16")
    commit = stage_exportable_repo(repo_root)
    bundle = tmp_path / f"bundle-{case}"
    bundle.mkdir()
    plan_id, _default_profile, raw, report = _controlled_bundle_documents(
        root=repo_root, training=False, commit=commit
    )
    session_start, machine = observe_real_session_start(
        tmp_path,
        sys_root,
        proc_root,
        execution={"target_id": "gpu", "engine_id": "cpp_hip"},
        gpu_device=gpu_device,
    )
    _apply_gpu_target_case(machine, case)
    report["plan_id"] = f"{plan_id}-{_FWD_B1_PROFILE}"
    report["machine"] = machine
    raw["session_start"] = session_start
    raw_bytes = json.dumps(raw, sort_keys=True).encode("utf-8")
    (bundle / "raw.json").write_bytes(raw_bytes)
    profile_doc = {"model_configuration": NETWORK_2, "workload_configuration": {"batch_size": 1}}
    (bundle / "profile.json").write_text(json.dumps(profile_doc), encoding="utf-8")
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    request = ForwardResultRequest(
        root=repo_root,
        profile_id=_FWD_B1_PROFILE,
        route_plan_id=plan_id,
        bundle=bundle,
        hardware_device=None if case == "no-hardware-inputs" else STRIX_REL,
    )

    # When: exporting the public forward row under each hardware binding case.
    if expect_refusal is not None:
        with pytest.raises(BenchmarkError, match=expect_refusal) as err:
            public_forward_result_row(request)
        # Then: refusal reports the actual reason and preserves the raw bundle untouched.
        assert err.value.code == "BENCH_PUBLIC_RESULT"
        assert (bundle / "raw.json").read_bytes() == raw_bytes
        return

    row = public_forward_result_row(request)
    if case == "no-hardware-inputs":
        assert "machine_reference" not in row
    else:
        ref = require_object(row["machine_reference"], "machine_reference")
        assert ref["device_id"] == "strix-halo"
        meas = require_object(ref["measured_reference"], "measured_reference")
        assert (
            meas["status"] == "not_measured" and isinstance(meas["reason"], str) and meas["reason"]
        )
