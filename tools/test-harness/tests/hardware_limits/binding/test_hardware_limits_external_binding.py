"""Fail-closed external device_id and cache_bytes binding tests for machine reference limits."""

from __future__ import annotations

import json
from collections.abc import Callable
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from typing import Literal, cast

import pytest
from kamerton_benchmark.hardware_limits.hardware_device_specs import (
    theoretical_compute_for_device,
)
from kamerton_benchmark.hardware_limits.task_limits import (
    DeviceLimits,
    forward_work,
    training_work,
)
from kamerton_benchmark.hardware_limits.theoretical_limits import (
    CACHE_CEILING_REASON,
    WORK_BASIS_LOWER_BOUND,
    WORK_BASIS_TRAINING_MODEL,
    CeilingPayloadOptions,
    TheoreticalSpec,
    assemble_ceiling_payload,
    available_theoretical,
    evaluate_forward_ceiling,
    fp16_context_payload,
    load_theoretical_device,
    not_measured_reference,
    not_measured_theoretical,
)
from kamerton_benchmark.hardware_limits.training_ceiling import evaluate_training_ceiling
from kamerton_benchmark.hardware_limits.work_model.ladder import MeasuredRung
from kamerton_benchmark.hardware_limits.work_model.model_types import MatrixFormat
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_object
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    public_forward_result_row,
)
from kamerton_benchmark.publication.public_rows.machine_reference import (
    MachineReferenceBinding,
    validate_machine_reference,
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
    stage_verified_gpu_selection,
)

_H100_REL = Path("benchmarks/hardware/devices/h100-sxm.json")
_FWD_B1_PROFILE = "diagnostic_network_2_batch1_existing_2a_streams"
_TRAIN_B1_PROFILE = "network_2_batch1_adamw32"
_TRAIN_OP = "ordinary_train_session_completed_work_v1"
_FORGED_FWD_CACHE = 200_000_000
_FORGED_TRAIN_CACHE = 3_000_000_000


def _preview_row(profile_id: str, operation: str, median_ns: str) -> JsonObject:
    return {
        "profile_id": profile_id,
        "operation": operation,
        "outcome": "preview",
        "measurements": {"median": median_ns},
    }


def _strip_utilization(entry: JsonObject) -> JsonObject:
    return {key: value for key, value in entry.items() if key != "utilization_share"}


def _h100_rung(ops_s: float, bytes_s: float, *, cache_bytes: int) -> MeasuredRung:
    return MeasuredRung(
        "a" * 64,
        "rocblas",
        "b" * 64,
        MatrixFormat("bf16", "fp32", "bf16"),
        (4096, 4096, 4096),
        ops_s,
        bytes_s,
        1 << 30,
        "NVIDIA H100 80GB HBM3 [sm_90] pci=0000:c3:00.0",
        power_profile="performance",
        power_policy_sha256="1" * 64,
        cache_bytes=cache_bytes,
        gpu_architecture="sm_90",
        gpu_pci_bus_id="0000:c3:00.0",
    )


def test_should_require_explicit_device_id_when_assembling_ceiling_payload() -> None:
    # Given: an available theoretical summary carrying device_id="h100-sxm".
    h100 = load_theoretical_device(ROOT, _H100_REL)
    comp = theoretical_compute_for_device(h100, "GPU", "bf16")
    assert comp is not None
    theo = available_theoretical(
        "compute",
        Decimal("0.0001"),
        comp,
        TheoreticalSpec(device_id=h100.device_id, operand_format="bf16"),
    )
    meas = not_measured_reference("no verified probe selection for this device")
    raw_ctor = cast(Callable[..., CeilingPayloadOptions], CeilingPayloadOptions)

    # When: omitting device_id versus passing device_id=None explicitly.
    with pytest.raises(TypeError, match="device_id"):
        raw_ctor(observed_ns=Decimal("10000"), matrix_operations=100)
    explicit_none = assemble_ceiling_payload(
        theo,
        meas,
        CeilingPayloadOptions(device_id=None, observed_ns=Decimal("10000"), matrix_operations=100),
    )

    # Then: CeilingPayloadOptions requires device_id and never falls back to theoretical.device_id.
    assert explicit_none["device_id"] is None


@pytest.mark.parametrize(
    "is_training", [pytest.param(False, id="fwd"), pytest.param(True, id="tr")]
)
@pytest.mark.parametrize(
    ("attack", "pass_binding", "pattern"),
    [
        pytest.param("null-device", False, "requires a bound device", id="null-standalone"),
        pytest.param("null-device", True, "requires a bound device", id="null-bound"),
        pytest.param(
            "swapped-device", True, "device_id differs from bound hardware device", id="swap-bound"
        ),
    ],
)
def test_should_refuse_attack_a_null_or_swapped_device_id_when_validating_machine_reference(
    is_training: bool,
    attack: Literal["null-device", "swapped-device"],
    pass_binding: bool,
    pattern: str,
) -> None:
    # Given: an H100 forward or training row whose observed speed exceeds the theoretical ceiling,
    # tampered to drop device_id to None (attack a) or swap it to strix-halo to drop the audit.
    h100 = load_theoretical_device(ROOT, _H100_REL)
    strix = load_theoretical_device(ROOT, STRIX_REL)
    if is_training:
        route = resolve_public_route(ROOT, "cpp-hip", accept_route_id=True)
        twork = training_work(NETWORK_2, 1, "bf16", optimizer="adamw32")
        obs = Decimal("750000")
        row = _preview_row(_TRAIN_B1_PROFILE, _TRAIN_OP, str(obs))
        genuine = evaluate_training_ceiling(twork, "GPU", device=h100, observed_ns=obs)
        dropped = evaluate_training_ceiling(twork, "GPU", device=None, observed_ns=obs)
        swapped = evaluate_training_ceiling(twork, "GPU", device=strix, observed_ns=obs)
    else:
        route = resolve_public_route(ROOT, "cpp-hip-forward-session")
        fwork = forward_work(NETWORK_2, 1, "bf16")
        obs = Decimal("10000")
        row = _preview_row(_FWD_B1_PROFILE, "forward", str(obs))
        genuine = evaluate_forward_ceiling(fwork, "GPU", device=h100, observed_ns=obs)
        dropped = evaluate_forward_ceiling(fwork, "GPU", device=None, observed_ns=obs)
        swapped = evaluate_forward_ceiling(fwork, "GPU", device=strix, observed_ns=obs)

    assert require_object(genuine["audit"], "genuine")["engine_exceeds_theoretical"] is True
    forged = dropped if attack == "null-device" else swapped
    assert require_object(forged["audit"], "forged")["engine_exceeds_theoretical"] is False
    binding = MachineReferenceBinding(device_id=h100.device_id, cache_bytes=None)

    # When: validating the genuine row and the null-device or device-swapped forgery.
    validate_machine_reference(genuine, row=row, route=route, root=ROOT, binding=binding)
    with pytest.raises(BenchmarkError, match=pattern) as err:
        validate_machine_reference(
            forged, row=row, route=route, root=ROOT, binding=binding if pass_binding else None
        )

    # Then: both null device_id and device swapping fail closed instead of dropping escalations.
    assert err.value.code == "BENCH_PUBLIC_RESULT"


@pytest.mark.parametrize(
    "is_training", [pytest.param(False, id="fwd"), pytest.param(True, id="tr")]
)
@pytest.mark.parametrize(
    ("binding_mode", "pattern"),
    [
        pytest.param("none", "measured_reference cache_bytes requires bound probe", id="unpinned"),
        pytest.param("unprobed", "cache_bytes contradicts bound probe cache", id="bound-unprobed"),
        pytest.param("small-cache", "cache_bytes contradicts bound probe cache", id="bound-small"),
    ],
)
def test_should_refuse_attack_b_forged_not_measured_cache_bytes_when_validating_machine_reference(
    is_training: bool,
    binding_mode: Literal["none", "unprobed", "small-cache"],
    pattern: str,
) -> None:
    # Given: an H100 forward or training row keeping device_id="h100-sxm" but forging
    # measured_reference.status="not_measured" with cache_bytes >= moved_bytes to suppress
    # theoretical and clear engine_exceeds_theoretical (attack b1).
    h100 = load_theoretical_device(ROOT, _H100_REL)
    if is_training:
        route = resolve_public_route(ROOT, "cpp-hip", accept_route_id=True)
        twork = training_work(NETWORK_2, 1, "bf16", optimizer="adamw32")
        obs = Decimal("750000")
        row = _preview_row(_TRAIN_B1_PROFILE, _TRAIN_OP, str(obs))
        genuine = evaluate_training_ceiling(twork, "GPU", device=h100, observed_ns=obs)
        ops, basis, cache_bytes = (
            twork.graph_operations,
            WORK_BASIS_TRAINING_MODEL,
            _FORGED_TRAIN_CACHE,
        )
    else:
        route = resolve_public_route(ROOT, "cpp-hip-forward-session")
        fwork = forward_work(NETWORK_2, 1, "bf16")
        obs = Decimal("10000")
        row = _preview_row(_FWD_B1_PROFILE, "forward", str(obs))
        genuine = evaluate_forward_ceiling(fwork, "GPU", device=h100, observed_ns=obs)
        ops, basis, cache_bytes = fwork.operations, WORK_BASIS_LOWER_BOUND, _FORGED_FWD_CACHE

    forged = assemble_ceiling_payload(
        not_measured_theoretical(CACHE_CEILING_REASON),
        not_measured_reference(
            "no verified probe selection for this device", cache_bytes=cache_bytes
        ),
        CeilingPayloadOptions(
            device_id=h100.device_id,
            observed_ns=obs,
            fp16_context=fp16_context_payload(h100, "GPU", "bf16"),
            matrix_operations=ops,
            work_basis=basis,
        ),
    )
    assert require_object(genuine["audit"], "genuine")["engine_exceeds_theoretical"] is True
    assert require_object(forged["audit"], "forged")["engine_exceeds_theoretical"] is False
    binding: MachineReferenceBinding | None
    if binding_mode == "none":
        binding = None
    elif binding_mode == "unprobed":
        binding = MachineReferenceBinding(device_id=h100.device_id, cache_bytes=None)
    else:
        binding = MachineReferenceBinding(device_id=h100.device_id, cache_bytes=1)

    # When: validating the forged not_measured cache-bytes row.
    with pytest.raises(BenchmarkError, match=pattern) as err:
        validate_machine_reference(forged, row=row, route=route, root=ROOT, binding=binding)

    # Then: forged cache_bytes on not_measured fails closed with or without external probe binding.
    assert err.value.code == "BENCH_PUBLIC_RESULT"


@pytest.mark.parametrize(
    "is_training", [pytest.param(False, id="fwd"), pytest.param(True, id="tr")]
)
@pytest.mark.parametrize(
    ("pass_binding", "pattern"),
    [
        pytest.param(False, "measured_reference cache_bytes requires bound probe", id="unpinned"),
        pytest.param(True, "cache_bytes contradicts bound probe cache", id="bound-off-cache"),
    ],
)
def test_should_refuse_attack_b_forged_compute_cache_bytes_when_hiding_theoretical_escalation(
    is_training: bool,
    pass_binding: bool,
    pattern: str,
) -> None:
    # Given: H100 Network 2 BF16 batch 1 (forward or training) with an off-cache measured compute
    # bound (probe cache_bytes=1) triggering engine_exceeds_theoretical=True, tampered by raising
    # cache_bytes >= moved_bytes so the cache-resident branch clears the escalation (attack b2).
    h100 = load_theoretical_device(ROOT, _H100_REL)
    comp = theoretical_compute_for_device(h100, "GPU", "bf16")
    assert comp is not None
    off_cache_limits = {"GPU": DeviceLimits("GPU", (_h100_rung(1.0e11, 2.0e12, cache_bytes=1),))}
    off_binding = MachineReferenceBinding(device_id=h100.device_id, cache_bytes=1)
    if is_training:
        route = resolve_public_route(ROOT, "cpp-hip", accept_route_id=True)
        twork = training_work(NETWORK_2, 1, "bf16", optimizer="adamw32")
        obs = Decimal("750000")
        row = _preview_row(_TRAIN_B1_PROFILE, _TRAIN_OP, str(obs))
        genuine = evaluate_training_ceiling(
            twork, "GPU", limits=off_cache_limits, device=h100, observed_ns=obs
        )
        forged_meas = deepcopy(
            _strip_utilization(require_object(genuine["measured_reference"], "m"))
        )
        forged_meas["cache_bytes"] = _FORGED_TRAIN_CACHE
        forged = assemble_ceiling_payload(
            not_measured_theoretical(CACHE_CEILING_REASON),
            forged_meas,
            CeilingPayloadOptions(
                device_id=h100.device_id,
                observed_ns=obs,
                matrix_operations=twork.graph_operations,
                work_basis=WORK_BASIS_TRAINING_MODEL,
            ),
        )
    else:
        route = resolve_public_route(ROOT, "cpp-hip-forward-session")
        fwork = forward_work(NETWORK_2, 1, "bf16")
        obs = Decimal("10000")
        row = _preview_row(_FWD_B1_PROFILE, "forward", str(obs))
        genuine = evaluate_forward_ceiling(
            fwork, "GPU", limits=off_cache_limits, device=h100, observed_ns=obs
        )
        forged_meas = deepcopy(
            _strip_utilization(require_object(genuine["measured_reference"], "m"))
        )
        forged_meas["cache_bytes"] = _FORGED_FWD_CACHE
        forged = assemble_ceiling_payload(
            available_theoretical(
                "compute",
                Decimal(fwork.operations) / Decimal(comp.rate_per_second),
                comp,
                TheoreticalSpec(device_id=h100.device_id, operand_format="bf16"),
            ),
            forged_meas,
            CeilingPayloadOptions(
                device_id=h100.device_id,
                observed_ns=obs,
                matrix_operations=fwork.operations,
                work_basis=WORK_BASIS_LOWER_BOUND,
            ),
        )

    assert require_object(genuine["measured_reference"], "gen meas")["status"] == "measured"
    assert require_object(genuine["audit"], "gen audit")["engine_exceeds_theoretical"] is True
    assert require_object(forged["audit"], "forged audit")["engine_exceeds_theoretical"] is False

    # When: validating the genuine off-cache row versus the forged large-cache compute row.
    validate_machine_reference(genuine, row=row, route=route, root=ROOT, binding=off_binding)
    with pytest.raises(BenchmarkError, match=pattern) as err:
        validate_machine_reference(
            forged, row=row, route=route, root=ROOT, binding=off_binding if pass_binding else None
        )

    # Then: raising cache_bytes on a measured compute row fails closed without matching probe proof.
    assert err.value.code == "BENCH_PUBLIC_RESULT"


def test_should_refuse_export_when_bundle_hardware_device_fails_to_bind(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: a GPU forward bundle whose observed PCI device ID does not match strix-halo.json.
    sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
    repo_root, selection_path = stage_verified_gpu_selection(
        tmp_path, sys_root, proc_root, datatype="bf16"
    )
    commit = stage_exportable_repo(repo_root)
    bundle = tmp_path / "fwd-bundle"
    bundle.mkdir()
    plan_id, _default_profile, raw, report = _controlled_bundle_documents(
        root=repo_root, training=False, commit=commit
    )
    profile_id = _FWD_B1_PROFILE
    session_start, machine = observe_real_session_start(
        tmp_path,
        sys_root,
        proc_root,
        execution={"target_id": "gpu", "engine_id": "cpp_hip"},
        gpu_device=gpu_device,
    )
    require_object(require_object(machine["gpu"], "gpu")["identity_files"], "ids")["device"] = {
        "status": "observed",
        "value": "0x1599",
    }
    report["plan_id"] = f"{plan_id}-{profile_id}"
    report["machine"] = machine
    raw["session_start"] = session_start
    (bundle / "profile.json").write_text(
        json.dumps({"model_configuration": NETWORK_2, "workload_configuration": {"batch_size": 1}}),
        encoding="utf-8",
    )
    _install_bundle_fixture(monkeypatch, bundle, raw, report)

    # When: exporting a public row with a hardware device spec that refuses to bind.
    with pytest.raises(
        BenchmarkError, match="hardware specification GPU PCI identity differs"
    ) as err:
        public_forward_result_row(
            ForwardResultRequest(
                root=repo_root,
                profile_id=profile_id,
                route_plan_id=plan_id,
                bundle=bundle,
                hardware_limits=selection_path,
                hardware_device=STRIX_REL,
            )
        )

    # Then: export refuses at binding with the actual mismatch reason rather than null device_id.
    assert err.value.code == "BENCH_PUBLIC_RESULT"


def test_should_accept_genuine_cache_resident_row_when_bound_probe_cache_matches() -> None:
    # Given: a genuine cache-resident forward row (moved_bytes <= cache_bytes, cache bandwidth)
    # produced from verified probe limits.
    strix = load_theoretical_device(ROOT, STRIX_REL)
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    work = forward_work(NETWORK_2, 1, "bf16")
    cache_bytes = work.moved_bytes * 2
    obs = Decimal("200000")
    row = _preview_row(_FWD_B1_PROFILE, "forward", str(obs))
    cache_rung = MeasuredRung(
        context_sha256="a" * 64,
        provider="rocblas",
        report_sha256="b" * 64,
        matrix_format=MatrixFormat("bf16", "fp32", "fp32"),
        matrix_shape=(4096, 4096, 4096),
        operations_per_second=3.0e13,
        memory_bytes_per_second=8.0e11,
        memory_working_set_bytes=work.moved_bytes,
        device="AMD Radeon Graphics",
        power_profile="performance",
        cache_bytes=cache_bytes,
        power_policy_sha256="c" * 64,
    )
    genuine = evaluate_forward_ceiling(
        work,
        "GPU",
        limits={"GPU": DeviceLimits("GPU", (cache_rung,))},
        device=strix,
        observed_ns=obs,
    )
    assert require_object(genuine["measured_reference"], "meas")["bound_by"] == "cache bandwidth"
    matched = MachineReferenceBinding(device_id=strix.device_id, cache_bytes=cache_bytes)
    device_only = MachineReferenceBinding(device_id=strix.device_id)
    mismatched = MachineReferenceBinding(device_id=strix.device_id, cache_bytes=cache_bytes // 4)
    # When: validating with matching external probe cache versus omitted or mismatched evidence.
    validate_machine_reference(genuine, row=row, route=route, root=ROOT, binding=matched)
    # Then: matching bound probe cache passes while omitted or mismatched cache fails closed.
    with pytest.raises(BenchmarkError, match="cache-resident machine reference requires bound"):
        validate_machine_reference(genuine, row=row, route=route, root=ROOT, binding=None)
    with pytest.raises(BenchmarkError, match="cache-resident machine reference requires bound"):
        validate_machine_reference(genuine, row=row, route=route, root=ROOT, binding=device_only)
    with pytest.raises(BenchmarkError, match="cache_bytes contradicts bound probe cache"):
        validate_machine_reference(genuine, row=row, route=route, root=ROOT, binding=mismatched)


@pytest.mark.parametrize(
    "altered_cache",
    [
        pytest.param(2 * 1024 * 1024, id="smaller-below-moved"),
        pytest.param(8 * 1024 * 1024, id="larger-below-moved"),
    ],
)
def test_should_refuse_single_nonresident_row_when_cache_is_unbound_or_altered(
    altered_cache: int,
) -> None:
    # Given: a single nonresident forward memory-bound row (cache_bytes=4 MiB < moved_bytes) and
    # a tampered copy whose cache_bytes is altered while still staying strictly below moved_bytes.
    strix = load_theoretical_device(ROOT, STRIX_REL)
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    work = forward_work(NETWORK_2, 1, "bf16")
    probe_cache = 4 * 1024 * 1024
    assert altered_cache < work.moved_bytes and probe_cache < work.moved_bytes
    obs = Decimal("1950000")
    row = _preview_row(_FWD_B1_PROFILE, "forward", str(obs))
    genuine = evaluate_forward_ceiling(
        work,
        "GPU",
        limits={
            "GPU": DeviceLimits("GPU", (_h100_rung(3.0e13, 1.95e11, cache_bytes=probe_cache),))
        },
        device=strix,
        observed_ns=obs,
    )
    tampered = deepcopy(genuine)
    require_object(tampered["measured_reference"], "meas")["cache_bytes"] = altered_cache
    bound = MachineReferenceBinding(device_id=strix.device_id, cache_bytes=probe_cache)
    device_only = MachineReferenceBinding(device_id=strix.device_id)
    # When: validating genuine vs altered cache_bytes with and without external probe evidence.
    validate_machine_reference(genuine, row=row, route=route, root=ROOT, binding=bound)
    # Then: genuine bound cache passes while unbound or altered small cache_bytes fails closed.
    with pytest.raises(BenchmarkError, match="measured_reference cache_bytes requires bound probe"):
        validate_machine_reference(genuine, row=row, route=route, root=ROOT, binding=None)
    with pytest.raises(BenchmarkError, match="measured_reference cache_bytes requires bound probe"):
        validate_machine_reference(genuine, row=row, route=route, root=ROOT, binding=device_only)
    with pytest.raises(BenchmarkError, match="cache_bytes contradicts bound probe cache"):
        validate_machine_reference(tampered, row=row, route=route, root=ROOT, binding=bound)
