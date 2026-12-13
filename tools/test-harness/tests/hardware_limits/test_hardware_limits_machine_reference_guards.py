"""Validator fail-closed guards for theoretical selection, one-rate rules, Q8, and cache arms."""

from __future__ import annotations

import json
import shutil
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from typing import Literal

import pytest
from kamerton_benchmark.hardware_limits.hardware_device_specs import (
    theoretical_bandwidth_for_device,
    theoretical_compute_for_device,
)
from kamerton_benchmark.hardware_limits.task_limits import (
    COMPUTE_PLUS_OPTIMIZER_BOUND,
    DeviceLimits,
    forward_work,
    training_work,
)
from kamerton_benchmark.hardware_limits.theoretical_limits import (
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
from kamerton_benchmark.hardware_limits.training_ceiling import (
    evaluate_training_ceiling,
)
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_object
from kamerton_benchmark.publication.public_rows.machine_reference import (
    MachineReferenceBinding,
    validate_machine_reference,
)
from kamerton_benchmark.publication.public_rows.routes import resolve_public_route

from hardware_limits.hardware_limits_e2e_support import NETWORK_1, NETWORK_2, ROOT, STRIX_REL
from hardware_limits.test_hardware_limits_ceiling import _gpu_rung

_H100_REL = Path("benchmarks/hardware/devices/h100-sxm.json")
_FWD_B1_PROFILE = "diagnostic_network_2_batch1_existing_2a_streams"
_FWD_B16K_PROFILE = "diagnostic_network_2_batch16384_existing_2a_streams"
_TRAIN_B1_PROFILE = "network_2_batch1_adamw32"
_TRAIN_Q8_16K_PROFILE = "network_2_batch16384_hybrid_blockwise_adamw8bit"
_TRAIN_OP = "ordinary_train_session_completed_work_v1"


def _row(profile_id: str, operation: str, median_ns: str) -> JsonObject:
    return {
        "profile_id": profile_id,
        "operation": operation,
        "outcome": "preview",
        "measurements": {"median": median_ns},
    }


def _measured(
    status: str,
    bound_by: str,
    seconds: str,
    probe: str,
    *,
    cache_bytes: int | None = 2 << 20,
) -> JsonObject:
    return {
        "status": status,
        "bound_by": bound_by,
        "reference_seconds": seconds,
        "probe": probe,
        "cache_bytes": cache_bytes,
        "reason": None,
    }


def test_should_refuse_h100_batch1_forged_compute_when_forward_is_validated() -> None:
    # Given: H100 batch-1 Network 2 forward (295x memory-limited) with a forged compute claim
    # hiding an engine_exceeds_theoretical escalation, plus a cache-resident compute point whose
    # complete measured reference establishes a compute bound.
    h100 = load_theoretical_device(ROOT, _H100_REL)
    comp = theoretical_compute_for_device(h100, "GPU", "bf16")
    assert comp is not None
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    work = forward_work(NETWORK_2, 1, "bf16")
    observed_ns = Decimal("10000")
    row = _row(_FWD_B1_PROFILE, "forward", str(observed_ns))
    valid_mem = evaluate_forward_ceiling(work, "GPU", device=h100, observed_ns=observed_ns)
    comp_theo = available_theoretical(
        "compute",
        Decimal(work.operations) / Decimal(comp.rate_per_second),
        comp,
        TheoreticalSpec(device_id=h100.device_id, operand_format="bf16"),
    )
    forged_compute = assemble_ceiling_payload(
        comp_theo,
        not_measured_reference("no verified probe selection for this device"),
        CeilingPayloadOptions(
            device_id=h100.device_id,
            observed_ns=observed_ns,
            matrix_operations=work.operations,
            work_basis=WORK_BASIS_LOWER_BOUND,
        ),
    )
    # Cache-resident compute point: complete measured reference proves compute-bound.
    cache_resident_limits = {"GPU": DeviceLimits("GPU", (_gpu_rung(1.0e11, 2.0e12),))}
    cache_work = forward_work(NETWORK_1, 16384, "bf16")
    cache_obs = Decimal("5000000")
    cache_row = _row(
        "diagnostic_network_1_batch16384_existing_2a_streams", "forward", str(cache_obs)
    )
    cache_compute = evaluate_forward_ceiling(
        cache_work, "GPU", limits=cache_resident_limits, device=h100, observed_ns=cache_obs
    )
    # When: validating valid memory-bound, cache-resident compute, and forged compute rows.
    cache_binding = MachineReferenceBinding(
        device_id=h100.device_id, cache_bytes=cache_resident_limits["GPU"].cache_bytes
    )
    validate_machine_reference(valid_mem, row=row, route=route, root=ROOT)
    validate_machine_reference(
        cache_compute, row=cache_row, route=route, root=ROOT, binding=cache_binding
    )
    with pytest.raises(BenchmarkError, match="forward theoretical bound_by contradicts") as err:
        validate_machine_reference(forged_compute, row=row, route=route, root=ROOT)
    # Then: forged H100 batch-1 compute hides escalation and fails closed; valid rows pass.
    assert require_object(valid_mem["audit"], "valid")["engine_exceeds_theoretical"] is True
    assert require_object(forged_compute["audit"], "forged")["engine_exceeds_theoretical"] is False
    assert err.value.code == "BENCH_PUBLIC_RESULT"


def test_should_reject_suppressed_theoretical_when_device_has_a_published_rate() -> None:
    # Given: an H100 forward row with an available theoretical reference.
    h100 = load_theoretical_device(ROOT, _H100_REL)
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    work = forward_work(NETWORK_2, 1, "bf16")
    observed_ns = Decimal("10000")
    row = _row(_FWD_B1_PROFILE, "forward", str(observed_ns))
    valid = evaluate_forward_ceiling(work, "GPU", device=h100, observed_ns=observed_ns)
    validate_machine_reference(valid, row=row, route=route, root=ROOT)
    # When: the row retains the device ID but drops the reference and its audit.
    suppressed = evaluate_forward_ceiling(work, "GPU", observed_ns=observed_ns)
    suppressed["device_id"] = valid["device_id"]
    assert require_object(valid["audit"], "audit")["engine_exceeds_theoretical"] is True
    # Then: publication refuses the missing reference.
    with pytest.raises(BenchmarkError, match="suppresses an available device reference"):
        validate_machine_reference(suppressed, row=row, route=route, root=ROOT)


@pytest.mark.parametrize(
    ("route_plan_id", "is_training", "measured_obj", "should_accept"),
    [
        pytest.param(
            "rust-educational-forward-session",
            False,
            _measured("partial", "memory bandwidth", "0.0015", "copy of 268435456 bytes"),
            False,
            id="cpu-bf16-forward-partial-refused",
        ),
        pytest.param(
            "cpp-hip-forward-session",
            False,
            _measured("partial", "memory bandwidth", "0.00077", "copy of 1073741824 bytes"),
            False,
            id="gpu-bf16-forward-partial-refused",
        ),
        pytest.param(
            "cpp-hip-forward-session",
            False,
            not_measured_reference("no verified probe selection for this device"),
            False,
            id="gpu-bf16-forward-not-measured-refused",
        ),
        pytest.param(
            "cpp-hip-forward-session",
            False,
            _measured("measured", "compute", "0.0005", "rocblas bf16 matrix multiply"),
            False,
            id="gpu-bf16-forward-measured-compute-refused",
        ),
        pytest.param(
            "cpp-hip-forward-session",
            False,
            _measured("measured", "memory bandwidth", "0.00077", "copy of 1073741824 bytes"),
            True,
            id="gpu-bf16-forward-measured-memory-accepted",
        ),
        pytest.param(
            "rust-educational-forward-session",
            True,
            _measured("partial", "memory bandwidth", "0.027", "copy of 268435456 bytes"),
            False,
            id="cpu-bf16-training-partial-refused",
        ),
        pytest.param(
            "cpp-hip-forward-session",
            True,
            not_measured_reference("no verified probe selection for this device"),
            False,
            id="gpu-bf16-training-not-measured-refused",
        ),
        pytest.param(
            "cpp-hip-forward-session",
            True,
            _measured("measured", "memory bandwidth", "0.0139", "copy of 1073741824 bytes"),
            True,
            id="gpu-bf16-training-measured-memory-accepted",
        ),
    ],
)
def test_should_require_complete_measured_memory_bound_when_device_omits_compute_peak(
    route_plan_id: str,
    is_training: bool,
    measured_obj: JsonObject,
    should_accept: bool,
) -> None:
    # Given: Strix Halo (publishes 256 GB/s bandwidth and NO BF16 compute peak on CPU or GPU).
    strix = load_theoretical_device(ROOT, STRIX_REL)
    route = resolve_public_route(ROOT, route_plan_id)
    target: Literal["CPU", "GPU"] = "GPU" if route.target.upper() == "GPU" else "CPU"
    mem = theoretical_bandwidth_for_device(strix, target)
    assert mem is not None
    obs = Decimal("5000000")
    if is_training:
        twork = training_work(NETWORK_2, 1, "bf16", optimizer="adamw32")
        assert twork.optimizer_moved_bytes is not None
        moved, ops = twork.graph_moved_bytes + twork.optimizer_moved_bytes, twork.graph_operations
        row = _row(_TRAIN_B1_PROFILE, _TRAIN_OP, str(obs))
        basis = WORK_BASIS_TRAINING_MODEL
    else:
        fwork = forward_work(NETWORK_2, 1, "bf16")
        moved, ops = fwork.moved_bytes, fwork.operations
        row = _row(_FWD_B1_PROFILE, "forward", str(obs))
        basis = WORK_BASIS_LOWER_BOUND
    payload = assemble_ceiling_payload(
        available_theoretical(
            "memory bandwidth",
            Decimal(moved) / Decimal(mem.rate_per_second),
            mem,
            TheoreticalSpec(device_id=strix.device_id),
        ),
        measured_obj,
        CeilingPayloadOptions(
            device_id=strix.device_id,
            observed_ns=obs,
            fp16_context=fp16_context_payload(strix, target, "bf16"),
            matrix_operations=ops,
            work_basis=basis,
        ),
    )
    # When: validating the one-rate memory-bandwidth row against the device and measured_reference.
    raw_cache = measured_obj.get("cache_bytes")
    binding = MachineReferenceBinding(
        device_id=strix.device_id,
        cache_bytes=raw_cache if type(raw_cache) is int else None,
    )
    error: BenchmarkError | None = None
    try:
        validate_machine_reference(payload, row=row, route=route, root=ROOT, binding=binding)
    except BenchmarkError as exc:
        error = exc
    # Then: only complete measured memory-bound references permit the one-rate theoretical figure.
    if should_accept:
        assert error is None
        assert require_object(payload["theoretical"], "theo")["bound_by"] == "memory bandwidth"
    else:
        assert error is not None
        assert error.code == "BENCH_PUBLIC_RESULT"
        assert "available theoretical is unsupported" in str(error)


@pytest.mark.parametrize(
    "is_training", [pytest.param(False, id="fwd"), pytest.param(True, id="tr")]
)
def test_should_refuse_available_theoretical_when_measured_bound_is_cache_bandwidth(
    is_training: bool,
) -> None:
    # Given: H100 publishes both rates, while measured_reference records cache bandwidth bound.
    h100 = load_theoretical_device(ROOT, _H100_REL)
    mem = theoretical_bandwidth_for_device(h100, "GPU")
    assert mem is not None
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    obs = Decimal("500000")
    if is_training:
        work = training_work(NETWORK_2, 1, "bf16", optimizer="adamw32")
        assert work.optimizer_moved_bytes is not None
        moved, ops = work.graph_moved_bytes + work.optimizer_moved_bytes, work.graph_operations
        row, basis = _row(_TRAIN_B1_PROFILE, _TRAIN_OP, str(obs)), WORK_BASIS_TRAINING_MODEL
    else:
        fwork = forward_work(NETWORK_2, 1, "bf16")
        moved, ops = fwork.moved_bytes, fwork.operations
        row, basis = _row(_FWD_B1_PROFILE, "forward", str(obs)), WORK_BASIS_LOWER_BOUND
    payload = assemble_ceiling_payload(
        available_theoretical(
            "memory bandwidth",
            Decimal(moved) / Decimal(mem.rate_per_second),
            mem,
            TheoreticalSpec(device_id=h100.device_id),
        ),
        _measured(
            "measured",
            "cache bandwidth",
            "0.0001",
            "copy of 1048576 bytes",
            cache_bytes=moved,
        ),
        CeilingPayloadOptions(
            device_id=h100.device_id, observed_ns=obs, matrix_operations=ops, work_basis=basis
        ),
    )
    # When: validating an available off-chip theoretical figure alongside cache-bound measured ref.
    binding = MachineReferenceBinding(device_id=h100.device_id, cache_bytes=moved)
    with pytest.raises(BenchmarkError, match="available theoretical is unsupported") as err:
        validate_machine_reference(payload, row=row, route=route, root=ROOT, binding=binding)
    # Then: validation fails closed because off-chip bandwidth is not a cache ceiling.
    assert err.value.code == "BENCH_PUBLIC_RESULT"


def test_should_refuse_compute_without_memory_rate_when_measured_bound_is_not_compute(
    tmp_path: Path,
) -> None:
    # Given: a device file publishing BF16 compute peak with memory bandwidth not_published.
    shutil.copytree(ROOT / "benchmarks", tmp_path / "benchmarks")
    device_file = tmp_path / _H100_REL
    doc = json.loads(device_file.read_text(encoding="utf-8"))
    doc["memory"]["bandwidth_bytes_per_second"]["published"] = {
        "kind": "not_published",
        "value": None,
    }
    device_file.write_text(json.dumps(doc), encoding="utf-8")
    device = load_theoretical_device(tmp_path, _H100_REL)
    comp = theoretical_compute_for_device(device, "GPU", "bf16")
    assert comp is not None and theoretical_bandwidth_for_device(device, "GPU") is None
    route = resolve_public_route(tmp_path, "cpp-hip-forward-session")
    work = forward_work(NETWORK_2, 16384, "bf16")
    obs = Decimal("5000000")
    row = _row(_FWD_B16K_PROFILE, "forward", str(obs))
    theo = available_theoretical(
        "compute",
        Decimal(work.operations) / Decimal(comp.rate_per_second),
        comp,
        TheoreticalSpec(device_id=device.device_id, operand_format="bf16"),
    )
    unprobed = assemble_ceiling_payload(
        theo,
        not_measured_reference("no verified probe selection for this device"),
        CeilingPayloadOptions(
            device_id=device.device_id,
            observed_ns=obs,
            matrix_operations=work.operations,
            work_basis=WORK_BASIS_LOWER_BOUND,
        ),
    )
    measured_comp = assemble_ceiling_payload(
        theo,
        _measured(
            "measured",
            "compute",
            "0.003",
            "rocblas bf16 matrix multiply",
            cache_bytes=work.moved_bytes,
        ),
        CeilingPayloadOptions(
            device_id=device.device_id,
            observed_ns=obs,
            matrix_operations=work.operations,
            work_basis=WORK_BASIS_LOWER_BOUND,
        ),
    )
    # When: validating an unprobed compute claim versus a cache-resident complete measured bound.
    with pytest.raises(BenchmarkError, match="available theoretical is unsupported") as err:
        validate_machine_reference(unprobed, row=row, route=route, root=tmp_path)
    cache_binding = MachineReferenceBinding(
        device_id=device.device_id, cache_bytes=work.moved_bytes
    )
    validate_machine_reference(
        measured_comp, row=row, route=route, root=tmp_path, binding=cache_binding
    )
    # Then: unprobed compute without memory rate refuses; cache-resident measured compute passes.
    assert err.value.code == "BENCH_PUBLIC_RESULT"


@pytest.mark.parametrize(
    ("mutation", "pattern"),
    [
        pytest.param("missing-ops", "contradicts registered profile work count", id="missing-ops"),
        pytest.param(
            "available-theo",
            "unmodeled training point cannot carry available theoretical",
            id="available-theo",
        ),
        pytest.param(
            "measured-ref",
            "unmodeled training point cannot carry measured reference",
            id="measured-ref",
        ),
        pytest.param(
            "partial-ref",
            "unmodeled training point cannot carry measured reference",
            id="partial-ref",
        ),
        pytest.param(
            "fp16-context",
            "unmodeled training point cannot carry fp16_context",
            id="fp16-context",
        ),
    ],
)
def test_should_validate_unmodeled_q8_ops_and_refuse_fabricated_refs_when_checked(
    mutation: str, pattern: str
) -> None:
    # Given: a hybrid 8-bit batch-16,384 training row carrying graph ops + TFLOPS and empty refs.
    h100 = load_theoretical_device(ROOT, _H100_REL)
    strix = load_theoretical_device(ROOT, STRIX_REL)
    comp = theoretical_compute_for_device(h100, "GPU", "bf16")
    mem = theoretical_bandwidth_for_device(h100, "GPU")
    assert comp is not None and mem is not None
    route = resolve_public_route(ROOT, "cpp-hip", accept_route_id=True)
    obs = Decimal("720000000")
    row = _row(_TRAIN_Q8_16K_PROFILE, _TRAIN_OP, str(obs))
    q8_work = training_work(NETWORK_2, 16384, "bf16", optimizer="hybrid_blockwise_adamw8bit")
    clean = evaluate_training_ceiling(q8_work, "GPU", device=h100, observed_ns=obs)
    validate_machine_reference(clean, row=row, route=route, root=ROOT)
    # When: planting one invalid mutation (missing ops, available theoretical, measured/fp16 ref).
    bad = deepcopy(clean)
    if mutation == "missing-ops":
        bad["matrix_operations"] = None
        bad["achieved_matrix_tflops"] = None
    elif mutation == "fp16-context":
        bad["fp16_context"] = fp16_context_payload(strix, "GPU", "bf16")
    elif mutation == "available-theo":
        bad = assemble_ceiling_payload(
            available_theoretical(
                COMPUTE_PLUS_OPTIMIZER_BOUND,
                Decimal("0.01"),
                comp,
                TheoreticalSpec(device_id=h100.device_id, operand_format="bf16"),
            ),
            not_measured_reference("optimizer variant not modeled for training-step reference"),
            CeilingPayloadOptions(
                device_id=h100.device_id,
                observed_ns=obs,
                matrix_operations=q8_work.graph_operations,
                work_basis=WORK_BASIS_TRAINING_MODEL,
            ),
        )
    else:
        status = "measured" if mutation == "measured-ref" else "partial"
        bad = assemble_ceiling_payload(
            not_measured_theoretical("optimizer variant not modeled for training-step reference"),
            _measured(status, "memory bandwidth", "0.02", "copy of 1073741824 bytes"),
            CeilingPayloadOptions(
                device_id=h100.device_id,
                observed_ns=obs,
                matrix_operations=q8_work.graph_operations,
                work_basis=WORK_BASIS_TRAINING_MODEL,
            ),
        )
    # Then: validation fails closed on every fabricated reference or missing graph-ops count.
    with pytest.raises(BenchmarkError, match=pattern):
        validate_machine_reference(bad, row=row, route=route, root=ROOT)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param("strix-altered-peak", id="strix-altered-peak-tflops"),
        pytest.param("strix-omitted-fp16", id="strix-omitted-fp16-context"),
        pytest.param("h100-injected-fp16", id="h100-non-none-fp16-context"),
    ],
)
def test_should_match_device_spec_fp16_context_when_device_provenance_is_present(
    case: str,
) -> None:
    # Given: valid GPU BF16 forward rows with identified devices (Strix Halo emits FP16 context;
    # H100 publishes a BF16 peak so its FP16 context is suppressed).
    strix = load_theoretical_device(ROOT, STRIX_REL)
    h100 = load_theoretical_device(ROOT, _H100_REL)
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    work = forward_work(NETWORK_2, 1, "bf16")
    obs = Decimal("5000000")
    row = _row(_FWD_B1_PROFILE, "forward", str(obs))
    device = h100 if case == "h100-injected-fp16" else strix
    mem = theoretical_bandwidth_for_device(device, "GPU")
    assert mem is not None
    clean = assemble_ceiling_payload(
        available_theoretical(
            "memory bandwidth",
            Decimal(work.moved_bytes) / Decimal(mem.rate_per_second),
            mem,
            TheoreticalSpec(device_id=device.device_id),
        ),
        _measured("measured", "memory bandwidth", "0.002", "copy of 1073741824 bytes"),
        CeilingPayloadOptions(
            device_id=device.device_id,
            observed_ns=obs,
            fp16_context=fp16_context_payload(device, "GPU", "bf16"),
            matrix_operations=work.operations,
        ),
    )
    binding = MachineReferenceBinding(device_id=device.device_id, cache_bytes=2 << 20)
    validate_machine_reference(clean, row=row, route=route, root=ROOT, binding=binding)
    # When: mutating ONLY fp16_context (peak_tflops on Strix Halo, omission, or H100 injection).
    bad = deepcopy(clean)
    if case == "strix-altered-peak":
        require_object(bad["fp16_context"], "fp16")["peak_tflops"] = "999"
    elif case == "strix-omitted-fp16":
        bad["fp16_context"] = None
    else:
        bad["fp16_context"] = fp16_context_payload(strix, "GPU", "bf16")
    # Then: validation rejects any fp16_context diverging from the identified device specification.
    with pytest.raises(BenchmarkError, match="fp16_context contradicts hardware device"):
        validate_machine_reference(bad, row=row, route=route, root=ROOT, binding=binding)
