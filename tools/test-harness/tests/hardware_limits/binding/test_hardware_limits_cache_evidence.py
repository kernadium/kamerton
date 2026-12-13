"""Tests binding probe cache_bytes evidence in measured_reference and validator enforcement."""

from __future__ import annotations

import json
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from typing import cast

import jsonschema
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
    CACHE_CEILING_REASON,
    WORK_BASIS_LOWER_BOUND,
    WORK_BASIS_TRAINING_MODEL,
    CeilingPayloadOptions,
    TheoreticalSpec,
    assemble_ceiling_payload,
    available_theoretical,
    ceiling_disclosure_summary,
    evaluate_forward_ceiling,
    fp16_context_payload,
    load_theoretical_device,
    not_measured_reference,
    not_measured_theoretical,
)
from kamerton_benchmark.hardware_limits.training_ceiling import evaluate_training_ceiling
from kamerton_benchmark.hardware_limits.work_model.ladder import MeasuredRung
from kamerton_benchmark.hardware_limits.work_model.model_types import FloatFormat, MatrixFormat
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, JsonValue, require_object
from kamerton_benchmark.publication.public_rows.machine_reference import (
    MachineReferenceBinding,
    validate_machine_reference,
)
from kamerton_benchmark.publication.public_rows.routes import resolve_public_route

from hardware_limits.hardware_limits_e2e_support import NETWORK_2, ROOT, STRIX_REL

_H100_REL = Path("benchmarks/hardware/devices/h100-sxm.json")
_FWD_B1_PROFILE = "diagnostic_network_2_batch1_existing_2a_streams"
_TRAIN_B1_PROFILE = "network_2_batch1_adamw32"
_TRAIN_OP = "ordinary_train_session_completed_work_v1"
_NETWORK_2_B1_BF16_BYTES = 151_071_874
_IN_CACHE_BYTES = 200_000_000
_TRAIN_IN_CACHE_BYTES = 3_000_000_000


def _custom_gpu_rung(
    rates: tuple[float, float],
    *,
    cache_bytes: int | None,
    working_set_bytes: int = 1 << 30,
    report_digest: str = "b" * 64,
    operand: FloatFormat = "bf16",
) -> MeasuredRung:
    ops_per_s, bytes_per_s = rates
    return MeasuredRung(
        "a" * 64,
        "rocblas",
        report_digest,
        MatrixFormat(operand, "fp32", operand),
        (4096, 4096, 4096),
        ops_per_s,
        bytes_per_s,
        working_set_bytes,
        "NVIDIA H100 80GB HBM3 [sm_90] pci=0000:c3:00.0",
        power_profile="performance",
        power_policy_sha256="1" * 64,
        cache_bytes=cache_bytes,
        gpu_architecture="sm_90",
        gpu_pci_bus_id="0000:c3:00.0",
    )


def _gpu_limits(*rungs: MeasuredRung) -> dict[str, DeviceLimits]:
    return {"GPU": DeviceLimits("GPU", rungs)}


def _preview_row(profile_id: str, operation: str, median_ns: str) -> JsonObject:
    return {
        "profile_id": profile_id,
        "operation": operation,
        "outcome": "preview",
        "measurements": {"median": median_ns},
    }


def _strip_utilization(measured: JsonObject) -> JsonObject:
    return {key: value for key, value in measured.items() if key != "utilization_share"}


def _measured_entry(
    status: str,
    bound_by: str,
    *,
    cache_bytes: JsonValue,
    seconds: str = "0.001",
    probe: str = "copy of 1073741824 bytes",
) -> JsonObject:
    return {
        "status": status,
        "bound_by": bound_by,
        "reference_seconds": seconds,
        "probe": probe,
        "cache_bytes": cache_bytes,
        "reason": None,
    }


def _validate_disclosure_schema(disclosure: JsonObject) -> None:
    pub_schema = json.loads(
        (ROOT / "benchmarks/schemas/publication-assessment.schema.json").read_bytes()
    )
    hw_schema = pub_schema["properties"]["disclosures"]["properties"]["hardware_limits"]
    jsonschema.Draft202012Validator(hw_schema).validate(disclosure)


def test_should_refuse_off_cache_forged_compute_when_probe_cache_is_too_small() -> None:
    # Given: H100 Network 2 BF16 batch 1 (151,071,874 B, median 10,000 ns) with synthetic measured
    # GPU rung (1e11 ops/s, 2e12 B/s, cache_bytes=1): production builder emits measured/compute
    # and theoretical/memory bandwidth with engine_exceeds_theoretical=True.
    h100 = load_theoretical_device(ROOT, _H100_REL)
    comp = theoretical_compute_for_device(h100, "GPU", "bf16")
    assert comp is not None
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    work = forward_work(NETWORK_2, 1, "bf16")
    assert work.moved_bytes == _NETWORK_2_B1_BF16_BYTES
    observed_ns = Decimal("10000")
    row = _preview_row(_FWD_B1_PROFILE, "forward", str(observed_ns))
    off_cache_limits = _gpu_limits(_custom_gpu_rung((1.0e11, 2.0e12), cache_bytes=1))
    genuine = evaluate_forward_ceiling(
        work, "GPU", limits=off_cache_limits, device=h100, observed_ns=observed_ns
    )
    prod_meas = require_object(genuine["measured_reference"], "off-cache measured")
    forged = assemble_ceiling_payload(
        available_theoretical(
            "compute",
            Decimal(work.operations) / Decimal(comp.rate_per_second),
            comp,
            TheoreticalSpec(device_id=h100.device_id, operand_format="bf16"),
        ),
        _strip_utilization(prod_meas),
        CeilingPayloadOptions(
            device_id=h100.device_id,
            observed_ns=observed_ns,
            matrix_operations=work.operations,
            work_basis=WORK_BASIS_LOWER_BOUND,
        ),
    )

    # When: validating the genuine off-cache row, the forged compute row keeping identical
    # measured_reference (cache_bytes=1), and the compact hardware_limits disclosure schema.
    binding = MachineReferenceBinding(device_id=h100.device_id, cache_bytes=1)
    validate_machine_reference(genuine, row=row, route=route, root=ROOT, binding=binding)
    with pytest.raises(
        BenchmarkError, match="forward theoretical bound_by contradicts the limiting bottleneck"
    ) as forged_err:
        validate_machine_reference(forged, row=row, route=route, root=ROOT, binding=binding)
    disclosure = ceiling_disclosure_summary(genuine, "GPU")
    _validate_disclosure_schema(disclosure)

    # Then: genuine off-cache memory-bound row passes; forged compute clearing escalation fails.
    assert prod_meas["status"] == "measured" and prod_meas["bound_by"] == "compute"
    assert prod_meas["cache_bytes"] == 1
    assert require_object(genuine["theoretical"], "off theo")["bound_by"] == "memory bandwidth"
    assert require_object(genuine["audit"], "off audit")["engine_exceeds_theoretical"] is True
    assert forged["measured_reference"] == genuine["measured_reference"]
    assert require_object(forged["audit"], "forged audit")["engine_exceeds_theoretical"] is False
    assert forged_err.value.code == "BENCH_PUBLIC_RESULT"
    assert "cache_bytes" not in require_object(disclosure["measured_reference"], "disc meas")


def test_should_accept_genuinely_cache_resident_forward_compute_when_validated() -> None:
    # Given: same H100 Network 2 BF16 batch 1 (where off-chip theoretical would choose memory
    # bandwidth), paired with a measured GPU rung whose 200 MB cache holds the 151 MB working set.
    h100 = load_theoretical_device(ROOT, _H100_REL)
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    work = forward_work(NETWORK_2, 1, "bf16")
    assert work.moved_bytes == _NETWORK_2_B1_BF16_BYTES < _IN_CACHE_BYTES
    observed_ns = Decimal("10000")
    row = _preview_row(_FWD_B1_PROFILE, "forward", str(observed_ns))
    in_cache_limits = _gpu_limits(
        _custom_gpu_rung((1.0e11, 2.0e12), cache_bytes=_IN_CACHE_BYTES, working_set_bytes=64 << 20)
    )
    genuine_in_cache = evaluate_forward_ceiling(
        work, "GPU", limits=in_cache_limits, device=h100, observed_ns=observed_ns
    )

    # When: validating the production-built cache-resident compute row and its disclosure schema.
    binding = MachineReferenceBinding(device_id=h100.device_id, cache_bytes=_IN_CACHE_BYTES)
    validate_machine_reference(genuine_in_cache, row=row, route=route, root=ROOT, binding=binding)
    _validate_disclosure_schema(ceiling_disclosure_summary(genuine_in_cache, "GPU"))

    # Then: measured_reference binds cache_bytes=200_000_000 and theoretical/compute is accepted.
    in_meas = require_object(genuine_in_cache["measured_reference"], "in-cache measured")
    in_theo = require_object(genuine_in_cache["theoretical"], "in-cache theoretical")
    assert in_meas["status"] == "measured" and in_meas["bound_by"] == "compute"
    assert in_meas["cache_bytes"] == _IN_CACHE_BYTES
    assert in_theo["status"] == "available" and in_theo["bound_by"] == "compute"


def test_should_refuse_forged_available_theoretical_when_training_graph_fits_cache() -> None:
    # Given: H100 Network 2 BF16 batch-1 AdamW32 training where graph bytes (~453 MB) fit inside
    # a 500 MB cache while optimizer bytes (~2.27 GB) remain off-chip.
    h100 = load_theoretical_device(ROOT, _H100_REL)
    mem = theoretical_bandwidth_for_device(h100, "GPU")
    assert mem is not None
    route = resolve_public_route(ROOT, "cpp-hip", accept_route_id=True)
    work = training_work(NETWORK_2, 1, "bf16", optimizer="adamw32")
    assert work.optimizer_moved_bytes is not None
    cache_bytes = 500_000_000
    assert work.graph_moved_bytes <= cache_bytes < work.optimizer_moved_bytes
    observed_ns = Decimal("500000")
    row = _preview_row(_TRAIN_B1_PROFILE, _TRAIN_OP, str(observed_ns))
    limits = _gpu_limits(
        _custom_gpu_rung(
            (3.0e13, 4.0e12),
            cache_bytes=cache_bytes,
            working_set_bytes=64 << 20,
            report_digest="c" * 64,
        ),
        _custom_gpu_rung(
            (3.0e13, 2.0e12),
            cache_bytes=cache_bytes,
            working_set_bytes=1 << 30,
            report_digest="d" * 64,
        ),
    )
    genuine = evaluate_training_ceiling(
        work, "GPU", limits=limits, device=h100, observed_ns=observed_ns
    )
    prod_meas = require_object(genuine["measured_reference"], "train measured")
    total_bytes = work.graph_moved_bytes + work.optimizer_moved_bytes
    forged = assemble_ceiling_payload(
        available_theoretical(
            "memory bandwidth",
            Decimal(total_bytes) / Decimal(mem.rate_per_second),
            mem,
            TheoreticalSpec(device_id=h100.device_id),
        ),
        _strip_utilization(prod_meas),
        CeilingPayloadOptions(
            device_id=h100.device_id,
            observed_ns=observed_ns,
            matrix_operations=work.graph_operations,
            work_basis=WORK_BASIS_TRAINING_MODEL,
        ),
    )

    # When: validating the genuine not_measured theoretical row versus the forged off-chip row.
    binding = MachineReferenceBinding(device_id=h100.device_id, cache_bytes=cache_bytes)
    validate_machine_reference(genuine, row=row, route=route, root=ROOT, binding=binding)
    with pytest.raises(BenchmarkError, match="available theoretical is unsupported") as err:
        validate_machine_reference(forged, row=row, route=route, root=ROOT, binding=binding)

    # Then: genuine cache-resident training passes and forged off-chip theoretical fails closed.
    assert prod_meas["status"] == "measured" and prod_meas["bound_by"] == "memory bandwidth"
    assert prod_meas["cache_bytes"] == cache_bytes
    assert require_object(genuine["theoretical"], "train theo")["reason"] == CACHE_CEILING_REASON
    assert err.value.code == "BENCH_PUBLIC_RESULT"


@pytest.mark.parametrize(
    ("case", "pattern"),
    [
        pytest.param(
            "measured-none-cache",
            "complete measured_reference requires cache_bytes",
            id="measured-none-cache",
        ),
        pytest.param(
            "not-measured-bool-cache",
            "cache_bytes must be a positive integer",
            id="not-measured-bool-cache",
        ),
        pytest.param(
            "not-measured-zero-cache",
            "cache_bytes must be a positive integer",
            id="not-measured-zero-cache",
        ),
        pytest.param(
            "not-measured-str-cache",
            "cache_bytes must be a positive integer",
            id="not-measured-str-cache",
        ),
        pytest.param(
            "bool-true-cache",
            "cache_bytes must be a positive integer",
            id="bool-true-cache",
        ),
        pytest.param("zero-cache", "cache_bytes must be a positive integer", id="zero-cache"),
        pytest.param(
            "negative-cache", "cache_bytes must be a positive integer", id="negative-cache"
        ),
        pytest.param("float-cache", "cache_bytes must be a positive integer", id="float-cache"),
        pytest.param("str-cache", "cache_bytes must be a positive integer", id="str-cache"),
        pytest.param(
            "memory-bound-fits-cache",
            "memory bandwidth measured_reference contradicts cache_bytes and forward work",
            id="memory-bound-fits-cache",
        ),
        pytest.param(
            "cache-bound-exceeds-cache",
            "cache bandwidth measured_reference contradicts cache_bytes and forward work",
            id="cache-bound-exceeds-cache",
        ),
        pytest.param(
            "partial-memory-none-cache",
            "memory bandwidth measured_reference contradicts cache_bytes and forward work",
            id="partial-memory-none-cache",
        ),
        pytest.param(
            "forward-training-bound",
            "forward measured_reference cannot use training bound",
            id="forward-training-bound",
        ),
    ],
)
def test_should_refuse_invalid_forward_cache_bytes_and_bound_mismatches_when_validated(
    case: str, pattern: str
) -> None:
    # Given: a forward Network 2 BF16 batch-1 row with one invalid cache_bytes or bound claim.
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    work = forward_work(NETWORK_2, 1, "bf16")
    obs = Decimal("500000")
    row = _preview_row(_FWD_B1_PROFILE, "forward", str(obs))
    invalid_values: dict[str, JsonValue] = {
        "bool-true-cache": True,
        "zero-cache": 0,
        "negative-cache": -1,
        "float-cache": 1024.5,
        "str-cache": "1024",
    }
    not_measured_invalid: dict[str, JsonValue] = {
        "not-measured-bool-cache": True,
        "not-measured-zero-cache": 0,
        "not-measured-str-cache": "1024",
    }
    if case in not_measured_invalid:
        measured = deepcopy(not_measured_reference("no verified probe selection for this device"))
        measured["cache_bytes"] = not_measured_invalid[case]
    elif case == "measured-none-cache":
        measured = _measured_entry("measured", "compute", cache_bytes=None)
    elif case in invalid_values:
        measured = _measured_entry("measured", "compute", cache_bytes=invalid_values[case])
    elif case == "memory-bound-fits-cache":
        measured = _measured_entry("measured", "memory bandwidth", cache_bytes=work.moved_bytes)
    elif case == "cache-bound-exceeds-cache":
        measured = _measured_entry("measured", "cache bandwidth", cache_bytes=work.moved_bytes - 1)
    elif case == "partial-memory-none-cache":
        measured = _measured_entry("partial", "memory bandwidth", cache_bytes=None)
    else:
        measured = _measured_entry("measured", COMPUTE_PLUS_OPTIMIZER_BOUND, cache_bytes=1)
    payload = assemble_ceiling_payload(
        not_measured_theoretical("no hardware specification loaded"),
        measured,
        CeilingPayloadOptions(
            device_id="strix-halo",
            observed_ns=obs,
            matrix_operations=work.operations,
            work_basis=WORK_BASIS_LOWER_BOUND,
        ),
    )

    # When: validating the tampered forward measured_reference.
    with pytest.raises(BenchmarkError, match=pattern) as err:
        validate_machine_reference(payload, row=row, route=route, root=ROOT)

    # Then: validation fails closed with BENCH_PUBLIC_RESULT on every cache/bound contradiction.
    assert err.value.code == "BENCH_PUBLIC_RESULT"


@pytest.mark.parametrize(
    ("status", "bound_by", "cache_bytes", "expect_pattern"),
    [
        pytest.param("partial", "compute", None, None, id="partial-compute-without-cache-ok"),
        pytest.param(
            "partial", "cache bandwidth", 500_000_000, None, id="partial-cache-one-phase-fits-ok"
        ),
        pytest.param(
            "measured",
            "cache bandwidth",
            500_000_000,
            "cache bandwidth measured_reference contradicts cache_bytes and training work",
            id="measured-cache-only-graph-fits-refused",
        ),
        pytest.param(
            "partial",
            "cache bandwidth",
            1024,
            "cache bandwidth measured_reference contradicts cache_bytes and training work",
            id="partial-cache-neither-fits-refused",
        ),
        pytest.param(
            "measured",
            "memory bandwidth",
            3_000_000_000,
            "memory bandwidth measured_reference contradicts cache_bytes and training work",
            id="measured-memory-both-fit-refused",
        ),
        pytest.param(
            "partial",
            COMPUTE_PLUS_OPTIMIZER_BOUND,
            None,
            "compute + optimizer bandwidth measured_reference requires cache_bytes",
            id="partial-compute-opt-null-cache-refused",
        ),
        pytest.param(
            "partial",
            "memory bandwidth",
            None,
            "memory bandwidth measured_reference contradicts cache_bytes and training work",
            id="partial-memory-null-cache-refused",
        ),
    ],
)
def test_should_enforce_training_measured_cache_consistency_when_validated(
    status: str, bound_by: str, cache_bytes: int | None, expect_pattern: str | None
) -> None:
    # Given: a training Network 2 BF16 batch-1 AdamW32 row with valid or contradictory cache_bytes.
    strix = load_theoretical_device(ROOT, STRIX_REL)
    route = resolve_public_route(ROOT, "cpp-hip", accept_route_id=True)
    work = training_work(NETWORK_2, 1, "bf16", optimizer="adamw32")
    obs = Decimal("500000")
    row = _preview_row(_TRAIN_B1_PROFILE, _TRAIN_OP, str(obs))
    payload = assemble_ceiling_payload(
        not_measured_theoretical("no hardware specification loaded"),
        _measured_entry(status, bound_by, cache_bytes=cast(JsonValue, cache_bytes)),
        CeilingPayloadOptions(
            device_id=strix.device_id,
            observed_ns=obs,
            fp16_context=fp16_context_payload(strix, "GPU", "bf16"),
            matrix_operations=work.graph_operations,
            work_basis=WORK_BASIS_TRAINING_MODEL,
        ),
    )

    # When: validating the training measured_reference against the registered training work.
    binding = (
        MachineReferenceBinding(device_id=strix.device_id, cache_bytes=cache_bytes)
        if expect_pattern is None
        else None
    )
    error: BenchmarkError | None = None
    try:
        validate_machine_reference(payload, row=row, route=route, root=ROOT, binding=binding)
    except BenchmarkError as exc:
        error = exc

    # Then: consistent partial references pass while contradictory cache/bound claims fail closed.
    if expect_pattern is None:
        assert error is None
    else:
        assert error is not None
        assert error.code == "BENCH_PUBLIC_RESULT"
        assert expect_pattern in str(error)


def _with_theoretical_and_audit(base: JsonObject, donor: JsonObject) -> JsonObject:
    forged = deepcopy(base)
    forged["theoretical"] = deepcopy(donor["theoretical"])
    forged["audit"] = deepcopy(donor["audit"])
    return forged


def test_should_bind_selected_cache_when_forward_no_term_is_measured() -> None:
    # Given: H100 Network 2 BF16 batch 1 (151,071,874 B, 10,000 ns) with FP32-only GPU probes so
    # neither BF16 compute nor the matching copy level is measured (200 MB in-cache vs 1 B off).
    h100 = load_theoretical_device(ROOT, _H100_REL)
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    work = forward_work(NETWORK_2, 1, "bf16")
    obs = Decimal("10000")
    row = _preview_row(_FWD_B1_PROFILE, "forward", str(obs))
    in_cache_limits = _gpu_limits(
        _custom_gpu_rung(
            (1.0e11, 2.0e12),
            cache_bytes=_IN_CACHE_BYTES,
            working_set_bytes=1 << 30,
            operand="fp32",
        )
    )
    off_cache_limits = _gpu_limits(
        _custom_gpu_rung((1.0e11, 2.0e12), cache_bytes=1, working_set_bytes=1, operand="fp32")
    )
    genuine_in_cache = evaluate_forward_ceiling(
        work, "GPU", limits=in_cache_limits, device=h100, observed_ns=obs
    )
    unprobed_off_chip = evaluate_forward_ceiling(
        work, "GPU", limits=None, device=h100, observed_ns=obs
    )
    forged_in_cache = _with_theoretical_and_audit(genuine_in_cache, unprobed_off_chip)
    genuine_off_cache = evaluate_forward_ceiling(
        work, "GPU", limits=off_cache_limits, device=h100, observed_ns=obs
    )

    # When: validating genuine in-cache no-term, forged off-chip ceiling, and off-cache no-term.
    in_binding = MachineReferenceBinding(device_id=h100.device_id, cache_bytes=_IN_CACHE_BYTES)
    off_binding = MachineReferenceBinding(device_id=h100.device_id, cache_bytes=1)
    validate_machine_reference(
        genuine_in_cache, row=row, route=route, root=ROOT, binding=in_binding
    )
    validate_machine_reference(
        genuine_off_cache, row=row, route=route, root=ROOT, binding=off_binding
    )
    with pytest.raises(BenchmarkError, match="available theoretical is unsupported") as err:
        validate_machine_reference(
            forged_in_cache, row=row, route=route, root=ROOT, binding=in_binding
        )

    # Then: cache_bytes is preserved on not_measured rows, blocking off-chip theoretical when fit.
    in_meas = require_object(genuine_in_cache["measured_reference"], "in-cache meas")
    off_meas = require_object(genuine_off_cache["measured_reference"], "off-cache meas")
    assert in_meas["status"] == "not_measured" and in_meas["cache_bytes"] == _IN_CACHE_BYTES
    assert require_object(genuine_in_cache["theoretical"], "in theo")["reason"] == (
        CACHE_CEILING_REASON
    )
    assert off_meas["status"] == "not_measured" and off_meas["cache_bytes"] == 1
    assert require_object(genuine_off_cache["theoretical"], "off theo")["bound_by"] == (
        "memory bandwidth"
    )
    assert err.value.code == "BENCH_PUBLIC_RESULT"


def test_should_bind_selected_cache_when_training_no_term_is_measured() -> None:
    # Given: H100 Network 2 BF16 batch-1 AdamW32 training (graph ~453 MB, opt ~2.27 GB) with a
    # 3 GB selected GPU cache and one FP32-only rung with a 4 GiB copy so no term is measured.
    h100 = load_theoretical_device(ROOT, _H100_REL)
    route = resolve_public_route(ROOT, "cpp-hip", accept_route_id=True)
    work = training_work(NETWORK_2, 1, "bf16", optimizer="adamw32")
    assert work.optimizer_moved_bytes is not None
    assert work.optimizer_moved_bytes <= _TRAIN_IN_CACHE_BYTES
    obs = Decimal("500000")
    row = _preview_row(_TRAIN_B1_PROFILE, _TRAIN_OP, str(obs))
    limits = _gpu_limits(
        _custom_gpu_rung(
            (1.0e11, 2.0e12),
            cache_bytes=_TRAIN_IN_CACHE_BYTES,
            working_set_bytes=4 << 30,
            operand="fp32",
        )
    )
    genuine = evaluate_training_ceiling(work, "GPU", limits=limits, device=h100, observed_ns=obs)
    unprobed = evaluate_training_ceiling(work, "GPU", limits=None, device=h100, observed_ns=obs)
    forged = _with_theoretical_and_audit(genuine, unprobed)

    # When: validating the genuine no-term cache-resident training row vs forged off-chip ceiling.
    binding = MachineReferenceBinding(device_id=h100.device_id, cache_bytes=_TRAIN_IN_CACHE_BYTES)
    validate_machine_reference(genuine, row=row, route=route, root=ROOT, binding=binding)
    with pytest.raises(BenchmarkError, match="available theoretical is unsupported") as err:
        validate_machine_reference(forged, row=row, route=route, root=ROOT, binding=binding)

    # Then: not_measured carries cache_bytes=3_000_000_000 and forged off-chip ceiling fails closed.
    meas = require_object(genuine["measured_reference"], "train no-term meas")
    assert meas["status"] == "not_measured" and meas["cache_bytes"] == _TRAIN_IN_CACHE_BYTES
    assert require_object(genuine["theoretical"], "train no-term theo")["reason"] == (
        CACHE_CEILING_REASON
    )
    assert err.value.code == "BENCH_PUBLIC_RESULT"
