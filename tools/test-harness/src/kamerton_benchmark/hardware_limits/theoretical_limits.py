"""Theoretical machine references, unclipped utilization, reached TFLOPS, and mismatch audits."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Final, Literal

from ..jsonio import BenchmarkError, JsonObject, JsonValue, require_object
from .ceiling_math import (
    achieved_tflops,
    exceeds_reference_time,
    format_bounded_decimal,
    utilization_share,
)
from .hardware_device_specs import (
    DEVICE_SCHEMA,
    PublishedRate,
    SourceCitation,
    TheoreticalDevice,
    fp16_context_payload,
    load_theoretical_device,
    theoretical_bandwidth_for_device,
    theoretical_compute_for_device,
)
from .task_limits import DEVICES, DeviceLimits, TaskWork, task_limit
from .work_model.model_types import FloatFormat

WORK_BASIS_LOWER_BOUND: Final = "matrix_work_only_lower_bound"
WORK_BASIS_TRAINING_MODEL: Final = "serial_two_phase_training_model"
CACHE_CEILING_REASON: Final = (
    "working set fits in cache; off-chip memory bandwidth is not a cache ceiling"
)


def not_measured_theoretical(reason: str) -> JsonObject:
    fields = (
        "device_id",
        "operand_format",
        "bound_by",
        "reference_seconds",
        "source_kind",
        "formula",
        "source_title",
        "source_url",
        "source_retrieved",
        "sources",
    )
    return {"status": "not_measured", **dict.fromkeys(fields), "reason": reason}


def _deduplicated_sources(
    primary: tuple[SourceCitation, ...], extra: tuple[SourceCitation, ...]
) -> list[JsonValue]:
    seen: set[str] = set()
    entries: list[JsonValue] = []
    for citation in (*primary, *extra):
        if citation.source_id not in seen:
            seen.add(citation.source_id)
            entries.append(citation.as_public_source())
    return entries


@dataclass(frozen=True, slots=True)
class TheoreticalSpec:
    """Identity and optional derived/extra-citation metadata for an available theoretical entry."""

    device_id: str
    operand_format: FloatFormat | None = None
    source_kind: Literal["published", "derived"] | None = None
    formula: str | None = None
    extra_citations: tuple[SourceCitation, ...] = ()


@dataclass(frozen=True, slots=True)
class MeasuredBasis:
    """Complete measured bound and cache context governing theoretical eligibility."""

    complete_bound: str | None
    cache_bound: bool
    cache_bytes: int | None


@dataclass(frozen=True, slots=True, kw_only=True)
class CeilingPayloadOptions:
    """Observation timing, FP16 context, work count, and basis for ceiling payload assembly."""

    device_id: str | None
    observed_ns: Decimal | None = None
    fp16_context: JsonObject | None = None
    matrix_operations: int | None = None
    work_basis: str = WORK_BASIS_LOWER_BOUND


def available_theoretical(
    bound_by: str,
    seconds: Decimal,
    rate: PublishedRate,
    spec: TheoreticalSpec,
) -> JsonObject:
    resolved_kind = rate.kind if spec.source_kind is None else spec.source_kind
    resolved_formula = rate.formula if spec.formula is None else spec.formula
    return {
        "status": "available",
        "device_id": spec.device_id,
        "operand_format": spec.operand_format,
        "bound_by": bound_by,
        "reference_seconds": format_bounded_decimal(seconds),
        "source_kind": resolved_kind,
        "formula": resolved_formula if resolved_kind == "derived" else None,
        "source_title": rate.citation.title,
        "source_url": rate.citation.effective_url,
        "source_retrieved": rate.citation.effective_date,
        "sources": _deduplicated_sources(rate.citations, spec.extra_citations),
        "reason": None,
    }


def _cache_resident_theoretical(
    work: TaskWork,
    device_id: str,
    compute_rate: PublishedRate | None,
    complete_measured_bound: str | None,
) -> JsonObject:
    if compute_rate is not None and complete_measured_bound == "compute":
        comp_s = Decimal(work.operations) / Decimal(compute_rate.rate_per_second)
        return available_theoretical(
            "compute",
            comp_s,
            compute_rate,
            TheoreticalSpec(device_id=device_id, operand_format=work.operand_format),
        )
    return not_measured_theoretical(CACHE_CEILING_REASON)


def theoretical_forward_summary(
    work: TaskWork,
    device: TheoreticalDevice | None,
    target_device: Literal["CPU", "GPU"],
    basis: MeasuredBasis,
) -> JsonObject:
    if device is None:
        return not_measured_theoretical("no hardware specification loaded")
    compute_rate = theoretical_compute_for_device(device, target_device, work.operand_format)
    memory_rate = theoretical_bandwidth_for_device(device, target_device)
    if basis.cache_bound or (
        basis.cache_bytes is not None and work.moved_bytes <= basis.cache_bytes
    ):
        return _cache_resident_theoretical(
            work, device.device_id, compute_rate, basis.complete_bound
        )
    if compute_rate is not None and memory_rate is not None:
        comp_s = Decimal(work.operations) / Decimal(compute_rate.rate_per_second)
        mem_s = Decimal(work.moved_bytes) / Decimal(memory_rate.rate_per_second)
        return (
            available_theoretical(
                "compute",
                comp_s,
                compute_rate,
                TheoreticalSpec(device_id=device.device_id, operand_format=work.operand_format),
            )
            if comp_s >= mem_s
            else available_theoretical(
                "memory bandwidth", mem_s, memory_rate, TheoreticalSpec(device_id=device.device_id)
            )
        )
    if memory_rate is None:
        return not_measured_theoretical("no published theoretical bandwidth or compute peak")
    if basis.complete_bound == "memory bandwidth":
        return available_theoretical(
            "memory bandwidth",
            Decimal(work.moved_bytes) / Decimal(memory_rate.rate_per_second),
            memory_rate,
            TheoreticalSpec(device_id=device.device_id),
        )
    reason = (
        f"no published {work.operand_format} theoretical compute peak; point is compute-bound"
        if basis.complete_bound == "compute"
        else f"no published {work.operand_format} theoretical compute peak and no complete "
        "measured reference establishing an off-chip memory-bound bottleneck"
    )
    return not_measured_theoretical(reason)


def not_measured_reference(reason: str, *, cache_bytes: int | None = None) -> JsonObject:
    return {
        "status": "not_measured",
        "bound_by": None,
        "reference_seconds": None,
        "probe": None,
        "cache_bytes": cache_bytes,
        "reason": reason,
    }


def _measured_forward_summary(
    work: TaskWork,
    limits: Mapping[str, DeviceLimits] | None,
    target_device: Literal["CPU", "GPU"],
) -> JsonObject:
    selected = None if limits is None else limits.get(target_device)
    if selected is None:
        return not_measured_reference("no verified probe selection for this device")
    evaluated = task_limit(work, selected)
    status = str(evaluated["status"])
    if status == "not_measured":
        comp = require_object(evaluated["compute"], "compute")
        mem = require_object(evaluated["memory"], "memory")
        return not_measured_reference(
            f"{comp['reason']}; {mem['reason']}", cache_bytes=selected.cache_bytes
        )
    bound_by = str(evaluated["bound_by"])
    source_term = require_object(
        evaluated["compute"] if bound_by == "compute" else evaluated["memory"], "bounding term"
    )
    return {
        "status": status,
        "bound_by": bound_by,
        "reference_seconds": format_bounded_decimal(Decimal(str(evaluated["seconds"]))),
        "probe": str(source_term["probe"]),
        "cache_bytes": selected.cache_bytes,
        "reason": None,
    }


def _optional_decimal(raw: object) -> Decimal | None:
    return Decimal(str(raw)) if raw is not None else None


def assemble_ceiling_payload(
    theoretical: JsonObject,
    measured: JsonObject,
    options: CeilingPayloadOptions,
) -> JsonObject:
    """Attach unclipped utilizations, reached TFLOPS, FP16 context, and mismatch audits."""
    observed_ns = options.observed_ns
    theo_s = _optional_decimal(theoretical["reference_seconds"])
    meas_s = _optional_decimal(measured["reference_seconds"])
    theo_util = utilization_share(theo_s, observed_ns) if theo_s and observed_ns else None
    meas_util = utilization_share(meas_s, observed_ns) if meas_s and observed_ns else None
    reached = (
        achieved_tflops(options.matrix_operations, observed_ns)
        if options.matrix_operations is not None and observed_ns is not None
        else None
    )
    same = theoretical["bound_by"] == measured["bound_by"] and bool(theoretical["bound_by"])
    return {
        "work_basis": options.work_basis,
        "device_id": options.device_id,
        "matrix_operations": options.matrix_operations,
        "achieved_matrix_tflops": reached,
        "theoretical": {**theoretical, "utilization_share": theo_util},
        "measured_reference": {**measured, "utilization_share": meas_util},
        "fp16_context": options.fp16_context,
        "audit": {
            "measured_reference_exceeds_theoretical": bool(
                same and theo_s and meas_s and meas_s < theo_s
            ),
            "engine_exceeds_theoretical": bool(
                theo_s and observed_ns and exceeds_reference_time(theo_s, observed_ns)
            ),
            "engine_exceeds_measured_reference": bool(
                meas_s and observed_ns and exceeds_reference_time(meas_s, observed_ns)
            ),
        },
    }


def measured_basis(
    measured: JsonObject,
    limits: Mapping[str, DeviceLimits] | None,
    target_device: Literal["CPU", "GPU"],
) -> MeasuredBasis:
    """Build MeasuredBasis from a measured reference summary and optional verified probe limits."""
    complete_bound = (
        measured["bound_by"]
        if measured["status"] == "measured" and isinstance(measured["bound_by"], str)
        else None
    )
    selected = None if limits is None else limits.get(target_device)
    return MeasuredBasis(
        complete_bound=complete_bound,
        cache_bound=measured.get("bound_by") == "cache bandwidth",
        cache_bytes=None if selected is None else selected.cache_bytes,
    )


def evaluate_forward_ceiling(
    work: TaskWork,
    target_device: Literal["CPU", "GPU"],
    *,
    limits: Mapping[str, DeviceLimits] | None = None,
    device: TheoreticalDevice | None = None,
    observed_ns: Decimal | None = None,
) -> JsonObject:
    """Evaluate theoretical and measured references plus mismatch audit flags for forward."""
    if target_device not in DEVICES:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"unknown device {target_device}")
    measured = _measured_forward_summary(work, limits, target_device)
    basis = measured_basis(measured, limits, target_device)
    theoretical = theoretical_forward_summary(work, device, target_device, basis)
    return assemble_ceiling_payload(
        theoretical,
        measured,
        CeilingPayloadOptions(
            observed_ns=observed_ns,
            fp16_context=fp16_context_payload(device, target_device, work.operand_format),
            matrix_operations=work.operations,
            work_basis=WORK_BASIS_LOWER_BOUND,
            device_id=device.device_id if device is not None else None,
        ),
    )


def ceiling_disclosure_summary(
    ceiling: JsonObject, target_device: Literal["CPU", "GPU"]
) -> JsonObject:
    """Compact publication-assessment hardware_limits disclosure derived from ceiling evaluation."""
    theo = require_object(ceiling["theoretical"], "theoretical")
    meas = require_object(ceiling["measured_reference"], "measured_reference")
    theo_ok, meas_ok = theo["status"] == "available", meas["status"] in {"measured", "partial"}
    if not theo_ok and not meas_ok:
        return {"status": "not_measured", "reason": "same_session_roof_observer_not_retained"}
    theo_keys = ("status", "bound_by", "reference_seconds", "source_kind", "reason")
    meas_keys = ("status", "bound_by", "reference_seconds", "probe", "reason")
    return {
        "status": "measured" if meas["status"] == "measured" else "partial",
        "device": target_device,
        "work_basis": ceiling["work_basis"],
        "theoretical": {key: theo[key] for key in theo_keys},
        "measured_reference": {key: meas[key] for key in meas_keys},
        "audit": ceiling["audit"],
    }


__all__ = [
    "CACHE_CEILING_REASON",
    "DEVICE_SCHEMA",
    "WORK_BASIS_LOWER_BOUND",
    "WORK_BASIS_TRAINING_MODEL",
    "CeilingPayloadOptions",
    "MeasuredBasis",
    "PublishedRate",
    "SourceCitation",
    "TheoreticalDevice",
    "TheoreticalSpec",
    "assemble_ceiling_payload",
    "available_theoretical",
    "ceiling_disclosure_summary",
    "evaluate_forward_ceiling",
    "format_bounded_decimal",
    "fp16_context_payload",
    "load_theoretical_device",
    "measured_basis",
    "not_measured_reference",
    "not_measured_theoretical",
    "theoretical_bandwidth_for_device",
    "theoretical_compute_for_device",
    "theoretical_forward_summary",
    "utilization_share",
]
