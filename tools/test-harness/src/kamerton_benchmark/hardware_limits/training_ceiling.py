"""Phase-specific training-step reference model (graph forward+backward + serial AdamW32)."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal, localcontext
from typing import Final, Literal

from ..jsonio import BenchmarkError, JsonObject, require_object
from .task_limits import (
    COMPUTE_PLUS_OPTIMIZER_BOUND,
    DEVICES,
    DeviceLimits,
    TrainingTaskWork,
    training_task_limit,
)
from .theoretical_limits import (
    CACHE_CEILING_REASON,
    WORK_BASIS_TRAINING_MODEL,
    CeilingPayloadOptions,
    MeasuredBasis,
    PublishedRate,
    TheoreticalDevice,
    TheoreticalSpec,
    assemble_ceiling_payload,
    available_theoretical,
    format_bounded_decimal,
    fp16_context_payload,
    measured_basis,
    not_measured_reference,
    not_measured_theoretical,
    theoretical_bandwidth_for_device,
    theoretical_compute_for_device,
)

_WIDE_DECIMAL_PREC: Final = 80
_MAX_FORMULA_LENGTH: Final = 240


def combined_training_formula(
    compute_rate: PublishedRate, memory_rate: PublishedRate
) -> str | None:
    if compute_rate.kind != "derived" and memory_rate.kind != "derived":
        return None
    parts = [item for item in (compute_rate.formula, memory_rate.formula) if isinstance(item, str)]
    joined = "; ".join(parts)
    return joined[:_MAX_FORMULA_LENGTH]


def both_rates_training_summary(
    work: TrainingTaskWork,
    device_id: str,
    compute_rate: PublishedRate,
    memory_rate: PublishedRate,
) -> JsonObject:
    opt_bytes = work.optimizer_moved_bytes
    if opt_bytes is None:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT", "optimizer variant not modeled for training-step reference"
        )
    with localcontext() as ctx:
        ctx.prec = _WIDE_DECIMAL_PREC
        graph_comp_s = Decimal(work.graph_operations) / Decimal(compute_rate.rate_per_second)
        graph_mem_s = Decimal(work.graph_moved_bytes) / Decimal(memory_rate.rate_per_second)
        opt_mem_s = Decimal(opt_bytes) / Decimal(memory_rate.rate_per_second)
        if graph_comp_s >= graph_mem_s:
            formula = combined_training_formula(compute_rate, memory_rate)
            kind: Literal["published", "derived"] = (
                "derived" if formula is not None else "published"
            )
            return available_theoretical(
                COMPUTE_PLUS_OPTIMIZER_BOUND,
                graph_comp_s + opt_mem_s,
                compute_rate,
                TheoreticalSpec(
                    device_id=device_id,
                    operand_format=work.operand_format,
                    source_kind=kind,
                    formula=formula,
                    extra_citations=memory_rate.citations,
                ),
            )
        return available_theoretical(
            "memory bandwidth",
            graph_mem_s + opt_mem_s,
            memory_rate,
            TheoreticalSpec(device_id=device_id),
        )


def _one_rate_training_summary(
    work: TrainingTaskWork,
    opt_bytes: int,
    device_id: str,
    memory_rate: PublishedRate | None,
    basis: MeasuredBasis,
) -> JsonObject:
    if memory_rate is None:
        return not_measured_theoretical("no published theoretical bandwidth for training step")
    if basis.complete_bound == "memory bandwidth":
        with localcontext() as ctx:
            ctx.prec = _WIDE_DECIMAL_PREC
            total_bytes = work.graph_moved_bytes + opt_bytes
            total_s = Decimal(total_bytes) / Decimal(memory_rate.rate_per_second)
        return available_theoretical(
            "memory bandwidth", total_s, memory_rate, TheoreticalSpec(device_id=device_id)
        )
    reason = (
        f"no published {work.operand_format} theoretical compute peak; "
        "training step is compute-bound"
        if basis.complete_bound in {COMPUTE_PLUS_OPTIMIZER_BOUND, "compute"}
        else f"no published {work.operand_format} theoretical compute peak and no complete "
        "measured reference establishing an off-chip memory-bound training step"
    )
    return not_measured_theoretical(reason)


def theoretical_training_summary(
    work: TrainingTaskWork,
    device: TheoreticalDevice | None,
    target_device: Literal["CPU", "GPU"],
    basis: MeasuredBasis,
) -> JsonObject:
    opt_bytes = work.optimizer_moved_bytes
    if opt_bytes is None:
        return not_measured_theoretical("optimizer variant not modeled for training-step reference")
    if device is None:
        return not_measured_theoretical("no hardware specification loaded")
    fits_in_cache = basis.cache_bound or (
        basis.cache_bytes is not None
        and (work.graph_moved_bytes <= basis.cache_bytes or opt_bytes <= basis.cache_bytes)
    )
    if fits_in_cache:
        return not_measured_theoretical(CACHE_CEILING_REASON)
    compute_rate = theoretical_compute_for_device(device, target_device, work.operand_format)
    memory_rate = theoretical_bandwidth_for_device(device, target_device)
    if compute_rate is not None and memory_rate is not None:
        return both_rates_training_summary(work, device.device_id, compute_rate, memory_rate)
    return _one_rate_training_summary(work, opt_bytes, device.device_id, memory_rate, basis)


def _measured_training_summary(
    work: TrainingTaskWork,
    limits: Mapping[str, DeviceLimits] | None,
    target_device: Literal["CPU", "GPU"],
) -> JsonObject:
    selected = None if limits is None else limits.get(target_device)
    if selected is None:
        return not_measured_reference("no verified probe selection for this device")
    evaluated = training_task_limit(work, selected)
    status = str(evaluated["status"])
    if status == "not_measured":
        comp = require_object(evaluated["compute"], "compute")
        gmem = require_object(evaluated["graph_memory"], "graph memory")
        return not_measured_reference(
            f"{comp['reason']}; {gmem['reason']}", cache_bytes=selected.cache_bytes
        )
    return {
        "status": status,
        "bound_by": str(evaluated["bound_by"]),
        "reference_seconds": format_bounded_decimal(Decimal(str(evaluated["seconds"]))),
        "probe": str(evaluated["probe"]),
        "cache_bytes": selected.cache_bytes,
        "reason": None,
    }


def evaluate_training_ceiling(
    work: TrainingTaskWork,
    target_device: Literal["CPU", "GPU"],
    *,
    limits: Mapping[str, DeviceLimits] | None = None,
    device: TheoreticalDevice | None = None,
    observed_ns: Decimal | None = None,
) -> JsonObject:
    """Evaluate theoretical model and measured reference plus mismatch audit flags for training."""
    if target_device not in DEVICES:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"unknown device {target_device}")
    if not work.optimizer_modeled:
        reason = "optimizer variant not modeled for training-step reference"
        return assemble_ceiling_payload(
            not_measured_theoretical(reason),
            not_measured_reference(reason),
            CeilingPayloadOptions(
                observed_ns=observed_ns,
                fp16_context=None,
                matrix_operations=work.graph_operations,
                work_basis=WORK_BASIS_TRAINING_MODEL,
                device_id=device.device_id if device is not None else None,
            ),
        )
    measured = _measured_training_summary(work, limits, target_device)
    basis = measured_basis(measured, limits, target_device)
    theoretical = theoretical_training_summary(work, device, target_device, basis)
    return assemble_ceiling_payload(
        theoretical,
        measured,
        CeilingPayloadOptions(
            observed_ns=observed_ns,
            fp16_context=fp16_context_payload(device, target_device, work.operand_format),
            matrix_operations=work.graph_operations,
            work_basis=WORK_BASIS_TRAINING_MODEL,
            device_id=device.device_id if device is not None else None,
        ),
    )


__all__ = [
    "both_rates_training_summary",
    "combined_training_formula",
    "evaluate_training_ceiling",
    "theoretical_training_summary",
]
