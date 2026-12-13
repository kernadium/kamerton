"""The `report --json` measurement report, read for its verdicts first.

Every verdict here is the harness's own field. This client never recomputes a statistic,
a qualification or a precision decision; it only reads and later formats them.
"""

from __future__ import annotations

from dataclasses import dataclass

from .fields import Fields

QUALIFICATIONS = frozenset({"qualified", "unqualified"})
REPEATABILITY_STATUSES = frozenset({"matched", "mismatched", "not_assessed"})
REASON_SEPARATOR = "; "


@dataclass(frozen=True)
class ExecutionIdentity:
    engine_id: str
    backend_id: str
    provider_id: str
    configuration_id: str
    device_id: str
    compute_dtype: str
    storage_dtype: str
    accumulation_dtype: str
    master_dtype: str


@dataclass(frozen=True)
class PrecisionVerdict:
    satisfied: bool
    median_ns: str
    minimum_ns: str
    maximum_ns: str
    range_over_median: str | None
    maximum_ratio: str


@dataclass(frozen=True)
class RepeatabilityVerdict:
    status: str
    fix_required: bool
    reason: str


@dataclass(frozen=True)
class CellResult:
    cell_id: str
    job_id: str
    qualification: str
    reasons: tuple[str, ...]
    numerics_label: str | None
    repeatability: RepeatabilityVerdict | None
    precision: PrecisionVerdict | None
    warmup_samples: int | None
    warmup_stable: bool | None
    pair_estimates_ns: tuple[str, ...]
    timing_scope: str
    speed_scope: str | None
    baseline_usage: str | None


@dataclass(frozen=True)
class MeasurementReport:
    qualification: str
    measurement_claim: str
    publication_eligible: bool
    execution: ExecutionIdentity
    cells: tuple[CellResult, ...]


@dataclass(frozen=True)
class UnrenderedReport:
    """A report kind this screen does not render yet; the CLI shows it in full."""

    identity: str


def read_report(data: Fields) -> MeasurementReport | UnrenderedReport:
    if not data.has("kind"):
        return UnrenderedReport(data.text("schema"))
    data.constant("kind", "measurement_report")
    return MeasurementReport(
        qualification=data.choice("qualification", QUALIFICATIONS),
        measurement_claim=data.text("measurement_claim"),
        publication_eligible=data.flag("publication_eligible"),
        execution=_read_execution(data.child("requested_execution")),
        cells=tuple(_read_cell(cell) for cell in data.children("cell_reports")),
    )


def _read_execution(execution: Fields) -> ExecutionIdentity:
    return ExecutionIdentity(
        engine_id=execution.text("engine_id"),
        backend_id=execution.text("backend_id"),
        provider_id=execution.text("provider_id"),
        configuration_id=execution.text("configuration_id"),
        device_id=execution.text("device_id"),
        compute_dtype=execution.text("compute_dtype"),
        storage_dtype=execution.text("storage_dtype"),
        accumulation_dtype=execution.text("accumulation_dtype"),
        master_dtype=execution.text("master_dtype"),
    )


def _cell_estimates(cell: Fields) -> tuple[str, ...]:
    comparisons = tuple(
        comparison.decimal_text("signed_step_estimate_ns")
        for comparison in (cell.children("comparisons") if cell.has("comparisons") else ())
    )
    if comparisons:
        return comparisons
    for field in ("interval_estimates_ns_per_step", "interval_estimates_ns_per_forward"):
        if cell.has(field):
            return cell.decimal_texts(field)
    return ()


def _read_cell(cell: Fields) -> CellResult:
    reason = cell.optional_text("reason")
    warmup = cell.optional_child("warmup")
    return CellResult(
        cell_id=cell.text("cell_id"),
        job_id=cell.text("job_id"),
        qualification=cell.choice("qualification", QUALIFICATIONS),
        reasons=tuple(reason.split(REASON_SEPARATOR)) if reason else (),
        numerics_label=cell.optional_text("training_numerics_label")
        or cell.optional_text("inference_numerics_label"),
        repeatability=_read_repeatability(cell.optional_child("repeatability")),
        precision=_read_precision(cell.optional_child("precision")),
        warmup_samples=warmup.integer("sample_count") if warmup else None,
        warmup_stable=warmup.flag("stability_observed") if warmup else None,
        pair_estimates_ns=_cell_estimates(cell),
        timing_scope=cell.text("timing_scope"),
        speed_scope=cell.optional_text("training_speed_scope")
        or cell.optional_text("inference_speed_scope"),
        baseline_usage=cell.optional_text("baseline_usage"),
    )


def _read_repeatability(repeatability: Fields | None) -> RepeatabilityVerdict | None:
    if repeatability is None:
        return None
    return RepeatabilityVerdict(
        status=repeatability.choice("status", REPEATABILITY_STATUSES),
        fix_required=repeatability.flag("fix_required"),
        reason=repeatability.text("reason"),
    )


def _read_precision(precision: Fields | None) -> PrecisionVerdict | None:
    if precision is None:
        return None
    return PrecisionVerdict(
        satisfied=precision.flag("satisfies_precision_rule"),
        median_ns=precision.decimal_text("median"),
        minimum_ns=precision.decimal_text("minimum"),
        maximum_ns=precision.decimal_text("maximum"),
        range_over_median=(
            precision.decimal_text("range_over_median")
            if precision.optional_text("range_over_median") is not None
            else None
        ),
        maximum_ratio=precision.child("rule").decimal_text("maximum_ratio"),
    )
