"""Result rows with the harness's verdicts first and numbers last.

Only formatting happens here: the qualification, repeatability, precision decision and
reasons are the harness's own fields, and numbers are rescaled for reading, never recomputed.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..machine_interface.results import CellResult, MeasurementReport, PrecisionVerdict
from .charts import BarChart, pair_estimate_chart
from .numbers import format_nanoseconds, significant

NOT_REPORTED = "not reported"
# Short table wording for the harness's numerics labels (schema enums); the detail view shows
# each label exactly as given, and an unknown label is shown as given.
NUMERICS_SHORT = {
    "training numerics not verified": "not verified",
    "training numerics not verified (forward/backward verified)": "forward/backward only",
    "training numerics verified for claimed scenario": "verified, claimed scenario",
    "inference numerics not verified for this diagnostic shape": "not verified, this shape",
}


@dataclass(frozen=True)
class ResultRow:
    cell_id: str
    job_id: str
    qualification: str
    repeatability: str
    precision: str
    numerics: str
    numerics_label: str
    median_step: str
    reasons: tuple[str, ...]
    reason_codes: tuple[str, ...]
    scope: str
    chart: BarChart | None


@dataclass(frozen=True)
class ReportSummary:
    headline: str
    route: str
    rows: tuple[ResultRow, ...]


def summarize_report(report: MeasurementReport) -> ReportSummary:
    execution = report.execution
    publication = "publishable" if report.publication_eligible else "not publishable"
    return ReportSummary(
        headline=(
            f"{report.qualification} · measurement claim: {report.measurement_claim} · "
            f"{publication}"
        ),
        route=(
            f"{execution.engine_id} · {execution.backend_id} · {execution.provider_id} · "
            f"{execution.device_id} · compute {execution.compute_dtype}, storage "
            f"{execution.storage_dtype}, accumulation {execution.accumulation_dtype}, master "
            f"{execution.master_dtype}"
        ),
        rows=tuple(result_row(cell) for cell in report.cells),
    )


def result_row(cell: CellResult) -> ResultRow:
    return ResultRow(
        cell_id=cell.cell_id,
        job_id=cell.job_id,
        qualification=cell.qualification,
        repeatability=repeatability_text(cell),
        precision=precision_text(cell.precision),
        numerics=NUMERICS_SHORT.get(cell.numerics_label or "", cell.numerics_label or NOT_REPORTED),
        numerics_label=cell.numerics_label or NOT_REPORTED,
        median_step=format_nanoseconds(cell.precision.median_ns) if cell.precision else "—",
        reasons=tuple(code.replace("_", " ") for code in cell.reasons),
        reason_codes=cell.reasons,
        scope=(cell.speed_scope or cell.timing_scope).replace("_", " "),
        chart=pair_estimate_chart(cell),
    )


def repeatability_text(cell: CellResult) -> str:
    verdict = cell.repeatability
    if verdict is None:
        return NOT_REPORTED
    text = verdict.status.replace("_", " ")
    return f"{text}, fix required" if verdict.fix_required else text


def precision_text(precision: PrecisionVerdict | None) -> str:
    if precision is None:
        return "not evaluated"
    decision = "met" if precision.satisfied else "not met"
    if precision.range_over_median is None:
        return f"{decision} (range/median not reported)"
    ratio = significant(precision.range_over_median)
    return f"{decision} · {ratio} vs {precision.maximum_ratio}"
