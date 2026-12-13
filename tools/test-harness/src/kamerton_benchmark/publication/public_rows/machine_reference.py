"""Closed machine_reference schema and fail-closed validation for public benchmark result rows."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Final, Literal, NoReturn, cast

from ...hardware_limits.ceiling_math import (
    achieved_tflops,
    exceeds_reference_time,
    utilization_share,
)
from ...hardware_limits.hardware_device_specs import (
    TheoreticalDevice,
    fp16_context_payload,
)
from ...hardware_limits.task_limits import (
    COMPUTE_PLUS_OPTIMIZER_BOUND,
    TaskWork,
    TrainingTaskWork,
)
from ...hardware_limits.theoretical_limits import (
    WORK_BASIS_LOWER_BOUND,
    WORK_BASIS_TRAINING_MODEL,
    MeasuredBasis,
    theoretical_forward_summary,
)
from ...hardware_limits.training_ceiling import theoretical_training_summary
from ...hardware_limits.work_model.model_types import FloatFormat
from ...jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
)
from .machine_reference_binding import (
    UNSET_CACHE,
    MachineReferenceBinding,
    resolve_basis_cache_bytes,
    resolve_bound_device,
)
from .output_check import parse_bounded_decimal
from .routes import PublicResultRoute
from .work import registered_point_work

MACHINE_REFERENCE_FIELDS: Final = frozenset(
    {
        "work_basis",
        "device_id",
        "matrix_operations",
        "achieved_matrix_tflops",
        "theoretical",
        "measured_reference",
        "fp16_context",
        "audit",
    }
)
THEORETICAL_FIELDS: Final = frozenset(
    {
        "status",
        "device_id",
        "operand_format",
        "bound_by",
        "reference_seconds",
        "utilization_share",
        "source_kind",
        "formula",
        "source_title",
        "source_url",
        "source_retrieved",
        "sources",
        "reason",
    }
)
THEORETICAL_SOURCE_FIELDS: Final = frozenset({"title", "url", "date", "is_archive_capture"})
MEASURED_REFERENCE_FIELDS: Final = frozenset(
    {
        "status",
        "bound_by",
        "reference_seconds",
        "utilization_share",
        "probe",
        "cache_bytes",
        "reason",
    }
)
FP16_CONTEXT_FIELDS: Final = frozenset(
    {
        "peak_tflops",
        "source_title",
        "source_url",
        "source_retrieved",
        "source_is_archive_capture",
        "note",
    }
)
AUDIT_FIELDS: Final = frozenset(
    {
        "measured_reference_exceeds_theoretical",
        "engine_exceeds_theoretical",
        "engine_exceeds_measured_reference",
    }
)
_THEORETICAL_BOUNDS: Final = frozenset(
    {"compute", "memory bandwidth", COMPUTE_PLUS_OPTIMIZER_BOUND}
)
_MEASURED_BOUNDS: Final = frozenset(
    {"compute", "memory bandwidth", "cache bandwidth", COMPUTE_PLUS_OPTIMIZER_BOUND}
)
_ISO_DATE: Final = re.compile(r"\d{4}-\d{2}-\d{2}\Z", re.ASCII)
_HTTPS_URL: Final = re.compile(r"https://\S+\Z", re.ASCII)
_MAX_TEXT_LENGTH: Final = 256


def _fail(message: str) -> NoReturn:
    raise BenchmarkError("BENCH_PUBLIC_RESULT", message)


def _require_bounded_text(value: JsonValue, label: str) -> str:
    text = require_string(value, label)
    if len(text) > _MAX_TEXT_LENGTH:
        _fail(f"{label} exceeds maximum length")
    return text


def _require_https_and_date(url_val: JsonValue, date_val: JsonValue, prefix: str) -> None:
    if _HTTPS_URL.fullmatch(_require_bounded_text(url_val, f"{prefix} url")) is None:
        _fail(f"{prefix} url must be https")
    if _ISO_DATE.fullmatch(_require_bounded_text(date_val, f"{prefix} date")) is None:
        _fail(f"{prefix} date must be ISO date")


def _validate_source_entry(raw_entry: JsonValue) -> None:
    entry = require_object(raw_entry, "theoretical source entry")
    require_exact_fields(entry, THEORETICAL_SOURCE_FIELDS, "theoretical source entry")
    _require_bounded_text(entry["title"], "theoretical source title")
    _require_https_and_date(entry["url"], entry["date"], "theoretical source")
    if type(entry["is_archive_capture"]) is not bool:
        _fail("theoretical source is_archive_capture must be boolean")


def _validate_theoretical_source(theoretical: JsonObject) -> None:
    source_kind = theoretical["source_kind"]
    if source_kind not in {"published", "derived"}:
        _fail("invalid theoretical source_kind")
    if source_kind == "derived":
        _require_bounded_text(theoretical["formula"], "theoretical formula")
    elif theoretical["formula"] is not None:
        _fail("published theoretical must omit formula")
    _require_bounded_text(theoretical["source_title"], "theoretical source_title")
    _require_https_and_date(
        theoretical["source_url"], theoretical["source_retrieved"], "theoretical"
    )
    sources = require_array(theoretical["sources"], "theoretical sources")
    if not sources:
        _fail("available theoretical requires sources")
    for entry in sources:
        _validate_source_entry(entry)


def _expected_theoretical(
    work: TaskWork | TrainingTaskWork,
    device: TheoreticalDevice,
    target_device: Literal["CPU", "GPU"],
    bound_by: str,
    basis: MeasuredBasis,
) -> JsonObject:
    expected = (
        theoretical_forward_summary(work, device, target_device, basis)
        if isinstance(work, TaskWork)
        else theoretical_training_summary(work, device, target_device, basis)
    )
    if expected["status"] != "available":
        _fail(
            "available theoretical is unsupported for device and measured reference: "
            f"{expected['reason']}"
        )
    if expected["bound_by"] != bound_by:
        kind = "forward" if isinstance(work, TaskWork) else "training"
        _fail(f"{kind} theoretical bound_by contradicts the limiting bottleneck")
    return expected


@dataclass(frozen=True, slots=True)
class _TheoreticalContext:
    work: TaskWork | TrainingTaskWork
    route: PublicResultRoute
    observed_ns: Decimal | None
    basis: MeasuredBasis


def _verify_theoretical_against_device(
    theoretical: JsonObject, context: _TheoreticalContext, device: TheoreticalDevice
) -> None:
    if isinstance(context.work, TrainingTaskWork) and not context.work.optimizer_modeled:
        _fail("unmodeled training point cannot carry available theoretical")
    if theoretical["device_id"] != device.device_id:
        _fail("theoretical device_id differs from the bound device")
    target_device = cast(Literal["CPU", "GPU"], context.route.target.upper())
    bound_by = str(theoretical["bound_by"])
    expected_format = context.route.number_type if bound_by != "memory bandwidth" else None
    if theoretical["operand_format"] != expected_format:
        _fail("theoretical operand_format differs from route number_type")
    expected = _expected_theoretical(context.work, device, target_device, bound_by, context.basis)
    for key, value in expected.items():
        if theoretical[key] != value:
            _fail(f"theoretical {key} contradicts hardware device specification and profile work")


def _validate_theoretical(
    theoretical: JsonObject, context: _TheoreticalContext, device: TheoreticalDevice
) -> tuple[str | None, Decimal | None]:
    require_exact_fields(theoretical, THEORETICAL_FIELDS, "machine reference theoretical")
    status = theoretical["status"]
    if status == "not_measured":
        _require_bounded_text(theoretical["reason"], "theoretical reason")
        for key in THEORETICAL_FIELDS - {"status", "reason"}:
            if theoretical[key] is not None:
                _fail(f"not_measured theoretical cannot populate {key}")
        target = cast(Literal["CPU", "GPU"], context.route.target.upper())
        expected = (
            theoretical_forward_summary(context.work, device, target, context.basis)
            if isinstance(context.work, TaskWork)
            else theoretical_training_summary(context.work, device, target, context.basis)
        )
        if expected["status"] == "available":
            _fail("not_measured theoretical suppresses an available device reference")
        return None, None
    if status != "available" or theoretical["bound_by"] not in _THEORETICAL_BOUNDS:
        _fail("invalid available theoretical status or bound")
    if theoretical["reason"] is not None:
        _fail("available theoretical must omit reason")
    seconds = parse_bounded_decimal(
        theoretical["reference_seconds"], "theoretical reference_seconds", strictly_positive=True
    )
    _validate_theoretical_source(theoretical)
    _verify_theoretical_against_device(theoretical, context, device)
    _validate_optional_utilization(
        theoretical["utilization_share"],
        "theoretical utilization_share",
        seconds,
        context.observed_ns,
    )
    return str(theoretical["bound_by"]), seconds


def _validate_optional_utilization(
    raw: object, label: str, reference_seconds: Decimal, observed_ns: Decimal | None
) -> None:
    if observed_ns is None:
        if raw is not None:
            _fail(f"{label} is forbidden without measured speed")
        return
    if raw is None:
        _fail(f"{label} is required on preview rows")
    parse_bounded_decimal(cast("str", raw), label, strictly_positive=True)
    if raw != utilization_share(reference_seconds, observed_ns):
        _fail(f"{label} contradicts reference_seconds and observed median")


def _validate_measured_cache_bytes(raw: JsonValue, *, require_present: bool) -> int | None:
    if raw is None:
        if require_present:
            _fail("complete measured_reference requires cache_bytes")
        return None
    if type(raw) is not int or raw < 1:
        _fail("measured_reference cache_bytes must be a positive integer")
    return raw


def _validate_forward_measured_bound(
    bound_by: str, cache_bytes: int | None, work: TaskWork
) -> None:
    if bound_by == COMPUTE_PLUS_OPTIMIZER_BOUND:
        _fail("forward measured_reference cannot use training bound")
    if bound_by == "cache bandwidth" and (cache_bytes is None or work.moved_bytes > cache_bytes):
        _fail("cache bandwidth measured_reference contradicts cache_bytes and forward work")
    if bound_by == "memory bandwidth" and (cache_bytes is None or work.moved_bytes <= cache_bytes):
        _fail("memory bandwidth measured_reference contradicts cache_bytes and forward work")


def _validate_training_measured_bound(
    status: str, bound_by: str, cache_bytes: int | None, work: TrainingTaskWork
) -> None:
    opt_bytes = work.optimizer_moved_bytes
    if opt_bytes is None:
        return
    graph_in = cache_bytes is not None and work.graph_moved_bytes <= cache_bytes
    opt_in = cache_bytes is not None and opt_bytes <= cache_bytes
    if bound_by == "cache bandwidth":
        fits = graph_in and opt_in if status == "measured" else graph_in or opt_in
        if cache_bytes is None or not fits:
            _fail("cache bandwidth measured_reference contradicts cache_bytes and training work")
    elif bound_by == "memory bandwidth":
        if cache_bytes is None or (graph_in and opt_in):
            _fail("memory bandwidth measured_reference contradicts cache_bytes and training work")
    elif bound_by == COMPUTE_PLUS_OPTIMIZER_BOUND and cache_bytes is None:
        _fail("compute + optimizer bandwidth measured_reference requires cache_bytes")


def _validate_measured_reference(
    measured: JsonObject,
    *,
    work: TaskWork | TrainingTaskWork,
    observed_ns: Decimal | None,
) -> tuple[str, str | None, Decimal | None, int | None]:
    require_exact_fields(measured, MEASURED_REFERENCE_FIELDS, "machine reference measured")
    status = measured["status"]
    if status == "not_measured":
        _require_bounded_text(measured["reason"], "measured reference reason")
        for field in ("bound_by", "reference_seconds", "utilization_share", "probe"):
            if measured[field] is not None:
                _fail(f"not_measured measured_reference cannot populate {field}")
        cache_bytes = _validate_measured_cache_bytes(measured["cache_bytes"], require_present=False)
        return "not_measured", None, None, cache_bytes
    if status not in {"measured", "partial"}:
        _fail("unknown measured_reference status")
    bound_by = measured["bound_by"]
    if not isinstance(bound_by, str) or bound_by not in _MEASURED_BOUNDS:
        _fail("invalid measured_reference bound_by")
    if measured["reason"] is not None:
        _fail("measured reference must omit reason")
    seconds = parse_bounded_decimal(
        measured["reference_seconds"], "measured reference_seconds", strictly_positive=True
    )
    _require_bounded_text(measured["probe"], "measured reference probe")
    cache_bytes = _validate_measured_cache_bytes(
        measured["cache_bytes"], require_present=status == "measured"
    )
    if isinstance(work, TaskWork):
        _validate_forward_measured_bound(bound_by, cache_bytes, work)
    else:
        _validate_training_measured_bound(str(status), bound_by, cache_bytes, work)
    _validate_optional_utilization(
        measured["utilization_share"], "measured_reference utilization_share", seconds, observed_ns
    )
    return str(status), bound_by, seconds, cache_bytes


def _validate_fp16_context(
    raw_fp16: JsonValue,
    route: PublicResultRoute,
    device: TheoreticalDevice,
    *,
    unmodeled_training: bool,
) -> None:
    if unmodeled_training:
        if raw_fp16 is not None:
            _fail("unmodeled training point cannot carry fp16_context")
        return
    if raw_fp16 is not None:
        context = require_object(raw_fp16, "fp16_context")
        require_exact_fields(context, FP16_CONTEXT_FIELDS, "machine reference fp16_context")
        if route.target.upper() != "GPU" or route.number_type != "bf16":
            _fail("fp16_context applies only to GPU BF16 routes")
        parse_bounded_decimal(
            context["peak_tflops"], "fp16_context peak_tflops", strictly_positive=True
        )
        _require_bounded_text(context["source_title"], "fp16_context source_title")
        _require_https_and_date(
            context["source_url"], context["source_retrieved"], "fp16_context source"
        )
        if type(context["source_is_archive_capture"]) is not bool:
            _fail("fp16_context source_is_archive_capture must be boolean")
        _require_bounded_text(context["note"], "fp16_context note")
    target = cast(Literal["CPU", "GPU"], route.target.upper())
    expected = fp16_context_payload(device, target, cast(FloatFormat, route.number_type))
    if raw_fp16 != expected:
        _fail("fp16_context contradicts hardware device specification")


def _validate_audit(
    audit: JsonObject,
    *,
    theo: tuple[str | None, Decimal | None],
    meas: tuple[str | None, Decimal | None],
    observed_ns: Decimal | None,
) -> None:
    require_exact_fields(audit, AUDIT_FIELDS, "machine reference audit")
    for field in AUDIT_FIELDS:
        if type(audit[field]) is not bool:
            _fail(f"audit.{field} must be boolean")
    theo_bound, theo_s = theo
    meas_bound, meas_s = meas
    expected = {
        "measured_reference_exceeds_theoretical": bool(
            theo_bound and theo_bound == meas_bound and theo_s and meas_s and meas_s < theo_s
        ),
        "engine_exceeds_theoretical": bool(
            theo_s and observed_ns and exceeds_reference_time(theo_s, observed_ns)
        ),
        "engine_exceeds_measured_reference": bool(
            meas_s and observed_ns and exceeds_reference_time(meas_s, observed_ns)
        ),
    }
    for field, value in expected.items():
        if audit[field] != value:
            _fail(f"{field} contradicts underlying times")


def _validate_matrix_rate(
    reference: JsonObject, *, expected_ops: int | None, observed_ns: Decimal | None
) -> None:
    matrix_ops, raw_tflops = reference["matrix_operations"], reference["achieved_matrix_tflops"]
    if expected_ops is None:
        if matrix_ops is not None or raw_tflops is not None:
            _fail("unmodeled point cannot carry matrix_operations or achieved_matrix_tflops")
        return
    if type(matrix_ops) is not int or matrix_ops != expected_ops:
        _fail("matrix_operations contradicts registered profile work count")
    if observed_ns is None:
        if raw_tflops is not None:
            _fail("achieved_matrix_tflops is forbidden without measured speed")
        return
    if raw_tflops is None:
        _fail("achieved_matrix_tflops is required on preview rows")
    parse_bounded_decimal(cast("str", raw_tflops), "achieved_matrix_tflops", strictly_positive=True)
    if raw_tflops != achieved_tflops(matrix_ops, observed_ns):
        _fail("achieved_matrix_tflops contradicts matrix_operations and observed median")


def validate_machine_reference(
    reference: JsonObject,
    *,
    row: JsonObject,
    route: PublicResultRoute,
    root: Path,
    binding: MachineReferenceBinding | None = None,
) -> None:
    """Fail-closed validation for an optional closed machine_reference field on a public row."""
    require_exact_fields(reference, MACHINE_REFERENCE_FIELDS, "public machine reference")
    is_training = row["operation"] == "ordinary_train_session_completed_work_v1"
    expected_basis = WORK_BASIS_TRAINING_MODEL if is_training else WORK_BASIS_LOWER_BOUND
    if reference["work_basis"] != expected_basis:
        _fail("machine reference work_basis is invalid")
    work = registered_point_work(
        root, str(row["profile_id"]), str(row["operation"]), cast(FloatFormat, route.number_type)
    )
    expected_ops = work.operations if isinstance(work, TaskWork) else work.graph_operations
    observed_ns: Decimal | None = None
    if row["outcome"] == "preview":
        measurements = require_object(row["measurements"], "public measurements")
        observed_ns = parse_bounded_decimal(
            measurements["median"], "public median", strictly_positive=True
        )
    _validate_matrix_rate(reference, expected_ops=expected_ops, observed_ns=observed_ns)
    meas_status, meas_bound, meas_s, meas_cache_bytes = _validate_measured_reference(
        require_object(reference["measured_reference"], "measured_reference"),
        work=work,
        observed_ns=observed_ns,
    )
    unmodeled_training = isinstance(work, TrainingTaskWork) and not work.optimizer_modeled
    if unmodeled_training and (meas_bound is not None or meas_cache_bytes is not None):
        _fail("unmodeled training point cannot carry measured reference")
    device = resolve_bound_device(reference["device_id"], root, binding)
    basis_cache_bytes = resolve_basis_cache_bytes(
        meas_bound=meas_bound,
        meas_cache_bytes=meas_cache_bytes,
        work=work,
        binding=binding,
    )
    basis = MeasuredBasis(
        complete_bound=meas_bound if meas_status == "measured" else None,
        cache_bound=meas_bound == "cache bandwidth",
        cache_bytes=basis_cache_bytes,
    )
    theo_bound, theo_s = _validate_theoretical(
        require_object(reference["theoretical"], "theoretical"),
        _TheoreticalContext(work, route, observed_ns, basis),
        device,
    )
    _validate_fp16_context(
        reference["fp16_context"], route, device, unmodeled_training=unmodeled_training
    )
    _validate_audit(
        require_object(reference["audit"], "audit"),
        theo=(theo_bound, theo_s),
        meas=(meas_bound, meas_s),
        observed_ns=observed_ns,
    )


__all__ = [
    "AUDIT_FIELDS",
    "FP16_CONTEXT_FIELDS",
    "MACHINE_REFERENCE_FIELDS",
    "MEASURED_REFERENCE_FIELDS",
    "THEORETICAL_FIELDS",
    "THEORETICAL_SOURCE_FIELDS",
    "UNSET_CACHE",
    "WORK_BASIS_LOWER_BOUND",
    "WORK_BASIS_TRAINING_MODEL",
    "MachineReferenceBinding",
    "validate_machine_reference",
]
