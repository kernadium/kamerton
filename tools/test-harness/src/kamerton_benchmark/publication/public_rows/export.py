"""Closed, privacy-safe projection for a single public benchmark result row.

This is a wire boundary, not publication authority. Callers must supply an ordinary
harness report selected by the normal result path; rich reports and replay evidence stay
internal. Unknown fields are rejected recursively rather than copied through.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ...fair_comparison.timing_extractor import extract_training_step_times
from ...forward_session import plan_identity as forward_plan_identity
from ...jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_object,
)
from ...results.verify import verify_result_bundle
from ...training_timing import plan_identity as training_plan_identity
from ..assessment import assess_result_bundle
from .bundle_ceiling import (
    BundleExportContext,
    CeilingInputs,
    forward_machine_reference_with_binding,
    training_machine_reference_with_binding,
)
from .bundle_checks import (
    forward_output_check_from_bundle,
    training_output_check_from_bundle,
)
from .bundle_measurements import (
    MeasurementDocumentInput,
    build_measurements_document,
    project_forward_measurements,
    project_training_measurements,
)
from .checks import (
    PreviewEligibility,
    PreviewEligibilityOptions,
    bind_source_object_ids,
    bundle_source_commit,
    check_preview_eligibility,
    checkout_head_source,
    forward_declared_repeatable,
    verified_bundle_source,
)
from .machine_reference_binding import MachineReferenceBinding
from .output_check import (
    PYTORCH_ENGINE_IDS,
    TRAINING_LABEL,
    forward_output_check,
    training_output_check,
)
from .routes import (
    PublicResultRoute,
    public_route_document,
    resolve_public_route,
)
from .validation import (
    COMMAND_TEMPLATE_BY_POINT,
    FORMAT_VERSION,
    KNOWN_DEFECT_DESCRIPTIONS,
    required_defect_ids,
    validate_public_result,
)


@dataclass(frozen=True, slots=True)
class PublicResultValues:
    kamerton_version: str
    profile_id: str
    route_plan_id: str
    operation: str
    median: str | None
    spread_range_over_median: str | None
    repeat_count: int
    output_check: JsonObject
    not_run_reason: str | None = None
    outcome: str | None = None
    unit: str = "ns/forward"
    run_context: JsonObject | None = None
    check_note: JsonObject | None = None
    labels: tuple[str, ...] = ()
    budget_seconds: int | None = None
    machine_reference: JsonObject | None = None
    minimum: str | None = None
    maximum: str | None = None
    start_medians: tuple[str, ...] | None = None
    load_to_ready_ns: tuple[str, ...] | None = None
    load_to_ready_stage: str | None = None
    prior_attempt: JsonObject | None = None
    forward_evidence: JsonObject | None = None
    forward_comparison: JsonObject | None = None
    machine_state_failures: tuple[str, ...] = ()
    memory_run_failure: str | None = None


@dataclass(frozen=True, slots=True)
class RunContextInput:
    """Explicit public run-context declarations; omitted values stay not_recorded/not_reviewed."""

    source_revision: str | None = None
    source_tree: str | None = None
    machine_class: str | None = None
    power_mode: str | None = None
    runtime_version: str | None = None
    runtime_mode: str | None = None
    runtime_not_applicable: bool = False
    known_defects_reviewed: bool = False
    known_defect_ids: tuple[str, ...] = ()
    command_executed: bool = False


@dataclass(frozen=True, slots=True)
class ForwardResultRequest:
    root: Path
    profile_id: str
    route_plan_id: str
    bundle: Path | None
    no_bundle_reason: str = "no_run"
    run_context: JsonObject | None = None
    allow_failed_checks: bool = False
    hardware_limits: Path | None = None
    hardware_device: Path | None = None
    prior_attempt: JsonObject | None = None


@dataclass(frozen=True, slots=True)
class TrainingResultRequest:
    root: Path
    bundle: Path | None
    route_id: str
    profile_id: str
    no_bundle_reason: str = "no_run"
    run_context: JsonObject | None = None
    allow_failed_checks: bool = False
    hardware_limits: Path | None = None
    hardware_device: Path | None = None
    prior_attempt: JsonObject | None = None
    forward_evidence: JsonObject | None = None
    forward_comparison: JsonObject | None = None


def _build_machine_context(options: RunContextInput) -> JsonObject:
    if (options.machine_class is None) != (options.power_mode is None):
        raise BenchmarkError(
            "BENCH_ARGUMENTS", "--machine-class and --power-mode must be supplied together"
        )
    if options.machine_class is not None:
        return {
            "status": "recorded",
            "class": options.machine_class,
            "power_mode": options.power_mode,
        }
    return {"status": "not_recorded", "class": None, "power_mode": None}


def _build_runtime_context(route: PublicResultRoute, options: RunContextInput) -> JsonObject:
    if options.runtime_not_applicable:
        if options.runtime_version is not None or options.runtime_mode is not None:
            raise BenchmarkError(
                "BENCH_ARGUMENTS",
                "--runtime-not-applicable cannot be combined with runtime version or mode",
            )
        return {"status": "not_applicable", "id": None, "version": None, "mode": None}
    if options.runtime_version is not None or options.runtime_mode is not None:
        complete = options.runtime_version is not None and options.runtime_mode is not None
        return {
            "status": "recorded" if complete else "partial",
            "id": route.engine_id,
            "version": options.runtime_version,
            "mode": options.runtime_mode,
        }
    return {"status": "not_recorded", "id": None, "version": None, "mode": None}


def _build_defect_context(route: PublicResultRoute, options: RunContextInput) -> JsonObject:
    if not options.known_defects_reviewed:
        if options.known_defect_ids:
            raise BenchmarkError(
                "BENCH_ARGUMENTS", "--known-defect requires --known-defects-reviewed"
            )
        return {"status": "not_reviewed", "ids": []}
    unknown = [code for code in options.known_defect_ids if code not in KNOWN_DEFECT_DESCRIPTIONS]
    if unknown:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "known defect ids are not curated")
    combined: list[JsonValue] = [*sorted({*required_defect_ids(route), *options.known_defect_ids})]
    return {"status": "reviewed", "ids": combined}


def _object_id_context(value: str | None) -> JsonObject:
    return (
        {"status": "recorded", "value": value}
        if value is not None
        else {"status": "not_recorded", "value": None}
    )


def build_run_context(
    operation: str,
    profile_id: str,
    route: PublicResultRoute,
    options: RunContextInput,
) -> JsonObject:
    """Construct a closed public run_context document from explicit CLI declarations."""
    template = (
        COMMAND_TEMPLATE_BY_POINT.get((operation, profile_id)) if options.command_executed else None
    )
    command: JsonObject = {
        "status": "recorded" if template is not None else "not_recorded",
        "template_id": template,
    }
    return {
        "format_version": FORMAT_VERSION,
        "command": command,
        "source_revision": _object_id_context(options.source_revision),
        "source_tree": _object_id_context(options.source_tree),
        "machine": _build_machine_context(options),
        "runtime": _build_runtime_context(route, options),
        "known_defects": _build_defect_context(route, options),
    }


def public_result_row(
    values: PublicResultValues,
    *,
    root: Path,
    hardware_binding: MachineReferenceBinding | None = None,
) -> JsonObject:
    """Project already-selected harness evidence into the exact public field allowlist.

    No report object is copied. A missing median is represented by a closed reason code,
    never a synthetic zero. Call validate_public_result before writing or importing.
    """
    selected_outcome = values.outcome or ("preview" if values.median is not None else "did_not_run")
    measurements = build_measurements_document(
        MeasurementDocumentInput(
            selected_outcome=selected_outcome,
            median=values.median,
            unit=values.unit,
            spread_range_over_median=values.spread_range_over_median,
            repeat_count=values.repeat_count,
            not_run_reason=values.not_run_reason,
            check_note=values.check_note,
            labels=values.labels,
            budget_seconds=values.budget_seconds,
            minimum=values.minimum,
            maximum=values.maximum,
            start_medians=values.start_medians,
            load_to_ready_ns=values.load_to_ready_ns,
            load_to_ready_stage=values.load_to_ready_stage,
            forward_evidence=values.forward_evidence,
            machine_state_failures=values.machine_state_failures,
            memory_run_failure=values.memory_run_failure,
        )
    )
    route = resolve_public_route(root, values.route_plan_id)
    default_context = build_run_context(
        values.operation,
        values.profile_id,
        route,
        RunContextInput(command_executed=selected_outcome != "did_not_run"),
    )
    row: JsonObject = {
        "format_version": FORMAT_VERSION,
        "kamerton_version": values.kamerton_version,
        "profile_id": values.profile_id,
        "route": public_route_document(route),
        "operation": values.operation,
        "outcome": selected_outcome,
        "measurements": measurements,
        "output_check": values.output_check,
        "run_context": values.run_context or default_context,
    }
    if (
        values.operation == "ordinary_train_session_completed_work_v1"
        and route.engine_id in PYTORCH_ENGINE_IDS
    ):
        row["training_label"] = TRAINING_LABEL
    if values.machine_reference is not None:
        row["machine_reference"] = values.machine_reference
    if values.prior_attempt is not None:
        row["prior_attempt"] = values.prior_attempt
    if values.forward_comparison is not None:
        row["forward_comparison"] = values.forward_comparison
    return validate_public_result(row, root=root, hardware_binding=hardware_binding)


@dataclass(frozen=True, slots=True)
class _BundleExportSpec:
    bundle: Path
    root: Path
    route: PublicResultRoute
    expected_plan_id: str
    operation: str
    profile_id: str
    run_context: JsonObject | None
    allow_failed_checks: bool = False


def _verify_bundle_for_export(
    spec: _BundleExportSpec,
) -> tuple[JsonObject, JsonObject, str, JsonObject, PreviewEligibility]:
    verify_result_bundle(spec.bundle)
    raw = load_json(
        spec.bundle / "raw.json", "verified raw record", canonical=True, document_kind="raw"
    )
    report = load_json(
        spec.bundle / "report.json", "verified report", canonical=True, document_kind="report"
    )
    assessment = assess_result_bundle(spec.bundle, spec.root)
    declared_repeatable = (
        forward_declared_repeatable(spec.bundle, raw, report)
        if spec.operation == "forward"
        else False
    )
    eligibility = check_preview_eligibility(
        assessment,
        raw,
        report,
        spec.operation,
        options=PreviewEligibilityOptions(
            allow_failed_checks=spec.allow_failed_checks,
            forward_declared_repeatable=declared_repeatable,
        ),
    )
    requested = require_object(report.get("requested_execution"), "requested execution")
    if report.get("plan_id") != spec.expected_plan_id or not spec.route.matches_execution(
        requested
    ):
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "verified result identity differs from row")
    version, bundle_commit, bundle_tree = verified_bundle_source(
        spec.root, bundle_source_commit(raw, report)
    )
    context = (
        build_run_context(
            spec.operation,
            spec.profile_id,
            spec.route,
            RunContextInput(
                source_revision=bundle_commit, source_tree=bundle_tree, command_executed=True
            ),
        )
        if spec.run_context is None
        else bind_source_object_ids(
            spec.run_context,
            bundle_commit,
            bundle_tree,
            commit_label="bundle source commit",
            tree_label="bundle source tree",
        )
    )
    return raw, report, version, context, eligibility


def _missing_bundle_row(
    request: ForwardResultRequest | TrainingResultRequest,
    route: PublicResultRoute,
    operation: str,
    *,
    unit: str = "ns/forward",
) -> JsonObject:
    if request.allow_failed_checks:
        raise BenchmarkError("BENCH_ARGUMENTS", "--allow-failed-checks requires --bundle")
    version, head_commit, head_tree = checkout_head_source(request.root)
    context = (
        build_run_context(
            operation,
            request.profile_id,
            route,
            RunContextInput(
                source_revision=head_commit, source_tree=head_tree, command_executed=False
            ),
        )
        if request.run_context is None
        else bind_source_object_ids(
            request.run_context,
            head_commit,
            head_tree,
            commit_label="checkout HEAD commit",
            tree_label="checkout HEAD tree",
        )
    )
    missing_output_check = (
        training_output_check()
        if operation == "ordinary_train_session_completed_work_v1"
        else forward_output_check(
            outcome="not_checked", reason_code="did_not_run", tolerance_status=None
        )
    )
    return public_result_row(
        PublicResultValues(
            kamerton_version=version,
            profile_id=request.profile_id,
            route_plan_id=route.plan_id,
            operation=operation,
            median=None,
            spread_range_over_median=None,
            repeat_count=0,
            output_check=missing_output_check,
            not_run_reason=request.no_bundle_reason,
            unit=unit,
            run_context=context,
            prior_attempt=request.prior_attempt,
            forward_evidence=(
                request.forward_evidence if isinstance(request, TrainingResultRequest) else None
            ),
            forward_comparison=(
                request.forward_comparison if isinstance(request, TrainingResultRequest) else None
            ),
        ),
        root=request.root,
    )


def public_forward_result_row(request: ForwardResultRequest) -> JsonObject:
    """Export a verified ordinary-forward observation as preview, or a closed failure status."""
    root = request.root
    route = resolve_public_route(root, request.route_plan_id)
    if request.bundle is None:
        return _missing_bundle_row(request, route, "forward")
    raw, report, version, context, eligibility = _verify_bundle_for_export(
        _BundleExportSpec(
            bundle=request.bundle,
            root=root,
            route=route,
            expected_plan_id=forward_plan_identity(request.route_plan_id, request.profile_id),
            operation="forward",
            profile_id=request.profile_id,
            run_context=request.run_context,
            allow_failed_checks=request.allow_failed_checks,
        )
    )
    output_check = forward_output_check_from_bundle(
        request.root,
        request.bundle,
        report=report,
        declared_repeatable=eligibility.forward_declared_repeatable,
    )
    projected = project_forward_measurements(report, eligibility)
    machine_reference, hardware_binding = forward_machine_reference_with_binding(
        BundleExportContext(root, request.bundle, raw, report, route),
        median_ns=projected.median if projected.outcome == "preview" else None,
        inputs=CeilingInputs(request.hardware_limits, request.hardware_device),
    )
    return public_result_row(
        PublicResultValues(
            kamerton_version=version,
            profile_id=request.profile_id,
            route_plan_id=route.plan_id,
            operation="forward",
            median=projected.median,
            spread_range_over_median=projected.spread_range_over_median,
            repeat_count=projected.repeat_count,
            not_run_reason=projected.not_run_reason,
            outcome=projected.outcome,
            run_context=context,
            check_note=projected.check_note,
            labels=projected.labels,
            budget_seconds=projected.budget_seconds,
            output_check=output_check,
            machine_reference=machine_reference,
            minimum=projected.minimum,
            maximum=projected.maximum,
            start_medians=projected.start_medians,
            load_to_ready_ns=projected.load_to_ready_ns,
            load_to_ready_stage=projected.load_to_ready_stage,
            prior_attempt=request.prior_attempt,
            machine_state_failures=projected.machine_state_failures,
            memory_run_failure=projected.memory_run_failure,
        ),
        root=root,
        hardware_binding=hardware_binding,
    )


def public_training_result_row(request: TrainingResultRequest) -> JsonObject:
    """Project a verified training bundle onto an active allowlisted engine route."""
    root = request.root
    route = resolve_public_route(root, request.route_id, accept_route_id=True)
    if request.bundle is None:
        return _missing_bundle_row(
            request,
            route,
            "ordinary_train_session_completed_work_v1",
            unit="ns/training-step",
        )
    raw, report, version, context, eligibility = _verify_bundle_for_export(
        _BundleExportSpec(
            bundle=request.bundle,
            root=root,
            route=route,
            expected_plan_id=training_plan_identity(route.route_id, request.profile_id),
            operation="ordinary_train_session_completed_work_v1",
            profile_id=request.profile_id,
            run_context=request.run_context,
            allow_failed_checks=request.allow_failed_checks,
        )
    )
    output_check = training_output_check_from_bundle(raw, report, route)
    projected = project_training_measurements(
        report, eligibility, extract_step_times=extract_training_step_times
    )
    machine_reference, hardware_binding = training_machine_reference_with_binding(
        BundleExportContext(root, request.bundle, raw, report, route),
        median_ns=projected.median if projected.outcome == "preview" else None,
        inputs=CeilingInputs(request.hardware_limits, request.hardware_device),
    )
    return public_result_row(
        PublicResultValues(
            kamerton_version=version,
            profile_id=request.profile_id,
            route_plan_id=route.plan_id,
            operation="ordinary_train_session_completed_work_v1",
            median=projected.median,
            spread_range_over_median=projected.spread_range_over_median,
            repeat_count=projected.repeat_count,
            not_run_reason=projected.not_run_reason,
            outcome=projected.outcome,
            unit="ns/training-step",
            run_context=context,
            check_note=projected.check_note,
            labels=projected.labels,
            budget_seconds=projected.budget_seconds,
            output_check=output_check,
            machine_reference=machine_reference,
            minimum=projected.minimum,
            maximum=projected.maximum,
            start_medians=projected.start_medians,
            load_to_ready_ns=projected.load_to_ready_ns,
            load_to_ready_stage=projected.load_to_ready_stage,
            prior_attempt=request.prior_attempt,
            forward_comparison=request.forward_comparison,
            machine_state_failures=projected.machine_state_failures,
        ),
        root=root,
        hardware_binding=hardware_binding,
    )


def load_public_result(
    path: Path,
    *,
    root: Path,
    hardware_binding: MachineReferenceBinding | None = None,
) -> JsonObject:
    """Read and validate the on-disk public row with the importer's expected version."""
    data = read_regular_file(path)
    row = load_json(path, "public benchmark result", canonical=True)
    if canonical_json_bytes(row) != data:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "public result bytes changed while reading")
    return validate_public_result(row, root=root, hardware_binding=hardware_binding)
