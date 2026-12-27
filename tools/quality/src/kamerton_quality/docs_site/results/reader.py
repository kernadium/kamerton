"""Read only privacy-validated blobs from an explicitly pinned local results checkout."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import cast

from kamerton_benchmark.hardware_limits.ceiling_math import achieved_tflops
from kamerton_benchmark.hardware_limits.task_limits import TaskWork, point_is_compute
from kamerton_benchmark.hardware_limits.work_model.model_types import FloatFormat
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    parse_json_bytes,
    require_array,
    require_object,
)
from kamerton_benchmark.publication.public_rows.routes import public_result_routes
from kamerton_benchmark.publication.public_rows.validation import (
    DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON,
    NOT_ATTEMPTED_AT_THIS_SIZE_REASON,
    PREVIEW_POINTS,
    REASON_DESCRIPTIONS,
    V010_PUBLIC_COMMIT,
    validate_public_result,
)
from kamerton_benchmark.publication.public_rows.work import registered_point_work
from kamerton_benchmark.results.point_retries import (
    RETRY_FAILURE_TRIGGERS,
    RETRY_TRIGGER_LABELS,
)
from kamerton_benchmark.runtime.git_runner import GitRunner
from kamerton_benchmark.time_budget.time_budget_core import did_not_finish_within_budget_text
from kamerton_benchmark.training_timing.forward_skip import (
    FORWARD_COMPARISON_UNAVAILABLE_DESCRIPTIONS,
    FORWARD_SKIP_ROW_TEXT,
)

from .ceiling_formatting import (
    PHYSICAL_LIMIT_HEADLINE,
    RowCeilingFlags,
    format_machine_reference,
    physical_limit_error_detail,
)
from .escalations import audit_ceiling_rows, require_passing_output_checks
from .formatting import (
    format_duration,
    format_load_to_ready,
    format_output_check,
    format_preview_display,
)
from .git_source import (
    object_bytes,
    open_results_checkout,
    released_sources,
    result_blob_entries,
)
from .hardware_binding import (
    ResultsHardwareContext,
    binding_for_document,
    load_results_hardware_context,
)
from .limitations import (
    SlowEngineLimitation,
    slow_engine_notes_from_design_reasons,
    v010_stored_result_notes,
)
from .models import (
    PreviewResults,
    ResultIdentity,
    ResultRow,
    ResultsPin,
    ResultsRequirement,
)
from .reproduction import ReleasedCode, Reproduction, reproduction
from .reused_v010_policy import (
    measured_on_version_notice,
    reused_v010_row_note,
    run_times_measured_on_version_notice,
    validate_reused_v010_release_sources,
)
from .run_durations import RunDurationDiscovery, discover_run_durations

_RESULT = re.compile(rb"100644 blob ([0-9a-f]{40})\t(([0-9a-f]{64})\.json)")


def _released_code(root: Path, revision: str | None) -> ReleasedCode | None:
    return released_sources(root, revision)[0]


@dataclass(frozen=True, slots=True)
class _ProjectionSource:
    root: Path
    runner: GitRunner
    released_code: ReleasedCode | None
    hardware: ResultsHardwareContext
    earlier_released_code: ReleasedCode | None = None
    strict_reused_v010_only: bool = False


@dataclass(frozen=True, slots=True)
class _RowRateContext:
    compute_point: bool
    reached_tflops: str | None


def _validate_blob_document(
    content: bytes,
    root: Path,
    hardware: ResultsHardwareContext,
    *,
    require_pinned_v010: bool = False,
) -> JsonObject:
    try:
        document = parse_json_bytes(content, "public benchmark result")
    except BenchmarkError:
        raise ValueError("public benchmark result is not valid JSON") from None
    if canonical_json_bytes(document) != content:
        raise ValueError("public benchmark result is not canonical JSON")
    try:
        binding = binding_for_document(document, root, hardware)
        validate_public_result(
            document,
            root=root,
            hardware_binding=binding,
            require_pinned_v010=require_pinned_v010,
        )
    except BenchmarkError as error:
        if error.code == "BENCH_SCHEMA_FIELDS":
            raise ValueError(
                "results commit contains an unexpected or missing public result field"
            ) from None
        if error.code == "BENCH_PUBLIC_RESULT_VERSION":
            raise ValueError(
                "results commit contains an unsupported public result version"
            ) from None
        raise ValueError("results commit contains an invalid public result file") from None
    except ValueError, TypeError, KeyError:
        raise ValueError("results commit contains an invalid public result file") from None
    return document


def _row_rate_context(
    root: Path, document: JsonObject, status: str, values: JsonObject
) -> _RowRateContext:
    route = require_object(document["route"], "public route")
    work = registered_point_work(
        root,
        str(document["profile_id"]),
        str(document["operation"]),
        cast(FloatFormat, str(route["number_type"])),
    )
    compute_point = point_is_compute(work)
    if not compute_point or status != "preview" or work is None:
        return _RowRateContext(compute_point=compute_point, reached_tflops=None)
    ops = work.operations if isinstance(work, TaskWork) else work.graph_operations
    return _RowRateContext(
        compute_point=True,
        reached_tflops=achieved_tflops(ops, Decimal(str(values["median"]))),
    )


def _format_row_display(
    document: JsonObject, values: JsonObject, status: str
) -> tuple[str, tuple[str, ...]]:
    labels: tuple[str, ...] = ()
    if status == "preview":
        display = format_preview_display(values)
        raw_labels = values.get("labels")
        if raw_labels is not None:
            labels = tuple(str(item) for item in require_array(raw_labels, "measurement labels"))
    elif values["reason_code"] == NOT_ATTEMPTED_AT_THIS_SIZE_REASON:
        fwd_ev = require_object(values["forward_evidence"], "forward evidence")
        fwd_time = format_duration(Decimal(str(fwd_ev["forward_pass_median_ns"])))
        limit_s = int(str(fwd_ev["forward_pass_limit_seconds"]))
        fwd_digest = str(fwd_ev["forward_report_sha256"])[:12]
        display = (
            f"{FORWARD_SKIP_ROW_TEXT} (matching forward pass {fwd_time} > {limit_s} s limit; "
            f"forward evidence {fwd_digest})"
        )
    elif values["reason_code"] == DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON:
        display = did_not_finish_within_budget_text(int(str(values["budget_seconds"])))
    else:
        label = "Did not run" if status == "did_not_run" else "Ran without a usable measurement"
        display = f"{label}: {REASON_DESCRIPTIONS[str(values['reason_code'])]}"
    if status == "ran_unusable":
        load_text = format_load_to_ready(values)
        if load_text is not None:
            display = f"{display}; {load_text}"
    raw_fwd_comp = document.get("forward_comparison")
    if isinstance(raw_fwd_comp, dict) and raw_fwd_comp.get("status") == "unavailable":
        comp_reason = FORWARD_COMPARISON_UNAVAILABLE_DESCRIPTIONS[str(raw_fwd_comp["reason_code"])]
        display = f"{display}; forward comparison unavailable: {comp_reason}"
    raw_prior = document.get("prior_attempt")
    if isinstance(raw_prior, dict):
        trigger = str(raw_prior["retry_trigger"])
        trigger_text = RETRY_TRIGGER_LABELS.get(trigger, trigger)
        cause = str(raw_prior["cause"])
        note = (
            f"first attempt failed ({trigger_text}: {cause})"
            if trigger in RETRY_FAILURE_TRIGGERS
            else f"second attempt after {trigger_text} ({cause})"
        )
        display = f"{display}; {note}"
    return display, labels


def _row(
    source: _ProjectionSource,
    entry: bytes,
    planned: dict[ResultIdentity, ResultRow],
) -> tuple[ResultIdentity, ResultRow, _RowRateContext]:
    match = _RESULT.fullmatch(entry)
    if match is None:
        raise ValueError("results directory contains a noncanonical file or a nonregular Git entry")
    blob, file_name, expected = (group.decode("ascii") for group in match.groups())
    content = object_bytes(source.runner, "blob", blob)
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError("cannot read exact content-addressed result bytes from Git")
    document = _validate_blob_document(
        content, source.root, source.hardware, require_pinned_v010=source.strict_reused_v010_only
    )
    profile = str(document["profile_id"])
    if profile not in PREVIEW_POINTS:
        raise ValueError("public result is not for one of the three fixed preview points")
    route = require_object(document["route"], "public route")
    identity = ResultIdentity(
        str(route["engine_id"]),
        str(route["backend_id"]),
        str(route["provider_id"]),
        str(route["target"]),
        str(route["number_type"]),
        str(route["plan_id"]),
        profile,
    )
    pending = planned.get(identity)
    if pending is None or pending.status != "missing":
        raise ValueError("results commit repeats or adds an unplanned route and preview point")
    values = require_object(document["measurements"], "public measurements")
    output_check = require_object(document["output_check"], "public output check")
    raw_ref = document.get("machine_reference")
    machine_ref = (
        require_object(raw_ref, "public machine reference") if raw_ref is not None else None
    )
    operation, status = str(document["operation"]), str(document["outcome"])
    display, labels = _format_row_display(document, values, status)
    training_label = document.get("training_label")
    rate_ctx = _row_rate_context(source.root, document, status, values)
    repro = reproduction(
        document,
        route=pending.reproduction.route,
        released_code=source.released_code,
        earlier_released_code=source.earlier_released_code,
        strict_reused_v010_only=source.strict_reused_v010_only,
    )
    row = ResultRow(
        identity,
        PREVIEW_POINTS[profile],
        pending.engine,
        str(route["target"]),
        str(route["number_type"]),
        status,
        display,
        f"results/{file_name}",
        expected,
        training_label if status == "preview" and isinstance(training_label, str) else None,
        pending.unranked_comparison,
        repro,
        output_check,
        format_output_check(output_check, operation=operation),
        machine_ref,
        "not measured",
        labels,
        median_ns=Decimal(str(values["median"])) if status == "preview" else None,
        reused_v010_note=reused_v010_row_note(
            engine_id=identity.engine_id,
            backend_id=identity.backend_id,
            target=identity.target,
            status=status,
            strict_reused_v010_only=source.strict_reused_v010_only,
        ),
    )
    return identity, row, rate_ctx


def _pending_rows(root: Path) -> dict[ResultIdentity, ResultRow]:
    pending: dict[ResultIdentity, ResultRow] = {}
    for route in public_result_routes(root):
        name = (
            f"Kamerton's {route.table_name} engine"
            if route.ranked
            else f"{route.table_name} (unranked comparison)"
        )
        for profile, point in PREVIEW_POINTS.items():
            identity = ResultIdentity(
                route.engine_id,
                route.backend_id,
                route.provider_id,
                route.target,
                route.number_type,
                route.plan_id,
                profile,
            )
            if identity in pending:
                raise ValueError("public route plans repeat a route and preview point")
            pending[identity] = ResultRow(
                identity,
                point,
                name,
                route.target,
                route.number_type,
                "missing",
                "No result file",
                None,
                None,
                None,
                not route.ranked,
                Reproduction(route.route_id),
            )
    return pending


def _format_machine_reference_rows(
    rows: dict[ResultIdentity, ResultRow],
    rate_contexts: dict[ResultIdentity, _RowRateContext],
) -> tuple[ResultRow, ...]:
    audit = audit_ceiling_rows(
        [(row.engine, row.device, row.point, row.machine_reference) for row in rows.values()]
    )
    rendered: list[ResultRow] = []
    for identity, row in rows.items():
        if row.raw_path is None:
            rendered.append(row)
            continue
        ctx = rate_contexts[identity]
        row_key = (row.engine, row.device, row.point)
        exceeds_theo = row_key in audit.engine_exceeds_theoretical_rows
        meas_exceeds_theo = row_key in audit.measured_exceeds_theoretical_rows
        beaten = audit.beaten_measured_reference_points.get((row.device, row.point), ())
        display = format_machine_reference(
            row.machine_reference,
            compute_point=ctx.compute_point,
            reached_tflops=ctx.reached_tflops,
            flags=RowCeilingFlags(
                engine_exceeds_theoretical=exceeds_theo,
                measured_exceeds_theoretical=meas_exceeds_theo,
                beaten_by_engines=beaten,
            ),
        )
        if exceeds_theo and row.machine_reference is not None:
            detail = physical_limit_error_detail(
                engine=row.engine,
                device=row.device,
                point=row.point,
                observed_display=row.display,
                reference=row.machine_reference,
            )
            rendered.append(
                replace(
                    row,
                    display=PHYSICAL_LIMIT_HEADLINE,
                    machine_reference_display=display,
                    measurement_error=detail,
                    measured_reference_flagged=bool(beaten),
                    median_ns=None,
                )
            )
        else:
            rendered.append(
                replace(
                    row,
                    machine_reference_display=display,
                    measured_reference_flagged=bool(beaten),
                )
            )
    return _assign_device_ranks(tuple(rendered))


def _assign_device_ranks(rows: tuple[ResultRow, ...]) -> tuple[ResultRow, ...]:
    """Assign 1-based places within each (point, device) by displayed time on unlabeled rows."""
    by_group: dict[tuple[str, str], list[tuple[Decimal, int]]] = {}
    for index, row in enumerate(rows):
        if row.ranked_eligible and row.median_ns is not None:
            by_group.setdefault((row.point, row.device), []).append((row.median_ns, index))
    ranks_by_index: dict[int, int] = {}
    for entries in by_group.values():
        entries.sort(key=lambda item: (item[0], item[1]))
        prev_displayed: str | None = None
        current_rank = 0
        for position, (median_ns, row_index) in enumerate(entries, start=1):
            displayed = format_duration(median_ns)
            if prev_displayed is None or displayed != prev_displayed:
                current_rank = position
                prev_displayed = displayed
            ranks_by_index[row_index] = current_rank
    return tuple(replace(row, rank=ranks_by_index.get(index)) for index, row in enumerate(rows))


def read_preview_results(
    root: Path,
    pin: ResultsPin | None,
    *,
    requirement: ResultsRequirement = "partial",
) -> PreviewResults:
    results = _read_preview_results(root, pin, requirement=requirement)
    if requirement != "partial" and not results.complete:
        raise ValueError(
            "complete preview results require a validated file for every planned point"
        )
    if requirement == "release":
        if not results.metadata_complete:
            raise ValueError("preview results lack reviewed release reproduction metadata")
        require_passing_output_checks(output_check_escalations=results.output_check_escalations)
        if results.run_durations is None:
            raise ValueError("release preview results require verified run-duration records")
    return results


def results_input_paths(root: Path) -> tuple[Path, ...]:
    """Main-tree settings used by row admission and the fixed roster."""
    design_reasons = root / "benchmarks/engine-design-reasons.json"
    return (
        root / "VERSION",
        root / "benchmarks/benchmark-definition.json",
        root / "benchmarks/comparison-anchors.json",
        *((design_reasons,) if design_reasons.is_file() else ()),
        root / "benchmarks/forward-session-settings.json",
        root / "benchmarks/route-names.json",
        root / "benchmarks/hardware/catalog.json",
        *sorted((root / "benchmarks/hardware/devices").glob("*.json")),
        *sorted((root / "benchmarks/plans").glob("*-forward-session.json")),
        *sorted((root / "benchmarks/plans/comparison-anchors").glob("*.json")),
        *sorted((root / "benchmarks/profiles").glob("network-*.json")),
        *sorted((root / "benchmarks/profiles").glob("training-*.json")),
    )


def _expected_source_commits(
    pin: ResultsPin, formatted: tuple[ResultRow, ...], *, strict_reused_v010: bool
) -> tuple[str, ...]:
    if strict_reused_v010:
        return (V010_PUBLIC_COMMIT,)
    return tuple(
        dict.fromkeys(
            commit
            for commit in (
                pin.public_source_revision,
                *(row.reproduction.source_revision for row in formatted),
            )
            if commit is not None
        )
    )


def _preview_result_limitations(
    root: Path,
    pin: ResultsPin,
    formatted: tuple[ResultRow, ...],
    *,
    strict_reused_v010: bool,
) -> tuple[tuple[SlowEngineLimitation, ...], str]:
    v010_route_notes, pytorch_paragraph = v010_stored_result_notes(
        strict_reused_v010=strict_reused_v010,
        results_revision=pin.revision,
        measured_rows=[
            (
                row.reproduction.route,
                row.identity.engine_id,
                row.identity.number_type,
                row.identity.profile_id,
            )
            for row in formatted
            if row.status == "preview"
        ],
    )
    slow_notes = slow_engine_notes_from_design_reasons(
        root,
        [
            (row.reproduction.route, row.identity.engine_id, row.engine, row.device)
            for row in formatted
            if not row.unranked_comparison
        ],
        explicit_notes=v010_route_notes,
    )
    return slow_notes, pytorch_paragraph


def _read_preview_results(
    root: Path, pin: ResultsPin | None, *, requirement: ResultsRequirement = "partial"
) -> PreviewResults:
    if pin is None:
        return PreviewResults()
    hardware = load_results_hardware_context(
        root,
        expected_revision=pin.revision,
        hardware_device_id=pin.hardware_device_id,
        hardware_limits_path=pin.hardware_limits_path,
    )
    runner = open_results_checkout(root, pin.checkout)
    entries = result_blob_entries(runner, pin.revision)
    released_code, earlier_released_code = released_sources(
        root, pin.public_source_revision, pin.earlier_public_source_revision
    )
    if not entries:
        return PreviewResults(revision=pin.revision)
    checkout_version = (root / "VERSION").read_text(encoding="ascii").strip()
    strict_reused_v010 = validate_reused_v010_release_sources(
        checkout_version,
        pin.earlier_public_source_revision,
        earlier_released_code,
    )
    rows = _pending_rows(root)
    rate_contexts: dict[ResultIdentity, _RowRateContext] = {}
    source = _ProjectionSource(
        root, runner, released_code, hardware, earlier_released_code, strict_reused_v010
    )
    for entry in entries:
        identity, row, rate_ctx = _row(source, entry, rows)
        rows[identity] = row
        rate_contexts[identity] = rate_ctx
    formatted = _format_machine_reference_rows(rows, rate_contexts)
    expected_commits = _expected_source_commits(
        pin, formatted, strict_reused_v010=strict_reused_v010
    )
    measured_revisions = tuple(
        row.reproduction.source_revision for row in formatted if row.status != "missing"
    )
    notice = measured_on_version_notice(
        earlier_released_code, measured_revisions, strict_reused_v010_only=strict_reused_v010
    )
    run_times_notice = run_times_measured_on_version_notice(
        earlier_released_code, measured_revisions, strict_reused_v010_only=strict_reused_v010
    )
    expected_route_ids = tuple(dict.fromkeys(row.reproduction.route for row in formatted))
    executed_route_ids = tuple(
        dict.fromkeys(
            row.reproduction.route for row in formatted if row.status in {"preview", "ran_unusable"}
        )
    )
    run_durations = discover_run_durations(
        root,
        runner,
        RunDurationDiscovery(
            revision=pin.revision,
            checkout=pin.checkout,
            run_durations_paths=pin.run_durations_paths,
            expected_source_commits=expected_commits,
            expected_route_ids=expected_route_ids,
            executed_route_ids=executed_route_ids,
            require_campaign_binding=requirement == "release",
        ),
    )
    slow_notes, pytorch_paragraph = _preview_result_limitations(
        root, pin, formatted, strict_reused_v010=strict_reused_v010
    )
    return PreviewResults(
        pin.revision,
        "preview_results_page",
        formatted,
        run_durations=run_durations,
        slow_engine_limitations=slow_notes,
        measured_on_version_notice=notice,
        run_times_measured_on_version_notice=run_times_notice,
        pytorch_limitations_paragraph=pytorch_paragraph,
    )
