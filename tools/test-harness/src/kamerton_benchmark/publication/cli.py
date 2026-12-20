"""Explicit local publication diagnostics; never hosting, release or bundle rewriting."""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from pathlib import Path

from ..checksum_files import publish_file_once_at
from ..forward_session.reference.words import format_output_check
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    open_authenticated_directory,
    require_array,
    require_object,
    sha256_bytes,
)
from ..preview.preview_routes import RUNTIME_MODES
from ..storage.store import FileStore
from .assessment import (
    assess_result_bundle,
    refuse_changed_fitness_checks,
    refuse_standalone_cpu_build,
)
from .census import run_census
from .public_rows.bundle_ceiling import CeilingInputs, resolve_bundle_hardware_binding
from .public_rows.export import (
    ForwardResultRequest,
    RunContextInput,
    TrainingResultRequest,
    build_run_context,
    load_public_result,
    public_forward_result_row,
    public_training_result_row,
)
from .public_rows.machine_reference_binding import MachineReferenceBinding
from .public_rows.prior_attempt import (
    PriorAttemptLookup,
    RunSummaryMetadata,
    resolve_public_run_summary_context,
)
from .public_rows.routes import registered_profiles, resolve_public_route
from .public_rows.validation import (
    FORMAT_VERSION,
    KNOWN_DEFECT_DESCRIPTIONS,
    MACHINE_CLASSES,
    NO_BUNDLE_REASONS,
    NOT_ATTEMPTED_AT_THIS_SIZE_REASON,
    POWER_MODES,
    validate_public_result,
)
from .route_attestation import check_route_attestation
from .run_duration_export import register_run_duration_export_command

PUBLIC_RESULT_EXPORT_SCHEMA = "kamerton.public-result-export/v1"


def create_file_once(path: Path, payload: bytes) -> None:
    """Atomically publish complete bytes through a no-follow parent without replacing existing."""
    output = path.absolute()
    parent = open_authenticated_directory(output.parent)
    try:
        publish_file_once_at(parent, output.name, payload, description="state file")
    finally:
        os.close(parent)


def write_public_result(
    path: Path,
    document: object,
    *,
    root: Path,
    hardware_binding: MachineReferenceBinding | None = None,
) -> bytes:
    """Write one sanitized public row once; never overwrite an existing release artifact."""
    row = validate_public_result(document, root=root, hardware_binding=hardware_binding)
    payload = canonical_json_bytes(row)
    create_file_once(path, payload)
    return payload


def _refuse_contained_destination(
    target: Path, container: Path, *, code: str, message: str
) -> None:
    output = target.absolute()
    resolved_container = container.resolve(strict=True)
    if output.is_relative_to(resolved_container):
        raise BenchmarkError(code, message)
    if output.parent.exists() and output.parent.resolve(strict=True).is_relative_to(
        resolved_container
    ):
        raise BenchmarkError(code, message)


def _refuse_bundle_destination(target: Path, bundle: Path, label: str) -> None:
    _refuse_contained_destination(
        target,
        bundle,
        code="BENCH_ASSESSMENT_LOCATION",
        message=f"{label} must be outside the immutable result bundle",
    )


def _verify(arguments: argparse.Namespace, root: Path, _store: FileStore) -> JsonObject:
    assessment = assess_result_bundle(
        arguments.bundle,
        root,
        hardware_limits=arguments.hardware_limits,
        hardware_device=arguments.hardware_device,
    )
    if arguments.assessment is not None:
        _refuse_bundle_destination(arguments.assessment, arguments.bundle, "assessment")
        create_file_once(arguments.assessment.absolute(), canonical_json_bytes(assessment))
    if arguments.require_publishable:
        raw_doc = load_json(
            arguments.bundle / "raw.json", "raw", canonical=True, document_kind="raw"
        )
        refuse_changed_fitness_checks(raw_doc)
        refuse_standalone_cpu_build(raw_doc)
    if arguments.require_publishable and assessment["publishable"] is not True:
        codes = [
            str(require_object(row, "criterion")["code"])
            for row in require_array(assessment["criteria"], "criteria")
            if require_object(row, "criterion")["status"] != "passed"
        ]
        raise BenchmarkError("BENCH_PUBLICATION_INELIGIBLE", ", ".join(codes))
    return assessment


def _census(arguments: argparse.Namespace, root: Path, _store: FileStore) -> JsonObject:
    record = run_census(root, arguments.answers_root)
    create_file_once(arguments.output_record, canonical_json_bytes(record))
    return {
        name: record[name]
        for name in ("schema", "status", "totals", "comparison_count", "all_rejected", "binding")
    }


def _attestation(arguments: argparse.Namespace, _root: Path, _store: FileStore) -> JsonObject:
    return check_route_attestation(
        load_json(arguments.record, "route attestation"),
        load_json(arguments.execution, "requested execution"),
    )


def _project_public_row(
    arguments: argparse.Namespace,
    root: Path,
    operation: str,
    context: JsonObject,
    *,
    state_root: Path | None = None,
) -> tuple[JsonObject, str]:
    route = resolve_public_route(root, arguments.route, accept_route_id=True)
    bundle: Path | None = arguments.bundle
    reason: str = arguments.no_bundle_reason or "no_run"
    allow_failed = bool(arguments.allow_failed_checks)
    hardware_limits: Path | None = arguments.hardware_limits
    hardware_device: Path | None = arguments.hardware_device
    run_summary: Path | None = getattr(arguments, "run_summary", None)
    summary_meta = (
        resolve_public_run_summary_context(
            run_summary,
            root,
            PriorAttemptLookup(operation, route, arguments.profile, bundle, state_root=state_root),
        )
        if run_summary is not None
        else RunSummaryMetadata(None)
    )
    if operation == "forward":
        row = public_forward_result_row(
            ForwardResultRequest(
                root=root,
                profile_id=arguments.profile,
                route_plan_id=route.plan_id,
                bundle=bundle,
                no_bundle_reason=reason,
                run_context=context,
                allow_failed_checks=allow_failed,
                hardware_limits=hardware_limits,
                hardware_device=hardware_device,
                prior_attempt=summary_meta.prior_attempt,
            )
        )
    else:
        effective_reason = (
            NOT_ATTEMPTED_AT_THIS_SIZE_REASON
            if bundle is None
            and summary_meta.forward_evidence is not None
            and arguments.no_bundle_reason is None
            else reason
        )
        row = public_training_result_row(
            TrainingResultRequest(
                root=root,
                bundle=bundle,
                route_id=route.route_id,
                profile_id=arguments.profile,
                no_bundle_reason=effective_reason,
                run_context=context,
                allow_failed_checks=allow_failed,
                hardware_limits=hardware_limits,
                hardware_device=hardware_device,
                prior_attempt=summary_meta.prior_attempt,
                forward_evidence=summary_meta.forward_evidence,
                forward_comparison=summary_meta.forward_comparison,
            )
        )
    return row, route.plan_id


def _export_public_result(
    arguments: argparse.Namespace, root: Path, _store: FileStore
) -> JsonObject:
    route = resolve_public_route(root, arguments.route, accept_route_id=True)
    operation = registered_profiles(root).get(arguments.profile)
    if operation is None:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "profile id is not registered")
    context = build_run_context(
        operation,
        arguments.profile,
        route,
        RunContextInput(
            source_revision=arguments.source_revision,
            source_tree=arguments.source_tree,
            machine_class=arguments.machine_class,
            power_mode=arguments.power_mode,
            runtime_version=arguments.runtime_version,
            runtime_mode=arguments.runtime_mode,
            runtime_not_applicable=bool(arguments.runtime_not_applicable),
            known_defects_reviewed=bool(arguments.known_defects_reviewed),
            known_defect_ids=tuple(arguments.known_defect or ()),
            command_executed=arguments.bundle is not None,
        ),
    )
    row, route_plan_id = _project_public_row(
        arguments, root, operation, context, state_root=_store.root
    )
    payload = canonical_json_bytes(row)
    digest = sha256_bytes(payload)
    target = (
        arguments.output_file
        if arguments.output_file is not None
        else arguments.output_directory / f"{digest}.json"
    )
    _refuse_contained_destination(
        target,
        root,
        code="BENCH_EXPORT_LOCATION",
        message="exported public result must be outside the repository checkout",
    )
    if arguments.bundle is not None:
        _refuse_bundle_destination(target, arguments.bundle, "exported public result")
    hardware_binding = (
        resolve_bundle_hardware_binding(
            root,
            arguments.bundle,
            route,
            CeilingInputs(arguments.hardware_limits, arguments.hardware_device),
        )
        if arguments.bundle is not None
        and (arguments.hardware_limits is not None or arguments.hardware_device is not None)
        else None
    )
    write_public_result(target, row, root=root, hardware_binding=hardware_binding)
    if load_public_result(target, root=root, hardware_binding=hardware_binding) != row:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "exported public result changed after write")
    output_check = require_object(row["output_check"], "public output check")
    return {
        "schema": PUBLIC_RESULT_EXPORT_SCHEMA,
        "output_path": str(target.absolute()),
        "sha256": digest,
        "byte_count": len(payload),
        "format_version": FORMAT_VERSION,
        "outcome": row["outcome"],
        "output_check_outcome": output_check["outcome"],
        "output_check_display": format_output_check(output_check, operation=operation),
        "route_plan_id": route_plan_id,
        "profile_id": arguments.profile,
        "operation": operation,
        "publication_eligible": False,
    }


def _register_export_context_arguments(export: argparse.ArgumentParser) -> None:
    export.add_argument(
        "--source-revision",
        help="verified public Git commit ID (must match the bundle commit or checkout HEAD)",
    )
    export.add_argument(
        "--source-tree",
        help="verified public Git tree ID (must match the bundle or checkout HEAD root tree)",
    )
    export.add_argument(
        "--machine-class",
        choices=tuple(sorted(MACHINE_CLASSES)),
        help="owner-declared machine class (required with --power-mode)",
    )
    export.add_argument(
        "--power-mode",
        choices=tuple(sorted(POWER_MODES)),
        help="owner-declared machine power mode (required with --machine-class)",
    )
    export.add_argument(
        "--runtime-version", help="public framework/runtime version token without local labels"
    )
    export.add_argument(
        "--runtime-mode",
        choices=tuple(sorted(RUNTIME_MODES)),
        help="reviewed runtime execution mode",
    )
    export.add_argument(
        "--runtime-not-applicable",
        action="store_true",
        help="declare that no separate framework runtime applies (non-PyTorch routes only)",
    )
    export.add_argument(
        "--known-defects-reviewed",
        action="store_true",
        help="record known defects reviewed (documented route defects attach automatically)",
    )
    export.add_argument(
        "--known-defect",
        action="append",
        choices=tuple(sorted(KNOWN_DEFECT_DESCRIPTIONS)),
        help="additional curated known defect ID (requires --known-defects-reviewed)",
    )
    export.add_argument(
        "--hardware-limits",
        type=Path,
        help="verified hardware-limit probe selection JSON for measured reference percentages",
    )
    export.add_argument(
        "--hardware-device",
        type=Path,
        help="hardware-device/v1 specification JSON for vendor-published theoretical figures",
    )
    export.add_argument(
        "--run-summary",
        type=Path,
        help="verified route or training run summary JSON for first-attempt retry history",
    )


def _register_export_command[Parser: argparse.ArgumentParser](
    commands: argparse._SubParsersAction[Parser], finish: Callable[..., None]
) -> None:
    export = commands.add_parser(
        "export-public-result",
        help=(
            "export one closed privacy-safe public result row from a verified bundle or explicit "
            "did-not-run reason; share only exported rows, never internal bundles. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    export.add_argument(
        "--route", required=True, help="active route id or plan id (e.g. cpp-hip, pytorch_cpu_bf16)"
    )
    export.add_argument("--profile", required=True, help="registered forward or training profile")
    source = export.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle", type=Path, help="verified immutable result bundle directory")
    source.add_argument(
        "--no-bundle-reason",
        choices=tuple(sorted(NO_BUNDLE_REASONS)),
        help="closed did-not-run reason when no run bundle exists",
    )
    export.add_argument(
        "--allow-failed-checks",
        action="store_true",
        help="export a failed-checks bundle as a number-free ran_unusable row (requires --bundle)",
    )
    destination = export.add_mutually_exclusive_group(required=True)
    destination.add_argument(
        "--output-file",
        type=Path,
        help="create-once output file outside the immutable result bundle",
    )
    destination.add_argument(
        "--output-directory",
        type=Path,
        help="existing directory in which to create <sha256>.json once",
    )
    _register_export_context_arguments(export)
    finish(export, "export-public-result", _export_public_result)


def register_publication_commands[Parser: argparse.ArgumentParser](
    commands: argparse._SubParsersAction[Parser], finish: Callable[..., None]
) -> None:
    parser = commands.add_parser(
        "verify-report",
        help=(
            "read-only publication eligibility and missing-evidence assessment. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--assessment", type=Path, help="create once outside the immutable result")
    parser.add_argument("--require-publishable", action="store_true")
    parser.add_argument("--hardware-limits", type=Path, help="verified probe selection JSON")
    parser.add_argument("--hardware-device", type=Path, help="hardware-device/v1 JSON")
    finish(parser, "verify-report", _verify)
    census = commands.add_parser(
        "wrong-answer-census",
        help=(
            "explicit CPU-only current canonical-judge sensitivity census. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    census.add_argument("--answers-root", type=Path, required=True)
    census.add_argument("--output-record", type=Path, required=True)
    finish(census, "wrong-answer-census", _census)
    attestation = commands.add_parser(
        "check-route-attestation",
        help=(
            "check supplied live-storage records; not an engine producer or hardware proof. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    attestation.add_argument("--record", type=Path, required=True)
    attestation.add_argument("--execution", type=Path, required=True)
    finish(attestation, "check-route-attestation", _attestation)
    _register_export_command(commands, finish)
    register_run_duration_export_command(commands, finish)
