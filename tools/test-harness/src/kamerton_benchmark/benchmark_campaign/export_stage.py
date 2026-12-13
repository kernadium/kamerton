"""Integrated public result row, run-duration, and hardware-probe evidence export stage."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_object,
    require_string,
    sha256_bytes,
)
from ..publication.cli import write_public_result
from ..publication.public_rows.bundle_ceiling import (
    CeilingInputs,
    resolve_bundle_hardware_binding,
)
from ..publication.public_rows.export import (
    ForwardResultRequest,
    TrainingResultRequest,
    load_public_result,
    public_forward_result_row,
    public_training_result_row,
)
from ..publication.public_rows.measurement_validation import NOT_ATTEMPTED_AT_THIS_SIZE_REASON
from ..publication.public_rows.prior_attempt import (
    PriorAttemptLookup,
    RunSummaryMetadata,
    resolve_public_run_summary_context,
)
from ..publication.public_rows.routes import PublicResultRoute, resolve_public_route
from ..publication.run_duration_export import (
    export_run_duration_summaries,
    parse_canonical_run_summary_bytes,
    sanitize_run_duration_summary,
)
from ..storage.store import FileStore
from .export_helpers import (
    HARDWARE_PROBE_EVIDENCE_FILENAME,
    HARDWARE_PROBE_EVIDENCE_SCHEMA,
    ExportHardware,
    authoritative_stage_entry,
    build_point_run_context,
    ensure_safe_export_dir,
    export_hardware_probe_evidence,
    resolve_export_hardware,
    resolve_point_bundle,
    structured_no_bundle_reason,
)
from .selection import CampaignOptions, CampaignRoute
from .state import (
    STAGE_FORWARD_B1,
    STAGE_FORWARD_B16K,
    STAGE_ORDER,
    STAGE_TRAIN_B16K,
    CampaignStateHandle,
    save_campaign_state,
    stage_routes,
)
from .training_plans import TRAIN_POINT_ID
from .training_support import TRAINING_ROUTE_SUMMARIES_DIR

_STAGE_PROFILES: dict[str, tuple[str, str]] = {
    STAGE_FORWARD_B1: ("forward", "diagnostic_network_2_batch1_existing_2a_streams"),
    STAGE_FORWARD_B16K: ("forward", "diagnostic_network_2_batch16384_existing_2a_streams"),
    STAGE_TRAIN_B16K: ("ordinary_train_session_completed_work_v1", TRAIN_POINT_ID),
}
_DIGEST_JSON_NAME = re.compile(r"^[0-9a-f]{64}\.json\Z", flags=re.ASCII)


@dataclass(frozen=True, slots=True)
class CampaignExportContext:
    """Inputs for exporting public rows, run durations, and portable probe evidence."""

    root: Path
    store: FileStore
    handle: CampaignStateHandle
    selected_routes: Sequence[CampaignRoute]
    options: CampaignOptions
    summaries: Mapping[str, JsonValue]


def _index_existing_public_rows(
    results_dir: Path,
) -> dict[tuple[str, str, str], tuple[Path, bytes]]:
    indexed: dict[tuple[str, str, str], tuple[Path, bytes]] = {}
    for path in sorted(results_dir.glob("*.json")):
        if path.is_symlink():
            raise BenchmarkError("BENCH_PUBLIC_RESULT", f"exported row must not be symlink: {path}")
        raw = read_regular_file(path, maximum_bytes=MAXIMUM_JSON_BYTES + 1)
        doc = load_json(path, "existing public result", canonical=True)
        route_doc = require_object(doc.get("route"), "existing public route")
        key = (
            require_string(route_doc.get("plan_id"), "existing plan_id"),
            require_string(doc.get("profile_id"), "existing profile_id"),
            require_string(doc.get("operation"), "existing operation"),
        )
        if key in indexed:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                f"duplicate exported public result rows exist in {results_dir} for {key}",
            )
        indexed[key] = (path, raw)
    return indexed


def _project_point_row(
    root: Path,
    point: tuple[PublicResultRoute, str, str, Path | None],
    context: JsonObject,
    metadata: tuple[RunSummaryMetadata, ExportHardware, str],
    *,
    allow_failed_checks: bool,
) -> JsonObject:
    public_route, operation, profile_id, bundle_dir = point
    summary_meta, hw, no_bundle_reason = metadata
    limits = hw.limits_path if bundle_dir is not None else None
    device = hw.device_path if bundle_dir is not None else None
    if operation == "forward":
        return public_forward_result_row(
            ForwardResultRequest(
                root=root,
                profile_id=profile_id,
                route_plan_id=public_route.plan_id,
                bundle=bundle_dir,
                no_bundle_reason=no_bundle_reason,
                run_context=context,
                allow_failed_checks=allow_failed_checks,
                hardware_limits=limits,
                hardware_device=device,
                prior_attempt=summary_meta.prior_attempt,
            )
        )
    effective_reason = (
        NOT_ATTEMPTED_AT_THIS_SIZE_REASON
        if bundle_dir is None and summary_meta.forward_evidence is not None
        else no_bundle_reason
    )
    return public_training_result_row(
        TrainingResultRequest(
            root=root,
            bundle=bundle_dir,
            route_id=public_route.route_id,
            profile_id=profile_id,
            no_bundle_reason=effective_reason,
            run_context=context,
            allow_failed_checks=allow_failed_checks,
            hardware_limits=limits,
            hardware_device=device,
            prior_attempt=summary_meta.prior_attempt,
            forward_evidence=summary_meta.forward_evidence,
            forward_comparison=summary_meta.forward_comparison,
        )
    )


def _resolve_stage_summary_path(
    ctx: CampaignExportContext, resolved_store: Path, route_id: str, stage_id: str
) -> Path | None:
    if stage_id == STAGE_TRAIN_B16K:
        route_train_summary = resolved_store / TRAINING_ROUTE_SUMMARIES_DIR / f"{route_id}.json"
        if route_train_summary.is_symlink():
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                f"per-route training summary must not be symlink: {route_train_summary}",
            )
        return route_train_summary if route_train_summary.is_file() else None
    raw_summary = ctx.summaries.get(stage_id)
    if isinstance(raw_summary, str) and Path(raw_summary).is_file():
        return Path(raw_summary)
    return None


def _export_one_point(
    ctx: CampaignExportContext,
    route: CampaignRoute,
    stage_id: str,
    hw: ExportHardware,
    results_state: tuple[Path, dict[tuple[str, str, str], tuple[Path, bytes]]],
) -> bool:
    """Export one point row; return True if newly written, False if byte-identically reused."""
    results_dir, existing_by_point = results_state
    operation, profile_id = _STAGE_PROFILES[stage_id]
    public_route = resolve_public_route(ctx.root, route.route_id, accept_route_id=True)
    resolved_store = ctx.store.root.resolve(strict=True)
    raw_rec = stage_routes(ctx.handle.state, stage_id).get(route.route_id)
    record = require_object(raw_rec, route.route_id) if isinstance(raw_rec, dict) else None
    entry = authoritative_stage_entry(stage_id, record)
    bundle_dir = resolve_point_bundle(ctx.root, resolved_store, route.route_id, stage_id, entry)
    summary_path = _resolve_stage_summary_path(ctx, resolved_store, route.route_id, stage_id)
    summary_meta = (
        resolve_public_run_summary_context(
            summary_path,
            ctx.root,
            PriorAttemptLookup(
                operation, public_route, profile_id, bundle_dir, state_root=resolved_store
            ),
        )
        if summary_path is not None and entry is not None
        else RunSummaryMetadata(None)
    )
    context = build_point_run_context(
        operation, profile_id, public_route, bundle_dir, (ctx.handle.state, ctx.options)
    )
    point_spec = (public_route, operation, profile_id, bundle_dir)
    meta_bundle = (summary_meta, hw, structured_no_bundle_reason(entry))
    try:
        row = _project_point_row(
            ctx.root, point_spec, context, meta_bundle, allow_failed_checks=False
        )
    except BenchmarkError as error:
        if bundle_dir is None or error.code != "BENCH_PUBLICATION_INELIGIBLE":
            raise
        row = _project_point_row(
            ctx.root, point_spec, context, meta_bundle, allow_failed_checks=True
        )
    hardware_binding = (
        resolve_bundle_hardware_binding(
            ctx.root, bundle_dir, public_route, CeilingInputs(hw.limits_path, hw.device_path)
        )
        if bundle_dir is not None and (hw.limits_path is not None or hw.device_path is not None)
        else None
    )
    payload = canonical_json_bytes(row)
    target = results_dir / f"{sha256_bytes(payload)}.json"
    point_key = (public_route.plan_id, profile_id, operation)
    existing = existing_by_point.get(point_key)
    if existing is not None:
        if existing[1] == payload and existing[0].name == target.name:
            return False
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            f"conflicting exported public result already exists for {route.route_id}/{profile_id}",
        )
    if target.exists():
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", f"conflicting exported file already exists at {target}"
        )
    write_public_result(target, row, root=ctx.root, hardware_binding=hardware_binding)
    if load_public_result(target, root=ctx.root, hardware_binding=hardware_binding) != row:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "exported public result changed after write")
    existing_by_point[point_key] = (target, payload)
    return True


def _load_duration_ledger(raw_entry: JsonValue) -> tuple[dict[str, str], list[str]]:
    if not isinstance(raw_entry, dict):
        return {}, []
    raw_active = raw_entry.get("active")
    if isinstance(raw_active, dict):
        active = {
            stage_id: value
            for stage_id, value in raw_active.items()
            if stage_id in STAGE_ORDER
            and isinstance(value, str)
            and _DIGEST_JSON_NAME.fullmatch(value) is not None
        }
        raw_pending = raw_entry.get("pending_retire", [])
        pending = (
            [
                name
                for name in raw_pending
                if isinstance(name, str) and _DIGEST_JSON_NAME.fullmatch(name) is not None
            ]
            if isinstance(raw_pending, list)
            else []
        )
        return active, pending
    legacy_active = {
        stage_id: value
        for stage_id, value in raw_entry.items()
        if stage_id in STAGE_ORDER
        and isinstance(value, str)
        and _DIGEST_JSON_NAME.fullmatch(value) is not None
    }
    return legacy_active, []


def _verify_and_unlink_pending_receipt(run_durations_dir: Path, old_name: str) -> None:
    candidate = run_durations_dir / old_name
    if candidate.parent != run_durations_dir:
        return
    if candidate.is_symlink():
        raise BenchmarkError(
            "BENCH_RUN_DURATIONS", f"refusing to retire symlink receipt: {candidate}"
        )
    if not candidate.exists():
        return
    if not candidate.is_file():
        raise BenchmarkError(
            "BENCH_RUN_DURATIONS", f"refusing to retire non-file receipt: {candidate}"
        )
    try:
        actual_bytes = read_regular_file(candidate, maximum_bytes=MAXIMUM_JSON_BYTES + 1)
    except BenchmarkError as error:
        raise BenchmarkError(
            "BENCH_RUN_DURATIONS", f"refusing to retire unreadable receipt: {candidate}"
        ) from error
    if sha256_bytes(actual_bytes) != candidate.stem:
        raise BenchmarkError(
            "BENCH_RUN_DURATIONS",
            f"refusing to retire receipt whose bytes do not match filename digest: {candidate}",
        )
    candidate.unlink()


def _retire_superseded_run_durations(
    run_durations_dir: Path, active_names: set[str], pending_retire: list[str]
) -> list[str]:
    for old_name in pending_retire:
        if _DIGEST_JSON_NAME.fullmatch(old_name) is None or old_name in active_names:
            continue
        _verify_and_unlink_pending_receipt(run_durations_dir, old_name)
    return []


def _export_campaign_run_durations(
    ctx: CampaignExportContext, output_dir: Path, run_durations_dir: Path
) -> tuple[int, int]:
    all_recorded = ctx.handle.state.setdefault("exported_run_durations", {})
    assert isinstance(all_recorded, dict)
    out_key = str(output_dir)
    active, pending_retire = _load_duration_ledger(all_recorded.get(out_key))
    reused = 0
    to_export: list[tuple[str, Path, str]] = []
    for stage_id in STAGE_ORDER:
        raw_summary = ctx.summaries.get(stage_id)
        if not isinstance(raw_summary, str) or not Path(raw_summary).is_file():
            continue
        summary_path = Path(raw_summary)
        raw = read_regular_file(summary_path, maximum_bytes=MAXIMUM_JSON_BYTES + 1)
        sanitized = sanitize_run_duration_summary(parse_canonical_run_summary_bytes(raw))
        payload = canonical_json_bytes(sanitized)
        filename = f"{sha256_bytes(payload)}.json"
        dest = run_durations_dir / filename
        if dest.is_symlink():
            raise BenchmarkError("BENCH_RUN_DURATIONS", f"run duration target is symlink: {dest}")
        old_name = active.get(stage_id)
        if old_name is not None and old_name != filename and old_name not in pending_retire:
            pending_retire.append(old_name)
        active[stage_id] = filename
        if dest.is_file():
            if read_regular_file(dest, maximum_bytes=MAXIMUM_JSON_BYTES + 1) != payload:
                raise BenchmarkError(
                    "BENCH_RUN_DURATIONS", f"conflicting run duration file at {dest}"
                )
            reused += 1
            continue
        to_export.append((stage_id, summary_path, filename))
    all_recorded[out_key] = {
        "active": dict(active),
        "pending_retire": cast(list[JsonValue], list(pending_retire)),
    }
    save_campaign_state(ctx.handle.path, ctx.handle.state)
    exported = 0
    if to_export:
        export_run_duration_summaries(
            ctx.root, [path for _stage, path, _fname in to_export], run_durations_dir
        )
        exported = len(to_export)
    all_active_present = all(
        (run_durations_dir / name).is_file() and not (run_durations_dir / name).is_symlink()
        for name in active.values()
    )
    remaining = (
        _retire_superseded_run_durations(run_durations_dir, set(active.values()), pending_retire)
        if all_active_present
        else list(pending_retire)
    )
    all_recorded[out_key] = {
        "active": dict(active),
        "pending_retire": cast(list[JsonValue], remaining),
    }
    save_campaign_state(ctx.handle.path, ctx.handle.state)
    return exported, reused


def run_campaign_exports(ctx: CampaignExportContext) -> JsonObject:
    """Export closed public result rows, run durations, and optional portable probe evidence."""
    assert ctx.options.output_directory is not None
    output_dir = ensure_safe_export_dir(ctx.root, ctx.options.output_directory)
    results_dir = ensure_safe_export_dir(ctx.root, output_dir / "results")
    run_durations_dir = ensure_safe_export_dir(ctx.root, output_dir / "run-durations")
    hw = resolve_export_hardware(ctx.root, ctx.handle.state, ctx.options)
    existing_by_point = _index_existing_public_rows(results_dir)
    exported_rows = 0
    reused_rows = 0
    for route in ctx.selected_routes:
        for stage_id in STAGE_ORDER:
            if _export_one_point(ctx, route, stage_id, hw, (results_dir, existing_by_point)):
                exported_rows += 1
            else:
                reused_rows += 1
    exported_durations, reused_durations = _export_campaign_run_durations(
        ctx, output_dir, run_durations_dir
    )
    evidence_path = export_hardware_probe_evidence(
        ctx.root, output_dir, hw, ctx.options.results_commit
    )
    return {
        "output_directory": str(output_dir),
        "results_directory": str(results_dir),
        "run_durations_directory": str(run_durations_dir),
        "hardware_device_path": str(hw.device_path) if hw.device_path is not None else None,
        "hardware_limits_path": str(hw.limits_path) if hw.limits_path is not None else None,
        "hardware_probe_evidence_path": str(evidence_path) if evidence_path is not None else None,
        "exported_rows": exported_rows,
        "reused_rows": reused_rows,
        "exported_run_durations": exported_durations,
        "reused_run_durations": reused_durations,
    }


__all__ = [
    "HARDWARE_PROBE_EVIDENCE_FILENAME",
    "HARDWARE_PROBE_EVIDENCE_SCHEMA",
    "CampaignExportContext",
    "run_campaign_exports",
]
