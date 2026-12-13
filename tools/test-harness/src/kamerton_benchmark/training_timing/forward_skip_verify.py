"""Replay verification and public projection for persisted forward-pass training skips."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from ..forward_session.reference_record import load_reference_check
from ..forward_session.workload_profile import diagnostic_id
from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_sha256,
    require_string,
    sha256_bytes,
)
from ..preview.preview_results import Cell
from ..time_budget.time_budget_core import MAXIMUM_SCORED_RUN_BUDGET_SECONDS
from . import ADMITTED, NOT_ATTEMPTED_AT_THIS_SIZE, plan_identity, plan_prefix
from .forward_skip_core import (
    FORWARD_COMPARISON_UNAVAILABLE_CODES,
    FORWARD_EVIDENCE_FIELDS,
    FORWARD_SKIP_FILE_PREFIX,
    FORWARD_SKIP_RECORD_FIELDS,
    FORWARD_SKIP_ROW_TEXT,
    FORWARD_SKIP_SCHEMA,
    NS_PER_SECOND,
    ForwardSkipIdentity,
    bundle_run_identity,
    forward_skip_filename,
    parse_positive_decimal,
    read_canonical_summary,
    require_commit_hex,
    require_machine_identity,
    resolve_forward_bundle,
    summary_median_matches,
    summary_profile_id,
    validate_forward_pass_condition,
)


def validate_forward_evidence_shape(evidence: JsonValue) -> JsonObject:
    """Validate structural invariants of a training forward-skip evidence object."""
    doc = require_object(evidence, "forward_evidence")
    require_exact_fields(doc, FORWARD_EVIDENCE_FIELDS, "forward_evidence")
    summary_ref = require_object(doc["forward_summary"], "forward_summary")
    require_exact_fields(
        summary_ref, frozenset({"path", "byte_count", "sha256"}), "forward_summary"
    )
    require_string(summary_ref["path"], "forward_summary path")
    require_integer(summary_ref["byte_count"], 1, MAXIMUM_JSON_BYTES, "forward_summary byte_count")
    require_sha256(
        summary_ref["sha256"], "forward_summary sha256", error_code="BENCH_TRAINING_REPORT"
    )
    require_string(doc["forward_route_id"], "forward_route_id")
    require_string(doc["forward_plan_id"], "forward_plan_id")
    require_string(doc["forward_profile_id"], "forward_profile_id")
    require_string(doc["forward_result_bundle"], "forward_result_bundle")
    require_sha256(
        doc["forward_report_sha256"], "forward_report_sha256", error_code="BENCH_TRAINING_REPORT"
    )
    limit_seconds = require_integer(
        doc["forward_pass_limit_seconds"],
        1,
        MAXIMUM_SCORED_RUN_BUDGET_SECONDS,
        "forward_pass_limit_seconds",
    )
    median_ns = parse_positive_decimal(doc["forward_pass_median_ns"])
    if median_ns is None or median_ns <= Decimal(limit_seconds) * NS_PER_SECOND:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            "forward_evidence median_ns must strictly exceed forward_pass_limit_seconds",
        )
    if doc["answer_check_outcome"] != "within_tolerance":
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT", "forward_evidence requires within_tolerance answer check"
        )
    require_commit_hex(
        doc["forward_source_commit"],
        "forward_source_commit",
        error_code="BENCH_TRAINING_REPORT",
    )
    require_machine_identity(
        doc["forward_machine_identity"],
        "forward_machine_identity",
        error_code="BENCH_TRAINING_REPORT",
    )
    return doc


def _expected_forward_profile_for_point(root: Path, point_id: str) -> str | None:
    profiles_dir = root / "benchmarks/profiles"
    if not profiles_dir.is_dir():
        return None
    for path in sorted(profiles_dir.glob("training-*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        doc = load_json(path, "training profile")
        opt = doc.get("optimizer_configuration")
        variant = opt.get("optimizer_variant") if isinstance(opt, dict) else None
        net_rel = doc.get("network_profile")
        if not isinstance(variant, str) or not isinstance(net_rel, str):
            continue
        net_path = root / net_rel
        if net_path.is_symlink() or not net_path.is_file():
            continue
        net_doc = load_json(net_path, "network profile")
        network_id = net_doc.get("network_id")
        workload = net_doc.get("workload_configuration")
        batch_size = workload.get("batch_size") if isinstance(workload, dict) else None
        if (
            isinstance(network_id, str)
            and type(batch_size) is int
            and batch_size >= 1
            and f"{network_id}_batch{batch_size}_{variant}" == point_id
        ):
            return diagnostic_id(network_id, batch_size)
    return None


def _verify_cited_forward_summary(
    root: Path,
    evidence: JsonObject,
    *,
    route_id: str,
    expected_profile: str,
    expected_plan_prefix: str,
) -> Path:
    summary_ref = require_object(evidence["forward_summary"], "forward_summary")
    raw_summary_path = Path(require_string(summary_ref["path"], "forward_summary path"))
    summary_path = raw_summary_path if raw_summary_path.is_absolute() else root / raw_summary_path
    if summary_path.is_symlink() or not summary_path.is_file():
        raise BenchmarkError("BENCH_TRAINING_REPORT", "forward skip referenced summary is missing")
    try:
        summary_doc, summary_bytes = read_canonical_summary(summary_path)
    except BenchmarkError as error:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT", f"forward skip referenced summary is invalid: {error}"
        ) from error
    if (
        len(summary_bytes) != summary_ref["byte_count"]
        or sha256_bytes(summary_bytes) != summary_ref["sha256"]
    ):
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT", "forward skip referenced summary digest or size differs"
        )
    if summary_profile_id(root, summary_doc) != expected_profile:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            "forward skip referenced summary workload_profile differs from training target",
        )
    matches = [
        row
        for item in require_array(summary_doc["routes"], "summary routes")
        if (row := require_object(item, "summary route")).get("route_id") == route_id
        or row.get("plan_id") == expected_plan_prefix
    ]
    if len(matches) != 1:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            "forward skip referenced summary does not match one entry for this route",
        )
    entry = matches[0]
    if (
        entry.get("status") != "succeeded"
        or entry.get("result_bundle") != evidence["forward_result_bundle"]
    ):
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            "forward skip referenced summary entry status or bundle differs from evidence",
        )
    entry_check = entry.get("reference_check")
    if isinstance(entry_check, dict) and entry_check.get("outcome") != "within_tolerance":
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            "forward skip referenced summary entry did not pass its answer check",
        )
    if not summary_median_matches(entry, str(evidence["forward_pass_median_ns"])):
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            "forward skip referenced summary median_ns differs from evidence",
        )
    return summary_path


def _verify_skip_identity(record: JsonObject, identity: ForwardSkipIdentity) -> None:
    require_exact_fields(record, FORWARD_SKIP_RECORD_FIELDS, "training forward skip")
    require_sha256(
        record["index_sha256"],
        "training forward skip index_sha256",
        error_code="BENCH_TRAINING_REPORT",
    )
    if record["plan_sha256"] is not None:
        require_sha256(
            record["plan_sha256"],
            "training forward skip plan_sha256",
            error_code="BENCH_TRAINING_REPORT",
        )
    if (
        record["schema"] != FORWARD_SKIP_SCHEMA
        or record["run_id"] != identity.run_id
        or record["route_id"] != identity.route_id
        or record["point_id"] != identity.point_id
        or record["plan_id"] != identity.plan_id
        or record["index_sha256"] != identity.index_sha256
        or record["plan_sha256"] != identity.plan_sha256
    ):
        raise BenchmarkError("BENCH_TRAINING_REPORT", "training forward skip identity differs")
    if record["reason"] != FORWARD_SKIP_ROW_TEXT:
        raise BenchmarkError("BENCH_TRAINING_REPORT", "training forward skip reason differs")


def _verify_evidence_against_condition(
    root: Path,
    evidence: JsonObject,
    expected_identity: ForwardSkipIdentity,
    condition: JsonObject,
) -> tuple[str, str, str]:
    expected_profile = _expected_forward_profile_for_point(root, expected_identity.point_id)
    if expected_profile is None or condition["matching_forward_profile_id"] != expected_profile:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            "forward_pass_condition profile differs from training target",
        )
    if condition["matching_route_id"] != expected_identity.route_id:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            "forward_pass_condition route differs from training target",
        )
    expected_plan_prefix = require_string(
        condition["matching_forward_plan_id"], "matching_forward_plan_id"
    )
    expected_forward_plan = f"{expected_plan_prefix}-{expected_profile}"
    if (
        evidence["forward_route_id"] != expected_identity.route_id
        or evidence["forward_profile_id"] != expected_profile
        or evidence["forward_plan_id"] != expected_forward_plan
        or evidence["forward_pass_limit_seconds"] != condition["forward_pass_limit_seconds"]
        or evidence["forward_source_commit"] != condition["expected_source_commit"]
        or evidence["forward_machine_identity"] != condition["expected_machine_identity"]
    ):
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            "forward skip evidence differs from hashed training plan condition",
        )
    return expected_profile, expected_plan_prefix, expected_forward_plan


def verify_persisted_forward_skip(
    root: Path,
    record: JsonObject,
    *,
    expected_identity: ForwardSkipIdentity,
    expected_condition: JsonValue,
) -> JsonObject:
    """Verify a persisted training-forward-skip/v1 record against plan, summary, and bundle."""
    _verify_skip_identity(record, expected_identity)
    condition = validate_forward_pass_condition(expected_condition)
    evidence = validate_forward_evidence_shape(record["forward_evidence"])
    expected_profile, expected_plan_prefix, expected_forward_plan = (
        _verify_evidence_against_condition(root, evidence, expected_identity, condition)
    )
    summary_path = _verify_cited_forward_summary(
        root,
        evidence,
        route_id=expected_identity.route_id,
        expected_profile=expected_profile,
        expected_plan_prefix=expected_plan_prefix,
    )
    bundle_text = require_string(evidence["forward_result_bundle"], "forward_result_bundle")
    bundle_dir = resolve_forward_bundle(root, summary_path, bundle_text)
    if bundle_dir is None:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT", "forward skip referenced result bundle is missing"
        )
    report_path = bundle_dir / "report.json"
    if report_path.is_symlink() or not report_path.is_file():
        raise BenchmarkError("BENCH_TRAINING_REPORT", "forward skip report.json is missing")
    report_bytes = read_regular_file(report_path)
    if sha256_bytes(report_bytes) != evidence["forward_report_sha256"]:
        raise BenchmarkError("BENCH_TRAINING_REPORT", "forward skip report digest differs")
    report = load_json(report_path, "forward report", canonical=True, document_kind="report")
    if report.get("plan_id") != expected_forward_plan:
        raise BenchmarkError("BENCH_TRAINING_REPORT", "forward skip report plan_id differs")
    run_id = bundle_run_identity(bundle_dir, report)
    if (
        run_id is None
        or run_id[0] != condition["expected_source_commit"]
        or run_id[1] != condition["expected_machine_identity"]
    ):
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            "forward skip bundle source commit or machine identity differs from this run",
        )
    check = load_reference_check(bundle_dir)
    if check is None or check.get("outcome") != "within_tolerance":
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT", "forward skip requires a verified passing answer check"
        )
    speed = require_object(report.get("inference_speed"), "forward inference_speed")
    if (
        speed.get("status") != "observed"
        or speed.get("median_ns") != evidence["forward_pass_median_ns"]
    ):
        raise BenchmarkError("BENCH_TRAINING_REPORT", "forward skip median_ns differs from report")
    return record


@dataclass(frozen=True, slots=True)
class RouteForwardSkipQuery:
    """Inputs for verifying one route run's persisted forward-skip files."""

    root: Path
    run_id: str
    run_dir: Path
    route_id: str
    index_sha256: str
    forward_skipped_point_ids: tuple[str, ...]
    route_points: Mapping[str, JsonObject]
    plan_hashes: Mapping[str, str]
    cells: Mapping[tuple[str, str], Cell]


def verify_route_forward_skips(query: RouteForwardSkipQuery) -> dict[tuple[str, str], JsonObject]:
    skip_prefix = FORWARD_SKIP_FILE_PREFIX + plan_prefix(query.route_id) + "-"
    expected_files: dict[str, tuple[ForwardSkipIdentity, JsonObject]] = {}
    for point_id in query.forward_skipped_point_ids:
        point = query.route_points.get(point_id)
        if point is None:
            raise BenchmarkError(
                "BENCH_TRAINING_REPORT", f"route run forward-skipped unknown point {point_id!r}"
            )
        plan_id = plan_identity(query.route_id, point_id)
        status = point.get("status")
        if status == ADMITTED:
            plan_hash: str | None = query.plan_hashes[plan_id]
            file_digest = query.plan_hashes[plan_id]
        elif status == NOT_ATTEMPTED_AT_THIS_SIZE:
            plan_hash = None
            file_digest = query.index_sha256
        else:
            raise BenchmarkError(
                "BENCH_TRAINING_REPORT", f"route run forward-skipped unadmitted point {point_id!r}"
            )
        identity = ForwardSkipIdentity(
            run_id=query.run_id,
            route_id=query.route_id,
            point_id=point_id,
            plan_id=plan_id,
            index_sha256=query.index_sha256,
            plan_sha256=plan_hash,
        )
        expected_files[forward_skip_filename(plan_id, file_digest)] = (identity, point)
    actual_skip_files = {
        entry.name
        for entry in query.run_dir.iterdir()
        if entry.name.startswith(skip_prefix) and entry.name.endswith(".json")
    }
    if actual_skip_files != set(expected_files):
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            f"route {query.route_id!r} forward-skip files in {query.run_id!r} do not match its run",
        )
    verified: dict[tuple[str, str], JsonObject] = {}
    for filename, (identity, point) in sorted(expected_files.items()):
        path = query.run_dir / filename
        if path.is_symlink() or not path.is_file():
            raise BenchmarkError(
                "BENCH_TRAINING_REPORT",
                f"training forward skip {path.name!r} must be a regular file",
            )
        cell = query.cells.get((plan_prefix(identity.route_id), identity.point_id))
        if cell is not None and cell.report is not None:
            raise BenchmarkError(
                "BENCH_TRAINING_REPORT",
                f"point {identity.point_id!r} cannot have both a measured report and forward skip",
            )
        record = load_json(path, "training forward skip", canonical=True)
        verified_record = verify_persisted_forward_skip(
            query.root,
            record,
            expected_identity=identity,
            expected_condition=point.get("forward_pass_condition"),
        )
        if point.get("status") == NOT_ATTEMPTED_AT_THIS_SIZE and verified_record[
            "forward_evidence"
        ] != point.get("forward_evidence"):
            raise BenchmarkError(
                "BENCH_TRAINING_REPORT",
                "persisted staged forward skip differs from training-plans.json",
            )
        verified[(query.route_id, identity.point_id)] = verified_record
    return verified


def public_forward_evidence_from_record(evidence: JsonObject) -> JsonObject:
    """Project internal forward_evidence into a privacy-safe public evidence object (no paths)."""
    validated = validate_forward_evidence_shape(evidence)
    return {
        "forward_profile_id": validated["forward_profile_id"],
        "forward_pass_median_ns": validated["forward_pass_median_ns"],
        "forward_pass_limit_seconds": validated["forward_pass_limit_seconds"],
        "forward_report_sha256": validated["forward_report_sha256"],
    }


def public_forward_comparison_from_record(comparison: JsonObject) -> JsonObject | None:
    """Project an unavailable forward_comparison entry into a closed privacy-safe object."""
    if comparison.get("status") != "unavailable":
        return None
    code = require_string(comparison.get("reason_code"), "forward_comparison reason_code")
    if code not in FORWARD_COMPARISON_UNAVAILABLE_CODES:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "unknown forward_comparison reason_code")
    profile_id = require_string(
        comparison.get("forward_profile_id"), "forward_comparison forward_profile_id"
    )
    return {
        "status": "unavailable",
        "reason_code": code,
        "forward_profile_id": profile_id,
    }


__all__ = [
    "RouteForwardSkipQuery",
    "public_forward_comparison_from_record",
    "public_forward_evidence_from_record",
    "validate_forward_evidence_shape",
    "verify_persisted_forward_skip",
    "verify_route_forward_skips",
]
