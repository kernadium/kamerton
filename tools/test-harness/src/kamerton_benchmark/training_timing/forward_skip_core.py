"""Shared constants, data structures, and canonical summary/bundle helpers for forward skips."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

from ..forward_session.workload_profile import diagnostic_id
from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    read_regular_file,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
)
from ..machine.machine_identity import MACHINE_SCHEMA
from ..publication.public_rows.source import bundle_source_commit
from ..runtime.git_runner import HEX_OBJECT_ID_PATTERN
from ..storage.artifacts import file_record
from ..time_budget.time_budget_core import MAXIMUM_SCORED_RUN_BUDGET_SECONDS

ROUTE_SUMMARY_SCHEMA = "kamerton.route-run-summary/v1"
FORWARD_SKIP_RULE = "skip_if_matching_forward_pass_exceeds_limit"
FORWARD_SKIP_SCHEMA = "kamerton.training-forward-skip/v1"
FORWARD_SKIP_STATUS = "not_attempted_at_this_size"
FORWARD_SKIP_ROW_TEXT = "not attempted at this size"
FORWARD_SKIP_REASON_CODE = "not_attempted_at_this_size"
FORWARD_SKIP_FILE_PREFIX = "forward-skip-"

UNAVAILABLE_NO_SUMMARY = "no_forward_summary_provided"
UNAVAILABLE_POINT_MISSING = "matching_forward_point_missing"
UNAVAILABLE_POINT_FAILED = "matching_forward_point_failed"
UNAVAILABLE_ANSWER_CHECK = "matching_forward_answer_check_not_passed"
UNAVAILABLE_RUN_IDENTITY = "matching_forward_run_identity_mismatch"

FORWARD_COMPARISON_UNAVAILABLE_DESCRIPTIONS: dict[str, str] = {
    UNAVAILABLE_NO_SUMMARY: "same-run forward comparison summary was not supplied",
    UNAVAILABLE_POINT_MISSING: "matching same-run forward point was missing",
    UNAVAILABLE_POINT_FAILED: "matching same-run forward point failed or gave no timed pass",
    UNAVAILABLE_ANSWER_CHECK: "matching same-run forward point did not pass its answer check",
    UNAVAILABLE_RUN_IDENTITY: (
        "matching forward point did not match this run's verified source commit "
        "and machine identity"
    ),
}
FORWARD_COMPARISON_UNAVAILABLE_CODES = frozenset(FORWARD_COMPARISON_UNAVAILABLE_DESCRIPTIONS)

NS_PER_SECOND = Decimal(1_000_000_000)
MACHINE_IDENTITY_FIELDS = frozenset(
    {
        "schema",
        "cpu_model_names",
        "logical_cpu_count",
        "physical_core_count",
        "thread_siblings",
        "gpu",
    }
)
CONDITION_FIELDS = frozenset(
    {
        "rule",
        "forward_pass_limit_seconds",
        "require_forward_answer_check",
        "matching_route_id",
        "matching_forward_plan_id",
        "matching_network_id",
        "matching_batch_size",
        "matching_forward_profile_id",
        "expected_source_commit",
        "expected_machine_identity",
    }
)
FORWARD_EVIDENCE_FIELDS = frozenset(
    {
        "forward_summary",
        "forward_route_id",
        "forward_plan_id",
        "forward_profile_id",
        "forward_result_bundle",
        "forward_report_sha256",
        "forward_pass_median_ns",
        "forward_pass_limit_seconds",
        "answer_check_outcome",
        "forward_source_commit",
        "forward_machine_identity",
    }
)
FORWARD_SKIP_RECORD_FIELDS = frozenset(
    {
        "schema",
        "run_id",
        "route_id",
        "point_id",
        "plan_id",
        "index_sha256",
        "plan_sha256",
        "reason",
        "forward_evidence",
    }
)


@dataclass(frozen=True, slots=True)
class ForwardSkipIdentity:
    """Expected target identity bound to one persisted training-forward-skip/v1 record."""

    run_id: str
    route_id: str
    point_id: str
    plan_id: str
    index_sha256: str
    plan_sha256: str | None


@dataclass(frozen=True, slots=True)
class ForwardPassResolution:
    """Resolved decision for one training point from same-run forward evidence."""

    decision: Literal["skip_training", "attempt_training"]
    forward_evidence: JsonObject | None
    forward_comparison: JsonObject


def forward_skip_filename(plan_id: str, plan_sha256: str) -> str:
    """Filename for one persisted run-scoped forward-pass training skip record."""
    return f"{FORWARD_SKIP_FILE_PREFIX}{plan_id}-{plan_sha256[:16]}.json"


def canonical_machine_identity(raw_machine: JsonValue) -> JsonObject | None:
    """Project verified hardware fields from kamerton.machine-identity/v1 for same-run matching."""
    if not isinstance(raw_machine, dict) or raw_machine.get("schema") != MACHINE_SCHEMA:
        return None
    cpu_names = raw_machine.get("cpu_model_names")
    logical = raw_machine.get("logical_cpu_count")
    physical = raw_machine.get("physical_core_count")
    siblings = raw_machine.get("thread_siblings")
    gpu = raw_machine.get("gpu")
    if (
        not isinstance(cpu_names, list)
        or not cpu_names
        or not all(isinstance(item, str) and item for item in cpu_names)
        or type(logical) is not int
        or logical < 1
        or type(physical) is not int
        or physical < 1
        or not isinstance(siblings, list)
        or not all(isinstance(item, str) and item for item in siblings)
        or (gpu is not None and not isinstance(gpu, dict))
    ):
        return None
    return {
        "schema": MACHINE_SCHEMA,
        "cpu_model_names": list(cpu_names),
        "logical_cpu_count": logical,
        "physical_core_count": physical,
        "thread_siblings": list(siblings),
        "gpu": dict(gpu) if isinstance(gpu, dict) else None,
    }


def require_commit_hex(value: JsonValue, label: str, *, error_code: str) -> str:
    commit = require_string(value, label)
    if HEX_OBJECT_ID_PATTERN.fullmatch(commit) is None:
        raise BenchmarkError(error_code, f"{label} must be a lowercase Git commit id")
    return commit


def require_machine_identity(value: JsonValue, label: str, *, error_code: str) -> JsonObject:
    doc = require_object(value, label)
    require_exact_fields(doc, MACHINE_IDENTITY_FIELDS, label)
    canonical = canonical_machine_identity(doc)
    if canonical is None:
        raise BenchmarkError(error_code, f"{label} is not a valid canonical machine identity")
    return canonical


def validate_forward_pass_condition(condition: JsonValue) -> JsonObject:
    """Validate one plan's closed forward-pass condition; reject unknown or malformed fields."""
    doc = require_object(condition, "forward_pass_condition")
    require_exact_fields(doc, CONDITION_FIELDS, "forward_pass_condition")
    if doc["rule"] != FORWARD_SKIP_RULE or doc["require_forward_answer_check"] is not True:
        raise BenchmarkError("BENCH_TRAINING_PLANS", "unsupported forward_pass_condition rule")
    require_integer(
        doc["forward_pass_limit_seconds"],
        1,
        MAXIMUM_SCORED_RUN_BUDGET_SECONDS,
        "forward_pass_limit_seconds",
    )
    require_string(doc["matching_route_id"], "matching_route_id")
    require_string(doc["matching_forward_plan_id"], "matching_forward_plan_id")
    require_string(doc["matching_network_id"], "matching_network_id")
    require_integer(doc["matching_batch_size"], 1, 1 << 30, "matching_batch_size")
    require_string(doc["matching_forward_profile_id"], "matching_forward_profile_id")
    require_commit_hex(
        doc["expected_source_commit"],
        "expected_source_commit",
        error_code="BENCH_TRAINING_PLANS",
    )
    require_machine_identity(
        doc["expected_machine_identity"],
        "expected_machine_identity",
        error_code="BENCH_TRAINING_PLANS",
    )
    return doc


def read_canonical_summary(summary_path: Path) -> tuple[JsonObject, bytes]:
    raw = read_regular_file(summary_path, maximum_bytes=MAXIMUM_JSON_BYTES + 1)
    stripped = raw[:-1] if raw.endswith(b"\n") and not raw.endswith(b"\n\n") else raw
    if len(stripped) > MAXIMUM_JSON_BYTES:
        raise BenchmarkError("BENCH_JSON_SIZE", "forward summary exceeds maximum JSON size")
    document = parse_json_bytes(stripped, "forward summary")
    if canonical_json_bytes(document) != stripped:
        raise BenchmarkError("BENCH_JSON_CANONICAL", "forward summary must be canonical JSON")
    if document.get("schema") == "kamerton.benchmark-command-envelope/v1":
        document = require_object(document.get("data"), "command envelope data")
    if (
        document.get("schema") != ROUTE_SUMMARY_SCHEMA
        or document.get("kind") != "run_routes"
        or document.get("dry_run") is not False
    ):
        raise BenchmarkError(
            "BENCH_TRAINING_RUN", "forward summary must be a completed run_routes summary"
        )
    return document, raw


def summary_profile_id(root: Path, summary: JsonObject) -> str | None:
    raw_profile = summary.get("workload_profile")
    if not isinstance(raw_profile, str) or not raw_profile:
        return None
    profile_path = Path(raw_profile)
    candidate = profile_path if profile_path.is_absolute() else root / profile_path
    if candidate.is_symlink() or not candidate.is_file():
        return None
    profile_doc = load_json(candidate, "forward workload profile")
    network_id = profile_doc.get("network_id")
    workload = profile_doc.get("workload_configuration")
    batch_size = workload.get("batch_size") if isinstance(workload, dict) else None
    if isinstance(network_id, str) and type(batch_size) is int and batch_size >= 1:
        return diagnostic_id(network_id, batch_size)
    return None


def summary_file_ref(root: Path, summary_path: Path, raw_bytes: bytes) -> JsonObject:
    resolved_root = root.resolve(strict=True)
    resolved_summary = summary_path.resolve(strict=True)
    if resolved_summary.is_relative_to(resolved_root):
        return file_record(resolved_root, resolved_summary)
    return {
        "path": resolved_summary.as_posix(),
        "byte_count": len(raw_bytes),
        "sha256": sha256_bytes(raw_bytes),
    }


def resolve_forward_bundle(root: Path, summary_path: Path, bundle_text: str) -> Path | None:
    candidate = Path(bundle_text)
    paths: tuple[Path, ...] = (
        (candidate,)
        if candidate.is_absolute()
        else (root / candidate, summary_path.parent / candidate)
    )
    for path in paths:
        if path.is_symlink():
            raise BenchmarkError("BENCH_TRAINING_RUN", "forward result bundle must not be symlink")
        if path.is_dir():
            return path
    return None


def parse_positive_decimal(value: object) -> Decimal | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = Decimal(value)
    except InvalidOperation:
        return None
    return parsed if parsed.is_finite() and parsed > 0 else None


def bundle_run_identity(bundle_dir: Path, report: JsonObject) -> tuple[str, JsonObject] | None:
    raw_path = bundle_dir / "raw.json"
    if raw_path.is_symlink() or not raw_path.is_file():
        return None
    try:
        raw = load_json(raw_path, "forward raw record", canonical=True, document_kind="raw")
        commit = bundle_source_commit(raw, report)
    except BenchmarkError:
        return None
    machine = canonical_machine_identity(report.get("machine"))
    if commit is None or machine is None:
        return None
    return commit, machine


def summary_median_matches(entry: JsonObject, report_median: str) -> bool:
    entry_median = entry.get("median_ns")
    return isinstance(entry_median, str) and entry_median == report_median
