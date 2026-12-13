"""Replay recorded complete and failed adaptive histories without numerical promotion."""

from __future__ import annotations

from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    validate_relative_path,
)
from ..measurement.measurement_inference_inputs import MAXIMUM_SESSION_FORWARD_COUNT
from ..storage.artifacts import file_record
from .adaptive_checkpoints import checkpoint_history_record
from .adaptive_history import history_record
from .adaptive_parameters import (
    FAILED_ATTEMPT,
    adaptive_integer,
    calibration_history_exclusion,
    evidence_store_root,
    is_excluded_comparison,
)


def verify_history_store(root: Path, metadata: JsonObject) -> Path:
    store_root = evidence_store_root(root, str(metadata["history_store_root"]))
    try:
        if not store_root.is_absolute() or store_root.is_symlink():
            raise OSError("store root is not an absolute regular directory")
        if not store_root.is_dir():
            raise OSError("store root is unavailable")
    except OSError as error:
        raise BenchmarkError(
            "BENCH_ADAPTIVE_HISTORY", "durable history store is unavailable"
        ) from error
    return store_root


def verify_history(
    root: Path, history: list[JsonValue], scope: str, *, original_store_root: str | None = None
) -> None:
    seen: set[str] = set()
    revision = 0
    for value in history:
        record = require_object(value, "history")
        if str(record["store_root"]) != (
            str(root.resolve()) if original_store_root is None else original_store_root
        ):
            raise BenchmarkError(
                "BENCH_ADAPTIVE_HISTORY", "history redirects the authenticated store"
            )
        next_revision = adaptive_integer(record["queue_revision"])
        if next_revision < revision:
            raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "prior attempts were reordered")
        revision = next_revision
        if record["outcome"] == FAILED_ATTEMPT:
            _verify_failed_history(root, record, scope, seen)
            continue
        require_exact_fields(
            record,
            frozenset(
                {
                    "result_identity",
                    "attempt_id",
                    "scope_sha256",
                    "counts",
                    "outcome",
                    "scored_set_started",
                    "change_identities",
                    "report_reference",
                    "score_summary",
                    "source_bundle",
                    "retained",
                    "queue_revision",
                    "store_root",
                    "raw_reference",
                }
            ),
            "retained prior measurement",
        )
        retained = require_object(record["retained"], "retained history")
        require_exact_fields(retained, frozenset({"raw", "report"}), "retained history")
        if any(retained[name] != record[name + "_reference"] for name in ("raw", "report")):
            raise BenchmarkError(
                "BENCH_ADAPTIVE_HISTORY", "history redirects its durable references"
            )
        documents: dict[str, JsonObject] = {}
        for name in ("raw", "report"):
            reference = require_object(retained[name], "history reference")
            path = root / validate_relative_path(str(reference["path"]), "history path")
            if file_record(root, path) != reference:
                raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "retained history bytes differ")
            documents[name] = load_json(
                path, "retained " + name, canonical=True, document_kind=name
            )
        old = documents["raw"]
        expected = history_record(
            old,
            documents["report"],
            require_object(record["report_reference"], "original reference"),
        )
        if (
            any(record[name] != item for name, item in expected.items())
            or record["scope_sha256"] != scope
            or str(record["attempt_id"]) in seen
        ):
            raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "history projection/scope/order differs")
        seen.add(str(record["attempt_id"]))
        original = require_object(record["report_reference"], "original report identity")
        actual = require_object(retained["report"], "retained report")
        if any(original[name] != actual[name] for name in ("byte_count", "sha256")):
            raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "history report identity was rewritten")


def _verify_failed_history(root: Path, record: JsonObject, scope: str, seen: set[str]) -> None:
    require_exact_fields(
        record,
        frozenset(
            {
                "result_identity",
                "attempt_id",
                "scope_sha256",
                "counts",
                "outcome",
                "scored_set_started",
                "change_identities",
                "checkpoint_reference",
                "score_summary",
                "source_bundle",
                "checkpoint_references",
                "retained",
                "queue_revision",
                "store_root",
            }
        ),
        "failed ordinary history",
    )
    original = require_array(record["checkpoint_references"], "original checkpoints")
    copies = require_array(record["retained"], "retained checkpoints")
    if not original or len(original) != len(copies):
        raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "partial checkpoints were dropped")
    markers: list[tuple[JsonObject, JsonObject]] = []
    for old, new in zip(original, copies, strict=True):
        reference = require_object(old, "original")
        copy = require_object(new, "copy")
        path = root / validate_relative_path(str(copy["path"]), "checkpoint copy")
        if file_record(root, path) != copy or any(
            copy[name] != reference[name] for name in ("byte_count", "sha256")
        ):
            raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "failed checkpoint bytes differ")
        marker = load_json(
            path, "retained failed checkpoint", canonical=True, document_kind="checkpoint"
        )
        _verify_marker(marker, record)
        markers.append((reference, marker))
    latest_reference, latest = max(
        markers, key=lambda item: adaptive_integer(item[1]["observed_ns"])
    )
    expected = checkpoint_history_record(latest, latest_reference)
    if (
        any(record[name] != value for name, value in expected.items())
        or record["scope_sha256"] != scope
        or str(record["attempt_id"]) in seen
    ):
        raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "failed attempt projection/scope differs")
    seen.add(str(record["attempt_id"]))


def _verify_marker(marker: JsonObject, record: JsonObject) -> None:
    require_exact_fields(
        marker,
        frozenset(
            {
                "scope_sha256",
                "result_identity",
                "attempt_id",
                "result_bundle",
                "change_identities",
                "event",
                "counts",
                "scored_set_started",
                "observed_ns",
                "queue_revision",
                "observations",
                "comparison",
                "predecessor",
            }
        ),
        "adaptive checkpoint",
    )
    counts = require_object(marker["counts"], "checkpoint counts")
    _verify_checkpoint_counts(counts, str(marker["event"]))
    if (
        require_object(marker["observations"], "observations")["counts"] != counts
        or marker["scored_set_started"] is not str(marker["event"]).startswith("score-")
        or any(
            marker[name] != record[name]
            for name in (
                "result_identity",
                "attempt_id",
                "scope_sha256",
                "change_identities",
                "queue_revision",
            )
        )
    ):
        raise BenchmarkError(
            "BENCH_ADAPTIVE_HISTORY", "failed attempt checkpoint scope/counts differ"
        )


def _verify_checkpoint_counts(counts: JsonObject, event: str) -> None:
    """Keep the closed time-budget forward session checkpoint count shape."""
    require_exact_fields(
        counts,
        frozenset({"session_work_limit", "warm_round_work_count", "measured_work_count"}),
        "checkpoint counts",
    )
    limit = require_integer(
        counts["session_work_limit"], 1, MAXIMUM_SESSION_FORWARD_COUNT, "session work limit"
    )
    warm, measured = counts["warm_round_work_count"], counts["measured_work_count"]
    if event.startswith("calibration-"):
        if limit == MAXIMUM_SESSION_FORWARD_COUNT and warm is None and measured is None:
            return
        raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "calibration checkpoint counts differ")
    warm_count = require_integer(warm, 1, limit, "warm round work")
    measured_count = require_integer(measured, 1, limit, "measured work")
    if warm_count + measured_count > limit:
        raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "scored checkpoint exceeds allowance")


def verify_history_census(
    metadata: JsonObject, history: list[JsonValue], current_attempt: str
) -> None:
    """The durable attempt catalog detects a dropped predecessor, even after work cleanup."""
    previous: dict[str, int] = {}
    scored: dict[str, int] = {}
    markers: dict[str, JsonObject] = {}
    comparison = metadata["comparison"]
    excluded = calibration_history_exclusion(
        require_object(comparison, "comparison") if comparison is not None else None
    )
    store_root = Path(str(metadata["history_store_root"]))
    reference = metadata["history_head"]
    seen: set[str] = set()
    while reference is not None:
        retained = require_object(reference, "durable predecessor")
        relative = validate_relative_path(str(retained["path"]), "predecessor")
        if relative in seen:
            raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "durable predecessor chain is cyclic")
        seen.add(relative)
        path = store_root / relative
        try:
            actual = file_record(store_root, path)
        except BenchmarkError as error:
            raise BenchmarkError(
                "BENCH_ADAPTIVE_HISTORY", "durable predecessor is missing"
            ) from error
        if actual != retained:
            raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "durable predecessor bytes differ")
        marker = load_json(
            path, "durable adaptive predecessor", canonical=True, document_kind="checkpoint"
        )
        if marker["scope_sha256"] != metadata["scope_sha256"]:
            raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "durable predecessor scope differs")
        identifier = str(marker["attempt_id"])
        if identifier == current_attempt or adaptive_integer(
            marker["queue_revision"]
        ) >= adaptive_integer(metadata["queue_revision"]):
            raise BenchmarkError(
                "BENCH_ADAPTIVE_HISTORY", "history includes the current or a future attempt"
            )
        if not is_excluded_comparison(marker["comparison"], excluded):
            markers.setdefault(identifier, marker)
            previous[identifier] = adaptive_integer(marker["queue_revision"])
            if marker["scored_set_started"] is True:
                scored[identifier] = previous[identifier]
        reference = marker["predecessor"]
    _verify_census_heads(previous, scored, history)
    for value in history:
        record = require_object(value, "history")
        _verify_census_projection(store_root, record, markers[str(record["attempt_id"])])


def _verify_census_projection(root: Path, record: JsonObject, marker: JsonObject) -> None:
    fields = (
        "result_identity",
        "attempt_id",
        "scope_sha256",
        "counts",
        "change_identities",
        "queue_revision",
        "scored_set_started",
    )
    if any(record[name] != marker[name] for name in fields):
        raise BenchmarkError(
            "BENCH_ADAPTIVE_HISTORY", "history differs from authenticated attempt head"
        )
    if record["outcome"] == FAILED_ATTEMPT:
        return
    references = (
        require_object(marker["published"], "published")
        if "published" in marker
        else {
            name: file_record(root, root / str(marker["result_bundle"]) / (name + ".json"))
            for name in ("raw", "report")
        }
    )
    if any(record[name + "_reference"] != references[name] for name in ("raw", "report")):
        raise BenchmarkError(
            "BENCH_ADAPTIVE_HISTORY", "history detached from its authenticated published head"
        )


def _verify_census_heads(
    previous: dict[str, int], scored: dict[str, int], history: list[JsonValue]
) -> None:
    heads = {max(previous, key=lambda identifier: previous[identifier])} if previous else set()
    if scored:
        heads.add(max(scored, key=lambda identifier: scored[identifier]))
    recorded = {str(require_object(value, "history")["attempt_id"]) for value in history}
    if recorded != heads:
        raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "a durable predecessor attempt is missing")
