"""Durable partial-attempt custody; failed work never becomes numerical evidence."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from time import perf_counter_ns
from typing import TYPE_CHECKING, NamedTuple

from ..forward_session.parameters import SESSION_TIMING_SCOPE
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    read_regular_file,
    require_exact_fields,
    require_object,
)
from ..storage.artifacts import file_record
from .adaptive_parameters import FAILED_ATTEMPT, measurement_metadata, retained_counts

if TYPE_CHECKING:
    from ..measurement.measurement_execution import MeasurementContext
    from ..storage.store import FileStore


class CheckpointWriter(NamedTuple):
    write: Callable[[str, JsonObject], None]
    predecessor: JsonObject | None


def checkpoint_writer(
    context: MeasurementContext, identity: str, identities: JsonObject, revision: JsonValue
) -> CheckpointWriter:
    durable = context.store.attempts_path / "adaptive" / identity
    previous = latest_checkpoint(attempt_heads(context.store.root, identity))
    predecessor = file_record(context.store.root, previous) if previous is not None else None

    def checkpoint(event: str, observations: JsonObject) -> None:
        nonlocal previous
        marker: JsonObject = {
            "scope_sha256": identity,
            "result_identity": context.expected["result_identity"],
            "attempt_id": context.attempt_id,
            "result_bundle": (
                context.store.result_path(
                    str(context.expected["job_id"]), str(context.expected["cell_id"])
                )
                / ("result-" + str(context.expected["result_identity"]))
            )
            .relative_to(context.store.root)
            .as_posix(),
            "change_identities": identities,
            "event": event,
            "counts": observations["counts"],
            "scored_set_started": event.startswith("score-"),
            "observed_ns": perf_counter_ns(),
            "queue_revision": revision,
            "observations": observations,
            "comparison": context.adaptive_context,
            "predecessor": file_record(context.store.root, previous)
            if previous is not None
            else None,
        }
        # Durable create-once attempt custody does not depend on work/*.incomplete.
        context.store.create_once_json(
            context.bundle / "adaptive-checkpoints" / (event + ".json"),
            marker,
            document_kind="checkpoint",
        )
        previous = durable / context.attempt_id / (event + ".json")
        context.store.create_once_json(previous, marker, document_kind="checkpoint")

    return CheckpointWriter(checkpoint, predecessor)


def checkpoint_history_record(marker: JsonObject, reference: JsonObject) -> JsonObject:
    return {
        "result_identity": marker["result_identity"],
        "attempt_id": marker["attempt_id"],
        "scope_sha256": marker["scope_sha256"],
        "counts": marker["counts"],
        "outcome": FAILED_ATTEMPT,
        "scored_set_started": marker["scored_set_started"],
        "change_identities": marker["change_identities"],
        "queue_revision": marker["queue_revision"],
        "checkpoint_reference": reference,
        "score_summary": {
            "qualification": "unqualified",
            "precision": None,
            "comparisons": None,
            "timing_scope": SESSION_TIMING_SCOPE,
            "measurement_claim": "none",
            "publication_eligible": False,
        },
    }


def attempt_heads(root: Path, scope: str) -> list[tuple[Path, JsonObject]]:
    """Read only this execution scope's durable catalog, not every queued job or result."""
    heads: list[tuple[Path, JsonObject]] = []
    for bundle in sorted((root / "attempts/adaptive" / scope).glob("*")):
        markers = [
            (
                path,
                load_json(path, "adaptive checkpoint", canonical=True, document_kind="checkpoint"),
            )
            for path in bundle.glob("*.json")
        ]
        if markers:
            heads.append(max(markers, key=lambda item: int(str(item[1]["observed_ns"]))))
    return heads


def latest_checkpoint(heads: list[tuple[Path, JsonObject]]) -> Path | None:
    return (
        max(
            heads,
            key=lambda item: (
                int(str(item[1]["queue_revision"])),
                int(str(item[1]["observed_ns"])),
            ),
        )[0]
        if heads
        else None
    )


def record_adaptive_completion(store: FileStore, raw: JsonObject, bundle: Path) -> None:
    """An immutable completion marker locates the published result for this exact attempt."""
    metadata = measurement_metadata(raw)
    counts = retained_counts(raw)
    directory = (
        store.attempts_path
        / "adaptive"
        / str(metadata["scope_sha256"])
        / str(metadata["attempt_id"])
    )
    predecessors = [
        (path, load_json(path, "checkpoint", canonical=True, document_kind="checkpoint"))
        for path in directory.glob("*.json")
    ]
    previous = (
        max(predecessors, key=lambda item: int(str(item[1]["observed_ns"])))[0]
        if predecessors
        else None
    )
    store.create_once_json(
        directory / "published.json",
        {
            "scope_sha256": metadata["scope_sha256"],
            "result_identity": raw["result_identity"],
            "attempt_id": metadata["attempt_id"],
            "result_bundle": bundle.relative_to(store.root).as_posix(),
            "change_identities": metadata["change_identities"],
            "event": "score-published"
            if metadata["scored_set_started"] is True
            else "calibration-published",
            "counts": counts,
            "scored_set_started": metadata["scored_set_started"],
            "observed_ns": perf_counter_ns(),
            "queue_revision": metadata["queue_revision"],
            "observations": {"counts": counts},
            "comparison": metadata["comparison"],
            "predecessor": file_record(store.root, previous)
            if previous is not None
            else metadata["history_head"],
            "published": {
                name: file_record(store.root, bundle / (name + ".json"))
                for name in ("raw", "report", "profile")
            },
        },
    )


def _time_budget_checkpoints(metadata: JsonObject) -> dict[str, JsonObject]:
    """Calibration started (and finished when it ran), then the scored set when it started."""
    expected: dict[str, JsonObject] = {
        "calibration-started": {"counts": metadata["calibration_counts"]}
    }
    if metadata["calibration"] is not None:
        expected["calibration-finished"] = require_object(metadata["calibration"], "calibration")
    if metadata["scored_set_started"] is True:
        counts = require_object(metadata["frozen"], "frozen")["counts"]
        expected["score-started"] = {"counts": counts, "intervals": []}
        expected["score-finished"] = {"counts": counts, "intervals": metadata["intervals"]}
    return expected


def _expected_checkpoints(raw: JsonObject) -> dict[str, JsonObject]:
    if "forward_session" not in raw:
        raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "session checkpoint metadata is absent")
    return _time_budget_checkpoints(measurement_metadata(raw))


def verify_checkpoints(root: Path, raw: JsonObject, *, store_root: Path) -> None:
    metadata = measurement_metadata(raw)
    expected = _expected_checkpoints(raw)
    actual = {path.stem for path in (root / "adaptive-checkpoints").glob("*.json")}
    if actual != set(expected):
        raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "adaptive durable checkpoints were dropped")
    if actual:
        first = min(
            (
                load_json(
                    root / "adaptive-checkpoints" / (event + ".json"),
                    "checkpoint",
                    canonical=True,
                    document_kind="checkpoint",
                )
                for event in actual
            ),
            key=lambda marker: int(str(marker["observed_ns"])),
        )
        if first["predecessor"] != metadata["history_head"]:
            raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "recorded history snapshot head differs")
    for event, observations in expected.items():
        marker = load_json(
            root / "adaptive-checkpoints" / (event + ".json"),
            "checkpoint",
            canonical=True,
            document_kind="checkpoint",
        )
        _verify_checkpoint_custody(root, store_root, marker, event)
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
        if (
            marker["observations"] != observations
            or marker["counts"] != observations["counts"]
            or marker["scored_set_started"] is not event.startswith("score-")
            or marker["event"] != event
            or marker["result_identity"] != raw["result_identity"]
            or marker["comparison"] != metadata["comparison"]
            or any(
                marker[name] != metadata[name]
                for name in ("scope_sha256", "change_identities", "queue_revision", "attempt_id")
            )
        ):
            raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "adaptive checkpoint projection changed")
        predecessor = marker["predecessor"]
        if predecessor is not None:
            reference = require_object(predecessor, "predecessor")
            try:
                predecessor_identity = file_record(store_root, store_root / str(reference["path"]))
            except BenchmarkError as error:
                raise BenchmarkError(
                    "BENCH_ADAPTIVE_HISTORY", "durable predecessor is missing"
                ) from error
            if predecessor_identity != reference:
                raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "durable predecessor bytes changed")


def _verify_checkpoint_custody(
    root: Path, store_root: Path, marker: JsonObject, event: str
) -> None:
    durable = (
        store_root
        / "attempts/adaptive"
        / str(marker["scope_sha256"])
        / str(marker["attempt_id"])
        / (event + ".json")
    )
    try:
        if read_regular_file(durable) != read_regular_file(
            root / "adaptive-checkpoints" / (event + ".json")
        ):
            raise BenchmarkError(
                "BENCH_ADAPTIVE_HISTORY", "local checkpoint detached from durable custody"
            )
    except BenchmarkError as error:
        raise BenchmarkError(
            "BENCH_ADAPTIVE_HISTORY", "current attempt durable checkpoint is missing or changed"
        ) from error
