"""Authenticated release-check task inputs; this owner neither generates nor chooses a task."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    require_array,
    require_exact_fields,
    require_object,
    sha256_bytes,
)
from ..runtime.route_inputs import authenticated_reference
from .artifacts import heldout_references
from .result import (
    LEARNING_STEP_COUNT,
    SHARED_INITIALIZATION_INPUT,
    ReferenceThreshold,
    coverage_pairs,
)


@dataclass(frozen=True, slots=True)
class LearningTask:
    """The reference's initial state, the unseen batches and an optional supplied pass mark."""

    reference_initial_state: JsonObject
    heldout_batches: tuple[JsonObject, ...]
    threshold: ReferenceThreshold | None = None


def _loss_number(value: object) -> float:
    if not isinstance(value, (float, int)) or isinstance(value, bool):
        raise BenchmarkError("BENCH_LEARNING_THRESHOLD", "loss threshold must be a number")
    return float(value)


def load_task(path: Path) -> LearningTask:
    """Read and validate one authenticated learning-task descriptor."""
    document = load_json(path, "learning task")
    require_exact_fields(
        document,
        frozenset({"schema", "reference_initial_state", "heldout_batches", "threshold"}),
        "learning task",
    )
    if document["schema"] != "kamerton.learning-task/v1":
        raise BenchmarkError("BENCH_LEARNING_TASK", "learning task version is unsupported")
    threshold = None
    if document["threshold"] is not None:
        values = require_object(document["threshold"], "threshold")
        accuracy_fields = frozenset({"reference_accuracy", "minimum_reference_accuracy"})
        present_accuracy = accuracy_fields & set(values)
        if present_accuracy and present_accuracy != accuracy_fields:
            raise BenchmarkError(
                "BENCH_LEARNING_THRESHOLD",
                "reference accuracy threshold fields must appear together",
            )
        require_exact_fields(
            values,
            frozenset({"reference_loss", "guess_loss", "maximum_loss", "reference_record"})
            | present_accuracy,
            "threshold",
        )
        threshold = ReferenceThreshold(
            reference_loss=_loss_number(values["reference_loss"]),
            guess_loss=_loss_number(values["guess_loss"]),
            maximum_loss=_loss_number(values["maximum_loss"]),
            reference_record=require_object(
                values["reference_record"], "reference threshold record"
            ),
            reference_accuracy=(
                _loss_number(values["reference_accuracy"])
                if "reference_accuracy" in values
                else None
            ),
            minimum_reference_accuracy=(
                _loss_number(values["minimum_reference_accuracy"])
                if "minimum_reference_accuracy" in values
                else None
            ),
        )
        threshold.validate()
    return LearningTask(
        reference_initial_state=require_object(
            document["reference_initial_state"], "reference initial state"
        ),
        heldout_batches=tuple(
            require_object(row, "held-out batch")
            for row in require_array(document["heldout_batches"], "held-out batches")
        ),
        threshold=threshold,
    )


def validate_task(root: Path, profile: JsonObject, task: LearningTask) -> None:
    """Admit the complete task before any engine call; no window or seed is substituted."""
    workload = require_object(profile["workload_configuration"], "workload")
    optimizer = require_object(profile["optimizer_configuration"], "optimizer")
    if (workload.get("loss_identity"), optimizer.get("optimizer_variant")) not in coverage_pairs():
        raise BenchmarkError(
            "BENCH_LEARNING_COVERAGE", "loss/optimizer pair is outside the release check"
        )
    steps = [require_object(value, "step") for value in require_array(profile["steps"], "steps")]
    if len(steps) != LEARNING_STEP_COUNT:
        raise BenchmarkError(
            "BENCH_LEARNING_STEPS", "release check needs exactly 128 ordered steps"
        )
    inputs = [require_object(step["input"], "training input")["sha256"] for step in steps]
    if len(set(inputs)) != len(inputs):
        raise BenchmarkError("BENCH_LEARNING_TASK", "training batches must never repeat")
    seed = parse_json_bytes(
        authenticated_reference(root, require_object(profile["initialization_input"], "seed")),
        "shared initialization",
    )
    if seed != SHARED_INITIALIZATION_INPUT:
        raise BenchmarkError("BENCH_LEARNING_START", "release check requires the shared start")
    heldout_references(root, profile, task.heldout_batches)
    for value in task.reference_initial_state.values():
        authenticated_reference(root, require_object(value, "reference initial state"))
    if task.threshold is not None:
        _validate_threshold(root, profile, task.threshold, list(task.heldout_batches))


def _validate_threshold(
    root: Path, profile: JsonObject, threshold: ReferenceThreshold, heldout: list[JsonValue]
) -> None:
    """The pass mark must name this exact workload and these exact unseen batches."""
    threshold.validate()
    record = parse_json_bytes(
        authenticated_reference(root, threshold.reference_record), "reference threshold"
    )
    expected = threshold.record_document(sha256_bytes(canonical_json_bytes(profile)), heldout)
    if record != expected:
        raise BenchmarkError("BENCH_LEARNING_THRESHOLD", "reference threshold record differs")


def training_residency_status(capabilities: JsonObject, execution: JsonObject) -> str:
    """The exact public status; a missing, repeated or unknown row is never not_started."""
    rows = [
        require_object(value, "residency")
        for value in require_array(capabilities["training_state_residency"], "residency")
        if require_object(value, "residency").get("resolved_execution") == execution
    ]
    if len(rows) != 1:
        raise BenchmarkError(
            "BENCH_LEARNING_CAPABILITY", "exact training status is missing or ambiguous"
        )
    status = rows[0].get("status")
    if status not in {"implemented", "not_started"}:
        raise BenchmarkError("BENCH_LEARNING_CAPABILITY", "unknown public training status")
    return str(status)
