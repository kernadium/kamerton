"""An inadmissible release task or pass mark is refused before any engine call."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_object,
)
from kamerton_benchmark.learning.check import run_learning_check
from kamerton_benchmark.learning.result import ReferenceThreshold
from kamerton_benchmark.learning.task import load_task, training_residency_status

from learning.learning_fake_route import FAKE_EXECUTION
from learning.learning_task_support import LearningBank, midpoint_threshold, retain


def _replace_profile(bank: LearningBank, profile: JsonObject) -> LearningBank:
    reference = retain(bank.root, "source/changed-workload.json", canonical_json_bytes(profile))
    cell = dataclasses.replace(bank.teacher.cell, training_profile=reference)
    return dataclasses.replace(bank, invocation=dataclasses.replace(bank.invocation, cell=cell))


def _changed_task(bank: LearningBank, change: str) -> LearningBank:
    steps = require_array(bank.teacher.profile["steps"], "steps")
    if change == "short-window":
        return _replace_profile(bank, bank.teacher.profile | {"steps": steps[:-1]})
    if change == "long-window":
        return _replace_profile(bank, bank.teacher.profile | {"steps": [*steps, steps[0]]})
    if change == "repeated-batch":
        return _replace_profile(bank, bank.teacher.profile | {"steps": [steps[0], *steps[:-1]]})
    if change == "other-seed":
        payload = canonical_json_bytes({"parameter_seed": "0x0000000000000020"})
        seed = retain(bank.root, "source/other-seed.json", payload)
        return _replace_profile(bank, bank.teacher.profile | {"initialization_input": seed})
    task = dataclasses.replace(bank.task, heldout_batches=(require_object(steps[3], "step"),))
    return dataclasses.replace(bank, task=task)


@pytest.mark.parametrize(
    "change, code",
    (
        pytest.param("short-window", "BENCH_SCHEMA_TYPE", id="short-window"),
        pytest.param("long-window", "BENCH_LEARNING_STEPS", id="long-window"),
        pytest.param("repeated-batch", "BENCH_LEARNING_TASK", id="repeated-batch"),
        pytest.param("other-seed", "BENCH_LEARNING_START", id="other-seed"),
        pytest.param("heldout-is-training", "BENCH_LEARNING_HELDOUT", id="heldout-is-training"),
    ),
)
def test_should_refuse_before_initialization_when_task_is_not_the_release_task(
    learning_bank: LearningBank, change: str, code: str
) -> None:
    # Given: one changed window, batch order, shared seed or unseen batch.
    bank = _changed_task(learning_bank, change)
    # When: task admission runs.
    with pytest.raises(BenchmarkError) as refusal:
        run_learning_check(bank.invocation, bank.task)
    # Then: only discovery ran; no initialization, training or evaluation is launched.
    assert refusal.value.code == code
    assert bank.route.calls == ["capabilities"]


def test_should_refuse_pass_mark_when_its_record_names_another_workload(
    learning_bank: LearningBank,
) -> None:
    # Given: a well-formed pass mark whose retained record names a different workload.
    task = midpoint_threshold(learning_bank.root, learning_bank.teacher, workload="a" * 64)
    # When: the pass mark is joined to this exact task.
    with pytest.raises(BenchmarkError) as refusal:
        run_learning_check(learning_bank.invocation, task)
    # Then: an unrelated reference cannot judge this route, and nothing is initialized.
    assert refusal.value.code == "BENCH_LEARNING_THRESHOLD"
    assert learning_bank.route.calls == ["capabilities"]


@pytest.mark.parametrize(
    "values",
    (
        pytest.param((0.5, 1.0, 1.0), id="mark-not-below-guess"),
        pytest.param((0.6, 1.0, 0.5), id="mark-below-reference"),
        pytest.param((0.1, float("nan"), 0.5), id="non-finite-guess"),
    ),
)
def test_should_refuse_pass_mark_when_it_is_not_clearly_below_the_guess(
    values: tuple[float, float, float],
) -> None:
    # Given: a pass mark that does not sit between the reference loss and the guess.
    threshold = ReferenceThreshold(*values, reference_record={})
    # When: it is validated.
    with pytest.raises(BenchmarkError) as refusal:
        threshold.validate()
    # Then: it is refused rather than reinterpreted.
    assert refusal.value.code == "BENCH_LEARNING_THRESHOLD"


@pytest.mark.parametrize(
    "rows",
    (
        pytest.param([], id="missing-row"),
        pytest.param([{"resolved_execution": FAKE_EXECUTION, "status": "unknown"}], id="unknown"),
        pytest.param(
            [{"resolved_execution": FAKE_EXECUTION, "status": "not_started"}] * 2, id="repeated"
        ),
    ),
)
def test_should_refuse_training_status_when_it_is_not_one_explicit_public_answer(
    rows: list[JsonObject],
) -> None:
    # Given: capabilities without exactly one known training status for the route.
    capabilities: JsonObject = {"training_state_residency": list(rows)}
    # When: the training status is read.
    with pytest.raises(BenchmarkError) as refusal:
        training_residency_status(capabilities, FAKE_EXECUTION)
    # Then: a malformed answer is a failure, never a quiet not tested.
    assert refusal.value.code == "BENCH_LEARNING_CAPABILITY"


@pytest.mark.parametrize(
    ("extra", "accepted"),
    (
        pytest.param(
            {"reference_accuracy": 0.85, "minimum_reference_accuracy": 0.75},
            True,
            id="valid-accuracy-pair",
        ),
        pytest.param(
            {"reference_accuracy": 0.85},
            False,
            id="missing-minimum-accuracy",
        ),
        pytest.param(
            {"reference_accuracy": 0.70, "minimum_reference_accuracy": 0.75},
            False,
            id="below-minimum-accuracy",
        ),
        pytest.param(
            {"reference_accuracy": 1.05, "minimum_reference_accuracy": 0.75},
            False,
            id="accuracy-above-one",
        ),
    ),
)
def test_should_validate_reference_accuracy_threshold_fields_when_loading_task(
    tmp_path: Path,
    extra: dict[str, object],
    accepted: bool,
) -> None:
    # Given: a task descriptor whose threshold carries optional or malformed accuracy metadata.
    task_path = tmp_path / "task.json"
    task_path.write_text(
        json.dumps(
            {
                "schema": "kamerton.learning-task/v1",
                "reference_initial_state": {},
                "heldout_batches": [],
                "threshold": {
                    "reference_loss": 0.2,
                    "guess_loss": 1.0,
                    "maximum_loss": 0.5,
                    "reference_record": {},
                    **extra,
                },
            }
        ),
        encoding="utf-8",
    )
    # When: loading the persisted task descriptor.
    # Then: valid pairs round-trip cleanly while partial or out-of-range pairs refuse.
    if accepted:
        loaded = load_task(task_path)
        assert loaded.threshold is not None
        assert loaded.threshold.reference_accuracy == extra["reference_accuracy"]
        assert loaded.threshold.minimum_reference_accuracy == extra["minimum_reference_accuracy"]
    else:
        with pytest.raises(BenchmarkError) as refusal:
            load_task(task_path)
        assert refusal.value.code == "BENCH_LEARNING_THRESHOLD"
