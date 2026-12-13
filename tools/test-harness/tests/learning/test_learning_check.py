"""The release learning check judges held-out loss; fake routes never stand for engines."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.learning import check as learning_check
from kamerton_benchmark.learning.check import run_learning_check
from kamerton_benchmark.learning.result import LEARNING_STEP_COUNT
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.publication.same_computation import child_affinity
from kamerton_benchmark.publication.tuning_phase import FILL_RECORD
from publication.tuning_fill_support import launch, launch_repository, tune

from learning.learning_task_support import LearningBank


def test_should_pass_when_fake_route_learns_the_teacher_task(learning_bank: LearningBank) -> None:
    # Given: a fake route that fits the linear teacher and a midpoint pass mark.
    bank = learning_bank
    # When: the check trains once and evaluates the unseen batches.
    result = run_learning_check(bank.invocation, bank.task)
    # Then: its own held-out loss is below the pass mark, retained with every phase.
    assert result["status"] == "passed"
    assert bank.route.calls == ["capabilities", "init", "train", "forward", "forward"]
    assert cast(float, result["mean_heldout_loss"]) < bank.teacher.guess_loss / 2
    assert len(cast(list[float], result["train_step_losses"])) == LEARNING_STEP_COUNT
    assert result["route_verification"] == [
        {"kind": "TEST_ONLY_route_check", "log_directory": "route-before", "run_completed": False},
        {"kind": "TEST_ONLY_route_check", "log_directory": "route-after", "run_completed": True},
    ]
    assert bank.result_document() == result


def _with_prepared_route_check(
    bank: LearningBank, monkeypatch: pytest.MonkeyPatch, verify_launch: Callable[..., None]
) -> learning_check.LearningInvocation:
    """The bank's invocation with the harness's own prepared-route check.

    The fake route has no runtime to probe, so the route inputs pass and ``verify_launch``
    stands for the launch recheck.
    """
    monkeypatch.setattr(learning_check, "reverify_route_inputs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(learning_check, "verify_bound_launch", verify_launch)
    invocation = bank.invocation
    return dataclasses.replace(
        invocation,
        verify_route=learning_check.prepared_route_check(
            bank.root, invocation.route_binding, invocation.storage.store, 10
        ),
    )


def test_should_recheck_the_prepared_route_on_both_sides_when_the_segment_may_be_a_fill(
    learning_bank: LearningBank, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the harness's prepared-route check, its launch rechecks recorded.
    rechecks: list[tuple[str, bool]] = []

    def record(
        _root: Path, _binding: JsonObject, probe_directory: Path, *, run_completed: bool
    ) -> None:
        rechecks.append((probe_directory.name, run_completed))

    invocation = _with_prepared_route_check(learning_bank, monkeypatch, record)
    # When: the check runs its segment.
    run_learning_check(invocation, learning_bank.task)
    # Then: only the recheck after the completed segment may refuse an untimed tuning fill.
    assert rechecks == [("route-before", False), ("route-after", True)]


def _tuning_launch_bank(
    bank: LearningBank, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> learning_check.LearningInvocation:
    """The fake route, rechecked by the real verifier of an untimed JAX launch under tuning.

    The fake tunes one saved choice when it is asked to train, as the engine fills its store.
    """
    fill, _child, _fields = launch(
        tmp_path, monkeypatch, "python-jax-gpu", "tuning", measured=False
    )

    def verify_tuning_launch(
        _root: Path, _binding: JsonObject, probe_directory: Path, *, run_completed: bool
    ) -> None:
        measurement_routes.verify_live_same_computation(
            launch_repository(tmp_path), fill, probe_directory, run_completed=run_completed
        )

    answer = bank.route.execute

    def tune_when_training(
        relative_work_directory: str,
        timeout_seconds: int,
        operation: str = "capabilities",
        *,
        measure: bool | None = None,
        deadline_ns: int | None = None,
    ) -> JsonObject:
        if operation == "train":
            tune(tmp_path, fill)
        return answer(
            relative_work_directory,
            timeout_seconds,
            operation,
            measure=measure,
            deadline_ns=deadline_ns,
        )

    monkeypatch.setattr(bank.route, "execute", tune_when_training)
    return _with_prepared_route_check(bank, monkeypatch, verify_tuning_launch)


def test_should_keep_the_zero_step_reason_when_a_tuning_launch_trains_nothing(
    learning_bank: LearningBank, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: an untimed JAX tuning launch whose route only answers capabilities.
    invocation = _tuning_launch_bank(learning_bank, monkeypatch, tmp_path)
    learning_bank.route.training_status = "not_started"
    # When: the check considers the route.
    result = run_learning_check(invocation, learning_bank.task)
    # Then: it is not tested for its own reason, and no fill receipt is written.
    assert result["status"] == "not_tested"
    assert result["reason"] == "public_route_cannot_train" and result["step_count"] == 0
    assert learning_bank.route.calls == ["capabilities"]
    assert not (invocation.storage.directory / "route-after" / FILL_RECORD).exists()


@pytest.mark.parametrize(
    ("refusal", "code"),
    (
        pytest.param(
            ("train", "software_managed_shared_memory_route_present", 5),
            "BENCH_TUNING_CHOICES_CHANGED",
            id="refused-part-way",
        ),
        pytest.param(None, "BENCH_TUNING_FILL", id="completed-fill"),
    ),
)
def test_should_write_a_fill_receipt_only_when_the_tuning_segment_completes(
    learning_bank: LearningBank,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    refusal: tuple[str, str, int] | None,
    code: str,
) -> None:
    # Given: an untimed JAX tuning launch whose training tunes a choice, then is refused part
    # way or completes the segment.
    invocation = _tuning_launch_bank(learning_bank, monkeypatch, tmp_path)
    learning_bank.route.refusal = refusal
    # When: the check runs its segment.
    with pytest.raises(BenchmarkError) as failure:
        run_learning_check(invocation, learning_bank.task)
    # Then: a refused segment is refused as changed choices without a receipt; only the
    # completed fill retains its receipt. Neither is a checked result.
    assert failure.value.code == code
    receipt = invocation.storage.directory / "route-after" / FILL_RECORD
    assert receipt.exists() is (refusal is None)
    assert learning_bank.result_document()["status"] == "failed"


def test_should_refuse_completed_tuning_segment_without_receipt_when_cpu_set_changes(
    learning_bank: LearningBank, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: an untimed JAX tuning launch whose live CPU set changes while its segment trains.
    invocation = _tuning_launch_bank(learning_bank, monkeypatch, tmp_path)
    shifted = [max(child_affinity()) + 1]
    original_verify = invocation.verify_route

    def verify_with_shifted_after(log_directory: Path, *, run_completed: bool) -> JsonObject:
        if run_completed:
            monkeypatch.setattr(measurement_routes, "child_affinity", lambda: shifted)
        return original_verify(log_directory, run_completed=run_completed)

    invocation = dataclasses.replace(invocation, verify_route=verify_with_shifted_after)
    # When: the check completes its segment and rechecks the route.
    with pytest.raises(BenchmarkError, match="execution settings changed") as failure:
        run_learning_check(invocation, learning_bank.task)
    # Then: the changed CPU set is refused as BENCH_SAME_COMPUTATION with no fill receipt.
    assert failure.value.code == "BENCH_SAME_COMPUTATION"
    assert not (invocation.storage.directory / "route-after" / FILL_RECORD).exists()
    recorded = learning_bank.result_document()
    assert recorded["status"] == "failed"
    assert cast(JsonObject, recorded["error"])["code"] == "BENCH_SAME_COMPUTATION"


def test_should_fail_when_fake_route_never_moves_from_its_start(stalled_bank: LearningBank) -> None:
    # Given: a fake route whose training returns its unchanged starting weights.
    bank = stalled_bank
    # When: the same complete segment runs.
    result = run_learning_check(bank.invocation, bank.task)
    # Then: successful process exits earn nothing; the unseen-data loss fails the pass mark.
    assert result["status"] == "failed"
    assessment = cast(JsonObject, result["assessment"])
    assert assessment["passed"] is False
    assert cast(float, result["mean_heldout_loss"]) > bank.teacher.guess_loss
    assert result["training_qualification"] is False


def test_should_keep_observation_unjudged_when_no_pass_mark_is_supplied(
    learning_bank: LearningBank,
) -> None:
    # Given: the same learning route, but the task carries no supplied pass mark.
    task = dataclasses.replace(learning_bank.task, threshold=None)
    # When: the check runs.
    result = run_learning_check(learning_bank.invocation, task)
    # Then: the loss is retained but never credited as a pass.
    assert result["status"] == "observed_unjudged" and result["assessment"] is None


def test_should_report_not_tested_when_route_cannot_train(learning_bank: LearningBank) -> None:
    # Given: authenticated capabilities that report training as not started.
    learning_bank.route.training_status = "not_started"
    # When: the check considers the route.
    result = run_learning_check(learning_bank.invocation, learning_bank.task)
    # Then: nothing is initialized or trained, and the route is neither failed nor passed.
    assert result["status"] == "not_tested"
    assert result["reason"] == "public_route_cannot_train" and result["step_count"] == 0
    assert learning_bank.route.calls == ["capabilities"]


def test_should_report_not_tested_when_refusal_joins_an_advertised_false_predicate(
    learning_bank: LearningBank,
) -> None:
    # Given: training refuses with exit 5, naming a predicate the route advertises as false.
    learning_bank.route.refusal = ("train", "software_managed_shared_memory_route_present", 5)
    # When: the check runs.
    result = run_learning_check(learning_bank.invocation, learning_bank.task)
    # Then: the joined honest refusal is not tested, with its evidence and zero completed steps.
    assert result["status"] == "not_tested"
    assert result["reason"] == "public_pair_capability_refused" and result["step_count"] == 0
    evidence = cast(JsonObject, result["refusal_evidence"])
    assert evidence["refusal_phase"] == "train"
    assert learning_bank.route.calls == ["capabilities", "init", "train"]


@pytest.mark.parametrize(
    "predicate, exit_code, code",
    (
        pytest.param("bf16.type_present", 5, "BENCH_LEARNING_REFUSAL", id="contradicts-true"),
        pytest.param(
            "software_managed_shared_memory_route_present", 3, "BENCH_ENGINE_EXIT", id="crash"
        ),
    ),
)
def test_should_retain_failure_when_training_stops_without_a_joined_refusal(
    learning_bank: LearningBank, predicate: str, exit_code: int, code: str
) -> None:
    # Given: an exit-5 refusal of a predicate advertised true, or a non-refusal exit.
    learning_bank.route.refusal = ("train", predicate, exit_code)
    # When: the check runs.
    with pytest.raises(BenchmarkError) as failure:
        run_learning_check(learning_bank.invocation, learning_bank.task)
    # Then: it fails rather than being relabelled not tested, and no evaluation runs.
    assert failure.value.code == code
    assert learning_bank.result_document()["status"] == "failed"
    assert "forward" not in learning_bank.route.calls


@pytest.mark.parametrize(
    "role",
    (
        pytest.param("initial_parameters", id="parameters"),
        pytest.param("initial_optimizer_state_tensorpack", id="moments-and-ages"),
        pytest.param("initialization_record", id="lineage"),
        pytest.param("initial_neuron_reset_ledger", id="ledger"),
        pytest.param("initial_optimizer_state", id="descriptor"),
    ),
)
def test_should_refuse_before_step_one_when_any_initial_member_differs(
    learning_bank: LearningBank, role: str
) -> None:
    # Given: one changed member of the route's own initial state.
    learning_bank.route.initial_mutation = role
    # When: the shared start is compared before any training request exists.
    with pytest.raises(BenchmarkError) as refusal:
        run_learning_check(learning_bank.invocation, learning_bank.task)
    # Then: that member is named and no step is launched.
    assert refusal.value.code == "BENCH_LEARNING_START" and role in str(refusal.value)
    assert learning_bank.route.calls == ["capabilities", "init"]
