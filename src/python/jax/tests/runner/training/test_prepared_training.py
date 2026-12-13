"""Current train lifetimes with explicit CPU standing; never GPU qualification."""

import json
from pathlib import Path
from typing import Never

import pytest
from kamerton_canonical.runner.protocol.request_records import parse_request

from kamerton_jax.runner._ordinary_admission import OrdinaryAdmission
from kamerton_jax.runner._ordinary_publication import OrdinaryPublication
from kamerton_jax.runner.training import ordinary_training, prepared_training
from kamerton_jax.runner.training._training_execution import (
    ResidentTrainingState,
    capture_resident_state,
    execute_resident_training,
)
from kamerton_jax.runner.training._training_inputs import (
    TrainingBatch,
    TrainingInputs,
    admit_training,
    authenticate_training_inputs,
)
from kamerton_jax.runner.training.prepared_training import PreparedTraining
from kamerton_jax.runner.training.training_step import TrainingStepResult
from runner.graph.test_current_ordinary_graph import _standing
from runner.training.test_current_ordinary_training import (
    TrainingSettings,
    _initial,
    _observed_program_closures,
    _training_document,
)


@pytest.fixture
def admitted_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[OrdinaryAdmission, TrainingInputs]:
    """Reuse authenticated finite BF16 inputs under the existing explicit CPU standing."""
    _standing(monkeypatch)
    document = _training_document(
        tmp_path,
        _initial(tmp_path, "adamw32"),
        verb="train",
        settings=TrainingSettings(compute="bf16", steps=3),
    )
    request = parse_request(json.dumps(document).encode())
    publication = OrdinaryPublication(
        request.output_directory, tmp_path, tmp_path / "trained/report.json"
    )
    admission = admit_training(request, tmp_path, publication)
    return admission, authenticate_training_inputs(request, admission, tmp_path)


class WhenPreparedTrainingRetainsItsOwnState:
    def should_match_finite_bf16_training_and_capture_inside_the_live_program_owner(
        self,
        admitted_training: tuple[OrdinaryAdmission, TrainingInputs],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one authenticated sequence and a real capture checked before disposal.
        admission, inputs = admitted_training
        closed = _observed_program_closures(monkeypatch)

        def capture(
            admission: OrdinaryAdmission,
            inputs: TrainingInputs,
            resident: ResidentTrainingState,
            *,
            step_count: int,
        ) -> dict[str, bytes]:
            resident.programs.require_open()
            return capture_resident_state(admission, inputs, resident, step_count=step_count)

        monkeypatch.setattr(prepared_training, "capture_resident_state", capture)
        expected = ordinary_training._execute_training(admission, inputs)
        # When: a separate ordinary lifetime advances the same sequence in unequal ranges.
        with PreparedTraining(admission, inputs) as prepared:
            prepared.run(1)
            prepared.run(2)
            actual = prepared.finish()
        # Then: state bytes, generations, loss and step provenance agree, and both owners closed.
        assert actual == expected
        assert len(closed) == 2
        for owner in closed:
            with pytest.raises(RuntimeError, match="closed"):
                owner.require_open()

    def should_refuse_early_capture_invalid_ranges_and_reuse_after_finalization_or_close(
        self, admitted_training: tuple[OrdinaryAdmission, TrainingInputs]
    ) -> None:
        # Given: a private lifetime with its complete original allowance.
        with PreparedTraining(*admitted_training) as prepared:
            # When: finalization or a range would bypass that allowance.
            with pytest.raises(ValueError, match="complete admitted"):
                prepared.finish()
            for count in (0, True, prepared.work_limit + 1):
                with pytest.raises(ValueError, match="remaining admitted"):
                    prepared.run(count)
            prepared.run(prepared.work_limit)
            prepared.finish()
            # Then: successful finalization and later disposal are both terminal.
            with pytest.raises(RuntimeError, match="finalized"):
                prepared.run(1)
            with pytest.raises(RuntimeError, match="finalized"):
                prepared.finish()
        with pytest.raises(RuntimeError, match="closed"):
            prepared.run(1)

    def should_close_without_allowing_retry_after_a_partly_completed_range_fails(
        self,
        admitted_training: tuple[OrdinaryAdmission, TrainingInputs],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: real first-step work followed by a failure before the second step.
        attempted = 0

        def fail_second(
            admission: OrdinaryAdmission,
            inputs: TrainingInputs,
            resident: ResidentTrainingState,
            batch: TrainingBatch,
        ) -> TrainingStepResult:
            nonlocal attempted
            attempted += 1
            if attempted == 2:
                raise RuntimeError("planted second-step failure")
            return execute_resident_training(admission, inputs, resident, batch)

        monkeypatch.setattr(prepared_training, "execute_resident_training", fail_second)
        closed = _observed_program_closures(monkeypatch)
        # When: one range partially advances before failing.
        with PreparedTraining(*admitted_training) as prepared:
            with pytest.raises(RuntimeError, match="second-step"):
                prepared.run(2)
            # Then: neither retry nor final-state capture can treat the partial range as fresh.
            with pytest.raises(RuntimeError, match="closed"):
                prepared.run(1)
            with pytest.raises(RuntimeError, match="closed"):
                prepared.finish()
        assert attempted == 2 and len(closed) == 1

    def should_close_when_abandoned_without_capturing_or_publishing_state(
        self,
        admitted_training: tuple[OrdinaryAdmission, TrainingInputs],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a capture hook that must not be invoked by cleanup.
        def forbidden_capture(*_arguments: object, **_keywords: object) -> Never:
            pytest.fail("cleanup captured a partial state")

        monkeypatch.setattr(prepared_training, "capture_resident_state", forbidden_capture)
        closed = _observed_program_closures(monkeypatch)
        # When: an incomplete lifetime is abandoned.
        with PreparedTraining(*admitted_training):
            pass
        # Then: only owner cleanup occurred.
        assert len(closed) == 1
