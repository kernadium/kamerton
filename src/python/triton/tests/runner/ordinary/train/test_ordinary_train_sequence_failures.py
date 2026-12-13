"""Private train failures discard all intermediate transitions and publish no next state."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from kamerton_triton import engine
from kamerton_triton.kernels import KernelError, KernelErrorCode
from kamerton_triton.runner.training import _train_sequence_execution
from kamerton_triton.runner.training._train_admission import TrainingAdmission
from kamerton_triton.runner.training._train_execution import (
    ResidentTrainingState,
    execute_resident_training,
)
from kamerton_triton.runner.training._train_inputs import TrainingInputs
from kamerton_triton.runner.training.training_step import TrainingStepResult
from tests.runner.ordinary.train.ordinary_train_sequence_test_support import (
    assert_failed_train,
    execute_train_document,
    train_sequence_document,
)


class WhenTrainCannotPublishACompleteSequence:
    @pytest.mark.parametrize(
        "code,exit_code",
        ((KernelErrorCode.KERNEL_EXECUTION_FAILED, 1), (KernelErrorCode.NONFINITE, 3)),
        ids=("second-step-operation-failure", "second-step-nonfinite"),
    )
    def should_discard_prior_private_steps_when_a_later_step_fails(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        code: KernelErrorCode,
        exit_code: int,
    ) -> None:
        # Given: the second native step fails after the first real transaction completed privately.
        document, _ = train_sequence_document(tmp_path, monkeypatch)
        originals = {
            item["path"]: (tmp_path / item["path"]).read_bytes() for item in document["inputs"]
        }
        native = execute_resident_training
        calls = []

        def execute(
            admission: TrainingAdmission, inputs: TrainingInputs, resident: ResidentTrainingState
        ) -> TrainingStepResult:
            calls.append(resident.state.optimizer_state.cohort_ages.update_count)
            if len(calls) == 2:
                raise KernelError(code, "injected second native transaction failure")
            return native(admission, inputs, resident)

        monkeypatch.setattr(_train_sequence_execution, "execute_resident_training", execute)
        # When: the sequence reaches the second native transaction.
        with patch.object(engine, "capture_state", wraps=engine.capture_state) as capture:
            result = execute_train_document(tmp_path, document)
        # Then: neither private first state nor inline success claims escape; inputs remain intact.
        assert_failed_train(tmp_path, document, result, exit_code)
        assert result.error is not None
        assert result.error.message == "injected second native transaction failure"
        assert calls == [0, 1]
        assert capture.call_count == 0
        assert all((tmp_path / path).read_bytes() == payload for path, payload in originals.items())

    def should_refuse_a_reused_native_result_without_publishing_state(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a faulty transaction owner returns its first result again on the second step.
        document, _ = train_sequence_document(tmp_path, monkeypatch)
        completed: list[TrainingStepResult] = []

        def repeat(
            admission: TrainingAdmission, inputs: TrainingInputs, resident: ResidentTrainingState
        ) -> TrainingStepResult:
            if not completed:
                completed.append(execute_resident_training(admission, inputs, resident))
            return completed[0]

        monkeypatch.setattr(_train_sequence_execution, "execute_resident_training", repeat)

        # When: the second step observes no new generation or diagnostic update count.
        result = execute_train_document(tmp_path, document)

        # Then: the complete train fails without claiming the earlier private transition.
        assert_failed_train(tmp_path, document, result, 1)
        assert result.error is not None
        assert result.error.message == "native train step did not advance one resident transaction"

    def should_rollback_final_artifacts_when_the_second_create_once_link_fails(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: all steps succeed but publication loses its second final-artifact link.
        document, _ = train_sequence_document(tmp_path, monkeypatch)
        original = os.link
        calls = []

        def link(source: Path, destination: str, *, dst_dir_fd: int, follow_symlinks: bool) -> None:
            calls.append(destination)
            if len(calls) == 2:
                raise OSError("injected train publication failure")
            original(source, destination, dst_dir_fd=dst_dir_fd, follow_symlinks=follow_symlinks)

        monkeypatch.setattr(os, "link", link)
        # When: create-once publication reaches the injected final-output failure.
        result = execute_train_document(tmp_path, document)
        # Then: rollback leaves only the final failure report, without private step claims.
        assert_failed_train(tmp_path, document, result, 4)
        assert result.error is not None
        assert result.error.message == "injected train publication failure"
        assert len(calls) == 3
        assert calls[-1] == "report.json"
        assert (
            json.loads((tmp_path / "sequence/report.json").read_bytes())["status"]
            == "io_or_format_error"
        )
