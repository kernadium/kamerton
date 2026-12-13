"""Private device-resident train transactions; capture and publish only the final state."""

import struct
from dataclasses import replace

from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.training.train_sequence import PreparedTrainSessionBase

from kamerton_triton.data_type import ElementDataType, TensorView

from .._ordinary_execution import output_record
from ._train_admission import TrainingAdmission
from ._train_execution import (
    ResidentTrainingState,
    capture_resident_state,
    execute_resident_training,
    load_training_state,
)
from ._train_outputs import (
    CapturedTrainingOutputs,
    capture_training_payloads,
    training_state_payloads,
)
from ._train_sequence_inputs import TrainingSequenceInputs


def _read_binary32_loss(loss: TensorView) -> float:
    loss_record = output_record("loss", loss, ((), ElementDataType.FP32))
    return float(struct.unpack("<f", loss_record.payload)[0])


def execute_training_sequence(
    request: ParsedRequest, admission: TrainingAdmission, inputs: TrainingSequenceInputs
) -> tuple[CapturedTrainingOutputs, list[dict[str, object]]]:
    """Keep native parameters and moments resident while preserving every inline transition."""

    with PreparedTraining(request, admission, inputs) as prepared:
        prepared.run(prepared.work_limit)
        return prepared.finish()


class PreparedTraining(
    PreparedTrainSessionBase[tuple[CapturedTrainingOutputs, list[dict[str, object]]], TensorView]
):
    """Retain the ordinary Triton training state across ordered execution ranges."""

    def __init__(
        self, request: ParsedRequest, admission: TrainingAdmission, inputs: TrainingSequenceInputs
    ) -> None:
        self._request, self._admission, self._inputs = request, admission, inputs
        self._init_train_tracker(
            tuple(batch.sources for batch in inputs.batches),
            step_count=inputs.step_count,
            cyclic=inputs.cyclic,
            read_loss=_read_binary32_loss,
        )
        self._resident: ResidentTrainingState | None = load_training_state(
            admission, inputs.initial
        )
        self._closed = False

    def close(self) -> None:
        self._closed = True
        self._resident = None
        self._tracker.clear()

    def _require_active(self) -> ResidentTrainingState:
        if self._closed or self._finished or self._resident is None:
            raise RuntimeError("prepared Triton training is closed or finalized")
        return self._resident

    def _advance(self, ordinal: int) -> None:
        resident = self._require_active()
        inputs, admission = self._inputs, self._admission
        batch = inputs.batches[self._tracker.pair_ordinal(ordinal)]
        current = replace(
            inputs.initial,
            input_tensor=batch.input_tensor,
            target=batch.target,
            batch_identity=batch.batch_identity,
        )
        incoming_generation = resident.parameters.parameter_generation_id
        result = execute_resident_training(admission, current, resident)
        generation = result.parameters.parameter_generation_id
        if (
            result.optimizer_state.cohort_ages.update_count
            != inputs.initial.update_count + ordinal + 1
            or generation == incoming_generation
        ):
            raise RuntimeError("native train step did not advance one resident transaction")
        self._tracker.record_step(
            ordinal,
            result.loss,
            incoming_generation=incoming_generation,
            outgoing_generation=generation,
        )
        self._resident = ResidentTrainingState(
            resident.device,
            result.parameters,
            replace(resident.state, optimizer_state=result.optimizer_state),
        )

    def _capture_final(
        self, completed: int
    ) -> tuple[CapturedTrainingOutputs, list[dict[str, object]]]:
        resident = self._require_active()
        admission, inputs = self._admission, self._inputs
        native = capture_resident_state(admission, inputs.initial, resident, step_count=completed)
        payloads = training_state_payloads(admission, inputs.initial, native, step_count=completed)
        generation = resident.parameters.parameter_generation_id
        captured = capture_training_payloads(
            self._request, admission, payloads, generation, completed_steps=completed
        )
        steps = self._tracker.finalize_steps(outgoing_generation=generation)
        return captured, steps
