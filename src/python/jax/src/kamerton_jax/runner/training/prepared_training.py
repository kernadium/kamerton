"""One finite ordinary train lifetime, retaining its own state between ordered ranges."""

import struct
from dataclasses import dataclass, replace

from kamerton_python_shared.training.train_sequence import PreparedTrainSessionBase

from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.engine._tensor_record import output_record

from .._ordinary_admission import OrdinaryAdmission
from ._training_execution import (
    ResidentTrainingState,
    capture_resident_state,
    execute_resident_training,
    load_training_state,
)
from ._training_inputs import TrainingInputs


@dataclass(frozen=True, slots=True)
class CapturedTrainingResult:
    """Published JAX training payloads, fresh generation, step transitions, and completed steps."""

    payloads: dict[str, bytes]
    parameter_generation_id: str
    train_steps: list[dict[str, object]]
    completed_steps: int


def _read_binary32_loss(loss: TensorView) -> float:
    return float(
        struct.unpack("<f", output_record("loss", loss, (), ElementDataType.FP32).payload)[0]
    )


class PreparedTraining(PreparedTrainSessionBase[CapturedTrainingResult, TensorView]):
    """Advance only the admitted batches and capture their complete final state once."""

    def __init__(self, admission: OrdinaryAdmission, inputs: TrainingInputs) -> None:
        self._admission = admission
        self._inputs = inputs
        self._init_train_tracker(
            tuple(batch.sources for batch in inputs.batches),
            step_count=inputs.step_count,
            cyclic=inputs.cyclic,
            read_loss=_read_binary32_loss,
        )
        self._closed = False
        self._resident: ResidentTrainingState | None = load_training_state(admission, inputs)

    def __enter__(self) -> PreparedTraining:
        resident = self._require_active()
        resident.programs.__enter__()
        return self

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            resident = self._resident
            self._resident = None
            self._tracker.clear()
            if resident is not None:
                resident.programs.close()

    def _require_active(self) -> ResidentTrainingState:
        resident = self._resident
        if self._closed or self._finished or resident is None:
            raise RuntimeError("prepared training is closed or finalized")
        resident.programs.require_open()
        return resident

    def _advance(self, ordinal: int) -> None:
        resident = self._require_active()
        batch = self._inputs.batches[self._tracker.pair_ordinal(ordinal)]
        incoming = resident.parameters.parameter_generation_id
        result = execute_resident_training(self._admission, self._inputs, resident, batch)
        generation = result.parameters.parameter_generation_id
        if (
            result.optimizer_state.cohort_ages.update_count
            != self._inputs.update_count + ordinal + 1
            or generation == incoming
        ):
            raise RuntimeError("native train step did not advance one resident transaction")
        self._tracker.record_step(
            ordinal,
            result.loss,
            incoming_generation=incoming,
            outgoing_generation=generation,
        )
        self._resident = ResidentTrainingState(
            resident.anchor,
            result.parameters,
            replace(resident.state, optimizer_state=result.optimizer_state),
            resident.programs,
        )

    def _capture_final(self, completed: int) -> CapturedTrainingResult:
        resident = self._require_active()
        payloads = capture_resident_state(
            self._admission, self._inputs, resident, step_count=completed
        )
        generation = resident.parameters.parameter_generation_id
        steps = self._tracker.finalize_steps(outgoing_generation=generation)
        return CapturedTrainingResult(payloads, generation, steps, completed)
