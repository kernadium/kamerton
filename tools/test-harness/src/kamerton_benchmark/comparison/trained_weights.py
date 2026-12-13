"""Proof for a finished, unranked eager PyTorch AdamW session, not optimizer restart."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_integer,
    require_object,
    require_sha256,
    sha256_bytes,
)
from ..ordinary.ordinary_requests import output_declaration
from ..time_budget.train_sequence_inputs import MAXIMUM_SESSION_TRAIN_STEPS, cyclic_final_step
from .identity import PYTORCH_ENGINE_ID, UNRANKED_STATUS, pytorch_device_identity

if TYPE_CHECKING:
    from ..ordinary.ordinary_session import SessionState


TRAINED_WEIGHTS_LABEL = "trained weights, not complete optimizer state"


def comparison_training_engine(selected_engine: str | None, binding: JsonObject) -> str | None:
    """Only an independently selected comparison cell may use the weights-only record."""
    if selected_engine != PYTORCH_ENGINE_ID:
        return None
    if (
        binding.get("engine_id") != selected_engine
        or binding.get("engine_status") != UNRANKED_STATUS
    ):
        raise BenchmarkError(
            "BENCH_BASELINE_ADMISSION", "training proof lacks an unranked route binding"
        )
    return selected_engine


@dataclass(frozen=True, slots=True)
class TrainedWeightsProof:
    """Facts from the supervisor's verified command stream, independent of the output report."""

    request_sha256: str
    completed: int
    work_limit: int

    @classmethod
    def for_finished_session(
        cls, selected_engine: str | None, operation: str, state: SessionState
    ) -> TrainedWeightsProof | None:
        if selected_engine != PYTORCH_ENGINE_ID or operation != "train":
            return None
        if not state.ready or not state.finished or state.completed_work != state.attempted_work:
            raise BenchmarkError("BENCH_TRAIN_COUNT", "comparison requires an acknowledged FINISH")
        limit = require_integer(state.work_limit, 1, MAXIMUM_SESSION_TRAIN_STEPS, "session limit")
        completed = require_integer(state.completed_work, 1, limit, "acknowledged updates")
        return cls(state.request_sha256, completed, limit)

    def verify_document(self, document: JsonObject, *, report: bool) -> None:
        """Apply the single-output proof only to the exact request admitted at OPEN."""
        digest = (
            document.get("request_sha256")
            if report
            else sha256_bytes(canonical_json_bytes(document))
        )
        if digest != self.request_sha256 or document.get("verb") != "train":
            raise BenchmarkError(
                "BENCH_TRAIN_COMPLETION", "trained weights belong to another request"
            )
        execution = require_object(document.get("requested_execution"), "comparison execution")
        pytorch_device_identity(execution)
        if not report:
            configuration = require_object(document.get("configuration"), "configuration")
            optimizer = require_object(configuration.get("optimizer_configuration"), "optimizer")
            if optimizer.get("optimizer_variant") != "adamw32":
                raise BenchmarkError("BENCH_TRAIN_STATE", "comparison training requires AdamW32")
        outputs = require_array(
            document.get("outputs" if report else "expected_outputs"), "outputs"
        )
        declaration = output_declaration("next_parameters")
        if len(outputs) != 1 or any(
            require_object(outputs[0], "trained weights").get(field) != value
            for field, value in declaration.items()
        ):
            raise BenchmarkError(
                "BENCH_TRAIN_STATE", "comparison must publish only trained weights"
            )
        if report:
            provenance = require_object(document.get("provenance"), "comparison provenance")
            if provenance.get("update_evidence", "missing") is not None:
                raise BenchmarkError(
                    "BENCH_TRAIN_STATE", "trained weights do not prove optimizer state"
                )

    def verify_steps(self, inputs: dict[str, JsonObject], report: JsonObject) -> None:
        step = cyclic_final_step(inputs, report, self.completed)
        if step["incoming_parameter_generation_id"] == step["outgoing_parameter_generation_id"]:
            raise BenchmarkError("BENCH_TRAIN_STATE", "comparison final generation did not advance")

    def verified_weights_digest(
        self, request: JsonObject, inputs: dict[str, JsonObject], report: JsonObject
    ) -> str:
        """Return the one output digest only after binding it to the acknowledged training work."""
        self.verify_document(request, report=False)
        self.verify_document(report, report=True)
        self.verify_steps(inputs, report)
        weights = require_object(require_array(report["outputs"], "outputs")[0], "trained weights")
        return require_sha256(
            weights["sha256"], "trained weights digest", error_code="BENCH_TRAIN_STATE"
        )
