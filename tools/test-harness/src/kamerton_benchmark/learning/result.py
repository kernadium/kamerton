"""Internal release learning observations; never training qualification, ranking or publication."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..jsonio import BenchmarkError, JsonObject, JsonValue

LEARNING_SCHEMA = "kamerton.release-learning-observation/v1"
# contract: the release check trains the teacher task briefly, for exactly this many ordered
# steps in one untimed segment. Another count is another task, so its threshold no longer applies.
LEARNING_STEP_COUNT = 128
# contract: every route starts from the one shared PRNG-001 initialization input (seed 31).
# Another seed is another starting state, so the reference run would no longer bind the routes.
SHARED_INITIALIZATION_INPUT: JsonObject = {"parameter_seed": "0x000000000000001f"}
_NEVER_CLAIMED: JsonObject = {
    "training_qualification": False,
    "publication_eligible": False,
    "ranking": False,
}


@dataclass(frozen=True, slots=True)
class ReferenceThreshold:
    """A supplied pass mark from the reference run; this owner never chooses its margin."""

    reference_loss: float
    guess_loss: float
    maximum_loss: float
    reference_record: JsonObject
    reference_accuracy: float | None = None
    minimum_reference_accuracy: float | None = None

    def validate(self) -> None:
        values = (self.reference_loss, self.guess_loss, self.maximum_loss)
        if any(type(value) is not float or not math.isfinite(value) for value in values) or not (
            0 <= self.reference_loss <= self.maximum_loss < self.guess_loss
        ):
            raise BenchmarkError("BENCH_LEARNING_THRESHOLD", "reference pass mark is invalid")
        accuracy, minimum = self.reference_accuracy, self.minimum_reference_accuracy
        if (accuracy is not None or minimum is not None) and (
            type(accuracy) is not float
            or type(minimum) is not float
            or not math.isfinite(accuracy)
            or not math.isfinite(minimum)
            or not (0 < minimum <= accuracy <= 1)
        ):
            raise BenchmarkError(
                "BENCH_LEARNING_THRESHOLD", "reference accuracy threshold is invalid"
            )

    def record_document(self, workload_sha256: str, heldout: list[JsonValue]) -> JsonObject:
        """The exact retained record bytes this pass mark must authenticate as."""
        document: JsonObject = {
            "reference_loss": self.reference_loss,
            "input_ignoring_guess_loss": self.guess_loss,
            "maximum_loss": self.maximum_loss,
            "workload_sha256": workload_sha256,
            "heldout_batches": heldout,
        }
        if self.reference_accuracy is not None:
            document["reference_accuracy"] = self.reference_accuracy
            document["minimum_reference_accuracy"] = self.minimum_reference_accuracy
        return document


def coverage_pairs() -> tuple[tuple[str, str], ...]:
    """Every admitted loss/optimizer pair; an absent capability is explicit, never skipped."""
    return tuple(
        (loss, optimizer)
        for loss in ("mean_squared_error", "softmax_cross_entropy")
        for optimizer in ("adamw32", "hybrid_blockwise_adamw8bit")
    )


def learning_result(
    execution: JsonObject,
    *,
    initial_state: JsonObject,
    losses: tuple[float, ...],
    threshold: ReferenceThreshold | None,
) -> JsonObject:
    """Average equal-size held-out batch losses; an absent pass mark stays unjudged."""
    if not losses or any(not math.isfinite(value) or value < 0 for value in losses):
        raise BenchmarkError(
            "BENCH_LEARNING_LOSS", "held-out losses must be finite and nonnegative"
        )
    mean = math.fsum(losses) / len(losses)
    assessment: JsonObject | None = None
    status = "observed_unjudged"
    if threshold is not None:
        threshold.validate()
        passed = mean <= threshold.maximum_loss
        assessment = {
            "reference_loss": threshold.reference_loss,
            "input_ignoring_guess_loss": threshold.guess_loss,
            "maximum_loss": threshold.maximum_loss,
            "reference_record": threshold.reference_record,
            "passed": passed,
        }
        status = "passed" if passed else "failed"
    return {
        "schema": LEARNING_SCHEMA,
        "requested_execution": execution,
        "status": status,
        "step_count": LEARNING_STEP_COUNT,
        "segment_count": 1,
        "timing_scope": "untimed_functional_protocol_smoke",
        "initial_state": initial_state,
        "heldout_batch_losses": list(losses),
        "mean_heldout_loss": mean,
        "assessment": assessment,
        **_NEVER_CLAIMED,
    }


def not_tested_result(
    execution: JsonObject, reason: str, evidence: JsonObject, *, completed_step_count: int
) -> JsonObject:
    """Retain authenticated unavailability; a route that cannot train is not a failure."""
    return {
        "schema": LEARNING_SCHEMA,
        "requested_execution": execution,
        "status": "not_tested",
        "reason": reason,
        "refusal_evidence": evidence,
        "step_count": completed_step_count,
        "assessment": None,
        **_NEVER_CLAIMED,
    }


def failed_result(execution: JsonObject, error: BenchmarkError) -> JsonObject:
    """A crash, non-refusal error or contradicting refusal is a failure, not a skipped route."""
    return {
        "schema": LEARNING_SCHEMA,
        "requested_execution": execution,
        "status": "failed",
        "error": {"code": error.code, "message": str(error)},
        "assessment": None,
        **_NEVER_CLAIMED,
    }
