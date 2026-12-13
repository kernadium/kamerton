"""Connect the existing stored-graph binary64 witness to the independent lifecycle.

Each graph consumes this witness's previous committed state, never a canonical
updated-parameter golden. Initial parameters and reset slices are separately
supplied exact input authorities; no canonical PRNG/reset numerical helper runs.
"""

from dataclasses import dataclass
from typing import cast

from kamerton_canonical.configuration import WorkloadConfiguration
from witnesses.pytorch_lifecycle.pytorch_lifecycle_identity import framed_digest
from witnesses.pytorch_lifecycle.pytorch_lifecycle_optimizer import (
    LifecycleApply,
    apply_lifecycle_step,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_records import StoredArray
from witnesses.pytorch_lifecycle.pytorch_lifecycle_state import (
    LifecycleContext,
    LifecycleState,
    validate_state,
)
from witnesses.pytorch_witnesses.pytorch_graph import (
    NumericMode,
    PyTorchGraphWitnessResult,
    TargetArray,
    evaluate_pytorch_graph_witness,
)


@dataclass(frozen=True, slots=True)
class TrainingBatch:
    workload: WorkloadConfiguration
    numeric_mode: NumericMode
    input_tensor: StoredArray
    target: StoredArray

    @property
    def identity(self) -> str:
        return framed_digest(
            "kamerton-first-witness-training-batch-v1",
            (repr(self.workload), self.numeric_mode, self.input_tensor.sha256, self.target.sha256),
        )


@dataclass(frozen=True, slots=True)
class TrainingWitnessStep:
    input_identity: str
    graph: PyTorchGraphWitnessResult
    apply: LifecycleApply


def train_graph_step(
    context: LifecycleContext,
    state: LifecycleState,
    batch: TrainingBatch,
    frozen: tuple[int, ...] = (),
) -> TrainingWitnessStep:
    """Run one whole stored graph/autograd and use its actual fp32 gradients in the apply."""
    validate_state(context, state)
    expected_target_dtype = (
        "fp32" if batch.workload.loss_identity == "mean_squared_error" else "uint32"
    )
    if batch.target.dtype != expected_target_dtype or batch.input_tensor.dtype != "fp32":
        raise ValueError("first witness training input/target storage dtype differs")
    parameters = {value.name: value.float32() for value in state.parameters}
    graph = evaluate_pytorch_graph_witness(
        context.model,
        batch.workload,
        parameters,
        (batch.input_tensor.float32(), cast(TargetArray, batch.target.array())),
        leg=(batch.numeric_mode, "float64"),
    )
    gradients = {name: graph.backward_stored[name].to_float32() for name in graph.parameter_names}
    applied = apply_lifecycle_step(context, state, gradients, frozen)
    identity = framed_digest(
        "kamerton-first-witness-training-input-v1",
        (context.identity, state.identity, batch.identity, applied.input_identity),
    )
    return TrainingWitnessStep(identity, graph, applied)
