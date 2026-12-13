from typing import Literal

import pytest
import torch

from kamerton_pytorch.capability.resident_forward import require_resident_cycle
from kamerton_pytorch.graph import InferenceGraph
from kamerton_pytorch.inference import ForwardExecution, prepare_forward


@pytest.mark.parametrize("numeric_mode", ("fp32", "bf16"), ids=("fp32", "bf16"))
def test_should_use_resident_inputs_when_caller_storage_changes(
    numeric_mode: Literal["fp32", "bf16"],
) -> None:
    # Given: two orthogonal inputs and exactly representable normalization.
    identity = torch.eye(2)
    projection = {"input_projection.weight": identity, "output_projection.weight": identity}
    parameters = {**projection, "final_normalization.normalization_scale": torch.ones(2)}
    inputs = (torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, -1.0]]))
    with prepare_forward(
        parameters,
        inputs,
        block_count=0,
        rms_epsilon=0.5,
        execution=ForwardExecution(
            numeric_mode=numeric_mode, device=torch.device("cpu"), forward_limit=5, session=True
        ),
    ) as operation:
        # When: the caller mutates its old buffers and executes two prefixes.
        identity.zero_()
        inputs[1].zero_()
        first_count, second_count = 3, 1
        operation.run(first_count)
        operation.run(second_count)
        prediction = operation.finish_session()
        # Then: the final prediction uses the resident input cycle.
        assert operation.completed_work == first_count + second_count
        assert prediction.dtype == (torch.float32 if numeric_mode == "fp32" else torch.bfloat16)
        # Mean square 1/2 + epsilon 1/2 = 1: both modes represent this answer exactly.
        assert torch.equal(prediction.float(), torch.tensor([[0.0, -1.0]]))
    with pytest.raises(RuntimeError, match="closed"):
        operation.run(1)


def test_should_refuse_a_cached_return_on_the_second_resident_cycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the first two calls really execute; the third returns the right earlier answer.
    native_forward = InferenceGraph.forward
    outputs: list[torch.Tensor] = []
    inputs_per_cycle = 2

    def replay_first_on_second_cycle(graph: InferenceGraph, inputs: torch.Tensor) -> torch.Tensor:
        if len(outputs) == inputs_per_cycle:
            return outputs[0]
        result = native_forward(graph, inputs)
        outputs.append(result)
        return result

    monkeypatch.setattr(InferenceGraph, "forward", replay_first_on_second_cycle)
    # When: the second resident cycle requests an input already seen in the first.
    # Then: the same guard used by ordinary inference refuses even a numerically correct answer.
    with pytest.raises(RuntimeError, match="output projection"):
        require_resident_cycle(torch.device("cpu"), "fp32")


@pytest.mark.parametrize("mode", ("bf16", "fp32"))
def test_should_observe_each_output_projection_for_two_cycles(
    mode: Literal["bf16", "fp32"], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real one-block graph on the CPU.
    native_forward = InferenceGraph.forward
    captures: list[tuple[int, float]] = []

    def capture(graph: InferenceGraph, inputs: torch.Tensor) -> torch.Tensor:
        output = native_forward(graph, inputs)
        captures.append((graph.evaluation_projections, float(output.item())))
        return output

    monkeypatch.setattr(InferenceGraph, "forward", capture)
    # When: the same two inputs are requested twice through its resident path.
    require_resident_cycle(torch.device("cpu"), mode)
    # Then: counts advance even when values repeat; the two inputs themselves are distinguishable.
    assert [ordinal for ordinal, _value in captures] == [1, 2, 3, 4]
    first, second, first_again, second_again = (value for _ordinal, value in captures)
    assert first != second and (first, second) == (first_again, second_again)
