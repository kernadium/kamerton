from dataclasses import replace

import pytest
import torch
from kamerton_canonical.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
    plan_parameter_shapes,
)
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from kamerton_python_shared.graph.forward_sequence import PreparedForwardRanges

from kamerton_pytorch.inference import ForwardExecution
from kamerton_pytorch.stored_inputs import prepare_stored_forward, training_pair


def test_should_validate_masters_when_loading_stored_graph() -> None:
    # Given: a complete parameter inventory and matching input.
    model = ModelConfiguration(
        input_width=2,
        model_width=2,
        output_width=2,
        intermediate_width=3,
        block_count=1,
        rms_epsilon=1e-5,
        output_bias=True,
    )
    parameters = tuple(
        TensorRecord(
            name=part.name.canonical_name,
            shape=part.shape.dimensions,
            dtype=TensorDType.FP32,
            payload=torch.ones(part.shape.dimensions).numpy().tobytes(),
        )
        for part in plan_parameter_shapes(model)
    )
    batch = TensorRecord(
        name="input",
        dtype=TensorDType.FP32,
        shape=(1, 2),
        payload=torch.ones(1, 2).numpy().tobytes(),
    )

    def load(
        records: tuple[TensorRecord, ...],
    ) -> PreparedForwardRanges[torch.Tensor, torch.Tensor]:
        return prepare_stored_forward(
            model,
            records,
            (batch,),
            batch_size=1,
            execution=ForwardExecution(
                numeric_mode="fp32", device=torch.device("cpu"), forward_limit=1
            ),
        )

    # When: loading the intact stored graph.
    with load(parameters) as operation:
        operation.run(1)
        assert operation.finish().shape == (1, 2)
    # Then: duplicate, misnamed and nonfinite replacements are each rejected.
    with pytest.raises(ValueError, match="inventory"):
        load((*parameters, parameters[0]))
    with pytest.raises(ValueError, match="missing or incorrectly shaped"):
        load((replace(parameters[0], name="unexpected"), *parameters[1:]))
    poisoned = bytearray(parameters[0].payload)
    poisoned[:4] = bytes.fromhex("0000c07f")
    with pytest.raises(FloatingPointError, match="non-finite"):
        load((replace(parameters[0], payload=bytes(poisoned)), *parameters[1:]))


def test_should_refuse_invalid_labels_when_loading_classification_inputs() -> None:
    # Given: one input and the last legal class of a two-class network.
    model = ModelConfiguration(
        input_width=2,
        model_width=2,
        output_width=2,
        intermediate_width=3,
        block_count=1,
        rms_epsilon=1e-5,
        output_bias=True,
    )
    workload = WorkloadConfiguration(batch_size=1, loss_identity="softmax_cross_entropy")
    inputs = TensorRecord(name="input", dtype=TensorDType.FP32, shape=(1, 2), payload=bytes(8))
    target = TensorRecord(
        name="target", dtype=TensorDType.UINT32, shape=(1,), payload=(1).to_bytes(4, "little")
    )
    # When: the on-disk unsigned class is prepared for the native loss.
    _, indices = training_pair(model, workload, (inputs, target))
    # Then: it is int64 without narrowing, and the first illegal class is rejected on the host.
    assert indices.dtype == torch.int64
    assert torch.equal(indices, torch.tensor([1]))
    with pytest.raises(ValueError, match="outside"):
        training_pair(model, workload, (inputs, replace(target, payload=(2).to_bytes(4, "little"))))
