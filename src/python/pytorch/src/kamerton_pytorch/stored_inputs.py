"""Admit decoded tensorpack records before moving any inputs or weights to a device."""

import torch
from kamerton_canonical.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
    plan_parameter_shapes,
)
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from kamerton_python_shared.graph.forward_sequence import PreparedForwardRanges

from .inference import ForwardExecution, prepare_forward


def _finite_tensor(record: TensorRecord) -> torch.Tensor:
    if record.dtype not in (TensorDType.FP32, TensorDType.BF16):
        raise ValueError(f"{record.name} must use FP32 or BF16 storage")
    dtype = torch.float32 if record.dtype is TensorDType.FP32 else torch.bfloat16
    value = torch.frombuffer(bytearray(record.payload), dtype=dtype).reshape(record.shape)
    if not torch.isfinite(value).all().item():
        raise FloatingPointError(f"{record.name} contains non-finite values")
    return value


def master_weights(
    model: ModelConfiguration, parameters: tuple[TensorRecord, ...]
) -> dict[str, torch.Tensor]:
    """Require exactly the model's named FP32 masters before building any device graph."""
    plan = plan_parameter_shapes(model)
    by_name = {record.name: record for record in parameters}
    if len(by_name) != len(parameters) or len(by_name) != len(plan):
        raise ValueError("parameter inventory does not match the model")
    weights: dict[str, torch.Tensor] = {}
    for descriptor in plan:
        name = descriptor.name.canonical_name
        record = by_name.get(name)
        if record is None or record.shape != descriptor.shape.dimensions:
            raise ValueError(f"missing or incorrectly shaped parameter: {name}")
        if record.dtype is not TensorDType.FP32:
            raise ValueError(f"master parameter {name} must use FP32 storage")
        weights[name] = _finite_tensor(record)
    return weights


def _input_batch(record: TensorRecord, batch_size: int, input_width: int) -> torch.Tensor:
    if record.name != "input" or record.shape != (batch_size, input_width):
        raise ValueError("input batch does not match the configured shape or role")
    return _finite_tensor(record)


def training_pair(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    records: tuple[TensorRecord, TensorRecord],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Check stored targets on the host before PyTorch can broadcast or ignore a label."""
    input_record, target = records
    if input_record.dtype is not TensorDType.FP32 or target.name != "target":
        raise ValueError("ordinary training requires an FP32 input and a named target")
    inputs = _input_batch(input_record, workload.batch_size, model.input_width)
    if workload.loss_identity == "mean_squared_error":
        if target.dtype is not TensorDType.FP32 or target.shape != (
            workload.batch_size,
            model.output_width,
        ):
            raise ValueError("MSE requires a matching FP32 target batch")
        return inputs, _finite_tensor(target)
    if workload.loss_identity != "softmax_cross_entropy":
        raise ValueError("training requires a supported loss")
    if target.dtype is not TensorDType.UINT32 or target.shape != (workload.batch_size,):
        raise ValueError("cross entropy requires one UINT32 class index per sample")
    indices = torch.frombuffer(bytearray(target.payload), dtype=torch.uint32).to(torch.int64)
    if indices.numel() != workload.batch_size or torch.any(indices >= model.output_width).item():
        raise ValueError("cross entropy class index outside the configured output width")
    return inputs, indices


def prepare_stored_forward(
    model: ModelConfiguration,
    parameters: tuple[TensorRecord, ...],
    inputs: tuple[TensorRecord, ...],
    *,
    batch_size: int,
    execution: ForwardExecution,
) -> PreparedForwardRanges[torch.Tensor, torch.Tensor]:
    """Load a validated graph with exactly its declared master weights and input batches."""
    return prepare_forward(
        master_weights(model, parameters),
        tuple(_input_batch(record, batch_size, model.input_width) for record in inputs),
        block_count=model.block_count,
        rms_epsilon=model.rms_epsilon,
        execution=execution,
    )
