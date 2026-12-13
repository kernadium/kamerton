"""Independent PyTorch/autograd witness for frozen GRAPH-001, with no expected values.
It owns graph/inventory and imports only canonical model/workload configuration types."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, assert_never, cast, final

import numpy as np
import torch
import torch.nn.functional as torch_functional
from numpy.typing import NDArray

import witnesses.pytorch_witnesses.pytorch_graph_operators as graph_operators
from kamerton_canonical.configuration.model import ModelConfiguration
from kamerton_canonical.configuration.workload import WorkloadConfiguration
from witnesses.pytorch_witnesses.pytorch_environment import (
    PYTORCH_ENVIRONMENT_ID,
    PYTORCH_WHEEL_SHA256,
    require_pinned_runtime,
)

PYTORCH_GRAPH_WITNESS_ID: Final = "pytorch_2_15_0_cpu_graph_autograd_v1"

type NumericMode = Literal["bf16", "fp32"]
type EvaluationDtype = Literal["float32", "float64"]
type StorageDtype = Literal["bf16", "fp32"]
type WitnessLeg = tuple[NumericMode, EvaluationDtype]
type Float32Array = NDArray[np.float32]
type TargetArray = NDArray[np.float32] | NDArray[np.uint32]
type WitnessBatch = tuple[Float32Array, TargetArray]
type _GraphState = tuple[
    ModelConfiguration, Mapping[str, torch.Tensor], NumericMode, dict[str, torch.Tensor]
]


class PyTorchGraphWitnessError(ValueError):
    """The graph witness received an invalid registry, tensor, target, or mode."""


@final
@dataclass(frozen=True, slots=True)
class WitnessParameterSpec:
    """One independently derived GRAPH-001 parameter name and shape."""

    name: str
    shape: tuple[int, ...]


@final
@dataclass(frozen=True, slots=True)
class WitnessTensorRecord:
    """Immutable little-endian stored tensor bytes suitable for suite comparison."""

    name: str
    storage_dtype: StorageDtype
    shape: tuple[int, ...]
    payload: bytes

    def to_float32(self) -> Float32Array:
        """Decode a fresh read-only binary32 view of the stored numeric values."""

        if self.storage_dtype == "fp32":
            payload = self.payload
        else:
            codes = np.frombuffer(self.payload, dtype="<u2").astype("<u4")
            payload = (codes << np.uint32(16)).tobytes(order="C")
        values = np.frombuffer(payload, dtype="<f4").reshape(self.shape)
        return cast(Float32Array, values)


@final
@dataclass(frozen=True, slots=True)
class PyTorchGraphWitnessResult:
    """One immutable dual-axis witness leg with stored forward and backward sites."""

    witness_id: str
    environment_id: str
    wheel_sha256: str
    leg_identity: str
    numeric_mode: NumericMode
    evaluation_dtype: EvaluationDtype
    parameter_names: tuple[str, ...]
    forward_stored: Mapping[str, WitnessTensorRecord]
    backward_stored: Mapping[str, WitnessTensorRecord]


def witness_parameter_specs(configuration: ModelConfiguration) -> tuple[WitnessParameterSpec, ...]:
    """Derive the complete ordered parameter inventory directly from configuration values."""

    specs = [
        WitnessParameterSpec(
            "input_projection.weight",
            (configuration.model_width, configuration.input_width),
        )
    ]
    for block_number in range(configuration.block_count):
        prefix = f"blocks.{block_number:08d}"
        specs.extend(
            (
                WitnessParameterSpec(f"{prefix}.normalization_scale", (configuration.model_width,)),
                WitnessParameterSpec(
                    f"{prefix}.up_projection.weight",
                    (configuration.intermediate_width, configuration.model_width),
                ),
                WitnessParameterSpec(
                    f"{prefix}.gate_projection.weight",
                    (configuration.intermediate_width, configuration.model_width),
                ),
                WitnessParameterSpec(
                    f"{prefix}.down_projection.weight",
                    (configuration.model_width, configuration.intermediate_width),
                ),
            )
        )
    specs.extend(
        (
            WitnessParameterSpec(
                "final_normalization.normalization_scale", (configuration.model_width,)
            ),
            WitnessParameterSpec(
                "output_projection.weight",
                (configuration.output_width, configuration.model_width),
            ),
        )
    )
    if configuration.output_bias:
        specs.append(WitnessParameterSpec("output_projection.bias", (configuration.output_width,)))
    return tuple(specs)


def _require_mode(numeric_mode: object) -> NumericMode:
    match numeric_mode:
        case "bf16" | "fp32":
            return numeric_mode
        case _:
            raise PyTorchGraphWitnessError("numeric_mode must be 'bf16' or 'fp32'")


def _require_evaluation_dtype(evaluation_dtype: object) -> EvaluationDtype:
    match evaluation_dtype:
        case "float32" | "float64":
            return evaluation_dtype
        case _:
            raise PyTorchGraphWitnessError("evaluation_dtype must be 'float32' or 'float64'")


def _torch_dtype(evaluation_dtype: EvaluationDtype) -> torch.dtype:
    match evaluation_dtype:
        case "float32":
            return torch.float32
        case "float64":
            return torch.float64
        case unreachable:
            assert_never(unreachable)


def _require_float32_array(value: object, shape: tuple[int, ...], role: str) -> Float32Array:
    if not isinstance(value, np.ndarray):
        raise PyTorchGraphWitnessError(f"{role} must be a NumPy array")
    if value.dtype != np.dtype(np.float32) or value.shape != shape:
        raise PyTorchGraphWitnessError(f"{role} must have dtype float32 and shape {shape}")
    if not bool(np.isfinite(value).all()):
        raise PyTorchGraphWitnessError(f"{role} must contain only finite values")
    return cast(Float32Array, np.array(value, dtype=np.float32, order="C", copy=True))


def _load_parameters(
    configuration: ModelConfiguration,
    parameters: Mapping[str, Float32Array],
    evaluation_dtype: EvaluationDtype,
) -> tuple[dict[str, torch.Tensor], tuple[WitnessParameterSpec, ...]]:
    specs = witness_parameter_specs(configuration)
    expected_names = tuple(spec.name for spec in specs)
    if set(parameters) != set(expected_names) or len(parameters) != len(expected_names):
        raise PyTorchGraphWitnessError("parameter mapping must match the exact GRAPH-001 inventory")
    torch_dtype = _torch_dtype(evaluation_dtype)
    loaded: dict[str, torch.Tensor] = {}
    for spec in specs:
        values = _require_float32_array(parameters[spec.name], spec.shape, spec.name)
        loaded[spec.name] = torch.tensor(
            values, dtype=torch_dtype, device="cpu", requires_grad=True
        )
    return loaded, specs


def _capture(captures: dict[str, torch.Tensor], name: str, value: torch.Tensor) -> torch.Tensor:
    if name in captures:
        raise PyTorchGraphWitnessError(f"duplicate forward capture {name}")
    captures[name] = value
    return value


def _block_forward(
    state: _GraphState,
    block_number: int,
    residual_stream: torch.Tensor,
) -> torch.Tensor:
    configuration, parameters, numeric_mode, captures = state
    prefix = f"blocks.{block_number:08d}"
    normalized = _capture(
        captures,
        f"{prefix}.normalized",
        graph_operators.rms_norm(
            residual_stream,
            parameters[f"{prefix}.normalization_scale"],
            configuration.rms_epsilon,
            numeric_mode,
        ),
    )
    up_projection = graph_operators.matrix_multiplication(
        normalized, parameters[f"{prefix}.up_projection.weight"], numeric_mode
    )
    gate_projection = _capture(
        captures,
        f"{prefix}.gate_projection",
        graph_operators.matrix_multiplication(
            normalized, parameters[f"{prefix}.gate_projection.weight"], numeric_mode
        ),
    )
    # The compound SwiGLU operation retains raw inputs and stores only its final graph output.
    gated_activation = graph_operators.swiglu_forward(up_projection, gate_projection, numeric_mode)
    block_delta = graph_operators.matrix_multiplication(
        gated_activation, parameters[f"{prefix}.down_projection.weight"], numeric_mode
    )
    next_residual_stream = graph_operators.activation_store(
        residual_stream + block_delta, numeric_mode
    )
    return _capture(captures, f"{prefix}.next_residual_stream", next_residual_stream)


def _graph_forward(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    parameters: Mapping[str, torch.Tensor],
    input_tensor: torch.Tensor,
    numeric_mode: NumericMode,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    captures: dict[str, torch.Tensor] = {}
    residual_stream = graph_operators.matrix_multiplication(
        graph_operators.activation_store(input_tensor, numeric_mode),
        parameters["input_projection.weight"],
        numeric_mode,
    )
    for block_number in range(configuration.block_count):
        state = (configuration, parameters, numeric_mode, captures)
        residual_stream = _block_forward(state, block_number, residual_stream)
    final_normalization = _capture(
        captures,
        "final_normalization",
        graph_operators.rms_norm(
            residual_stream,
            parameters["final_normalization.normalization_scale"],
            configuration.rms_epsilon,
            numeric_mode,
        ),
    )
    if configuration.output_bias:
        output = graph_operators.dense_forward(
            final_normalization,
            parameters["output_projection.weight"],
            parameters["output_projection.bias"],
            numeric_mode,
        )
    else:
        output = graph_operators.matrix_multiplication(
            final_normalization, parameters["output_projection.weight"], numeric_mode
        )
    output_name = (
        "prediction" if workload_configuration.loss_identity == "mean_squared_error" else "logits"
    )
    return _capture(captures, output_name, output), captures


def _loss(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    output: torch.Tensor,
    target: TargetArray,
    leg: WitnessLeg,
) -> torch.Tensor:
    numeric_mode, evaluation_dtype = leg
    if workload_configuration.loss_identity == "mean_squared_error":
        checked = _require_float32_array(
            target,
            (workload_configuration.batch_size, configuration.output_width),
            "mean_squared_error target",
        )
        target_tensor = torch.tensor(checked, dtype=_torch_dtype(evaluation_dtype), device="cpu")
        compute_target = graph_operators.round_value(target_tensor, numeric_mode)
        loss = torch_functional.mse_loss(output, compute_target, reduction="mean")
    else:
        if not isinstance(target, np.ndarray):
            raise PyTorchGraphWitnessError("softmax_cross_entropy target must be a NumPy array")
        if target.dtype != np.dtype(np.uint32) or target.shape != (
            workload_configuration.batch_size,
        ):
            raise PyTorchGraphWitnessError(
                "softmax_cross_entropy target must have dtype uint32 and shape (batch_size,)"
            )
        if bool(np.any(target >= configuration.output_width)):
            raise PyTorchGraphWitnessError("softmax_cross_entropy target is out of range")
        class_index = torch.tensor(
            np.array(target, dtype=np.int64, order="C", copy=True),
            dtype=torch.int64,
            device="cpu",
        )
        loss = torch_functional.cross_entropy(output, class_index, reduction="mean")
    return graph_operators.activation_store(loss, "fp32")


def _tensor_record(
    name: str, value: torch.Tensor, storage_dtype: StorageDtype
) -> WitnessTensorRecord:
    values = value.detach().cpu().to(dtype=torch.float32).numpy()
    if not bool(np.isfinite(values).all()):
        raise PyTorchGraphWitnessError(f"witness site {name} contains a non-finite value")
    binary32_payload = values.astype("<f4", copy=False).tobytes(order="C")
    if storage_dtype == "fp32":
        payload = binary32_payload
    else:
        bits = np.frombuffer(binary32_payload, dtype="<u4")
        if bool((bits & np.uint32(0xFFFF)).any()):
            raise PyTorchGraphWitnessError(f"witness site {name} is not a bfloat16 store")
        payload = (bits >> np.uint32(16)).astype("<u2").tobytes(order="C")
    return WitnessTensorRecord(name, storage_dtype, tuple(value.shape), payload)


def _require_batch(batch: WitnessBatch) -> WitnessBatch:
    if type(batch) is not tuple:
        raise PyTorchGraphWitnessError("batch must pair input_tensor with target")
    try:
        input_tensor, target = batch
    except ValueError as error:
        raise PyTorchGraphWitnessError("batch must pair input_tensor with target") from error
    return input_tensor, target


def evaluate_pytorch_graph_witness(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    parameters: Mapping[str, Float32Array],
    batch: WitnessBatch,
    *,
    leg: WitnessLeg,
) -> PyTorchGraphWitnessResult:
    """Evaluate one independent witness leg for an input-tensor/target batch pair."""

    if workload_configuration.loss_identity is None:
        raise PyTorchGraphWitnessError(
            "loss/backward witness requires a non-null workload loss_identity"
        )
    require_pinned_runtime()
    if type(leg) is not tuple:
        raise PyTorchGraphWitnessError("leg must pair numeric_mode with evaluation_dtype")
    try:
        numeric_mode, evaluation_dtype = leg
    except ValueError as error:
        raise PyTorchGraphWitnessError(
            "leg must pair numeric_mode with evaluation_dtype"
        ) from error
    checked_mode = _require_mode(numeric_mode)
    checked_evaluation_dtype = _require_evaluation_dtype(evaluation_dtype)
    loaded_parameters, specs = _load_parameters(configuration, parameters, checked_evaluation_dtype)
    input_tensor, target = _require_batch(batch)
    checked_input = _require_float32_array(
        input_tensor,
        (workload_configuration.batch_size, configuration.input_width),
        "input_tensor",
    )
    loaded_input = torch.tensor(
        checked_input,
        dtype=_torch_dtype(checked_evaluation_dtype),
        device="cpu",
        requires_grad=True,
    )
    output, forward_tensors = _graph_forward(
        configuration,
        workload_configuration,
        loaded_parameters,
        loaded_input,
        checked_mode,
    )
    stored_loss = _loss(
        configuration,
        workload_configuration,
        output,
        target,
        (checked_mode, checked_evaluation_dtype),
    )
    cast(Callable[[], None], stored_loss.backward)()
    if loaded_input.grad is None:
        raise PyTorchGraphWitnessError("PyTorch autograd omitted input_gradient")
    forward_records = {
        name: _tensor_record(name, value, checked_mode) for name, value in forward_tensors.items()
    }
    backward_records: dict[str, WitnessTensorRecord] = {
        "loss": _tensor_record("loss", stored_loss, "fp32"),
        "input_gradient": _tensor_record("input_gradient", loaded_input.grad, checked_mode),
    }
    for spec in specs:
        gradient = loaded_parameters[spec.name].grad
        if gradient is None:
            raise PyTorchGraphWitnessError(f"PyTorch autograd omitted gradient {spec.name}")
        backward_records[spec.name] = _tensor_record(spec.name, gradient, "fp32")
    leg_identity = f"{PYTORCH_GRAPH_WITNESS_ID}:{checked_mode}:{checked_evaluation_dtype}"
    return PyTorchGraphWitnessResult(
        PYTORCH_GRAPH_WITNESS_ID,
        PYTORCH_ENVIRONMENT_ID,
        PYTORCH_WHEEL_SHA256,
        leg_identity,
        checked_mode,
        checked_evaluation_dtype,
        tuple(spec.name for spec in specs),
        MappingProxyType(forward_records),
        MappingProxyType(backward_records),
    )


__all__ = [
    "PYTORCH_GRAPH_WITNESS_ID",
    "EvaluationDtype",
    "NumericMode",
    "PyTorchGraphWitnessError",
    "PyTorchGraphWitnessResult",
    "WitnessBatch",
    "WitnessLeg",
    "WitnessParameterSpec",
    "WitnessTensorRecord",
    "evaluate_pytorch_graph_witness",
    "witness_parameter_specs",
]
