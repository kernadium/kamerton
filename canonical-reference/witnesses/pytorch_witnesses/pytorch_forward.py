"""Pinned CPU PyTorch witness for the approved GRAPH-001 forward equations.

This module is outside ``src``: it is not an engine or golden producer.  Pairwise output deltas are
descriptive testimony; the TOL-001 comparator owns every conformance verdict.  The pinned Torch
wheel has SHA-256 ``f089c94912c955269a20e5fee6b6a371209b610849c9ece26e908a748d87a723``;
the installed runtime exposes the remaining identity fields checked below.  Its SiLU association,
``up * (gate * sigmoid(gate))``, deliberately differs from the canonical
``((up * gate) * sigmoid(gate))`` to preserve implementation independence.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal, assert_never, final

import numpy
import torch
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_canonical.data_type import (
    CANONICAL_NUMERICS_ID,
    FloatTensor,
    require_finite,
    require_tensor,
)
from kamerton_canonical.engine import (
    block_prefix,
    parameter_specs,
    validate_parameters,
)
from witnesses.pytorch_witnesses.pytorch_environment import (
    PYTORCH_WHEEL_SHA256,
    WitnessEnvironmentError,
    require_pinned_runtime,
)

PYTORCH_WITNESS_ID: Final = "pytorch_2_15_0_cpu_forward_diagnostic_v1"

type WitnessDtype = Literal["float32", "float64"]
type TorchParameterMap = dict[str, torch.Tensor]


@final
@dataclass(frozen=True, slots=True)
class DiagnosticDeltaRecord:
    """Descriptive pairwise distances with deliberately no tolerance verdict."""

    canonical_numerics_id: str
    pytorch_witness_id: str
    pytorch_wheel_sha256: str
    canonical_to_pytorch_float32_maximum_absolute_delta: float
    canonical_to_pytorch_float64_maximum_absolute_delta: float
    pytorch_float32_to_float64_maximum_absolute_delta: float


def _require_pinned_runtime() -> None:
    require_pinned_runtime()


def _torch_dtype(dtype_identity: WitnessDtype) -> torch.dtype:
    match dtype_identity:
        case "float32":
            return torch.float32
        case "float64":
            return torch.float64
        case unreachable:
            assert_never(unreachable)


def _load_tensor(value: FloatTensor, dtype_identity: WitnessDtype) -> torch.Tensor:
    private_float32 = torch.from_numpy(value.copy())
    return private_float32.to(dtype=_torch_dtype(dtype_identity))


def load_parameters(
    configuration: ModelConfiguration,
    parameters: Mapping[str, FloatTensor],
    dtype_identity: WitnessDtype,
) -> TorchParameterMap:
    """Copy the validated registry exactly, then optionally widen binary32 values to binary64."""

    _require_pinned_runtime()
    validated = validate_parameters(configuration, parameters)
    return {
        spec.name: _load_tensor(validated[spec.name], dtype_identity)
        for spec in parameter_specs(configuration)
    }


def _load_input(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    input_tensor: FloatTensor,
    dtype_identity: WitnessDtype,
) -> torch.Tensor:
    expected_shape = (workload_configuration.batch_size, configuration.input_width)
    checked = require_tensor(input_tensor, numpy.float32, expected_shape, "witness input")
    require_finite(checked, "witness input")
    return _load_tensor(checked, dtype_identity)


def _matrix_multiplication(input_tensor: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.matmul(input_tensor, weight.transpose(0, 1))


def _rms_norm(
    residual_stream: torch.Tensor,
    normalization_scale: torch.Tensor,
    rms_epsilon: float,
) -> torch.Tensor:
    mean_square = torch.mean(residual_stream * residual_stream, dim=1)
    inverse_root_mean_square = torch.rsqrt(mean_square + rms_epsilon)
    return (
        residual_stream * inverse_root_mean_square.unsqueeze(1) * normalization_scale.unsqueeze(0)
    )


def _block_forward(
    parameters: TorchParameterMap,
    block_number: int,
    residual_stream: torch.Tensor,
    rms_epsilon: float,
) -> torch.Tensor:
    prefix = block_prefix(block_number)
    normalized = _rms_norm(
        residual_stream,
        parameters[f"{prefix}.normalization_scale"],
        rms_epsilon,
    )
    up_projection = _matrix_multiplication(normalized, parameters[f"{prefix}.up_projection.weight"])
    gate_projection = _matrix_multiplication(
        normalized, parameters[f"{prefix}.gate_projection.weight"]
    )
    sigmoid_gate = torch.sigmoid(gate_projection)
    silu_gate = gate_projection * sigmoid_gate
    gated_activation = up_projection * silu_gate
    block_delta = _matrix_multiplication(
        gated_activation, parameters[f"{prefix}.down_projection.weight"]
    )
    return residual_stream + block_delta


def pytorch_forward(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    parameters: Mapping[str, FloatTensor],
    input_tensor: FloatTensor,
    dtype_identity: WitnessDtype,
) -> torch.Tensor:
    """Run the GRAPH-001 forward graph with Torch primitives on the CPU."""

    loaded_parameters = load_parameters(configuration, parameters, dtype_identity)
    loaded_input = _load_input(configuration, workload_configuration, input_tensor, dtype_identity)
    with torch.no_grad():
        residual_stream = _matrix_multiplication(
            loaded_input, loaded_parameters["input_projection.weight"]
        )
        for block_number in range(configuration.block_count):
            residual_stream = _block_forward(
                loaded_parameters,
                block_number,
                residual_stream,
                configuration.rms_epsilon,
            )
        final_normalized = _rms_norm(
            residual_stream,
            loaded_parameters["final_normalization.normalization_scale"],
            configuration.rms_epsilon,
        )
        output = _matrix_multiplication(
            final_normalized, loaded_parameters["output_projection.weight"]
        )
        if configuration.output_bias:
            output = output + loaded_parameters["output_projection.bias"]
    return output.detach().clone()


def diagnostic_delta_record(
    canonical_output: NDArray[numpy.float32],
    pytorch_float32_output: torch.Tensor,
    pytorch_float64_output: torch.Tensor,
) -> DiagnosticDeltaRecord:
    """Report three pairwise maximum absolute deltas without judging any of them."""

    canonical_float64 = canonical_output.astype(numpy.float64)
    pytorch_float32_as_float64 = pytorch_float32_output.detach().cpu().numpy().astype(numpy.float64)
    pytorch_float64 = pytorch_float64_output.detach().cpu().numpy()
    if not (canonical_float64.shape == pytorch_float32_as_float64.shape == pytorch_float64.shape):
        raise ValueError("the three diagnostic outputs must have the same shape")
    return DiagnosticDeltaRecord(
        CANONICAL_NUMERICS_ID,
        PYTORCH_WITNESS_ID,
        PYTORCH_WHEEL_SHA256,
        float(numpy.max(numpy.abs(canonical_float64 - pytorch_float32_as_float64))),
        float(numpy.max(numpy.abs(canonical_float64 - pytorch_float64))),
        float(numpy.max(numpy.abs(pytorch_float32_as_float64 - pytorch_float64))),
    )


__all__ = [
    "PYTORCH_WHEEL_SHA256",
    "PYTORCH_WITNESS_ID",
    "DiagnosticDeltaRecord",
    "WitnessDtype",
    "WitnessEnvironmentError",
    "diagnostic_delta_record",
    "load_parameters",
    "pytorch_forward",
]
