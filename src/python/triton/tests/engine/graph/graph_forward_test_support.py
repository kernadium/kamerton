"""Authenticated nondegenerate graph fixtures and independent Torch expectations."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
from kamerton_canonical.configuration import ConfigurationRecord as CanonicalConfiguration
from kamerton_canonical.configuration import parse_configuration as canonical_parse
from kamerton_canonical.configuration import validate_configuration as canonical_validate
from kamerton_canonical.data_type import FloatTensor, Target
from kamerton_canonical.engine import (
    BackwardRequest,
    CachedForwardRequest,
    ForwardNumericRequest,
)
from kamerton_canonical.engine import ForwardResult as CanonicalForwardResult
from kamerton_canonical.engine import backward as canonical_backward
from kamerton_canonical.engine import forward as canonical_forward

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ConfigurationRecord,
    ExecutionConfiguration,
    LossIdentity,
    ModelConfiguration,
    NumericDataType,
    WorkloadConfiguration,
    parse_configuration,
    serialize_configuration,
)
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import ParameterRegistry


def admitted_graph_configuration(
    *,
    output_bias: bool = False,
    loss_identity: LossIdentity | None = LossIdentity.MEAN_SQUARED_ERROR,
    compute_dtype: NumericDataType = NumericDataType.FP32,
    width: int | None = None,
) -> AdmittedConfiguration:
    """Return one authenticated two-block graph with non-square projections.

    ``width``, when given, sets both the model and the intermediate width.
    """

    model = ModelConfiguration(
        input_width=3,
        model_width=4 if width is None else width,
        intermediate_width=5 if width is None else width,
        block_count=2,
        output_width=2,
        output_bias=output_bias,
        rms_epsilon=1.0e-5,
    )
    execution = ExecutionConfiguration(
        engine_id="triton",
        backend_id="torch_rocm",
        provider_id="project_triton",
        configuration_id="graph_forward_test",
        target_id="gfx1151",
        device_id="test_gpu",
        master_data_type=NumericDataType.FP32,
        compute_data_type=compute_dtype,
        accumulation_data_type=NumericDataType.FP32,
        storage_data_type=compute_dtype,
        materialization_permission="forbid",
    )
    payload = serialize_configuration(
        ConfigurationRecord(model, None, execution, WorkloadConfiguration(2, loss_identity))
    )
    return parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def graph_input(device: torch.device) -> tuple[torch.Tensor, TensorView]:
    """Return a noncontiguous input and its exact transposed provenance."""

    source = torch.tensor(
        ((0.25, -0.75), (1.5, 0.5), (-1.0, 2.0)),
        dtype=torch.float32,
        device=device,
    )
    logical = source.transpose(0, 1)
    view = torch_backend.admit_tensor(
        logical,
        NormalizedLayoutTransform((1, 0), (1, 1)),
    )
    return logical, view


def graph_target(
    loss_identity: LossIdentity,
    device: torch.device,
    *,
    mean_squared_error_storage: tuple[tuple[float, ...], ...] = ((0.25, 1.5), (-0.5, 0.75)),
) -> tuple[torch.Tensor, TensorView]:
    """Return one selected-loss target, including a transposed MSE route.

    The MSE target is the transpose of ``mean_squared_error_storage``, admitted as such.
    """

    if loss_identity is LossIdentity.MEAN_SQUARED_ERROR:
        storage = torch.tensor(
            mean_squared_error_storage,
            dtype=torch.float32,
            device=device,
        )
        tensor = storage.transpose(0, 1)
        return tensor, torch_backend.admit_tensor(
            tensor,
            NormalizedLayoutTransform((1, 0), (1, 1)),
        )
    tensor = torch.tensor((1, 0), dtype=torch.uint32, device=device)
    return tensor, torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(1),
    )


def _parameter(registry: ParameterRegistry, name: str) -> torch.Tensor:
    return torch_backend.logical_tensor(registry[name].tensor_view)


def _torch_graph(
    configuration: AdmittedConfiguration,
    input_tensor: torch.Tensor,
    parameter: Callable[[str], torch.Tensor],
) -> torch.Tensor:
    model = configuration.model_configuration
    residual = input_tensor.contiguous() @ parameter("input_projection.weight").transpose(0, 1)
    for block_number in range(model.block_count):
        prefix = f"blocks.{block_number:08d}."
        mean_square = torch.mean(residual * residual, dim=1, keepdim=True)
        normalized = residual * torch.rsqrt(mean_square + model.rms_epsilon)
        normalized = normalized * parameter(prefix + "normalization_scale")
        up = normalized @ parameter(prefix + "up_projection.weight").transpose(0, 1)
        gate = normalized @ parameter(prefix + "gate_projection.weight").transpose(0, 1)
        gated = up * (gate * torch.sigmoid(gate))
        delta = gated @ parameter(prefix + "down_projection.weight").transpose(0, 1)
        residual = residual + delta
    mean_square = torch.mean(residual * residual, dim=1, keepdim=True)
    normalized = residual * torch.rsqrt(mean_square + model.rms_epsilon)
    normalized = normalized * parameter("final_normalization.normalization_scale")
    output = normalized @ parameter("output_projection.weight").transpose(0, 1)
    if model.output_bias:
        output = output + parameter("output_projection.bias")
    return output


def torch_graph_reference(
    configuration: AdmittedConfiguration,
    registry: ParameterRegistry,
    input_tensor: torch.Tensor,
) -> torch.Tensor:
    """Evaluate GRAPH-001 independently through Torch eager fp32 operators."""

    return _torch_graph(configuration, input_tensor, lambda name: _parameter(registry, name))


@dataclass(frozen=True, slots=True)
class TorchGraphBackwardReference:
    loss: torch.Tensor
    input_gradient: torch.Tensor
    gradients: dict[str, torch.Tensor]


def torch_graph_backward_reference(
    configuration: AdmittedConfiguration,
    registry: ParameterRegistry,
    input_tensor: torch.Tensor,
    target: torch.Tensor,
) -> TorchGraphBackwardReference:
    """Differentiate independent eager equations for the complete graph and selected loss."""

    parameters = {
        entry.name.canonical_name: _parameter(registry, entry.name.canonical_name)
        .detach()
        .clone()
        .requires_grad_()
        for entry in registry
    }
    differentiable_input = input_tensor.detach().clone().requires_grad_()
    output = _torch_graph(configuration, differentiable_input, parameters.__getitem__)
    if configuration.require_workload().loss_identity is LossIdentity.MEAN_SQUARED_ERROR:
        difference = output - target
        loss = torch.mean(difference * difference)
    else:
        indices = target.to(torch.int64)
        rows = torch.arange(output.shape[0], device=output.device)
        loss = torch.mean(torch.logsumexp(output, dim=1) - output[rows, indices])
    names = tuple(parameters)
    differentiated = torch.autograd.grad(
        loss,
        (differentiable_input, *(parameters[name] for name in names)),
    )
    gradients = dict(zip(names, differentiated[1:], strict=True))
    return TorchGraphBackwardReference(loss, differentiated[0], gradients)


def host_parameters(registry: ParameterRegistry) -> dict[str, FloatTensor]:
    """Copy every master parameter to the host, by canonical name."""

    return {
        entry.name.canonical_name: np.array(
            _parameter(registry, entry.name.canonical_name).detach().cpu().numpy(),
            dtype=np.float32,
            order="C",
            copy=True,
        )
        for entry in registry
    }


def _canonical_bfloat16_forward(
    configuration: AdmittedConfiguration,
    registry: ParameterRegistry,
    input_tensor: torch.Tensor,
) -> tuple[CanonicalConfiguration, dict[str, FloatTensor], CanonicalForwardResult]:
    """Reuse current canonical BF16 stores and FP64 arithmetic, without a native oracle."""

    return canonical_bfloat16_forward_of(
        configuration, host_parameters(registry), input_tensor, trace=False
    )


def canonical_bfloat16_forward_of(
    configuration: AdmittedConfiguration,
    parameters: dict[str, FloatTensor],
    input_tensor: torch.Tensor,
    *,
    trace: bool,
) -> tuple[CanonicalConfiguration, dict[str, FloatTensor], CanonicalForwardResult]:
    assert configuration.execution_configuration.compute_data_type is NumericDataType.BF16
    canonical_configuration = canonical_validate(
        canonical_parse(
            configuration.serialize(),
            expected_byte_count=configuration.byte_count,
            expected_sha256=configuration.configuration_sha256,
        )
    )
    workload = canonical_configuration.workload_configuration
    assert workload is not None
    result = canonical_forward(
        canonical_configuration.model_configuration,
        workload,
        parameters,
        np.array(input_tensor.detach().cpu().numpy(), dtype=np.float32, order="C", copy=True),
        CachedForwardRequest(
            "bf16_graph_reference",
            configuration.configuration_sha256,
            ForwardNumericRequest("bf16", trace),
        ),
    )
    return canonical_configuration, parameters, result


def canonical_bfloat16_graph_reference(
    configuration: AdmittedConfiguration,
    registry: ParameterRegistry,
    input_tensor: torch.Tensor,
) -> torch.Tensor:
    """Return the independent BF16 whole-graph output using current canonical semantics."""

    _, _, result = _canonical_bfloat16_forward(configuration, registry, input_tensor)
    return torch.tensor(result.output, dtype=torch.bfloat16, device=input_tensor.device)


def canonical_bfloat16_graph_backward_reference(
    configuration: AdmittedConfiguration,
    registry: ParameterRegistry,
    input_tensor: torch.Tensor,
    target: torch.Tensor,
) -> TorchGraphBackwardReference:
    """Return canonical BF16 input gradients and FP32 parameter gradients for either loss."""

    canonical_configuration, parameters, forward_result = _canonical_bfloat16_forward(
        configuration, registry, input_tensor
    )
    workload = canonical_configuration.workload_configuration
    assert workload is not None
    result = canonical_backward(
        canonical_configuration.model_configuration,
        workload,
        parameters,
        forward_result,
        BackwardRequest(
            cast(Target, np.array(target.detach().cpu().numpy(), order="C", copy=True)),
            configuration.configuration_sha256,
        ),
    )
    device = input_tensor.device
    return TorchGraphBackwardReference(
        torch.tensor(result.loss, dtype=torch.float32, device=device),
        torch.tensor(result.input_gradient, dtype=torch.bfloat16, device=device),
        {
            name: torch.tensor(value, dtype=torch.float32, device=device)
            for name, value in result.gradient_registry.entries.items()
        },
    )
