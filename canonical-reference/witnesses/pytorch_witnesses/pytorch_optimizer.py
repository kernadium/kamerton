"""Verdict-free pinned CPU PyTorch testimony for both approved AdamW variants."""

import hashlib
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, final

import numpy as np
import torch

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
)
from kamerton_canonical.data_type import CANONICAL_NUMERICS_ID, FloatTensor, ParameterMap
from kamerton_canonical.engine import (
    GradientRegistry,
    parameter_specs,
    validate_parameters,
)
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.update.core import OptimizerStepRequest, OptimizerStepResult
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
)
from witnesses.pytorch_witnesses.pytorch_environment import PYTORCH_WHEEL_SHA256
from witnesses.pytorch_witnesses.pytorch_forward import WitnessDtype, load_parameters
from witnesses.pytorch_witnesses.pytorch_optimizer_metrics import (
    canonical_registry_as_float64,
    independent_moment_registries,
    maximum_absolute_delta,
    torch_registry_as_float64,
)
from witnesses.pytorch_witnesses.pytorch_optimizer_provenance import optimizer_source_identity

PYTORCH_OPTIMIZER_WITNESS_ID: Final = "pytorch_2_15_0_cpu_adamw_diagnostic_v1"

type TorchTensorRegistry = Mapping[str, torch.Tensor]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class PytorchOptimizerSnapshot:
    pytorch_optimizer_witness_id: str
    comparison_input_sha256: str
    optimizer_variant: OptimizerVariant
    dtype_identity: WitnessDtype
    step_count: int
    parameter_registry: TorchTensorRegistry
    first_moment: TorchTensorRegistry
    second_moment: TorchTensorRegistry


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class PairwiseMaximumAbsoluteDeltas:
    canonical_to_pytorch_float32: float
    canonical_to_pytorch_float64: float
    pytorch_float32_to_float64: float


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerDiagnosticDeltaRecord:
    canonical_numerics_id: str
    source_commit: str
    source_dirty: bool
    pytorch_optimizer_witness_id: str
    pytorch_wheel_sha256: str
    comparison_input_sha256: str
    optimizer_variant: OptimizerVariant
    step_count: int
    parameter_registry_deltas: PairwiseMaximumAbsoluteDeltas
    first_moment_deltas: PairwiseMaximumAbsoluteDeltas
    second_moment_deltas: PairwiseMaximumAbsoluteDeltas


def _capture_registry(
    configuration: ModelConfiguration, registry: Mapping[str, FloatTensor]
) -> ParameterMap:
    captured = deepcopy(dict(registry))
    validate_parameters(configuration, captured)
    return captured


def _validate_gradient_sequence(
    configuration: ModelConfiguration,
    gradient_registries: tuple[Mapping[str, FloatTensor], ...],
) -> tuple[ParameterMap, ...]:
    if len(gradient_registries) not in (1, 2):
        raise ValueError("the diagnostic optimizer witness accepts exactly one or two steps")
    return tuple(
        _capture_registry(configuration, gradient_registry)
        for gradient_registry in gradient_registries
    )


def _framed(value: str | bytes) -> bytes:
    encoded = value.encode("utf-8") if isinstance(value, str) else value
    return len(encoded).to_bytes(8, byteorder="little") + encoded


def _comparison_input_sha256(
    configuration: ModelConfiguration,
    optimizer_configuration: OptimizerConfiguration,
    parameters: ParameterMap,
    gradients: tuple[ParameterMap, ...],
) -> str:
    digest = hashlib.sha256()
    digest.update(_framed("kamerton-pytorch-optimizer-witness-input-v1"))
    metadata = (
        ("input_width", configuration.input_width),
        ("model_width", configuration.model_width),
        ("intermediate_width", configuration.intermediate_width),
        ("block_count", configuration.block_count),
        ("output_width", configuration.output_width),
        ("rms_epsilon", configuration.rms_epsilon),
        ("output_bias", configuration.output_bias),
        ("optimizer_variant", optimizer_configuration.optimizer_variant),
        ("learning_rate", optimizer_configuration.learning_rate),
        ("beta_one", optimizer_configuration.beta_one),
        ("beta_two", optimizer_configuration.beta_two),
        ("optimizer_epsilon", optimizer_configuration.optimizer_epsilon),
        ("weight_decay", optimizer_configuration.weight_decay),
        ("variant_payload", "empty"),
    )
    for name, value in metadata:
        digest.update(_framed(name))
        digest.update(_framed(str(value)))
    for role, registry in (
        ("parameter_registry", parameters),
        *(
            (f"gradient_registry.{step_number:08d}", value)
            for step_number, value in enumerate(gradients)
        ),
    ):
        digest.update(_framed(role))
        for name, tensor in registry.items():
            digest.update(_framed(name))
            digest.update(_framed(",".join(str(dimension) for dimension in tensor.shape)))
            digest.update(_framed(tensor.astype("<f4", copy=False).tobytes(order="C")))
    return digest.hexdigest()


def _build_torch_parameters(
    configuration: ModelConfiguration,
    parameter_registry: Mapping[str, FloatTensor],
    dtype_identity: WitnessDtype,
) -> dict[str, torch.nn.Parameter]:
    loaded = load_parameters(configuration, parameter_registry, dtype_identity)
    return {
        name: torch.nn.Parameter(tensor.detach().clone(), requires_grad=True)
        for name, tensor in loaded.items()
    }


def _build_torch_optimizer(
    configuration: ModelConfiguration,
    optimizer_configuration: OptimizerConfiguration,
    parameters: Mapping[str, torch.nn.Parameter],
) -> torch.optim.AdamW:
    decaying_parameters = [
        parameters[spec.name] for spec in parameter_specs(configuration) if spec.kind != "bias"
    ]
    bias_parameters = [
        parameters[spec.name] for spec in parameter_specs(configuration) if spec.kind == "bias"
    ]
    optimizer = torch.optim.AdamW(
        decaying_parameters,
        lr=optimizer_configuration.learning_rate,
        betas=(optimizer_configuration.beta_one, optimizer_configuration.beta_two),
        eps=optimizer_configuration.optimizer_epsilon,
        weight_decay=optimizer_configuration.weight_decay,
        amsgrad=False,
        maximize=False,
        foreach=False,
        capturable=False,
        differentiable=False,
        fused=False,
    )
    if bias_parameters:
        optimizer.add_param_group({"params": bias_parameters, "weight_decay": 0.0})
    return optimizer


def _apply_fixed_gradient(
    parameters: Mapping[str, torch.nn.Parameter], gradient_registry: ParameterMap
) -> None:
    for name, parameter in parameters.items():
        gradient = torch.from_numpy(gradient_registry[name].copy()).to(dtype=parameter.dtype)
        parameter.grad = gradient


def _clone_optimizer_state_tensor(
    optimizer: torch.optim.AdamW,
    parameter: torch.nn.Parameter,
    state_name: str,
) -> torch.Tensor:
    state_value = optimizer.state[parameter].get(state_name)
    if not isinstance(state_value, torch.Tensor):
        raise RuntimeError(f"PyTorch AdamW did not publish tensor state {state_name}")
    return state_value.detach().clone()


def _require_step_receipt(
    optimizer: torch.optim.AdamW,
    parameters: Mapping[str, torch.nn.Parameter],
    expected_step_count: int,
) -> None:
    for parameter in parameters.values():
        step = optimizer.state[parameter].get("step")
        if not isinstance(step, torch.Tensor) or int(step.item()) != expected_step_count:
            raise RuntimeError("PyTorch AdamW state has an unexpected step receipt")


def pytorch_adamw_steps(
    *,
    configuration: ModelConfiguration,
    optimizer_configuration: OptimizerConfiguration,
    parameter_registry: Mapping[str, FloatTensor],
    gradient_registries: tuple[Mapping[str, FloatTensor], ...],
    dtype_identity: WitnessDtype,
) -> PytorchOptimizerSnapshot:
    """Run one or two plain AdamW steps as the pinned comparison leg for either variant."""

    validated_parameters = _capture_registry(configuration, parameter_registry)
    validated_gradients = _validate_gradient_sequence(configuration, gradient_registries)
    _ = create_state(
        graph_configuration=configuration,
        optimizer_configuration=optimizer_configuration,
        parameter_registry=validated_parameters,
    )
    comparison_input_sha256 = _comparison_input_sha256(
        configuration, optimizer_configuration, validated_parameters, validated_gradients
    )
    parameters = _build_torch_parameters(configuration, validated_parameters, dtype_identity)
    optimizer = _build_torch_optimizer(configuration, optimizer_configuration, parameters)
    for gradient_registry in validated_gradients:
        _apply_fixed_gradient(parameters, gradient_registry)
        optimizer.step()
    step_count = len(validated_gradients)
    _require_step_receipt(optimizer, parameters, step_count)
    return PytorchOptimizerSnapshot(
        pytorch_optimizer_witness_id=PYTORCH_OPTIMIZER_WITNESS_ID,
        comparison_input_sha256=comparison_input_sha256,
        optimizer_variant=optimizer_configuration.optimizer_variant,
        dtype_identity=dtype_identity,
        step_count=step_count,
        parameter_registry=MappingProxyType(
            {name: parameter.detach().clone() for name, parameter in parameters.items()}
        ),
        first_moment=MappingProxyType(
            {
                name: _clone_optimizer_state_tensor(optimizer, parameter, "exp_avg")
                for name, parameter in parameters.items()
            }
        ),
        second_moment=MappingProxyType(
            {
                name: _clone_optimizer_state_tensor(optimizer, parameter, "exp_avg_sq")
                for name, parameter in parameters.items()
            }
        ),
    )


def _pairwise_deltas(
    canonical: Mapping[str, np.ndarray[tuple[int, ...], np.dtype[np.float64]]],
    pytorch_float32: Mapping[str, np.ndarray[tuple[int, ...], np.dtype[np.float64]]],
    pytorch_float64: Mapping[str, np.ndarray[tuple[int, ...], np.dtype[np.float64]]],
) -> PairwiseMaximumAbsoluteDeltas:
    return PairwiseMaximumAbsoluteDeltas(
        canonical_to_pytorch_float32=maximum_absolute_delta(canonical, pytorch_float32),
        canonical_to_pytorch_float64=maximum_absolute_delta(canonical, pytorch_float64),
        pytorch_float32_to_float64=maximum_absolute_delta(pytorch_float32, pytorch_float64),
    )


def _canonical_optimizer_steps(
    configuration: ModelConfiguration,
    optimizer_configuration: OptimizerConfiguration,
    parameter_registry: Mapping[str, FloatTensor],
    gradient_registries: tuple[Mapping[str, FloatTensor], ...],
) -> OptimizerStepResult:
    validated_gradients = _validate_gradient_sequence(configuration, gradient_registries)
    current_parameters: Mapping[str, FloatTensor] = validate_parameters(
        configuration, parameter_registry
    )
    current_state = create_state(
        graph_configuration=configuration,
        optimizer_configuration=optimizer_configuration,
        parameter_registry=current_parameters,
    )
    result: OptimizerStepResult | None = None
    for gradient_registry in validated_gradients:
        result = apply_step(
            graph_configuration=configuration,
            optimizer_configuration=optimizer_configuration,
            request=OptimizerStepRequest(
                phase_context=OptimizerOnlyContext(),
                parameter_registry=current_parameters,
                gradient_registry=GradientRegistry(
                    entries=gradient_registry,
                    source_parameter_generation_id=current_state.parameter_generation_id,
                ),
                optimizer_state=current_state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
        )
        current_parameters = result.parameter_registry
        current_state = result.optimizer_state
    if result is None:
        raise AssertionError("validated optimizer witness gradient sequence cannot be empty")
    return result


def _build_diagnostic_delta_record(
    *,
    configuration: ModelConfiguration,
    canonical_result: OptimizerStepResult,
    pytorch_float32: PytorchOptimizerSnapshot,
    pytorch_float64: PytorchOptimizerSnapshot,
    comparison_identity: tuple[str, int],
) -> OptimizerDiagnosticDeltaRecord:
    comparison_input_sha256, step_count = comparison_identity
    optimizer_variant = canonical_result.optimizer_state.optimizer_variant
    observed_identities = tuple(
        (
            snapshot.pytorch_optimizer_witness_id,
            snapshot.optimizer_variant,
            snapshot.dtype_identity,
            snapshot.comparison_input_sha256,
            snapshot.step_count,
        )
        for snapshot in (pytorch_float32, pytorch_float64)
    )
    expected_prefix = (PYTORCH_OPTIMIZER_WITNESS_ID, optimizer_variant)
    expected_identities = tuple(
        (*expected_prefix, dtype, comparison_input_sha256, step_count)
        for dtype in ("float32", "float64")
    )
    canonical_step_count = canonical_result.optimizer_state.cohort_ages.update_count
    if observed_identities != expected_identities or canonical_step_count != step_count:
        raise RuntimeError("optimizer diagnostic legs do not share one input identity")
    logical_first, logical_second = independent_moment_registries(
        configuration=configuration,
        optimizer_variant=optimizer_variant,
        payload=canonical_result.optimizer_state.payload,
    )
    canonical_registries = (
        canonical_registry_as_float64(configuration, canonical_result.parameter_registry),
        canonical_registry_as_float64(configuration, logical_first),
        canonical_registry_as_float64(configuration, logical_second),
    )
    float32_registries = tuple(
        torch_registry_as_float64(configuration, registry, "float32")
        for registry in (
            pytorch_float32.parameter_registry,
            pytorch_float32.first_moment,
            pytorch_float32.second_moment,
        )
    )
    float64_registries = tuple(
        torch_registry_as_float64(configuration, registry, "float64")
        for registry in (
            pytorch_float64.parameter_registry,
            pytorch_float64.first_moment,
            pytorch_float64.second_moment,
        )
    )
    deltas = tuple(
        _pairwise_deltas(canonical, float32, float64)
        for canonical, float32, float64 in zip(
            canonical_registries, float32_registries, float64_registries, strict=True
        )
    )
    source_commit, source_dirty = optimizer_source_identity()
    return OptimizerDiagnosticDeltaRecord(
        canonical_numerics_id=CANONICAL_NUMERICS_ID,
        source_commit=source_commit,
        source_dirty=source_dirty,
        pytorch_optimizer_witness_id=PYTORCH_OPTIMIZER_WITNESS_ID,
        pytorch_wheel_sha256=PYTORCH_WHEEL_SHA256,
        comparison_input_sha256=comparison_input_sha256,
        optimizer_variant=optimizer_variant,
        step_count=step_count,
        parameter_registry_deltas=deltas[0],
        first_moment_deltas=deltas[1],
        second_moment_deltas=deltas[2],
    )


def diagnostic_optimizer_delta_record(
    *,
    configuration: ModelConfiguration,
    optimizer_configuration: OptimizerConfiguration,
    parameter_registry: Mapping[str, FloatTensor],
    gradient_registries: tuple[Mapping[str, FloatTensor], ...],
) -> OptimizerDiagnosticDeltaRecord:
    """Run canonical and Torch fp32/fp64 legs and report distances without a verdict."""
    captured_parameters = _capture_registry(configuration, parameter_registry)
    captured_gradients = _validate_gradient_sequence(configuration, gradient_registries)
    comparison_input_sha256 = _comparison_input_sha256(
        configuration, optimizer_configuration, captured_parameters, captured_gradients
    )
    canonical_result = _canonical_optimizer_steps(
        configuration, optimizer_configuration, captured_parameters, captured_gradients
    )
    pytorch_float32 = pytorch_adamw_steps(
        configuration=configuration,
        optimizer_configuration=optimizer_configuration,
        parameter_registry=captured_parameters,
        gradient_registries=captured_gradients,
        dtype_identity="float32",
    )
    pytorch_float64 = pytorch_adamw_steps(
        configuration=configuration,
        optimizer_configuration=optimizer_configuration,
        parameter_registry=captured_parameters,
        gradient_registries=captured_gradients,
        dtype_identity="float64",
    )
    return _build_diagnostic_delta_record(
        configuration=configuration,
        canonical_result=canonical_result,
        pytorch_float32=pytorch_float32,
        pytorch_float64=pytorch_float64,
        comparison_identity=(comparison_input_sha256, len(captured_gradients)),
    )
