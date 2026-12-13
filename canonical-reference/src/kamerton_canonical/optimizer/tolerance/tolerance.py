"""Canonical-only TOL-001 propagation for one OPT-STATE-001 apply."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import numpy as np

from ...configuration import OptimizerConfiguration
from ...configuration.optimizer import _is_muon_variant
from ...data_type import Float64Tensor, FloatTensor, ParameterMap
from ...diagnostics.tolerance import compose_absolute_limit
from ...errors import CanonicalReferenceError
from ..cohorts import cohort_count, frozen_cohort_ordinals, optimizer_cohort_layout
from ..ports import (
    OptimizerParameterPlan,
    OptimizerParameterRegistryPort,
    OptimizerParameterSpec,
    authenticate_optimizer_parameter_registry,
    authenticated_optimizer_gradients,
    optimizer_parameter_specifications,
)
from ..state_persistence.codec import (
    BlockwiseMomentEncoding,
    encode_first_moment,
    encode_second_moment,
    is_q8_eligible,
)
from ..update.core import (
    HybridBlockwiseAdamW8bitPayload,
    OptimizerStepRequest,
    OptimizerStepResult,
    UpdateCohortAgeState,
    _authenticate_optimizer_state,
    apply_step,
)
from .q8_tolerance import Q8MomentReconstructionFloor, derive_q8_reconstruction_floor
from .tolerance_arithmetic import floor_norm, immutable_floor, scale_with_floor, validate_floor
from .tolerance_propagation import OptimizerTolerancePropagator
from .tolerance_types import (
    OptimizerApplyToleranceAsset,
    OptimizerRouteEnvelopeRequirement,
    OptimizerTensorTolerance,
    OptimizerToleranceInputs,
)

__all__ = (
    "OptimizerApplyToleranceAsset",
    "OptimizerRouteEnvelopeRequirement",
    "OptimizerTensorTolerance",
    "OptimizerToleranceInputs",
    "derive_optimizer_apply_tolerance_asset",
    "zero_optimizer_tolerance_inputs",
)

_FP32_ROUNDING_REASON_ID: Final = "fp32_optimizer_operation_rounding"
_DEPENDENCY_REASON_ID: Final = "optimizer_dependency_propagation"


def _validated_floor_mapping(
    specifications: Sequence[OptimizerParameterSpec],
    value: Mapping[str, Float64Tensor],
    role: str,
) -> Mapping[str, Float64Tensor]:
    if not isinstance(value, Mapping) or tuple(value) != tuple(
        spec.name for spec in specifications
    ):
        raise CanonicalReferenceError(f"{role} floor names or order do not match the registry")
    captured: dict[str, Float64Tensor] = {}
    for spec in specifications:
        captured[spec.name] = validate_floor(value[spec.name], spec.shape, f"{spec.name}.{role}")
    return MappingProxyType(captured)


def zero_optimizer_tolerance_inputs(
    parameter_plan: OptimizerParameterPlan,
) -> OptimizerToleranceInputs:
    """Create exact-zero prior-state and gradient floors for a validated graph."""

    specifications = optimizer_parameter_specifications(parameter_plan)
    zeros = MappingProxyType(
        {
            spec.name: immutable_floor(np.zeros(spec.shape, dtype=np.float64))
            for spec in specifications
        }
    )
    products = immutable_floor(np.zeros((cohort_count(parameter_plan),), dtype=np.float64))
    return OptimizerToleranceInputs(
        master_parameter=zeros,
        gradient=zeros,
        first_moment=zeros,
        second_moment=zeros,
        first_beta_product=products,
        second_beta_product=products,
    )


def _tensor_tolerance(
    comparison_id: str,
    floor: Float64Tensor,
    q8: Q8MomentReconstructionFloor | None = None,
) -> OptimizerTensorTolerance:
    combined = floor if q8 is None else immutable_floor(floor + q8.per_coordinate_absolute_limits)
    reasons = (
        _DEPENDENCY_REASON_ID,
        _FP32_ROUNDING_REASON_ID,
        *((q8.physical_reason_id,) if q8 is not None else ()),
    )
    absolute = compose_absolute_limit(
        0.0,
        absolute_floors=((_DEPENDENCY_REASON_ID, floor_norm(combined)),),
        dependencies=(),
    )
    return OptimizerTensorTolerance(
        comparison_id=comparison_id,
        shape=combined.shape,
        per_coordinate_absolute_limits=combined,
        concrete_absolute_floor=absolute.absolute_limit,
        q8_reconstruction=q8,
        physical_reason_ids=reasons,
    )


def _product_floor(
    product: FloatTensor,
    source_floor: Float64Tensor,
    beta: np.float32,
    frozen: frozenset[int],
) -> tuple[FloatTensor, Float64Tensor]:
    result = product.copy()
    floor = np.array(source_floor, dtype=np.float64, copy=True)
    active = np.ones(product.shape, dtype=np.bool_)
    if frozen:
        active[np.fromiter(frozen, dtype=np.int64, count=len(frozen))] = False
    if bool(active.any()):
        scaled, scaled_floor = scale_with_floor(product[active], source_floor[active], beta)
        result[active] = scaled
        floor[active] = scaled_floor
    return result, immutable_floor(floor)


def _stored_moment_matches(
    stored: object,
    logical: FloatTensor,
    *,
    second: bool,
) -> bool:
    if isinstance(stored, np.ndarray):
        return stored.dtype == np.dtype(np.float32) and np.array_equal(
            stored.view(np.uint32), logical.view(np.uint32)
        )
    if type(stored) is not BlockwiseMomentEncoding:
        return False
    expected = encode_second_moment(logical) if second else encode_first_moment(logical)
    return (
        stored.kind == expected.kind
        and np.array_equal(stored.moment_code, expected.moment_code)
        and np.array_equal(
            stored.moment_scale.view(np.uint32), expected.moment_scale.view(np.uint32)
        )
    )


@dataclass(frozen=True, slots=True)
class _ValidatedApply:
    parameters: Mapping[str, FloatTensor]
    gradients: Mapping[str, FloatTensor]
    old_first: ParameterMap
    old_second: ParameterMap
    cohort_ages: UpdateCohortAgeState
    inputs: OptimizerToleranceInputs
    specifications: Sequence[OptimizerParameterSpec]


@dataclass(frozen=True, slots=True)
class _PropagationState:
    propagator: OptimizerTolerancePropagator
    first_product: FloatTensor
    first_product_floor: Float64Tensor
    second_product: FloatTensor
    second_product_floor: Float64Tensor


@dataclass(frozen=True, slots=True)
class _DerivedRows:
    masters: tuple[OptimizerTensorTolerance, ...]
    first_moments: tuple[OptimizerTensorTolerance, ...]
    second_moments: tuple[OptimizerTensorTolerance, ...]
    routes: tuple[OptimizerRouteEnvelopeRequirement, ...]


def _validate_apply(
    parameter_plan: OptimizerParameterPlan,
    optimizer: OptimizerConfiguration,
    request: OptimizerStepRequest,
    inputs: OptimizerToleranceInputs,
    parameter_registry_port: OptimizerParameterRegistryPort,
) -> _ValidatedApply:
    if type(optimizer) is not OptimizerConfiguration:
        raise CanonicalReferenceError("optimizer must be an exact validated configuration")
    if _is_muon_variant(optimizer.optimizer_variant):
        raise CanonicalReferenceError(
            "Muon requires its own independently derived qualification asset"
        )
    if type(inputs) is not OptimizerToleranceInputs:
        raise CanonicalReferenceError("inputs must be exact OptimizerToleranceInputs")
    if type(request) is not OptimizerStepRequest:
        raise CanonicalReferenceError("request must be an exact OptimizerStepRequest")
    parameters, parameter_generation_id, specifications = authenticate_optimizer_parameter_registry(
        parameter_plan=parameter_plan,
        registry=request.parameter_registry,
        registry_port=parameter_registry_port,
    )
    gradients = authenticated_optimizer_gradients(
        parameter_plan=parameter_plan,
        gradient_registry=request.gradient_registry,
        current_parameter_generation_id=parameter_generation_id,
    )
    authenticated_state = _authenticate_optimizer_state(
        parameter_plan=parameter_plan,
        optimizer_configuration=optimizer,
        parameter_generation_id=parameter_generation_id,
        optimizer_state=request.optimizer_state,
    )
    product_shape = authenticated_state.cohort_ages.first_beta_product.shape
    validated = OptimizerToleranceInputs(
        master_parameter=_validated_floor_mapping(
            specifications, inputs.master_parameter, "master_parameter"
        ),
        gradient=_validated_floor_mapping(specifications, inputs.gradient, "gradient"),
        first_moment=_validated_floor_mapping(specifications, inputs.first_moment, "first_moment"),
        second_moment=_validated_floor_mapping(
            specifications, inputs.second_moment, "second_moment"
        ),
        first_beta_product=validate_floor(
            inputs.first_beta_product, product_shape, "first_beta_product"
        ),
        second_beta_product=validate_floor(
            inputs.second_beta_product, product_shape, "second_beta_product"
        ),
    )
    return _ValidatedApply(
        parameters,
        gradients,
        authenticated_state.first_moment,
        authenticated_state.second_moment,
        authenticated_state.cohort_ages,
        validated,
        specifications,
    )


def _prepare_propagation(
    parameter_plan: OptimizerParameterPlan,
    optimizer: OptimizerConfiguration,
    request: OptimizerStepRequest,
    validated: _ValidatedApply,
) -> _PropagationState:
    frozen = frozen_cohort_ordinals(parameter_plan, request.freeze_selection)
    ages = validated.cohort_ages
    first_product, first_floor = _product_floor(
        ages.first_beta_product,
        validated.inputs.first_beta_product,
        np.float32(optimizer.beta_one),
        frozen,
    )
    second_product, second_floor = _product_floor(
        ages.second_beta_product,
        validated.inputs.second_beta_product,
        np.float32(optimizer.beta_two),
        frozen,
    )
    propagator = OptimizerTolerancePropagator(
        cohort_layout=optimizer_cohort_layout(parameter_plan),
        optimizer=optimizer,
        parameter_registry=validated.parameters,
        gradient_registry=validated.gradients,
        inputs=validated.inputs,
        first_product=first_product,
        first_product_floor=first_floor,
        second_product=second_product,
        second_product_floor=second_floor,
        frozen=frozen,
    )
    return _PropagationState(propagator, first_product, first_floor, second_product, second_floor)


def _verify_products(state: _PropagationState, result: OptimizerStepResult) -> None:
    ages = result.optimizer_state.cohort_ages
    if not np.array_equal(
        state.first_product.view(np.uint32), ages.first_beta_product.view(np.uint32)
    ) or not np.array_equal(
        state.second_product.view(np.uint32), ages.second_beta_product.view(np.uint32)
    ):
        raise CanonicalReferenceError(
            "optimizer product tolerance arithmetic drifted from canonical apply"
        )


def _q8_floors(
    payload: object,
    spec: OptimizerParameterSpec,
    first_stored: object,
    second_stored: object,
) -> tuple[Q8MomentReconstructionFloor | None, Q8MomentReconstructionFloor | None]:
    if not isinstance(payload, HybridBlockwiseAdamW8bitPayload) or not is_q8_eligible(spec):
        return None, None
    if not isinstance(first_stored, BlockwiseMomentEncoding) or not isinstance(
        second_stored, BlockwiseMomentEncoding
    ):
        raise CanonicalReferenceError("eligible hybrid moment lacks q8 storage")
    return (
        derive_q8_reconstruction_floor(first_stored),
        derive_q8_reconstruction_floor(second_stored),
    )


def _derive_rows(
    validated: _ValidatedApply,
    state: _PropagationState,
    result: OptimizerStepResult,
    specifications: Sequence[OptimizerParameterSpec],
) -> _DerivedRows:
    master_rows: list[OptimizerTensorTolerance] = []
    first_rows: list[OptimizerTensorTolerance] = []
    second_rows: list[OptimizerTensorTolerance] = []
    routes: list[OptimizerRouteEnvelopeRequirement] = []
    payload = result.optimizer_state.payload
    for spec in specifications:
        derived = state.propagator.derive(
            spec,
            validated.old_first[spec.name],
            validated.old_second[spec.name],
        )
        if not np.array_equal(
            derived.master_parameter.view(np.uint32),
            result.parameter_registry[spec.name].view(np.uint32),
        ):
            raise CanonicalReferenceError(
                "optimizer tolerance arithmetic drifted from canonical apply"
            )
        routes.extend(derived.route_requirements)
        first_stored = payload.first_moment[spec.name]
        second_stored = payload.second_moment[spec.name]
        if not _stored_moment_matches(
            first_stored, derived.first_moment, second=False
        ) or not _stored_moment_matches(second_stored, derived.second_moment, second=True):
            raise CanonicalReferenceError(
                "optimizer moment tolerance arithmetic drifted from apply"
            )
        first_q8, second_q8 = _q8_floors(payload, spec, first_stored, second_stored)
        master_rows.append(
            _tensor_tolerance(f"{spec.name}.master_parameter", derived.master_parameter_floor)
        )
        first_rows.append(
            _tensor_tolerance(f"{spec.name}.first_moment", derived.first_moment_floor, first_q8)
        )
        second_rows.append(
            _tensor_tolerance(f"{spec.name}.second_moment", derived.second_moment_floor, second_q8)
        )
    return _DerivedRows(tuple(master_rows), tuple(first_rows), tuple(second_rows), tuple(routes))


def derive_optimizer_apply_tolerance_asset(
    parameter_plan: OptimizerParameterPlan,
    optimizer: OptimizerConfiguration,
    request: OptimizerStepRequest,
    inputs: OptimizerToleranceInputs,
    *,
    parameter_registry_port: OptimizerParameterRegistryPort,
) -> OptimizerApplyToleranceAsset:
    """Derive one apply's floors from canonical inputs before any engine is observed."""

    validated = _validate_apply(parameter_plan, optimizer, request, inputs, parameter_registry_port)
    state = _prepare_propagation(parameter_plan, optimizer, request, validated)
    result = apply_step(
        parameter_plan=parameter_plan,
        optimizer_configuration=optimizer,
        request=request,
        parameter_registry_port=parameter_registry_port,
    )
    _verify_products(state, result)
    rows = _derive_rows(
        validated,
        state,
        result,
        validated.specifications,
    )
    return OptimizerApplyToleranceAsset(
        asset_version="tol001_optimizer_apply_asset_v1",
        tolerance_decision_id="TOL-001",
        master_parameters=rows.masters,
        first_moments=rows.first_moments,
        second_moments=rows.second_moments,
        first_beta_product=_tensor_tolerance(
            "optimizer_state.first_beta_product", state.first_product_floor
        ),
        second_beta_product=_tensor_tolerance(
            "optimizer_state.second_beta_product", state.second_product_floor
        ),
        exact_update_count=result.optimizer_state.cohort_ages.update_count,
        route_envelope_requirements=rows.routes,
    )
