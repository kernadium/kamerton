"""Canonical OPT-STATE-001 AdamW variants and OPT-AGE-001 update semantics."""

from collections.abc import Mapping, Sequence
from copy import replace
from dataclasses import dataclass
from typing import Final, final

import numpy as np

from ... import configuration
from ...configuration.optimizer import _is_muon_variant
from ...data_type import DataTypeError, FloatTensor, ParameterMap, require_finite, require_tensor
from ..cohorts import (
    FreezeSelection,
    cohort_count,
    frozen_cohort_ordinals,
    muon_cohort_ordinals,
    parameter_cohort_activity,
)
from ..muon.blocks import is_muon_parameter
from ..muon.update import update_muon_matrix
from ..ports import (
    OptimizerError,
    OptimizerGradientRegistryPort,
    OptimizerParameterPlan,
    OptimizerParameterRegistryPort,
    OptimizerParameterSpec,
    _require_sha256,
    authenticate_optimizer_parameter_registry,
    authenticated_optimizer_gradients,
    publish_optimizer_parameter_registry,
)
from ..state_persistence.storage import AdamW32Payload as _AdamW32Payload
from ..state_persistence.storage import (
    HybridBlockwiseAdamW8bitPayload as _HybridBlockwiseAdamW8bitPayload,
)
from ..state_persistence.storage import (
    OptimizerPayload,
    authenticate_optimizer_payload,
    create_fresh_payload,
    readonly_tensor,
    store_updated_payload,
)
from .age_update import prepare_update_context
from .transaction_generation import (
    OptimizerOnlyContext,
    OptimizerPhaseContext,
    next_apply_generation,
)
from .update import _ParameterUpdateContext, _update_parameter

AdamW32Payload = _AdamW32Payload
HybridBlockwiseAdamW8bitPayload = _HybridBlockwiseAdamW8bitPayload
_UINT64_MAXIMUM: Final = 0xFFFF_FFFF_FFFF_FFFF


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class UpdateCohortAgeState:
    """Own the two dense cohort-product vectors and diagnostic apply receipt."""

    first_beta_product: FloatTensor
    second_beta_product: FloatTensor
    update_count: int


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerState:
    """Mirror the ARCH-001 tagged optimizer-state structure exactly."""

    optimizer_variant: configuration.OptimizerVariant
    payload: OptimizerPayload
    cohort_ages: UpdateCohortAgeState
    parameter_generation_id: str


def _snapshot_update_cohort_age_state(value: object) -> UpdateCohortAgeState:
    if type(value) is not UpdateCohortAgeState:
        raise OptimizerError(
            "optimizer state has the wrong age record (tagged payload or age record)"
        )
    try:
        return replace(value)
    except AttributeError as error:
        raise OptimizerError("optimizer state age record must be complete") from error


def _snapshot_optimizer_state(value: object) -> OptimizerState:
    if type(value) is not OptimizerState:
        raise OptimizerError("optimizer_state must be an exact OptimizerState")
    try:
        return replace(value)
    except AttributeError as error:
        raise OptimizerError("optimizer_state must be a complete OptimizerState") from error


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerStepResult:
    """Publish one complete nonaliasing parameter and optimizer-state candidate."""

    parameter_registry: Mapping[str, FloatTensor]
    optimizer_state: OptimizerState


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerStepRequest:
    """Carry one explicit optimizer transaction, including its request-local freeze selection."""

    parameter_registry: Mapping[str, FloatTensor]
    gradient_registry: OptimizerGradientRegistryPort
    optimizer_state: OptimizerState
    freeze_selection: FreezeSelection
    phase_context: OptimizerPhaseContext | OptimizerOnlyContext


def _snapshot_optimizer_step_request(
    value: object, high_precision: bool = False
) -> OptimizerStepRequest:
    if type(high_precision) is not bool:
        raise OptimizerError("high_precision_between_stores must be an exact bool")
    if type(value) is not OptimizerStepRequest:
        raise OptimizerError("request must be an exact OptimizerStepRequest")
    try:
        return replace(value)
    except AttributeError as error:
        raise OptimizerError("request must be a complete OptimizerStepRequest") from error


@final
@dataclass(frozen=True, slots=True)
class _AuthenticatedOptimizerState:
    """Hold private nonaliasing state values after complete transaction authentication."""

    first_moment: ParameterMap
    second_moment: ParameterMap
    cohort_ages: UpdateCohortAgeState
    optimizer_state: OptimizerState


def validate_optimizer_state(
    *,
    parameter_plan: OptimizerParameterPlan,
    optimizer_configuration: configuration.OptimizerConfiguration,
    parameter_registry: Mapping[str, FloatTensor],
    optimizer_state: OptimizerState,
    parameter_registry_port: OptimizerParameterRegistryPort,
) -> tuple[ParameterMap, ParameterMap]:
    """Validate optimizer state through an explicit optimizer-owned registry port."""

    _, parameter_generation_id, _ = authenticate_optimizer_parameter_registry(
        parameter_plan=parameter_plan,
        registry=parameter_registry,
        registry_port=parameter_registry_port,
    )
    authenticated = _authenticate_optimizer_state(
        parameter_plan=parameter_plan,
        optimizer_configuration=optimizer_configuration,
        parameter_generation_id=parameter_generation_id,
        optimizer_state=optimizer_state,
    )
    return authenticated.first_moment, authenticated.second_moment


def _authenticate_cohort_ages(
    parameter_plan: OptimizerParameterPlan,
    value: object,
    optimizer_variant: configuration.OptimizerVariant,
) -> UpdateCohortAgeState:
    value = _snapshot_update_cohort_age_state(value)
    update_count = value.update_count
    if type(update_count) is not int or not 0 <= update_count <= _UINT64_MAXIMUM:
        raise OptimizerError("update_count must fit uint64")
    snapshots: list[FloatTensor] = []
    for name, product in (
        ("first_beta_product", value.first_beta_product),
        ("second_beta_product", value.second_beta_product),
    ):
        try:
            tensor = require_tensor(product, np.float32, (cohort_count(parameter_plan),), name)
            snapshot = readonly_tensor(tensor)
            require_finite(snapshot, name)
        except DataTypeError as error:
            raise OptimizerError(str(error)) from error
        if bool(((snapshot < 0.0) | (snapshot > 1.0)).any()):
            raise OptimizerError(f"{name} entries must be in [0,1]")
        if bool(((snapshot == 0.0) & np.signbit(snapshot)).any()):
            raise OptimizerError(f"{name} must use positive rather than negative zero")
        if _is_muon_variant(optimizer_variant):
            ordinals = tuple(muon_cohort_ordinals(parameter_plan))
            if not bool((snapshot[list(ordinals)] == np.float32(1.0)).all()):
                raise OptimizerError("Muon cohort products must remain exactly positive one")
        snapshots.append(snapshot)
    return UpdateCohortAgeState(
        first_beta_product=snapshots[0],
        second_beta_product=snapshots[1],
        update_count=update_count,
    )


def _authenticate_optimizer_state(
    *,
    parameter_plan: OptimizerParameterPlan,
    optimizer_configuration: configuration.OptimizerConfiguration,
    parameter_generation_id: str,
    optimizer_state: OptimizerState,
) -> _AuthenticatedOptimizerState:
    """Authenticate state into private nonaliasing logical moments and cohort products."""

    optimizer_configuration = _validated_optimizer_configuration(optimizer_configuration)
    optimizer_state = _snapshot_optimizer_state(optimizer_state)
    if optimizer_state.optimizer_variant != optimizer_configuration.optimizer_variant:
        raise OptimizerError("optimizer_state variant does not match optimizer configuration")
    authenticated_generation = _require_sha256(
        parameter_generation_id, "parameter generation", OptimizerError
    )
    state_generation = _require_sha256(
        optimizer_state.parameter_generation_id,
        "optimizer state parameter generation",
        OptimizerError,
    )
    if state_generation != authenticated_generation:
        raise OptimizerError("parameter_generation_id does not match parameters")
    cohort_ages = _authenticate_cohort_ages(
        parameter_plan, optimizer_state.cohort_ages, optimizer_state.optimizer_variant
    )
    payload = authenticate_optimizer_payload(
        parameter_plan=parameter_plan,
        optimizer_variant=optimizer_state.optimizer_variant,
        payload=optimizer_state.payload,
    )
    state_snapshot = OptimizerState(
        optimizer_variant=optimizer_state.optimizer_variant,
        payload=payload.stored_payload,
        cohort_ages=cohort_ages,
        parameter_generation_id=state_generation,
    )
    return _AuthenticatedOptimizerState(
        first_moment=dict(payload.first_moment),
        second_moment=dict(payload.second_moment),
        cohort_ages=cohort_ages,
        optimizer_state=state_snapshot,
    )


def validate_authenticated_optimizer_state(
    *,
    parameter_plan: OptimizerParameterPlan,
    optimizer_configuration: configuration.OptimizerConfiguration,
    parameter_generation_id: str,
    optimizer_state: OptimizerState,
) -> tuple[ParameterMap, ParameterMap]:
    """Validate state and return private nonaliasing logical moment snapshots."""

    authenticated = _authenticate_optimizer_state(
        parameter_plan=parameter_plan,
        optimizer_configuration=optimizer_configuration,
        parameter_generation_id=parameter_generation_id,
        optimizer_state=optimizer_state,
    )
    return authenticated.first_moment, authenticated.second_moment


def _validated_optimizer_configuration(
    optimizer_configuration: configuration.OptimizerConfiguration,
) -> configuration.OptimizerConfiguration:
    if type(optimizer_configuration) is not configuration.OptimizerConfiguration:
        raise OptimizerError("optimizer_configuration must be validated")
    try:
        return replace(optimizer_configuration)
    except AttributeError as error:
        raise configuration.OptimizerConfigurationError(
            "optimizer_configuration is an incomplete forged exact-type value"
        ) from error


def create_state(
    *,
    parameter_plan: OptimizerParameterPlan,
    optimizer_configuration: configuration.OptimizerConfiguration,
    parameter_registry: Mapping[str, FloatTensor],
    parameter_registry_port: OptimizerParameterRegistryPort,
) -> OptimizerState:
    """Create fresh optimizer state through an explicit optimizer-owned registry port."""

    optimizer_configuration = _validated_optimizer_configuration(optimizer_configuration)
    _, parameter_generation_id, _ = authenticate_optimizer_parameter_registry(
        parameter_plan=parameter_plan,
        registry=parameter_registry,
        registry_port=parameter_registry_port,
    )
    cohort_products = np.ones(cohort_count(parameter_plan), dtype=np.float32)
    state = OptimizerState(
        optimizer_variant=optimizer_configuration.optimizer_variant,
        payload=create_fresh_payload(
            parameter_plan,
            optimizer_configuration.optimizer_variant,
        ),
        cohort_ages=UpdateCohortAgeState(
            first_beta_product=readonly_tensor(cohort_products),
            second_beta_product=readonly_tensor(cohort_products),
            update_count=0,
        ),
        parameter_generation_id=parameter_generation_id,
    )
    return state


def _updated_logical_state(
    *,
    context: _ParameterUpdateContext,
    specifications: Sequence[OptimizerParameterSpec],
    parameters: Mapping[str, FloatTensor],
    gradients: Mapping[str, FloatTensor],
    state: _AuthenticatedOptimizerState,
) -> tuple[dict[str, FloatTensor], dict[str, FloatTensor], dict[str, FloatTensor]]:
    parameters_next: dict[str, FloatTensor] = {}
    first_next: dict[str, FloatTensor] = {}
    second_next: dict[str, FloatTensor] = {}
    muon = _is_muon_variant(context.optimizer_configuration.optimizer_variant)
    for specification in specifications:
        name = specification.name
        if muon and is_muon_parameter(specification):
            if context.high_precision_between_stores:
                raise OptimizerError("Muon has no admitted skipped-store diagnostic profile")
            _, active = parameter_cohort_activity(
                context.cohort_layout, specification, parameters[name], context.frozen_cohorts
            )
            parameters_next[name], first_next[name] = update_muon_matrix(
                parameter=parameters[name],
                gradient=gradients[name],
                previous_momentum=state.first_moment[name],
                configuration=context.optimizer_configuration,
                active=active,
            )
            continue
        parameters_next[name], first_next[name], second_next[name] = _update_parameter(
            context=context,
            spec=specification,
            operands=(
                parameters[specification.name],
                gradients[specification.name],
                state.first_moment[specification.name],
                state.second_moment[specification.name],
            ),
        )
    return parameters_next, first_next, second_next


def apply_step(
    *,
    parameter_plan: OptimizerParameterPlan,
    optimizer_configuration: configuration.OptimizerConfiguration,
    request: OptimizerStepRequest,
    parameter_registry_port: OptimizerParameterRegistryPort,
    high_precision_between_stores: bool = False,
) -> OptimizerStepResult:
    """Apply one generation-bound transaction through an explicit registry port."""

    optimizer_configuration = _validated_optimizer_configuration(optimizer_configuration)
    request = _snapshot_optimizer_step_request(request, high_precision_between_stores)
    validated_parameters, parameter_generation_id, specifications = (
        authenticate_optimizer_parameter_registry(
            parameter_plan=parameter_plan,
            registry=request.parameter_registry,
            registry_port=parameter_registry_port,
        )
    )
    frozen_cohorts = frozen_cohort_ordinals(parameter_plan, request.freeze_selection)
    validated_gradients = authenticated_optimizer_gradients(
        parameter_plan=parameter_plan,
        gradient_registry=request.gradient_registry,
        current_parameter_generation_id=parameter_generation_id,
    )
    authenticated_state = _authenticate_optimizer_state(
        parameter_plan=parameter_plan,
        optimizer_configuration=optimizer_configuration,
        parameter_generation_id=parameter_generation_id,
        optimizer_state=request.optimizer_state,
    )
    next_parameter_generation_id = next_apply_generation(
        (parameter_generation_id, request.phase_context),
        optimizer_configuration,
        parameter_registry_port,
        (validated_parameters, validated_gradients),
        frozen_cohorts,
    )
    if authenticated_state.cohort_ages.update_count == _UINT64_MAXIMUM:
        raise OptimizerError("update_count overflow would exceed uint64")
    next_cohort_ages, update_context = prepare_update_context(
        parameter_plan,
        optimizer_configuration,
        authenticated_state.cohort_ages,
        frozen_cohorts,
        high_precision_between_stores,
    )
    next_parameters, next_first_moment, next_second_moment = _updated_logical_state(
        context=update_context,
        specifications=specifications,
        parameters=validated_parameters,
        gradients=validated_gradients,
        state=authenticated_state,
    )
    published_parameters = publish_optimizer_parameter_registry(
        parameter_plan=parameter_plan,
        registry=next_parameters,
        registry_port=parameter_registry_port,
        generation=next_parameter_generation_id,
    )
    next_state = replace(
        authenticated_state.optimizer_state,
        payload=store_updated_payload(
            parameter_plan=parameter_plan,
            optimizer_variant=optimizer_configuration.optimizer_variant,
            logical_moments=(next_first_moment, next_second_moment),
            previous_payload=authenticated_state.optimizer_state.payload,
            frozen_cohorts=frozen_cohorts,
        ),
        cohort_ages=next_cohort_ages,
        parameter_generation_id=next_parameter_generation_id,
    )
    return _validated_step_result(
        parameter_plan,
        optimizer_configuration,
        OptimizerStepResult(parameter_registry=published_parameters, optimizer_state=next_state),
    )


def _validated_step_result(
    plan: OptimizerParameterPlan,
    optimizer: configuration.OptimizerConfiguration,
    result: OptimizerStepResult,
) -> OptimizerStepResult:
    validate_authenticated_optimizer_state(
        parameter_plan=plan,
        optimizer_configuration=optimizer,
        parameter_generation_id=result.optimizer_state.parameter_generation_id,
        optimizer_state=result.optimizer_state,
    )
    return result
