"""Independent host expectations and physical fixtures for python_jax optimizer steps."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal

import numpy as np
from kamerton_canonical.diagnostics.elementary_envelope import (
    canonical_elementary_envelope_catalog,
)
from kamerton_canonical.diagnostics.tolerance_comparison import ToleranceComparisonResult
from kamerton_canonical.engine import GradientRegistry as CanonicalGradientRegistry
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.state_persistence.codec import BlockwiseMomentEncoding
from kamerton_canonical.optimizer.state_persistence.storage import (
    AdamW32Payload,
    HybridBlockwiseAdamW8bitPayload,
)
from kamerton_canonical.optimizer.update.core import OptimizerState as CanonicalOptimizerState
from kamerton_canonical.optimizer.update.core import OptimizerStepRequest as CanonicalStepRequest
from kamerton_canonical.optimizer.update.core import OptimizerStepResult as CanonicalStepResult
from kamerton_canonical.optimizer.update.core import UpdateCohortAgeState as CanonicalCohortAgeState
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step as canonical_apply_step,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    compare_optimizer_apply,
    derive_optimizer_apply_tolerance_asset,
    zero_optimizer_tolerance_inputs,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    create_state as canonical_create_state,
)
from numpy.typing import NDArray

from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import ConfigurationRecord, plan_parameter_shapes
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine import GradientRegistry, ParameterRegistry
from kamerton_jax.optimizer import (
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerState,
    OptimizerStepResult,
)
from optimizer.state.optimizer_state_test_support import FixedGradientSource, FixedParameterSource

type FloatArray = NDArray[np.float32]
type HostParameterMap = dict[str, FloatArray]
type CanonicalStoredMoment = FloatArray | BlockwiseMomentEncoding
type MomentKind = Literal["signed_first_moment", "unsigned_second_moment"]
type CanonicalStepInputs = tuple[
    Mapping[str, FloatArray],
    Mapping[str, FloatArray],
    CanonicalOptimizerState,
]
type CandidateStepOutputs = tuple[Mapping[str, FloatArray], OptimizerState]


def array(view: TensorView) -> NDArray[np.generic]:
    """Read one device view only at a test inspection boundary."""

    return np.array(jax_backend.copy_to_host(view), order="C", copy=True)


def assert_float32_bits_equal(
    actual: NDArray[np.generic],
    expected: NDArray[np.generic],
) -> None:
    """Compare exact binary32 storage, including the sign of zero."""

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def _patterned_values(
    shape: tuple[int, ...],
    descriptor_number: int,
    *,
    hybrid: bool,
) -> tuple[FloatArray, FloatArray]:
    ordinal = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    if hybrid:
        parameter = np.full(shape, np.float32(0.25), dtype=np.float32)
        gradient = (
            np.remainder(ordinal + np.float32(descriptor_number), np.float32(31.0))
            - np.float32(15.0)
        ) / np.float32(16.0)
        return parameter, np.asarray(gradient, dtype=np.float32)
    parameter = (
        np.remainder(ordinal + np.float32(3 * descriptor_number), np.float32(23.0))
        - np.float32(11.0)
    ) / np.float32(16.0)
    gradient = (
        np.remainder(ordinal + np.float32(5 * descriptor_number), np.float32(19.0))
        - np.float32(9.0)
    ) / np.float32(8.0)
    return np.asarray(parameter, dtype=np.float32), np.asarray(gradient, dtype=np.float32)


def physical_sources(
    configuration: ConfigurationRecord,
    anchor: TensorView,
    *,
    hybrid: bool,
) -> tuple[FixedParameterSource, FixedGradientSource, HostParameterMap, HostParameterMap]:
    """Build complete asymmetric host mappings and matching device snapshots."""

    parameters: HostParameterMap = {}
    gradients: HostParameterMap = {}
    parameter_views: list[TensorView] = []
    gradient_views: list[TensorView] = []
    for descriptor_number, descriptor in enumerate(
        plan_parameter_shapes(configuration.model_configuration)
    ):
        name = descriptor.name.canonical_name
        parameter, gradient = _patterned_values(
            descriptor.shape.dimensions,
            descriptor_number,
            hybrid=hybrid,
        )
        if not hybrid and descriptor.graph_role == "output_projection_bias":
            parameter.fill(np.float32(0.75))
            gradient.fill(np.float32(0.0))
        parameters[name] = parameter
        gradients[name] = gradient
        parameter_views.append(jax_backend.admit_host_array_on_device(parameter, anchor))
        gradient_views.append(jax_backend.admit_host_array_on_device(gradient, anchor))
    parameter_source = FixedParameterSource(views=tuple(parameter_views))
    gradient_source = FixedGradientSource(
        configuration,
        batch_identity="optimizer_step_physical_first",
        views=tuple(gradient_views),
    )
    return parameter_source, gradient_source, parameters, gradients


def canonical_step(
    configuration: ConfigurationRecord,
    parameters: Mapping[str, FloatArray],
    gradients: Mapping[str, FloatArray],
    state: CanonicalOptimizerState | None = None,
) -> CanonicalStepResult:
    """Apply the independent canonical optimizer to the same stored inputs."""

    optimizer = configuration.optimizer_configuration
    assert optimizer is not None
    current = (
        canonical_create_state(
            graph_configuration=configuration.model_configuration,
            optimizer_configuration=optimizer,
            parameter_registry=parameters,
        )
        if state is None
        else state
    )
    return canonical_apply_step(
        graph_configuration=configuration.model_configuration,
        optimizer_configuration=optimizer,
        request=CanonicalStepRequest(
            parameter_registry=parameters,
            gradient_registry=CanonicalGradientRegistry(
                entries=gradients,
                source_parameter_generation_id=current.parameter_generation_id,
            ),
            optimizer_state=current,
            freeze_selection=ALL_COHORTS_ACTIVE,
            phase_context=OptimizerOnlyContext(),
        ),
    )


def compare_without_unproved_elementary_route(
    configuration: ConfigurationRecord,
    source: CanonicalStepInputs,
    candidate_outputs: CandidateStepOutputs,
) -> ToleranceComparisonResult:
    """Run the approved comparator without inventing a JAX div/sqrt route binding."""

    optimizer = configuration.optimizer_configuration
    assert optimizer is not None
    source_parameters, gradients, source_state = source
    candidate_parameters, candidate_state = candidate_outputs
    request = CanonicalStepRequest(
        parameter_registry=source_parameters,
        gradient_registry=CanonicalGradientRegistry(
            entries=gradients,
            source_parameter_generation_id=source_state.parameter_generation_id,
        ),
        optimizer_state=source_state,
        freeze_selection=ALL_COHORTS_ACTIVE,
        phase_context=OptimizerOnlyContext(),
    )
    golden = canonical_apply_step(
        graph_configuration=configuration.model_configuration,
        optimizer_configuration=optimizer,
        request=request,
    )
    asset = derive_optimizer_apply_tolerance_asset(
        configuration.model_configuration,
        optimizer,
        request,
        zero_optimizer_tolerance_inputs(configuration.model_configuration),
    )
    captured_candidate = dict(candidate_parameters)
    candidate = CanonicalStepResult(
        parameter_registry=MappingProxyType(captured_candidate),
        optimizer_state=canonical_state(
            configuration,
            captured_candidate,
            candidate_state,
        ),
    )
    return compare_optimizer_apply(
        graph=configuration.model_configuration,
        optimizer=optimizer,
        golden=golden,
        candidate=candidate,
        asset=asset,
        route_bindings=(),
        envelope_catalog=canonical_elementary_envelope_catalog(),
    )


def _q8_moment(
    moment: BlockwiseQ8MomentState,
    kind: MomentKind,
) -> BlockwiseMomentEncoding:
    return BlockwiseMomentEncoding(
        kind=kind,
        moment_code=np.asarray(array(moment.moment_code.tensor_view), dtype=np.uint8),
        moment_scale=np.asarray(array(moment.moment_scale.tensor_view), dtype=np.float32),
    )


def canonical_state(
    configuration: ConfigurationRecord,
    parameters: Mapping[str, FloatArray],
    state: OptimizerState,
) -> CanonicalOptimizerState:
    """Re-express authenticated python_jax stored state for an independent canonical apply."""

    optimizer = configuration.optimizer_configuration
    assert optimizer is not None
    initial = canonical_create_state(
        graph_configuration=configuration.model_configuration,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    payload: AdamW32Payload | HybridBlockwiseAdamW8bitPayload
    if state.optimizer_variant == "adamw32":
        first: dict[str, FloatArray] = {}
        second: dict[str, FloatArray] = {}
        for parameter in state.parameter_states:
            assert type(parameter.first_moment) is Binary32MomentState
            assert type(parameter.second_moment) is Binary32MomentState
            name = parameter.descriptor.name.canonical_name
            first[name] = np.asarray(
                array(parameter.first_moment.values.tensor_view), dtype=np.float32
            )
            second[name] = np.asarray(
                array(parameter.second_moment.values.tensor_view), dtype=np.float32
            )
        payload = AdamW32Payload(first_moment=first, second_moment=second)
    else:
        first_hybrid: dict[str, CanonicalStoredMoment] = {}
        second_hybrid: dict[str, CanonicalStoredMoment] = {}
        for parameter in state.parameter_states:
            name = parameter.descriptor.name.canonical_name
            if type(parameter.first_moment) is Binary32MomentState:
                assert type(parameter.second_moment) is Binary32MomentState
                first_hybrid[name] = np.asarray(
                    array(parameter.first_moment.values.tensor_view), dtype=np.float32
                )
                second_hybrid[name] = np.asarray(
                    array(parameter.second_moment.values.tensor_view), dtype=np.float32
                )
            else:
                assert type(parameter.first_moment) is BlockwiseQ8MomentState
                assert type(parameter.second_moment) is BlockwiseQ8MomentState
                first_hybrid[name] = _q8_moment(
                    parameter.first_moment,
                    "signed_first_moment",
                )
                second_hybrid[name] = _q8_moment(
                    parameter.second_moment,
                    "unsigned_second_moment",
                )
        payload = HybridBlockwiseAdamW8bitPayload(
            first_moment=first_hybrid,
            second_moment=second_hybrid,
        )
    return CanonicalOptimizerState(
        optimizer_variant=state.optimizer_variant.wire_value,
        payload=payload,
        cohort_ages=CanonicalCohortAgeState(
            first_beta_product=np.asarray(
                array(state.cohort_ages.first_beta_product.tensor_view), dtype=np.float32
            ),
            second_beta_product=np.asarray(
                array(state.cohort_ages.second_beta_product.tensor_view), dtype=np.float32
            ),
            update_count=state.cohort_ages.update_count,
        ),
        parameter_generation_id=initial.parameter_generation_id,
    )


def result_parameters(result: OptimizerStepResult) -> HostParameterMap:
    """Capture one direct optimizer result in canonical parameter order."""

    return {
        binding.descriptor.name.canonical_name: np.asarray(
            array(binding.tensor_view), dtype=np.float32
        )
        for binding in result.parameters.bindings
    }


def registry_parameters(registry: ParameterRegistry) -> HostParameterMap:
    """Capture one engine registry in canonical parameter order."""

    return {
        entry.name.canonical_name: np.asarray(array(entry.tensor_view), dtype=np.float32)
        for entry in registry
    }


def gradient_parameters(registry: GradientRegistry) -> HostParameterMap:
    """Capture one engine gradient registry in canonical parameter order."""

    return {
        entry.name.canonical_name: np.asarray(array(entry.tensor_view), dtype=np.float32)
        for entry in registry
    }


def assert_state_matches_canonical(
    actual: OptimizerState,
    expected: CanonicalOptimizerState,
) -> None:
    """Compare every persisted device state value with the independent result."""

    assert actual.cohort_ages.update_count == expected.cohort_ages.update_count
    assert_float32_bits_equal(
        array(actual.cohort_ages.first_beta_product.tensor_view),
        expected.cohort_ages.first_beta_product,
    )
    assert_float32_bits_equal(
        array(actual.cohort_ages.second_beta_product.tensor_view),
        expected.cohort_ages.second_beta_product,
    )
    for parameter in actual.parameter_states:
        name = parameter.descriptor.name.canonical_name
        for moment, expected_mapping in (
            (parameter.first_moment, expected.payload.first_moment),
            (parameter.second_moment, expected.payload.second_moment),
        ):
            expected_moment = expected_mapping[name]
            if type(moment) is Binary32MomentState:
                assert isinstance(expected_moment, np.ndarray)
                assert_float32_bits_equal(array(moment.values.tensor_view), expected_moment)
            else:
                assert type(moment) is BlockwiseQ8MomentState
                assert type(expected_moment) is BlockwiseMomentEncoding
                np.testing.assert_array_equal(
                    array(moment.moment_code.tensor_view),
                    expected_moment.moment_code,
                )
                assert_float32_bits_equal(
                    array(moment.moment_scale.tensor_view),
                    expected_moment.moment_scale,
                )


__all__ = [
    "array",
    "assert_float32_bits_equal",
    "assert_state_matches_canonical",
    "canonical_state",
    "canonical_step",
    "compare_without_unproved_elementary_route",
    "gradient_parameters",
    "physical_sources",
    "registry_parameters",
    "result_parameters",
]
