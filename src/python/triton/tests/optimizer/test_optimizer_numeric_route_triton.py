"""Physical exact-route and persisted-q8 proofs for python_triton optimizer programs."""

import math
from collections.abc import Mapping
from typing import Literal, cast

import numpy as np
import pytest
import torch
from kamerton_canonical.optimizer.state_persistence.codec import BlockwiseMomentEncoding
from kamerton_canonical.optimizer.update.core import (
    HybridBlockwiseAdamW8bitPayload as CanonicalHybridPayload,
)
from kamerton_canonical.optimizer.update.core import OptimizerState as CanonicalOptimizerState
from kamerton_canonical.optimizer.update.core import (
    UpdateCohortAgeState as CanonicalUpdateCohortAgeState,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    create_state as canonical_create_state,
)
from numpy.typing import NDArray

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.optimizer_device_adapter import (
    TorchOptimizerDeviceOperations,
)
from kamerton_triton._internal.optimizer_step_adapter import (
    TorchOptimizerStepDeviceOperations,
)
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    OptimizerVariant,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import TensorView
from kamerton_triton.optimizer import (
    ALL_COHORTS_ACTIVE,
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerParameterMomentState,
    OptimizerState,
    OptimizerStepRequest,
    apply_step,
    create_state,
)
from tests.optimizer.optimizer_numeric_test_support import float32_bits as _float32_bits
from tests.optimizer.optimizer_numeric_test_support import float32_from_bits as _float32_from_bits
from tests.optimizer.optimizer_q8_test_support import partial_block_gradients
from tests.optimizer.state.optimizer_state_test_support import (
    FixedGradientSource,
    FixedParameterSource,
    OptimizerFixtureSettings,
    optimizer_configuration,
    tensor_bits,
)
from tests.optimizer.step import test_optimizer_step_triton as existing_steps
from tests.random_number_generation.parameter_initialization_test_support import require_gpu_anchor

pytestmark = pytest.mark.rocm

type FloatArray = NDArray[np.float32]
type MomentKind = Literal["signed_first_moment", "unsigned_second_moment"]
type StoredCanonicalMoment = FloatArray | BlockwiseMomentEncoding

_NON_DYADIC_FIRST_GRADIENT_BITS = 0x40D0_21D6
_NON_DYADIC_SECOND_GRADIENT_BITS = 0xC080_DED9
_NON_DYADIC_SEPARATE_FIRST_MOMENT_BITS = 0x3E3B_08FC
_NON_DYADIC_FUSED_FIRST_MOMENT_BITS = 0x3E3B_08FE


def _replace_gradients(
    configuration: AdmittedConfiguration,
    source: FixedGradientSource,
    host_gradients: dict[str, FloatArray],
    replacements: Mapping[str, tuple[np.float32, ...]],
) -> None:
    plan = plan_parameter_shapes(configuration.model_configuration)
    for descriptor, view in zip(plan, source.views, strict=True):
        name = descriptor.name.canonical_name
        host = host_gradients[name]
        host.fill(np.float32(0.0))
        values = replacements.get(name, ())
        if values:
            host.reshape(-1)[: len(values)] = values
        target = torch_backend.logical_tensor(view)
        target.copy_(torch.tensor(host, dtype=torch.float32, device=target.device))


def _gradient_source(
    configuration: AdmittedConfiguration,
    anchor: TensorView,
    *,
    source_generation_id: str,
    batch_identity: str,
    replacements: Mapping[str, tuple[np.float32, ...]],
) -> tuple[FixedGradientSource, dict[str, FloatArray]]:
    host_gradients = {
        descriptor.name.canonical_name: np.zeros(descriptor.shape.dimensions, dtype=np.float32)
        for descriptor in plan_parameter_shapes(configuration.model_configuration)
    }
    source = FixedGradientSource(
        configuration.configuration_sha256,
        batch_identity,
        source_generation_id,
        tuple(existing_steps._view(value, anchor) for value in host_gradients.values()),
    )
    _replace_gradients(configuration, source, host_gradients, replacements)
    return source, host_gradients


def _parameter_state(state: OptimizerState, name: str) -> OptimizerParameterMomentState:
    return next(
        parameter
        for parameter in state.parameter_states
        if parameter.descriptor.name.canonical_name == name
    )


def _replace_q8_moment(
    moment: BlockwiseQ8MomentState,
    codes: NDArray[np.uint8],
    scales: FloatArray,
) -> None:
    code_tensor = torch_backend.logical_tensor(moment.moment_code.tensor_view)
    scale_tensor = torch_backend.logical_tensor(moment.moment_scale.tensor_view)
    code_tensor.copy_(torch.tensor(codes, dtype=torch.uint8, device=code_tensor.device))
    scale_tensor.copy_(torch.tensor(scales, dtype=torch.float32, device=scale_tensor.device))


def _owned_array(view: TensorView) -> FloatArray:
    return np.array(existing_steps._array(view), dtype=np.float32, order="C", copy=True)


def _canonical_hybrid_state(
    configuration: AdmittedConfiguration,
    host_parameters: Mapping[str, FloatArray],
    state: OptimizerState,
) -> CanonicalOptimizerState:
    assert state.optimizer_variant is OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT
    model, optimizer = existing_steps._canonical_configurations(configuration)
    canonical_generation = canonical_create_state(
        graph_configuration=model,
        optimizer_configuration=optimizer,
        parameter_registry=host_parameters,
    ).parameter_generation_id
    first: dict[str, StoredCanonicalMoment] = {}
    second: dict[str, StoredCanonicalMoment] = {}
    for parameter in state.parameter_states:
        name = parameter.descriptor.name.canonical_name
        for destination, moment, kind in (
            (first, parameter.first_moment, "signed_first_moment"),
            (second, parameter.second_moment, "unsigned_second_moment"),
        ):
            if type(moment) is Binary32MomentState:
                destination[name] = _owned_array(moment.values.tensor_view)
            else:
                assert type(moment) is BlockwiseQ8MomentState
                codes = np.array(
                    torch_backend.logical_tensor(moment.moment_code.tensor_view)
                    .detach()
                    .cpu()
                    .numpy(),
                    dtype=np.uint8,
                    order="C",
                    copy=True,
                )
                destination[name] = BlockwiseMomentEncoding(
                    kind=cast(MomentKind, kind),
                    moment_code=codes,
                    moment_scale=_owned_array(moment.moment_scale.tensor_view),
                )
    return CanonicalOptimizerState(
        optimizer_variant="hybrid_blockwise_adamw8bit",
        payload=CanonicalHybridPayload(first_moment=first, second_moment=second),
        cohort_ages=CanonicalUpdateCohortAgeState(
            first_beta_product=_owned_array(state.cohort_ages.first_beta_product.tensor_view),
            second_beta_product=_owned_array(state.cohort_ages.second_beta_product.tensor_view),
            update_count=state.cohort_ages.update_count,
        ),
        parameter_generation_id=canonical_generation,
    )


def _non_dyadic_configuration() -> AdmittedConfiguration:
    return optimizer_configuration(
        OptimizerVariant.ADAMW32,
        OptimizerFixtureSettings(
            input_width=1,
            model_width=2,
            intermediate_width=1,
            output_width=1,
            output_bias=False,
            batch_size=1,
            learning_rate=0.125,
            beta_one=0.9,
            beta_two=0.75,
            optimizer_epsilon=0.125,
            weight_decay=0.0,
        ),
    )


def _partial_block_configuration() -> AdmittedConfiguration:
    return optimizer_configuration(
        OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
        OptimizerFixtureSettings(
            input_width=241,
            model_width=17,
            intermediate_width=241,
            output_width=241,
            output_bias=False,
            learning_rate=0.125,
            beta_one=0.0,
            beta_two=0.0,
            optimizer_epsilon=0.125,
            weight_decay=0.0,
        ),
    )


def _assert_separate_and_fused_first_moment_differ(
    configuration: AdmittedConfiguration,
    first_gradient: np.float32,
    second_gradient: np.float32,
) -> None:
    optimizer = configuration.optimizer_configuration
    assert optimizer is not None
    beta_one = np.float32(optimizer.beta_one)
    one_minus_beta = np.float32(np.float32(1.0) - beta_one)
    old_first = np.float32(one_minus_beta * first_gradient)
    innovation = np.float32(one_minus_beta * second_gradient)
    separate = np.float32(np.float32(beta_one * old_first) + innovation)
    fused = np.float32(math.fma(float(beta_one), float(old_first), float(innovation)))
    assert _float32_bits(separate) == _NON_DYADIC_SEPARATE_FIRST_MOMENT_BITS
    assert _float32_bits(fused) == _NON_DYADIC_FUSED_FIRST_MOMENT_BITS


class WhenTheOptimizerFpRouteIsBound:
    def should_keep_non_dyadic_second_step_recurrence_on_the_separate_rne_route(self) -> None:
        # Given: two gradients whose second first-moment recurrence separates from binary32 FMA
        configuration = _non_dyadic_configuration()
        anchor = require_gpu_anchor()
        parameters, _, host_parameters, _ = existing_steps._source_mappings(
            configuration, anchor, hybrid_pattern=False
        )
        name = "output_projection.weight"
        first_gradient = _float32_from_bits(_NON_DYADIC_FIRST_GRADIENT_BITS)
        second_gradient = _float32_from_bits(_NON_DYADIC_SECOND_GRADIENT_BITS)
        first_gradients, host_first_gradients = _gradient_source(
            configuration,
            anchor,
            source_generation_id=parameters.generation_id,
            batch_identity="batch_optimizer_non_dyadic_first",
            replacements={name: (first_gradient,)},
        )
        state = create_state(configuration, parameters, TorchOptimizerDeviceOperations())
        expected_first = existing_steps._canonical_step(
            configuration, host_parameters, host_first_gradients
        )
        first = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=parameters,
                gradient_source=first_gradients,
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            TorchOptimizerStepDeviceOperations(),
        )
        second_parameters = FixedParameterSource(
            generation_id=first.parameters.parameter_generation_id,
            views=tuple(binding.tensor_view for binding in first.parameters.bindings),
        )
        second_gradients, host_second_gradients = _gradient_source(
            configuration,
            anchor,
            source_generation_id=first.parameters.parameter_generation_id,
            batch_identity="batch_optimizer_non_dyadic_second",
            replacements={name: (second_gradient,)},
        )

        # When: the second update executes with optimizer-only fp contraction disabled
        second = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=second_parameters,
                gradient_source=second_gradients,
                optimizer_state=first.optimizer_state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            TorchOptimizerStepDeviceOperations(),
        )
        expected_second = existing_steps._canonical_step(
            configuration,
            expected_first.parameter_registry,
            host_second_gradients,
            expected_first.optimizer_state,
        )

        # Then: the stored moment chooses separate RNE, not the demonstrably different FMA
        _assert_separate_and_fused_first_moment_differ(
            configuration, first_gradient, second_gradient
        )
        first_moment = _parameter_state(second.optimizer_state, name).first_moment
        assert type(first_moment) is Binary32MomentState
        observed = existing_steps._array(first_moment.values.tensor_view).reshape(-1)[0]
        assert _float32_bits(observed) == _NON_DYADIC_SEPARATE_FIRST_MOMENT_BITS
        existing_steps._assert_state_matches_canonical(
            second.optimizer_state, expected_second.optimizer_state
        )
        for parameter_name, actual in existing_steps._mapping(second).items():
            np.testing.assert_array_equal(
                actual, expected_second.parameter_registry[parameter_name]
            )


class WhenThePersistedQ8ProgramsAreConsumed:
    def should_consume_every_signed_and_unsigned_code_through_the_real_update(self) -> None:
        # Given: one resident q8 matrix whose sixteen blocks each contain both complete tables
        configuration = optimizer_configuration(
            OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
            OptimizerFixtureSettings(
                input_width=64,
                model_width=64,
                intermediate_width=64,
                output_width=64,
                output_bias=False,
                learning_rate=0.125,
                beta_one=0.5,
                beta_two=0.5,
                optimizer_epsilon=0.125,
                weight_decay=0.0,
            ),
        )
        anchor = require_gpu_anchor()
        parameters, gradients, host_parameters, host_gradients = existing_steps._source_mappings(
            configuration, anchor, hybrid_pattern=False
        )
        _replace_gradients(configuration, gradients, host_gradients, {})
        state = create_state(configuration, parameters, TorchOptimizerDeviceOperations())
        selected = _parameter_state(state, "input_projection.weight")
        assert type(selected.first_moment) is BlockwiseQ8MomentState
        assert type(selected.second_moment) is BlockwiseQ8MomentState
        table_codes = np.tile(np.arange(256, dtype=np.uint8), 16).reshape(64, 64)
        unit_scales = np.ones(16, dtype=np.float32)
        _replace_q8_moment(selected.first_moment, table_codes, unit_scales)
        _replace_q8_moment(selected.second_moment, table_codes, unit_scales)
        canonical_state = _canonical_hybrid_state(configuration, host_parameters, state)

        # When: the statically named decode, update, and encode programs consume the state
        result = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=parameters,
                gradient_source=gradients,
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            TorchOptimizerStepDeviceOperations(),
        )
        expected = existing_steps._canonical_step(
            configuration, host_parameters, host_gradients, canonical_state
        )

        # Then: all 256 inputs from both tables contribute to an exact canonical transaction
        for moment in (selected.first_moment, selected.second_moment):
            assert np.array_equal(
                torch_backend.logical_tensor(moment.moment_code.tensor_view).detach().cpu().numpy(),
                table_codes,
            )
        existing_steps._assert_state_matches_canonical(
            result.optimizer_state, expected.optimizer_state
        )
        for name, actual in existing_steps._mapping(result).items():
            np.testing.assert_array_equal(actual, expected.parameter_registry[name])

    def should_encode_ties_near_zeros_and_partial_blocks_when_device_program_runs(self) -> None:
        # Given: a 4097-value matrix with ties, near-zero values, zero blocks, and a tail
        configuration = _partial_block_configuration()
        anchor = require_gpu_anchor()
        parameters, _, host_parameters, _ = existing_steps._source_mappings(
            configuration, anchor, hybrid_pattern=False
        )
        name = "input_projection.weight"
        fixture = partial_block_gradients()
        gradients, host_gradients = _gradient_source(
            configuration,
            anchor,
            source_generation_id=parameters.generation_id,
            batch_identity="batch_optimizer_q8_partial_ties",
            replacements={name: tuple(fixture)},
        )
        state = create_state(configuration, parameters, TorchOptimizerDeviceOperations())
        first = cast(BlockwiseQ8MomentState, _parameter_state(state, name).first_moment)
        initial_codes = np.full(first.moment_code.shape.dimensions, 127, dtype=np.uint8)
        initial_codes.reshape(-1)[[8, 15]] = (255, 127)
        initial_scales = np.zeros(first.moment_scale.shape.dimensions, dtype=np.float32)
        initial_scales[0] = np.float32(1.0)
        _replace_q8_moment(first, initial_codes, initial_scales)
        canonical_state = _canonical_hybrid_state(configuration, host_parameters, state)

        # When: the actual Hybrid update encodes its freshly computed moments on the device
        result = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=parameters,
                gradient_source=gradients,
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            TorchOptimizerStepDeviceOperations(),
        )
        expected = existing_steps._canonical_step(
            configuration, host_parameters, host_gradients, canonical_state
        )

        # Then: tie direction, canonical zero blocks, and the final partial scale are all exact
        selected = _parameter_state(result.optimizer_state, name)
        assert type(selected.first_moment) is BlockwiseQ8MomentState
        assert type(selected.second_moment) is BlockwiseQ8MomentState
        first_codes = tensor_bits(selected.first_moment.moment_code)
        second_codes = tensor_bits(selected.second_moment.moment_code)
        first_scales = existing_steps._array(selected.first_moment.moment_scale.tensor_view)
        second_scales = existing_steps._array(selected.second_moment.moment_scale.tensor_view)
        assert int(first_codes[0]) == 220
        assert int(second_codes[1]) == 129
        assert tuple(int(code) for code in first_codes[8:17]) == (
            255,
            127,
            127,
            127,
            127,
            127,
            127,
            127,
            134,
        )
        assert {int(code) for code in first_codes[256:4096]} == {127}
        assert {int(code) for code in second_codes[256:4096]} == {0}
        assert tuple(first_scales[1:16].view(np.uint32)) == (0,) * 15
        assert tuple(second_scales[1:16].view(np.uint32)) == (0,) * 15
        assert (int(first_codes[-1]), int(second_codes[-1])) == (0, 255)
        assert tuple(first_scales.shape) == (17,)
        assert tuple(second_scales.shape) == (17,)
        existing_steps._assert_state_matches_canonical(
            result.optimizer_state, expected.optimizer_state
        )
        for parameter_name, actual in existing_steps._mapping(result).items():
            np.testing.assert_array_equal(actual, expected.parameter_registry[parameter_name])
