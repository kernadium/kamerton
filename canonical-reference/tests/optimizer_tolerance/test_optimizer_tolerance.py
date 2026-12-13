"""Focused known answers and refusals for generated optimizer TOL-001 floors."""

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
)
from kamerton_canonical.engine import GradientRegistry, parameter_specs
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE, FreezeSelection
from kamerton_canonical.optimizer.state_persistence.codec import (
    encode_first_moment,
    encode_second_moment,
)
from kamerton_canonical.optimizer.tolerance.q8_tolerance import derive_q8_reconstruction_floor
from kamerton_canonical.optimizer.tolerance.tolerance import (
    OptimizerApplyToleranceAsset,
    OptimizerTensorTolerance,
    OptimizerToleranceInputs,
)
from kamerton_canonical.optimizer.tolerance.tolerance_arithmetic import (
    divide_with_floor,
    immutable_floor,
)
from kamerton_canonical.optimizer.update.core import OptimizerStepRequest
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    create_state,
    derive_optimizer_apply_tolerance_asset,
    zero_optimizer_tolerance_inputs,
)
from tests.configuration.optimizer_configuration_support import optimizer_configuration

_INPUT_WEIGHT = "input_projection.weight"
_OUTPUT_WEIGHT = "output_projection.weight"
_ROUTES_PER_PARAMETER = 4
_Q8_BLOCK_COUNT = 16
_FROZEN_FLOOR = 0.125


def _graph(*, width: int = 2, input_width: int = 1) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=input_width,
        model_width=width,
        intermediate_width=1,
        block_count=1,
        output_width=1,
        rms_epsilon=1.0e-6,
        output_bias=False,
    )


def _optimizer(variant: OptimizerVariant = "adamw32") -> OptimizerConfiguration:
    return optimizer_configuration(variant)


def _registry(
    graph: ModelConfiguration,
    overrides: Mapping[str, NDArray[np.float32]],
) -> dict[str, NDArray[np.float32]]:
    return {
        spec.name: overrides.get(spec.name, np.zeros(spec.shape, dtype=np.float32)).copy()
        for spec in parameter_specs(graph)
    }


def _request(
    graph: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    parameters: Mapping[str, NDArray[np.float32]],
    gradients: Mapping[str, NDArray[np.float32]],
    *,
    freeze: FreezeSelection = ALL_COHORTS_ACTIVE,
) -> OptimizerStepRequest:
    state = create_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    return OptimizerStepRequest(
        phase_context=OptimizerOnlyContext(),
        parameter_registry=parameters,
        gradient_registry=GradientRegistry(
            entries=gradients,
            source_parameter_generation_id=state.parameter_generation_id,
        ),
        optimizer_state=state,
        freeze_selection=freeze,
    )


def _row(
    rows: tuple[OptimizerTensorTolerance, ...], comparison_id: str
) -> OptimizerTensorTolerance:
    return next(row for row in rows if row.comparison_id == comparison_id)


def _u64_bits(value: NDArray[np.float64]) -> tuple[int, ...]:
    return tuple(int(item) for item in np.ascontiguousarray(value).reshape(-1).view(np.uint64))


class WhenAdamW32ToleranceIsDerivedForTheOneStepVector:
    def should_match_the_frozen_floor_bits_and_open_route_functions(self) -> None:
        # Given: the canonical two-coordinate AdamW known-answer input
        graph = _graph()
        optimizer = _optimizer()
        parameters = _registry(graph, {_OUTPUT_WEIGHT: np.asarray([[1.0, -2.0]], dtype=np.float32)})
        gradients = _registry(graph, {_OUTPUT_WEIGHT: np.asarray([[0.5, -0.25]], dtype=np.float32)})
        request = _request(graph, optimizer, parameters, gradients)

        # When: TOL-001 propagates exact-zero source floors through that apply
        asset = derive_optimizer_apply_tolerance_asset(
            graph, optimizer, request, zero_optimizer_tolerance_inputs(graph)
        )

        # Then: the canonical floor bits and route coefficients remain frozen
        assert type(asset) is OptimizerApplyToleranceAsset
        master = _row(asset.master_parameters, f"{_OUTPUT_WEIGHT}.master_parameter")
        first = _row(asset.first_moments, f"{_OUTPUT_WEIGHT}.first_moment")
        second = _row(asset.second_moments, f"{_OUTPUT_WEIGHT}.second_moment")
        assert _u64_bits(master.per_coordinate_absolute_limits) == (
            0x3EAD_225D_515C_47EF,
            0x3EB2_912E_A8AE_23F8,
        )
        assert _u64_bits(first.per_coordinate_absolute_limits) == (
            0x3E50_0000_0000_0000,
            0x3E40_0000_0000_0000,
        )
        assert _u64_bits(second.per_coordinate_absolute_limits) == (
            0x3DE8_3120_0000_0000,
            0x3DC8_3120_0000_0000,
        )
        assert (
            _u64_bits(asset.first_beta_product.per_coordinate_absolute_limits)
            == (0x3E80_0000_0000_0000,) * 8
        )
        assert asset.exact_update_count == 1
        assert len(asset.route_envelope_requirements) == _ROUTES_PER_PARAMETER * len(
            parameter_specs(graph)
        )
        output_routes = tuple(
            row
            for row in asset.route_envelope_requirements
            if row.target_comparison_id == f"{_OUTPUT_WEIGHT}.master_parameter"
        )
        assert tuple(row.function_family for row in output_routes) == (
            "division",
            "division",
            "sqrt",
            "division",
        )
        coefficients = tuple(row.ulp_coefficients[0] for row in output_routes)
        assert tuple(row.propagation_coefficient.hex() for row in coefficients) == (
            "0x1.47ae140000000p-5",
            "0x1.47ae140000000p-4",
            "0x1.47ae140000000p-5",
            "0x1.47ae140000000p-7",
        )
        assert tuple(row.absolute_contribution_per_ulp.hex() for row in coefficients) == (
            "0x1.6e5b7c8d032f3p-29",
            "0x1.51c3ca47bb75dp-29",
            "0x1.6e5b7c8d032f3p-29",
            "0x1.cf68d45228fe0p-30",
        )
        assert all(row.evaluation_dtype == "binary32" for row in coefficients)
        assert all(
            row.base_floor_overlap_reason_id == "fp32_optimizer_operation_rounding"
            for row in output_routes
        )


class WhenAQ8BlockFloorUsesTheGoldenScaleNeighborhood:
    def should_include_both_adjacent_scale_quanta_and_local_code_spacing(self) -> None:
        # Given: signed and unsigned blocks whose golden scale is exactly binary32 one
        signed = encode_first_moment(np.asarray([0.0, 0.5, 1.0], dtype=np.float32))
        unsigned = encode_second_moment(np.asarray([0.0, 0.5, 1.0], dtype=np.float32))

        # When: their decoded-logical reconstruction floors are derived
        signed_floor = derive_q8_reconstruction_floor(signed)
        unsigned_floor = derive_q8_reconstruction_floor(unsigned)

        # Then: previous/current/next scales and per-magnitude local steps are exact
        assert signed_floor.blocks[0].reachable_scale_bits == (
            0x3F7F_FFFF,
            0x3F80_0000,
            0x3F80_0001,
        )
        assert unsigned_floor.blocks[0].reachable_scale_bits == (
            0x3F7F_FFFF,
            0x3F80_0000,
            0x3F80_0001,
        )
        assert _u64_bits(signed_floor.per_coordinate_absolute_limits) == (
            0x3EA2_7477_04E8_EDC0,
            0x3F8C_CCD0_3999_A000,
            0x3F7C_CCD0_3999_A000,
        )
        assert _u64_bits(unsigned_floor.per_coordinate_absolute_limits) == (
            0x3E92_1E90_D43D_2160,
            0x3F7C_CCD8_0000_0000,
            0x3F6C_CCC0_3999_8000,
        )
        assert signed_floor.code_distance_is_diagnostic_only
        assert signed_floor.scale_distance_is_diagnostic_only

    def should_keep_positive_zero_and_its_next_scale_lawful(self) -> None:
        # Given: one canonical all-zero q8 block
        encoded = encode_first_moment(np.zeros((3,), dtype=np.float32))

        # When: its scale neighborhood is derived at the nonnegative boundary
        floor = derive_q8_reconstruction_floor(encoded)

        # Then: negative subnormal is excluded while positive min-subnormal is retained
        assert floor.blocks[0].reachable_scale_bits == (0x0000_0000, 0x0000_0001)
        assert _u64_bits(floor.per_coordinate_absolute_limits) == (0x3552_7476_E000_0000,) * 3


class WhenHybridToleranceIsDerivedForAnEligibleMatrix:
    def should_add_per_block_q8_floors_only_to_logical_q8_moments(self) -> None:
        # Given: exactly one threshold-eligible 64-by-64 matrix with varying gradients
        graph = _graph(width=64, input_width=64)
        optimizer = _optimizer("hybrid_blockwise_adamw8bit")
        parameters = _registry(graph, {})
        gradients = _registry(
            graph,
            {_INPUT_WEIGHT: np.linspace(-1.0, 1.0, 4096, dtype=np.float32).reshape(64, 64)},
        )
        request = _request(graph, optimizer, parameters, gradients)

        # When: the hybrid apply floor is generated from its canonical stored payload
        asset = derive_optimizer_apply_tolerance_asset(
            graph, optimizer, request, zero_optimizer_tolerance_inputs(graph)
        )

        # Then: each tensor-local codec block contributes its own decoded-moment floor
        first = _row(asset.first_moments, f"{_INPUT_WEIGHT}.first_moment")
        second = _row(asset.second_moments, f"{_INPUT_WEIGHT}.second_moment")
        output_first = _row(asset.first_moments, f"{_OUTPUT_WEIGHT}.first_moment")
        assert first.q8_reconstruction is not None
        assert second.q8_reconstruction is not None
        assert len(first.q8_reconstruction.blocks) == _Q8_BLOCK_COUNT
        assert first.q8_reconstruction.blocks[0].reachable_scale_bits == (
            0x3DCC_CCCF,
            0x3DCC_CCD0,
            0x3DCC_CCD1,
        )
        assert first.concrete_absolute_floor.hex() == "0x1.cf119a8d84ee7p-5"
        assert output_first.q8_reconstruction is None


class WhenOptimizerFloorInputsWouldMakePropagationInvalid:
    def should_refuse_a_bias_correction_interval_that_reaches_zero(self) -> None:
        # Given: an active cohort-product source floor larger than its bias correction
        graph = _graph()
        optimizer = _optimizer()
        parameters = _registry(graph, {})
        gradients = _registry(graph, {})
        request = _request(graph, optimizer, parameters, gradients)
        zero = zero_optimizer_tolerance_inputs(graph)
        inputs = replace(
            zero,
            first_beta_product=np.ones(zero.first_beta_product.shape, dtype=np.float64),
        )

        # When: the invalid interval is submitted for optimizer-floor derivation
        # Then: propagation refuses instead of inventing a finite denominator bound
        with pytest.raises(CanonicalReferenceError, match="denominator uncertainty reaches zero"):
            derive_optimizer_apply_tolerance_asset(graph, optimizer, request, inputs)

    @pytest.mark.parametrize(
        "lower_bound",
        (
            pytest.param(np.float32(0.0), id="zero"),
            pytest.param(np.float32(-1.0), id="negative"),
            pytest.param(np.float32(np.inf), id="infinite"),
        ),
    )
    def should_refuse_an_invalid_structural_denominator_bound(
        self, lower_bound: np.float32
    ) -> None:
        # Given: an interval-only denominator lower bound that crosses zero
        value = np.asarray([4.0e-5], dtype=np.float32)
        floor = immutable_floor(np.asarray([5.0e-5], dtype=np.float64))
        zero = immutable_floor(np.zeros((1,), dtype=np.float64))

        # When: the invalid structural bound is submitted to division
        # Then: a nonpositive or nonfinite structural claim cannot rescue it
        with pytest.raises(
            CanonicalReferenceError, match="lower bound must be finite positive binary32"
        ):
            divide_with_floor(
                value,
                zero,
                value,
                floor,
                candidate_denominator_lower_bound=lower_bound,
            )

    def should_use_the_positive_adam_epsilon_as_a_structural_denominator_bound(self) -> None:
        # Given: a q8-sized propagated floor wider than the canonical adaptive denominator
        numerator = np.asarray([2.0e-5], dtype=np.float32)
        denominator = np.asarray([4.2289226e-5], dtype=np.float32)
        numerator_floor = immutable_floor(np.asarray([1.0e-6], dtype=np.float64))
        denominator_floor = immutable_floor(np.asarray([5.5497914e-5], dtype=np.float64))

        # When: sqrt(nonnegative)+epsilon authenticates the candidate denominator minimum
        result, floor = divide_with_floor(
            numerator,
            numerator_floor,
            denominator,
            denominator_floor,
            candidate_denominator_lower_bound=np.float32(1.0e-8),
        )

        # Then: the lawful quotient remains finite without deleting any propagated floor
        assert np.isfinite(result).all()
        assert np.isfinite(floor).all()
        assert floor[0] > numerator_floor[0]

    def should_leave_a_stronger_interval_denominator_bound_unchanged(self) -> None:
        # Given: an ordinary positive denominator interval already far above epsilon
        numerator = np.asarray([1.0], dtype=np.float32)
        denominator = np.asarray([2.0], dtype=np.float32)
        numerator_floor = immutable_floor(np.asarray([0.01], dtype=np.float64))
        denominator_floor = immutable_floor(np.asarray([0.1], dtype=np.float64))

        # When: the structural optimizer bound is available but not the tighter proof
        ordinary = divide_with_floor(numerator, numerator_floor, denominator, denominator_floor)
        structural = divide_with_floor(
            numerator,
            numerator_floor,
            denominator,
            denominator_floor,
            candidate_denominator_lower_bound=np.float32(1.0e-8),
        )

        # Then: max(interval, epsilon) preserves the stronger interval result exactly
        np.testing.assert_array_equal(structural[0].view(np.uint32), ordinary[0].view(np.uint32))
        np.testing.assert_array_equal(structural[1].view(np.uint64), ordinary[1].view(np.uint64))

    def should_admit_the_attainable_root_zero_epsilon_denominator(self) -> None:
        # Given: root_second is zero, so the configured epsilon is the exact denominator
        numerator = np.asarray([0.0], dtype=np.float32)
        epsilon = np.float32(1.0e-8)
        denominator = np.asarray([epsilon], dtype=np.float32)
        zero = immutable_floor(np.zeros((1,), dtype=np.float64))
        wider_than_value = immutable_floor(np.asarray([2.0e-8], dtype=np.float64))

        # When: the structural lower bound records the attainable OPT-STATE endpoint
        result, floor = divide_with_floor(
            numerator,
            zero,
            denominator,
            wider_than_value,
            candidate_denominator_lower_bound=epsilon,
        )

        # Then: the exact zero quotient and a finite conservative floor are retained
        assert result.view(np.uint32).item() == 0
        assert np.isfinite(floor).all()

    def should_preserve_frozen_coordinate_floors_without_evaluating_their_routes(self) -> None:
        # Given: one frozen input row and one active row with distinct source floors
        graph = _graph()
        optimizer = _optimizer()
        parameters = _registry(graph, {_INPUT_WEIGHT: np.asarray([[1.0], [2.0]], dtype=np.float32)})
        gradients = _registry(graph, {_INPUT_WEIGHT: np.asarray([[0.5], [0.25]], dtype=np.float32)})
        request = _request(
            graph,
            optimizer,
            parameters,
            gradients,
            freeze=FreezeSelection(update_cohort_ordinals=("0",)),
        )
        zero = zero_optimizer_tolerance_inputs(graph)
        master_floors = dict(zero.master_parameter)
        master_floors[_INPUT_WEIGHT] = np.asarray([[_FROZEN_FLOOR], [0.25]], dtype=np.float64)
        product_floor = np.zeros(zero.first_beta_product.shape, dtype=np.float64)
        product_floor[0] = _FROZEN_FLOOR
        inputs = OptimizerToleranceInputs(
            master_parameter=MappingProxyType(master_floors),
            gradient=zero.gradient,
            first_moment=zero.first_moment,
            second_moment=zero.second_moment,
            first_beta_product=product_floor,
            second_beta_product=zero.second_beta_product,
        )

        # When: the mixed frozen/active parameter receives one tolerance derivation
        asset = derive_optimizer_apply_tolerance_asset(graph, optimizer, request, inputs)

        # Then: frozen floors are copied exactly and active coordinates are propagated
        master = _row(asset.master_parameters, f"{_INPUT_WEIGHT}.master_parameter")
        assert master.per_coordinate_absolute_limits[0, 0] == _FROZEN_FLOOR
        assert master.per_coordinate_absolute_limits[1, 0] > 0.0
        assert asset.first_beta_product.per_coordinate_absolute_limits[0] == _FROZEN_FLOOR
        assert (
            sum(
                row.target_comparison_id == f"{_INPUT_WEIGHT}.master_parameter"
                for row in asset.route_envelope_requirements
            )
            == _ROUTES_PER_PARAMETER
        )
