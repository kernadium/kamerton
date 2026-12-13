"""Given/When/Then KATs for the family's sole PRNG-001 reset-address implementation.

Every expected value is a literal taken from spec/decisions/PRNG-001.json alone:
the decision's own explicit_neuron_reset.address_kats rows (ids prefixed prng001_), and rows
derived from its stream_formula, lane_formula, matrix_role_ordinals and block_counter text by an
independent integer derivation that first recomputes every decision literal. Counter words
follow address_map.counter_words order: block_counter low32, high32, stream_id low32, high32.
Retained literal controls do not count as independent Python/reference value evidence.
"""

from typing import Literal

import pytest
from kamerton_python_shared.initialization.values import (
    reset_slice_counters as slice_block_counters,
)
from kamerton_python_shared.random_number_generation import (
    ResetAddressError as NeuronResetAddressError,
)
from kamerton_python_shared.random_number_generation import (
    ResetAddressErrorCode as NeuronResetAddressErrorCode,
)
from kamerton_python_shared.random_number_generation import (
    explicit_neuron_reset_address as neuron_reset_address,
)

MAXIMUM_BLOCK_COUNTER = 4_611_686_014_132_420_608
MAXIMUM_NEURON_RESET_GENERATION = 30_023_997
NEURON_RESET_STREAM_LAST = 0x4FFF_FFFD_2D8C_BCFF
type ResetSliceAxis = Literal[0, 1]
# (random_matrix_ordinal, neuron_reset_generation, block_counter, sampler_attempt)
type _Coordinate = tuple[int, int, int, int]
# (stream_id, (first_lane, second_lane), Philox counter words)
type _Expected = tuple[int, tuple[int, int], tuple[int, int, int, int]]


class WhenANeuronResetAddressIsDerived:
    @pytest.mark.parametrize(
        ("coordinate", "expected"),
        [
            pytest.param(
                (1, 1, 2, 0),
                (0x4000_0000_0000_0080, (0, 1), (0x2, 0x0, 0x80, 0x4000_0000)),
                id="prng001_small_slice_up_model_index_0",
            ),
            pytest.param(
                (1, 1, 3, 0),
                (0x4000_0000_0000_0080, (0, 1), (0x3, 0x0, 0x80, 0x4000_0000)),
                id="prng001_small_slice_up_model_index_1",
            ),
            pytest.param(
                (2, 1, 2, 0),
                (0x4000_0000_0000_0100, (0, 1), (0x2, 0x0, 0x100, 0x4000_0000)),
                id="prng001_small_slice_gate_model_index_0",
            ),
            pytest.param(
                (2, 1, 3, 0),
                (0x4000_0000_0000_0100, (0, 1), (0x3, 0x0, 0x100, 0x4000_0000)),
                id="prng001_small_slice_gate_model_index_1",
            ),
            pytest.param(
                (3, 1, 1, 0),
                (0x4000_0000_0000_0180, (0, 1), (0x1, 0x0, 0x180, 0x4000_0000)),
                id="prng001_small_slice_down_model_index_0",
            ),
            pytest.param(
                (3, 1, 4, 0),
                (0x4000_0000_0000_0180, (0, 1), (0x4, 0x0, 0x180, 0x4000_0000)),
                id="prng001_small_slice_down_model_index_1",
            ),
            pytest.param(
                (1, 1, 2, 1),
                (0x4000_0000_0000_0080, (2, 3), (0x2, 0x0, 0x80, 0x4000_0000)),
                id="prng001_same_slice_attempt_one",
            ),
            pytest.param(
                (1, 1, 2, 2),
                (0x4000_0000_0000_0081, (0, 1), (0x2, 0x0, 0x81, 0x4000_0000)),
                id="prng001_same_slice_attempt_two",
            ),
            pytest.param(
                (1, 2, 2, 0),
                (0x4000_0008_F0D1_8180, (0, 1), (0x2, 0x0, 0xF0D1_8180, 0x4000_0008)),
                id="prng001_second_generation_attempt_zero",
            ),
            pytest.param(
                (300_000_000, 30_023_997, 4_611_686_014_132_420_608, 255),
                (0x4FFF_FFFD_2D8C_BC7F, (2, 3), (0x0, 0x3FFF_FFFF, 0x2D8C_BC7F, 0x4FFF_FFFD)),
                id="prng001_maximum_boundary",
            ),
            pytest.param(
                (7, 3, 19, 0),
                (0x4000_0011_E1A3_0580, (0, 1), (0x13, 0x0, 0xE1A3_0580, 0x4000_0011)),
                id="derived_three_blocks_last_block_up_middle_neuron",
            ),
            pytest.param(
                (8, 3, 15, 1),
                (0x4000_0011_E1A3_0600, (2, 3), (0xF, 0x0, 0xE1A3_0600, 0x4000_0011)),
                id="derived_three_blocks_last_block_gate_middle_neuron",
            ),
            pytest.param(
                (9, 3, 31, 2),
                (0x4000_0011_E1A3_0681, (0, 1), (0x1F, 0x0, 0xE1A3_0681, 0x4000_0011)),
                id="derived_three_blocks_last_block_down_middle_neuron",
            ),
            pytest.param(
                (6, 1, 34, 3),
                (0x4000_0000_0000_0301, (2, 3), (0x22, 0x0, 0x301, 0x4000_0000)),
                id="derived_three_blocks_middle_block_down_last_neuron",
            ),
            pytest.param(
                (1, 1, 0, 254),
                (0x4000_0000_0000_00FF, (0, 1), (0x0, 0x0, 0xFF, 0x4000_0000)),
                id="derived_three_blocks_first_block_up_first_neuron",
            ),
            pytest.param(
                (6, 30_023_997, 4095, 255),
                (0x4FFF_FFF4_3CBB_3F7F, (2, 3), (0xFFF, 0x0, 0x3CBB_3F7F, 0x4FFF_FFF4)),
                id="derived_wide_last_block_down_maximum_generation",
            ),
        ],
    )
    def should_match_literal_philox_tuple_when_coordinate_is_in_domain(
        self, coordinate: _Coordinate, expected: _Expected
    ) -> None:
        # Given: one reset draw coordinate with its literal PRNG-001 stream, lanes and words
        ordinal, generation, block_counter, attempt = coordinate
        stream_id, lanes, words = expected

        # When: the family delegates the exact reset address without sampling
        address = neuron_reset_address(
            random_matrix_ordinal=ordinal,
            neuron_reset_generation=generation,
            element_index=block_counter,
            sampler_attempt=attempt,
        )

        # Then: stream, counter, lanes and the four Philox counter words match the literals
        assert address == (stream_id, block_counter, *lanes)
        assert (
            address[1] & 0xFFFF_FFFF,
            address[1] >> 32,
            address[0] & 0xFFFF_FFFF,
            address[0] >> 32,
        ) == words
        assert address[0] <= NEURON_RESET_STREAM_LAST

    @pytest.mark.parametrize(
        ("coordinate", "expected_code"),
        [
            pytest.param(
                (1, MAXIMUM_NEURON_RESET_GENERATION + 1, 0, 0),
                NeuronResetAddressErrorCode.GENERATION_OUT_OF_RANGE,
                id="prng001_next_generation_refusal",
            ),
            pytest.param(
                (1, 0, 0, 0),
                NeuronResetAddressErrorCode.GENERATION_OUT_OF_RANGE,
                id="zero_generation",
            ),
            pytest.param(
                (1, True, 0, 0),
                NeuronResetAddressErrorCode.GENERATION_OUT_OF_RANGE,
                id="boolean_generation",
            ),
            pytest.param(
                (0, 1, 0, 0),
                NeuronResetAddressErrorCode.MATRIX_ORDINAL_OUT_OF_RANGE,
                id="input_projection_ordinal",
            ),
            pytest.param(
                (300_000_001, 1, 0, 0),
                NeuronResetAddressErrorCode.MATRIX_ORDINAL_OUT_OF_RANGE,
                id="output_projection_ordinal_of_maximum_graph",
            ),
            pytest.param(
                (1, 1, MAXIMUM_BLOCK_COUNTER + 1, 0),
                NeuronResetAddressErrorCode.BLOCK_COUNTER_OUT_OF_RANGE,
                id="block_counter_past_maximum_element",
            ),
            pytest.param(
                (1, 1, -1, 0),
                NeuronResetAddressErrorCode.BLOCK_COUNTER_OUT_OF_RANGE,
                id="negative_block_counter",
            ),
            pytest.param(
                (1, 1, 0, 256),
                NeuronResetAddressErrorCode.SAMPLER_ATTEMPT_OUT_OF_RANGE,
                id="attempt_past_window",
            ),
        ],
    )
    def should_refuse_with_its_rule_when_coordinate_leaves_the_domain(
        self, coordinate: _Coordinate, expected_code: NeuronResetAddressErrorCode
    ) -> None:
        # Given: one coordinate immediately outside a closed PRNG-001 reset domain
        ordinal, generation, block_counter, attempt = coordinate

        # When: the address is derived
        with pytest.raises(NeuronResetAddressError) as captured:
            neuron_reset_address(
                random_matrix_ordinal=ordinal,
                neuron_reset_generation=generation,
                element_index=block_counter,
                sampler_attempt=attempt,
            )

        # Then: the refusal names exactly the violated coordinate rule
        assert captured.value.code is expected_code


class WhenASelectedSliceIsScheduled:
    @pytest.mark.parametrize(
        ("axis", "fixed_index", "row_count", "column_count", "counters"),
        [
            pytest.param(0, 1, 3, 2, (2, 3), id="prng001_small_slice_up_or_gate_row"),
            pytest.param(1, 1, 2, 3, (1, 4), id="prng001_small_slice_down_column"),
            pytest.param(0, 3, 7, 5, (15, 16, 17, 18, 19), id="derived_middle_neuron_row"),
            pytest.param(1, 3, 5, 7, (3, 10, 17, 24, 31), id="derived_middle_neuron_column"),
            pytest.param(0, 6, 7, 5, (30, 31, 32, 33, 34), id="derived_last_neuron_row"),
            pytest.param(1, 6, 5, 7, (6, 13, 20, 27, 34), id="derived_last_neuron_column"),
            pytest.param(0, 0, 1, 1, (0,), id="derived_single_element_row"),
        ],
    )
    def should_walk_row_major_element_indices_when_slice_is_in_its_matrix(
        self,
        axis: ResetSliceAxis,
        fixed_index: int,
        row_count: int,
        column_count: int,
        counters: tuple[int, ...],
    ) -> None:
        # Given: one row slice (up/gate, [F, D]) or column slice (down, [D, F]) at fixed_index
        # When: the complete draw schedule is derived in model-index order
        observed = slice_block_counters(
            axis=axis,
            fixed_index=fixed_index,
            row_count=row_count,
            column_count=column_count,
        )

        # Then: each counter is the unchanged GRAPH-001 row-major element index
        assert tuple(observed) == counters

    @pytest.mark.parametrize(
        ("axis", "fixed_index", "row_count", "column_count"),
        [
            pytest.param(0, 3, 3, 2, id="row_past_intermediate_width"),
            pytest.param(1, 3, 2, 3, id="column_past_intermediate_width"),
            pytest.param(0, -1, 3, 2, id="negative_neuron"),
            pytest.param(2, 0, 3, 2, id="unknown_axis"),
            pytest.param(True, 0, 3, 2, id="boolean_axis"),
            pytest.param(0, 0, 0, 2, id="empty_matrix"),
        ],
    )
    def should_refuse_when_slice_is_outside_its_matrix(
        self, axis: int, fixed_index: int, row_count: int, column_count: int
    ) -> None:
        # Given: a selected neuron or axis outside its complete owning matrix
        # When: the draw schedule is derived
        with pytest.raises(NeuronResetAddressError) as captured:
            slice_block_counters(
                axis=axis,  # type: ignore[arg-type]  # negative control: invalid runtime axis
                fixed_index=fixed_index,
                row_count=row_count,
                column_count=column_count,
            )

        # Then: no partial schedule exists and the slice rule is named
        assert captured.value.code is NeuronResetAddressErrorCode.SLICE_OUT_OF_RANGE
