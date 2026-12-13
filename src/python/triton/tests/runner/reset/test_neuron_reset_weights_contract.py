"""Given/When/Then contract for python_triton's own explicit-neuron-reset weight materialization.

Plans and values are pinned to retained from-spec literals. Draw schedules come from the
PRNG-001 decision text; scale bits and the first weights of every slice come from an
independent from-spec derivation (Philox4x32-10 self-checked on the decision's official vectors,
exact-rational binary32 Marsaglia with correctly rounded log32/div32/sqrt32, round-to-nearest-even
products), so python_triton and the shared determinism leaf cannot drift together unnoticed.
These literal regression controls are not independent initialization/reset-value qualification:
the Python family and canonical reference count once.
"""

import struct

import pytest

from kamerton_triton.configuration import plan_parameter_shapes
from kamerton_triton.engine.parameters.initialization import _materialize_host_parameters
from kamerton_triton.engine.parameters.neuron_reset_weights import (
    NeuronResetDrawSchedule,
    materialize_neuron_reset_weights,
    plan_neuron_reset_slice,
)
from tests.runner.reset.neuron_reset_weights_test_support import (
    MAXIMUM_SEED,
    Coordinate,
    Dimensions,
    reset_coordinate,
    reset_model,
)

# (parameter_name, axis, random_matrix_ordinal, scale_bits, block_counters)
type _Schedule = tuple[str, int, int, int, tuple[int, ...]]
# first binary32 words of the up row, gate row and down column
type _FirstWords = tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]


def _words(payload: bytes) -> tuple[int, ...]:
    return struct.unpack(f"<{len(payload) // 4}I", payload)


def _schedule(schedule: NeuronResetDrawSchedule) -> _Schedule:
    return (
        schedule.parameter_name,
        schedule.axis,
        schedule.random_matrix_ordinal,
        schedule.scale_bits,
        tuple(schedule.block_counters),
    )


class WhenANeuronResetSliceIsPlanned:
    @pytest.mark.parametrize(
        ("dimensions", "coordinate", "expected"),
        [
            pytest.param(
                (2, 3, 1),
                (0, 1, 1),
                (
                    ("blocks.00000000.up_projection.weight", 0, 1, 0x3F35_04F3, (2, 3)),
                    ("blocks.00000000.gate_projection.weight", 0, 2, 0x3F35_04F3, (2, 3)),
                    ("blocks.00000000.down_projection.weight", 1, 3, 0x3F13_CD3A, (1, 4)),
                ),
                id="prng001_small_slice",
            ),
            pytest.param(
                (5, 7, 3),
                (2, 3, 3),
                (
                    (
                        "blocks.00000002.up_projection.weight",
                        0,
                        7,
                        0x3EE4_F92E,
                        (15, 16, 17, 18, 19),
                    ),
                    (
                        "blocks.00000002.gate_projection.weight",
                        0,
                        8,
                        0x3EE4_F92E,
                        (15, 16, 17, 18, 19),
                    ),
                    (
                        "blocks.00000002.down_projection.weight",
                        1,
                        9,
                        0x3E5F_7482,
                        (3, 10, 17, 24, 31),
                    ),
                ),
                id="three_blocks_last_block_middle_neuron",
            ),
            pytest.param(
                (5, 7, 3),
                (1, 6, 1),
                (
                    (
                        "blocks.00000001.up_projection.weight",
                        0,
                        4,
                        0x3EE4_F92E,
                        (30, 31, 32, 33, 34),
                    ),
                    (
                        "blocks.00000001.gate_projection.weight",
                        0,
                        5,
                        0x3EE4_F92E,
                        (30, 31, 32, 33, 34),
                    ),
                    (
                        "blocks.00000001.down_projection.weight",
                        1,
                        6,
                        0x3E5F_7482,
                        (6, 13, 20, 27, 34),
                    ),
                ),
                id="three_blocks_middle_block_last_neuron",
            ),
        ],
    )
    def should_bind_role_ordinals_counters_and_scales_when_coordinate_is_admitted(
        self,
        dimensions: Dimensions,
        coordinate: Coordinate,
        expected: tuple[_Schedule, _Schedule, _Schedule],
    ) -> None:
        # Given: one GRAPH-001 model and one selected block-intermediate coordinate
        model = reset_model(dimensions)

        # When: the complete reset draw plan is resolved without sampling
        plan = plan_neuron_reset_slice(model, reset_coordinate(coordinate))

        # Then: names, axes, PRNG-001 ordinals, row-major counters and H_FANIN+D1 scales match
        assert plan.coordinate == reset_coordinate(coordinate)
        assert (
            _schedule(plan.up_projection_row),
            _schedule(plan.gate_projection_row),
            _schedule(plan.down_projection_column),
        ) == expected


class WhenNeuronResetWeightsAreMaterialized:
    @pytest.mark.parametrize(
        ("dimensions", "parameter_seed", "coordinate", "first_words"),
        [
            pytest.param(
                (2, 3, 1),
                0,
                (0, 1, 1),
                (
                    (0x3F89_1A00, 0xBF2E_4FAD),
                    (0x3F63_1F16, 0x3F15_A8A8),
                    (0xBEBB_5DF7, 0x3EA7_BD6D),
                ),
                id="prng001_small_slice_seed_zero",
            ),
            pytest.param(
                (5, 7, 3),
                0x0123_4567_89AB_CDEF,
                (2, 6, 3),
                (
                    (0xBD2B_77D5, 0x3EA2_5881, 0x3F6F_3FBF),
                    (0xBDBF_5A2A, 0xBE61_3625, 0x3DCA_C53A),
                    (0xBD85_5F1E, 0x3DBC_AB3C, 0xBD7F_3926),
                ),
                id="three_blocks_last_block_last_neuron",
            ),
            pytest.param(
                (64, 64, 2),
                MAXIMUM_SEED,
                (1, 0, 30_023_997),
                (
                    (0x3D35_BBD6, 0xBDB3_18F2, 0x3D93_C2AA),
                    (0x3E4B_6F1E, 0x3DB1_A323, 0x3D33_F977),
                    (0x3CA2_7768, 0x3B1D_AA21, 0xBD80_481E),
                ),
                id="wide_last_block_first_neuron_maximum_seed_and_generation",
            ),
        ],
    )
    def should_match_retained_prng001_derivation_when_slice_is_sampled(
        self,
        dimensions: Dimensions,
        parameter_seed: int,
        coordinate: Coordinate,
        first_words: _FirstWords,
    ) -> None:
        # Given: one authenticated seed and one selected coordinate
        model = reset_model(dimensions)

        # When: Triton rematerializes the neuron's three slices with its own initialization math
        (material,) = materialize_neuron_reset_weights(
            model, parameter_seed, (reset_coordinate(coordinate),)
        )

        # Then: every slice has model_width binary32 words led by the retained from-spec literals
        slices = (
            material.up_projection_row,
            material.gate_projection_row,
            material.down_projection_column,
        )
        assert all(len(payload) == 4 * model.model_width for payload in slices)
        assert (
            tuple(
                _words(payload)[: len(expected)]
                for payload, expected in zip(slices, first_words, strict=True)
            )
            == first_words
        )

    def should_draw_fresh_values_instead_of_initial_values_when_neuron_is_reset(
        self,
    ) -> None:
        # Given: the PRNG-001 small-slice model initialized from the same seed
        model = reset_model((2, 3, 1))
        initial = {
            parameter.descriptor.name.canonical_name: _words(parameter.payload_bytes)
            for parameter in _materialize_host_parameters(model, plan_parameter_shapes(model), 0)
        }
        up_rows = initial["blocks.00000000.up_projection.weight"]
        gate_rows = initial["blocks.00000000.gate_projection.weight"]
        down_rows = initial["blocks.00000000.down_projection.weight"]

        # When: neuron one is reset for the first time
        (material,) = materialize_neuron_reset_weights(model, 0, (reset_coordinate((0, 1, 1)),))

        # Then: no reset element reuses the initialization stream's value at the same element
        initial_slices = (up_rows[2:4], gate_rows[2:4], (down_rows[1], down_rows[4]))
        reset_slices = (
            _words(material.up_projection_row),
            _words(material.gate_projection_row),
            _words(material.down_projection_column),
        )
        for initial_values, reset_values in zip(initial_slices, reset_slices, strict=True):
            assert all(
                before != after for before, after in zip(initial_values, reset_values, strict=True)
            )

    def should_change_every_slice_when_the_generation_advances(self) -> None:
        # Given: one selected neuron at two successive committed generations
        model = reset_model((5, 7, 3))

        # When: both generations are materialized
        first, second = materialize_neuron_reset_weights(
            model,
            7,
            (reset_coordinate((1, 2, 1)),),
        ) + materialize_neuron_reset_weights(model, 7, (reset_coordinate((1, 2, 2)),))

        # Then: the generation reaches every draw of all three slices
        assert first.up_projection_row != second.up_projection_row
        assert first.gate_projection_row != second.gate_projection_row
        assert first.down_projection_column != second.down_projection_column

    def should_keep_request_order_and_single_slice_bytes_when_several_neurons_are_selected(
        self,
    ) -> None:
        # Given: three coordinates across blocks and neuron positions
        model = reset_model((5, 7, 3))
        coordinates = tuple(
            reset_coordinate(values) for values in ((0, 0, 1), (1, 3, 2), (2, 6, 5))
        )

        # When: they are materialized together and one at a time
        together = materialize_neuron_reset_weights(model, 11, coordinates)
        alone = tuple(
            materialize_neuron_reset_weights(model, 11, (coordinate,))[0]
            for coordinate in coordinates
        )

        # Then: batching changes neither order nor bytes
        assert tuple(material.plan.coordinate for material in together) == coordinates
        assert together == alone
