"""Given/When/Then parity of Triton's own neuron-reset-ledger advance with the canonical oracle.

Advancing each selected slice's generation is state advancement, so python_triton owns it
(optimizer.reset_ledger). Canonical ``advance_neuron_reset_generation_ledger`` is imported here as
a test-only oracle: accepted rows must produce the identical record and v1 bytes, and forged rows
must be refused by both.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
    advance_neuron_reset_generation_ledger,
    encode_neuron_reset_generation_ledger,
)

from kamerton_triton.configuration import OptimizerVariant
from kamerton_triton.optimizer import OptimizerStateError, OptimizerStateErrorCode
from kamerton_triton.optimizer.reset_ledger import advance_generation_ledger
from tests.optimizer.reset.optimizer_reset_material_test_support import canonical_plan
from tests.optimizer.state.optimizer_state_test_support import (
    OptimizerFixtureSettings,
    optimizer_configuration,
)

_LINEAGE = "7a" * 32
_THREE_BLOCKS = OptimizerFixtureSettings(
    model_width=5, intermediate_width=7, block_count=3, output_bias=False
)


def _ledger(*entries: tuple[int, int, int]) -> NeuronResetGenerationLedger:
    return NeuronResetGenerationLedger(
        initialization_event_identity_sha256=_LINEAGE,
        neuron_reset_generation_entries=tuple(
            NeuronResetGenerationEntry(
                block_number=block, intermediate_index=index, neuron_reset_generation=generation
            )
            for block, index, generation in entries
        ),
    )


def _refused(action: Callable[[], object], refusal: type[Exception]) -> bool:
    try:
        action()
    except refusal as error:
        return not isinstance(error, OptimizerStateError) or (
            error.code is OptimizerStateErrorCode.INVALID_ARTIFACT
        )
    return False


class WhenSelectedSlicesAdvance:
    @pytest.mark.parametrize(
        ("prior", "coordinates"),
        [
            pytest.param((), ((0, 0),), id="first_reset_first_slice"),
            pytest.param((), ((0, 0), (1, 3), (2, 6)), id="first_reset_every_block"),
            pytest.param(((1, 3, 1),), ((1, 3),), id="second_generation_same_slice"),
            pytest.param(((0, 4, 9), (2, 1, 2)), ((0, 4), (1, 0), (2, 1)), id="mixed_history"),
            pytest.param(((2, 6, 30_023_996),), ((2, 6),), id="reaches_domain_maximum"),
        ],
    )
    def should_equal_the_oracle_record_and_bytes(
        self,
        prior: tuple[tuple[int, int, int], ...],
        coordinates: tuple[tuple[int, int], ...],
    ) -> None:
        # Given: one three-block model, a prior sparse ledger and sorted distinct selections
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32, _THREE_BLOCKS)
        plan = canonical_plan(configuration)
        ledger = _ledger(*prior)

        # When: python_triton and the canonical oracle each advance the selected slices
        own = advance_generation_ledger(configuration.model_configuration, ledger, coordinates)
        expected = advance_neuron_reset_generation_ledger(plan, ledger, coordinates)

        # Then: the records, their v1 bytes and every selected +1 generation are identical
        assert own == expected
        assert encode_neuron_reset_generation_ledger(
            plan, own
        ) == encode_neuron_reset_generation_ledger(plan, expected)
        prior_generations = {(block, index): generation for block, index, generation in prior}
        advanced = {
            (entry.block_number, entry.intermediate_index): entry.neuron_reset_generation
            for entry in own.neuron_reset_generation_entries
        }
        assert all(
            advanced[coordinate] == prior_generations.get(coordinate, 0) + 1
            for coordinate in coordinates
        )


class WhenAForgedAdvanceIsRequested:
    @pytest.mark.parametrize(
        ("prior", "coordinates"),
        [
            pytest.param((), (), id="empty_selection"),
            pytest.param((), ((1, 0), (0, 0)), id="unsorted"),
            pytest.param((), ((0, 1), (0, 1)), id="duplicate"),
            pytest.param((), ((3, 0),), id="block_outside_plan"),
            pytest.param((), ((0, 7),), id="intermediate_outside_plan"),
            pytest.param((), ((True, 0),), id="boolean_block"),
            pytest.param((), ([0, 0],), id="list_coordinate"),
            pytest.param((), ((0, 0, 0),), id="triple_coordinate"),
            pytest.param(((0, 0, 30_023_997),), ((0, 0),), id="domain_exhausted"),
            pytest.param(((5, 0, 1),), ((0, 0),), id="prior_entry_outside_plan"),
        ],
    )
    def should_be_refused_by_python_triton_and_by_the_oracle(
        self, prior: tuple[tuple[int, int, int], ...], coordinates: tuple[object, ...]
    ) -> None:
        # Given: one three-block model and one forged prior ledger or selection
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32, _THREE_BLOCKS)
        plan = canonical_plan(configuration)
        ledger = _ledger(*prior)
        model = configuration.model_configuration

        # When: python_triton and the canonical oracle each try to advance it
        refused = (
            _refused(
                lambda: advance_generation_ledger(model, ledger, coordinates), OptimizerStateError
            ),
            _refused(
                lambda: advance_neuron_reset_generation_ledger(
                    plan,
                    ledger,
                    coordinates,  # type: ignore[arg-type]  # negative control: forged selection
                ),
                CanonicalReferenceError,
            ),
        )

        # Then: both refuse; neither returns a ledger for the forged request
        assert refused == (True, True)
