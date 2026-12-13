"""One saved family advance of the sparse reset ledger; no engine state adoption."""

from collections.abc import Callable, Iterable
from typing import Final, Never

from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
)
from kamerton_canonical.optimizer.ports import OptimizerResetSelection
from kamerton_python_shared.configuration.metadata import ModelDimensions as ModelConfiguration
from kamerton_python_shared.neuron_reset.material import (
    MAXIMUM_NEURON_RESET_GENERATION,
    ResetMaterialError,
    intermediate_cohort_ordinal,
    intermediate_update_cohort_ordinal,
)

_COORDINATE_ARITY: Final = 2


class ResetLedgerReader:
    """Translate only this mechanism's native refusal, without admitting a native state."""

    def __init__(self, refusal: Callable[[ResetMaterialError], Exception]) -> None:
        self._refusal = refusal

    def advance(
        self,
        model: ModelConfiguration,
        ledger: object,
        selected_coordinates: object,
    ) -> NeuronResetGenerationLedger:
        try:
            return advance_generation_ledger(model, ledger, selected_coordinates)
        except ResetMaterialError as error:
            raise self._refusal(error) from error

    def selections(
        self,
        model: ModelConfiguration,
        coordinates: tuple[tuple[int, int], ...],
        prior: NeuronResetGenerationLedger,
        advanced: NeuronResetGenerationLedger,
    ) -> tuple[OptimizerResetSelection, ...]:
        try:
            return reset_selections(model, coordinates, prior, advanced)
        except ResetMaterialError as error:
            raise self._refusal(error) from error


def _refuse(message: str) -> Never:
    raise ResetMaterialError("invalid_artifact", message)


def _coordinate(model: ModelConfiguration, value: object) -> tuple[int, int]:
    if type(value) is not tuple or len(value) != _COORDINATE_ARITY:
        _refuse("optimizer reset coordinates must be exact block/intermediate pairs")
    block_number, intermediate_index = value
    if type(block_number) is not int or not 0 <= block_number < model.block_count:
        _refuse("optimizer reset block_number is outside the parameter plan")
    if type(intermediate_index) is not int or not 0 <= intermediate_index < (
        model.intermediate_width
    ):
        _refuse("optimizer reset intermediate_index is outside the parameter plan")
    return block_number, intermediate_index


def advance_generation_ledger(
    model: ModelConfiguration,
    ledger: object,
    selected_coordinates: object,
) -> NeuronResetGenerationLedger:
    """Return a new ledger whose every selected slice advanced exactly one generation."""

    if type(ledger) is not NeuronResetGenerationLedger:
        _refuse("optimizer reset requires an exact prior neuron reset ledger")
    if type(selected_coordinates) is not tuple or not selected_coordinates:
        _refuse("optimizer reset coordinates must be a nonempty exact tuple")
    coordinates = tuple(_coordinate(model, value) for value in selected_coordinates)
    if list(coordinates) != sorted(set(coordinates)):
        _refuse("optimizer reset coordinates must be numerically sorted and distinct")
    generations = {
        _coordinate(model, (entry.block_number, entry.intermediate_index)): (
            entry.neuron_reset_generation
        )
        for entry in ledger.neuron_reset_generation_entries
    }
    for coordinate in coordinates:
        prior = generations.get(coordinate, 0)
        if prior >= MAXIMUM_NEURON_RESET_GENERATION:
            _refuse("neuron_reset_generation cannot exceed the complete PRNG-001 domain")
        generations[coordinate] = prior + 1
    return NeuronResetGenerationLedger(
        initialization_event_identity_sha256=ledger.initialization_event_identity_sha256,
        neuron_reset_generation_entries=tuple(
            NeuronResetGenerationEntry(
                block_number=block_number,
                intermediate_index=intermediate_index,
                neuron_reset_generation=generation,
            )
            for (block_number, intermediate_index), generation in sorted(generations.items())
        ),
    )


__all__ = [
    "advance_generation_ledger",
    "require_completed_cohort_bindings",
    "require_completed_ledger_advance",
    "reset_selections",
]


def require_completed_ledger_advance(
    before: Iterable[tuple[int, int, int]],
    after: Iterable[tuple[int, int, int]],
    coordinates: tuple[tuple[int, int], ...],
) -> None:
    """Validate retained pre/post values; do not advance or adopt an engine ledger."""

    expected = {(block, intermediate): generation for block, intermediate, generation in before}
    for coordinate in coordinates:
        prior = expected.get(coordinate, 0)
        if prior == MAXIMUM_NEURON_RESET_GENERATION:
            _refuse("reset generation cannot advance past the PRNG domain")
        expected[coordinate] = prior + 1
    expected_entries = tuple(
        (*coordinate, generation) for coordinate, generation in sorted(expected.items())
    )
    if tuple(after) != expected_entries:
        _refuse("post-reset generation ledger is not the exact selected advance")


def reset_selections(
    model: ModelConfiguration,
    coordinates: tuple[tuple[int, int], ...],
    prior: NeuronResetGenerationLedger,
    advanced: NeuronResetGenerationLedger,
) -> tuple[OptimizerResetSelection, ...]:
    """Reuse the saved OPT-AGE-001 selected-generation projection without adopting engine state."""

    prior_by_coordinate = {
        (entry.block_number, entry.intermediate_index): entry.neuron_reset_generation
        for entry in prior.neuron_reset_generation_entries
    }
    advanced_by_coordinate = {
        (entry.block_number, entry.intermediate_index): entry.neuron_reset_generation
        for entry in advanced.neuron_reset_generation_entries
    }
    return tuple(
        OptimizerResetSelection(
            block_number=block_number,
            intermediate_index=intermediate_index,
            update_cohort_ordinal=intermediate_update_cohort_ordinal(
                model,
                block_number,
                intermediate_index,
            ),
            neuron_reset_generation=advanced_by_coordinate[(block_number, intermediate_index)],
        )
        for block_number, intermediate_index in coordinates
        if advanced_by_coordinate[(block_number, intermediate_index)]
        == prior_by_coordinate.get((block_number, intermediate_index), 0) + 1
    )


def require_completed_cohort_bindings(
    model: ModelConfiguration,
    generations: dict[tuple[int, int], int],
    slices: Iterable[tuple[int, int, int, int]],
) -> None:
    """Reuse the exact saved event-to-cohort/generation predicate over admitted records."""

    for block, intermediate, ordinal, generation in slices:
        coordinate = (block, intermediate)
        if (
            ordinal != intermediate_cohort_ordinal(model, block, intermediate)
            or generations.get(coordinate) != generation
        ):
            _refuse("reset event slice does not bind its cohort or reset generation")
