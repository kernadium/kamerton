"""Immutable sparse neuron-reset-generation ledger and its first versioned wire form."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Final, Never, cast, final

import rfc8785

from ...errors import CanonicalReferenceError
from ..cohorts import optimizer_cohort_layout
from ..ports import OptimizerParameterPlan

_LEDGER_SCHEMA: Final = "kamerton.neuron-reset-generation-ledger/v1"
_MAXIMUM_NEURON_RESET_GENERATION: Final = 30_023_997
_SHA256_HEXADECIMAL_LENGTH: Final = 64
_COORDINATE_ARITY: Final = 2
_LOWER_HEXADECIMAL_DIGITS: Final = frozenset("0123456789abcdef")
_LEDGER_FIELDS: Final = frozenset(
    {"initialization_event_identity_sha256", "neuron_reset_generation_entries", "schema"}
)
_ENTRY_FIELDS: Final = frozenset({"block_number", "intermediate_index", "neuron_reset_generation"})


def _require_sha256(value: object, role: str) -> str:
    if (
        type(value) is not str
        or len(value) != _SHA256_HEXADECIMAL_LENGTH
        or any(character not in _LOWER_HEXADECIMAL_DIGITS for character in value)
    ):
        raise CanonicalReferenceError(f"{role} must be a 64-character lowercase SHA-256")
    return value


def _require_nonnegative_integer(value: object, role: str) -> int:
    if type(value) is not int or value < 0:
        raise CanonicalReferenceError(f"{role} must be a nonnegative non-boolean integer")
    return value


def _require_generation(value: object) -> int:
    if type(value) is not int or not 1 <= value <= _MAXIMUM_NEURON_RESET_GENERATION:
        raise CanonicalReferenceError(
            "neuron_reset_generation must be a non-boolean integer in [1,30023997]"
        )
    return value


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NeuronResetGenerationEntry:
    """Record one committed positive generation for an exact block-intermediate slice."""

    block_number: int
    intermediate_index: int
    neuron_reset_generation: int

    def __post_init__(self) -> None:
        _require_nonnegative_integer(self.block_number, "block_number")
        _require_nonnegative_integer(self.intermediate_index, "intermediate_index")
        _require_generation(self.neuron_reset_generation)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NeuronResetGenerationLedger:
    """Carry the immutable sparse reduction of one authenticated initialization lineage."""

    initialization_event_identity_sha256: str
    neuron_reset_generation_entries: tuple[NeuronResetGenerationEntry, ...]

    def __post_init__(self) -> None:
        _require_sha256(
            self.initialization_event_identity_sha256,
            "initialization_event_identity_sha256",
        )
        if type(self.neuron_reset_generation_entries) is not tuple:
            raise CanonicalReferenceError("neuron_reset_generation_entries must be an exact tuple")
        coordinates: list[tuple[int, int]] = []
        for entry in self.neuron_reset_generation_entries:
            if type(entry) is not NeuronResetGenerationEntry:
                raise CanonicalReferenceError(
                    "neuron_reset_generation_entries must contain exact entry records"
                )
            coordinates.append((entry.block_number, entry.intermediate_index))
        if coordinates != sorted(coordinates) or len(set(coordinates)) != len(coordinates):
            raise CanonicalReferenceError(
                "neuron_reset_generation_entries must be numerically sorted and unique"
            )


def create_neuron_reset_generation_ledger_root(
    initialization_event_identity_sha256: str,
) -> NeuronResetGenerationLedger:
    """Create the sole lawful empty ledger root for an authenticated initialization identity."""

    return NeuronResetGenerationLedger(
        initialization_event_identity_sha256=initialization_event_identity_sha256,
        neuron_reset_generation_entries=(),
    )


def _validate_coordinate(
    parameter_plan: OptimizerParameterPlan,
    block_number: object,
    intermediate_index: object,
) -> tuple[int, int]:
    layout = optimizer_cohort_layout(parameter_plan)
    checked_block = _require_nonnegative_integer(block_number, "block_number")
    checked_intermediate = _require_nonnegative_integer(intermediate_index, "intermediate_index")
    if checked_block >= layout.block_count:
        raise CanonicalReferenceError("block_number is outside the authenticated plan bound")
    if checked_intermediate >= layout.intermediate_width:
        raise CanonicalReferenceError("intermediate_index is outside the authenticated plan bound")
    return checked_block, checked_intermediate


def validate_neuron_reset_generation_ledger(
    parameter_plan: OptimizerParameterPlan,
    ledger: NeuronResetGenerationLedger,
) -> None:
    """Validate an exact ledger record and every sparse coordinate against its graph."""

    if type(ledger) is not NeuronResetGenerationLedger:
        raise CanonicalReferenceError("ledger must be an exact NeuronResetGenerationLedger")
    optimizer_cohort_layout(parameter_plan)
    _require_sha256(
        ledger.initialization_event_identity_sha256,
        "initialization_event_identity_sha256",
    )
    for entry in ledger.neuron_reset_generation_entries:
        _validate_coordinate(
            parameter_plan,
            entry.block_number,
            entry.intermediate_index,
        )
        _require_generation(entry.neuron_reset_generation)


def _canonical_decimal(value: int) -> str:
    return str(value)


def _entry_document(entry: NeuronResetGenerationEntry) -> dict[str, object]:
    return {
        "block_number": _canonical_decimal(entry.block_number),
        "intermediate_index": _canonical_decimal(entry.intermediate_index),
        "neuron_reset_generation": entry.neuron_reset_generation,
    }


def encode_neuron_reset_generation_ledger(
    parameter_plan: OptimizerParameterPlan,
    ledger: NeuronResetGenerationLedger,
) -> bytes:
    """Encode the exact compact UTF-8 v1 ledger bytes without a trailing newline."""

    validate_neuron_reset_generation_ledger(parameter_plan, ledger)
    document: dict[str, object] = {
        "initialization_event_identity_sha256": ledger.initialization_event_identity_sha256,
        "neuron_reset_generation_entries": [
            _entry_document(entry) for entry in ledger.neuron_reset_generation_entries
        ],
        "schema": _LEDGER_SCHEMA,
    }
    try:
        return rfc8785.dumps(cast(Any, document))
    except rfc8785.CanonicalizationError as error:
        raise CanonicalReferenceError(
            "neuron reset ledger cannot be represented as RFC 8785 JSON"
        ) from error


def _reject_non_integer_number(value: str) -> Never:
    raise ValueError(f"non-integer JSON number is forbidden: {value}")


def _object_without_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    document: dict[str, object] = {}
    for name, value in pairs:
        if name in document:
            raise ValueError(f"duplicate JSON field: {name}")
        document[name] = value
    return document


def _canonical_decimal_value(value: object, role: str) -> int:
    if type(value) is not str:
        raise CanonicalReferenceError(f"{role} must be a canonical unsigned-decimal string")
    canonical = (
        value != "" and value.isascii() and value.isdecimal() and (value == "0" or value[0] != "0")
    )
    if not canonical:
        raise CanonicalReferenceError(f"{role} must be a canonical unsigned-decimal string")
    return int(value)


def _decode_entry(value: object) -> NeuronResetGenerationEntry:
    if type(value) is not dict:
        raise CanonicalReferenceError("each neuron_reset_generation entry must be a JSON object")
    document = cast(dict[str, object], value)
    if frozenset(document) != _ENTRY_FIELDS:
        raise CanonicalReferenceError(
            "neuron_reset_generation entry fields are incomplete or unknown"
        )
    return NeuronResetGenerationEntry(
        block_number=_canonical_decimal_value(document["block_number"], "block_number"),
        intermediate_index=_canonical_decimal_value(
            document["intermediate_index"], "intermediate_index"
        ),
        neuron_reset_generation=_require_generation(document["neuron_reset_generation"]),
    )


def decode_neuron_reset_generation_ledger(
    parameter_plan: OptimizerParameterPlan,
    payload: bytes,
) -> NeuronResetGenerationLedger:
    """Decode only the exact closed canonical v1 ledger representation."""

    if type(payload) is not bytes:
        raise CanonicalReferenceError("neuron reset ledger payload must be exact bytes")
    try:
        decoded = cast(
            object,
            json.loads(
                payload.decode("utf-8", errors="strict"),
                object_pairs_hook=_object_without_duplicate_keys,
                parse_constant=_reject_non_integer_number,
                parse_float=_reject_non_integer_number,
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise CanonicalReferenceError("neuron reset ledger must be strict UTF-8 JSON") from error
    if type(decoded) is not dict:
        raise CanonicalReferenceError("neuron reset ledger must be one JSON object")
    document = cast(dict[str, object], decoded)
    if frozenset(document) != _LEDGER_FIELDS:
        raise CanonicalReferenceError("neuron reset ledger fields are incomplete or unknown")
    if document["schema"] != _LEDGER_SCHEMA:
        raise CanonicalReferenceError("neuron reset ledger schema is unsupported")
    raw_entries = document["neuron_reset_generation_entries"]
    if type(raw_entries) is not list:
        raise CanonicalReferenceError("neuron_reset_generation_entries must be a JSON array")
    ledger = NeuronResetGenerationLedger(
        initialization_event_identity_sha256=_require_sha256(
            document["initialization_event_identity_sha256"],
            "initialization_event_identity_sha256",
        ),
        neuron_reset_generation_entries=tuple(_decode_entry(entry) for entry in raw_entries),
    )
    validate_neuron_reset_generation_ledger(parameter_plan, ledger)
    if encode_neuron_reset_generation_ledger(parameter_plan, ledger) != payload:
        raise CanonicalReferenceError("neuron reset ledger bytes are not canonical v1 JSON")
    return ledger


def neuron_reset_generation_ledger_sha256(payload: bytes) -> str:
    """Return the lowercase SHA-256 identity of exact ledger bytes."""

    if type(payload) is not bytes:
        raise CanonicalReferenceError("neuron reset ledger payload must be exact bytes")
    return hashlib.sha256(payload).hexdigest()


def _selected_coordinates(
    parameter_plan: OptimizerParameterPlan,
    selected_coordinates: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    if type(selected_coordinates) is not tuple or not selected_coordinates:
        raise CanonicalReferenceError("selected_coordinates must be a nonempty exact tuple")
    checked: list[tuple[int, int]] = []
    for coordinate in selected_coordinates:
        if type(coordinate) is not tuple or len(coordinate) != _COORDINATE_ARITY:
            raise CanonicalReferenceError("each selected coordinate must be an exact pair tuple")
        checked.append(_validate_coordinate(parameter_plan, coordinate[0], coordinate[1]))
    checked_tuple = tuple(checked)
    if checked_tuple != tuple(sorted(checked_tuple)) or len(set(checked_tuple)) != len(
        checked_tuple
    ):
        raise CanonicalReferenceError(
            "selected coordinates must be numerically sorted and distinct"
        )
    return checked_tuple


def advance_neuron_reset_generation_ledger(
    parameter_plan: OptimizerParameterPlan,
    ledger: NeuronResetGenerationLedger,
    selected_coordinates: tuple[tuple[int, int], ...],
) -> NeuronResetGenerationLedger:
    """Derive every selected prior plus one and return a new immutable sparse ledger."""

    validate_neuron_reset_generation_ledger(parameter_plan, ledger)
    checked_coordinates = _selected_coordinates(parameter_plan, selected_coordinates)
    entries_by_coordinate = {
        (entry.block_number, entry.intermediate_index): entry
        for entry in ledger.neuron_reset_generation_entries
    }
    next_generations: dict[tuple[int, int], int] = {}
    for coordinate in checked_coordinates:
        prior = entries_by_coordinate.get(coordinate)
        prior_generation = 0 if prior is None else prior.neuron_reset_generation
        if prior_generation == _MAXIMUM_NEURON_RESET_GENERATION:
            raise CanonicalReferenceError(
                "neuron_reset_generation cannot exceed the complete PRNG-001 domain"
            )
        next_generations[coordinate] = prior_generation + 1
    for coordinate, next_generation in next_generations.items():
        entries_by_coordinate[coordinate] = NeuronResetGenerationEntry(
            block_number=coordinate[0],
            intermediate_index=coordinate[1],
            neuron_reset_generation=next_generation,
        )
    return NeuronResetGenerationLedger(
        initialization_event_identity_sha256=ledger.initialization_event_identity_sha256,
        neuron_reset_generation_entries=tuple(
            entries_by_coordinate[coordinate] for coordinate in sorted(entries_by_coordinate)
        ),
    )
