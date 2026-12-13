"""Closed neuron-reset-event values, canonical encoding, and byte identity."""

import hashlib
import hmac
import json
from dataclasses import dataclass, field, replace
from typing import Any, Final, Never, cast, final

import rfc8785

from ...configuration import ModelConfiguration, OptimizerVariant, plan_parameter_shapes
from ...configuration.consumed_versions import (
    VERSION_CATEGORIES,
    ConsumedVersions,
    consumed_versions_from_document,
    neuron_reset_event_versions,
    snapshot_record_versions,
)
from ...errors import CanonicalReferenceError
from ..cohorts import intermediate_update_cohort_ordinal

_EVENT_SCHEMA: Final = "kamerton.neuron-reset-event/v1"
_LOWER_HEXADECIMAL_DIGITS: Final = frozenset("0123456789abcdef")
_SHA256_HEXADECIMAL_COUNT: Final = 64
_MAXIMUM_NEURON_RESET_GENERATION: Final = 30_023_997
_PARAMETER_SEED_TEXT_COUNT: Final = 18
_EVENT_FIELDS: Final = frozenset(
    {
        "action_identity_sha256",
        *VERSION_CATEGORIES,
        "initialization_event_identity_sha256",
        "optimizer_variant",
        "parameter_seed",
        "policy_identity_sha256",
        "post_parameter_generation_id",
        "post_neuron_reset_generation_ledger_sha256",
        "pre_parameter_generation_id",
        "pre_neuron_reset_generation_ledger_sha256",
        "schema",
        "selected_slices",
    }
)
_SLICE_FIELDS: Final = frozenset(
    {
        "block_number",
        "intermediate_index",
        "neuron_reset_generation",
        "reset_slice_sha256",
        "update_cohort_ordinal",
    }
)
_RESET_DIGEST_FIELDS: Final = frozenset(
    {"down_projection_column", "gate_projection_row", "up_projection_row"}
)


def _require_sha256(value: object, role: str) -> str:
    if (
        type(value) is not str
        or len(value) != _SHA256_HEXADECIMAL_COUNT
        or any(character not in _LOWER_HEXADECIMAL_DIGITS for character in value)
    ):
        raise CanonicalReferenceError(f"{role} must be a 64-character lowercase SHA-256")
    return value


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NeuronResetEventSlice:
    """Bind one selected coordinate, derived generation, and exact reset materialization."""

    block_number: int
    intermediate_index: int
    update_cohort_ordinal: int
    neuron_reset_generation: int
    up_projection_row_sha256: str
    gate_projection_row_sha256: str
    down_projection_column_sha256: str

    def __post_init__(self) -> None:
        for role, integer_value in (
            ("block_number", self.block_number),
            ("intermediate_index", self.intermediate_index),
            ("update_cohort_ordinal", self.update_cohort_ordinal),
        ):
            if type(integer_value) is not int or integer_value < 0:
                raise CanonicalReferenceError(f"{role} must be a nonnegative non-boolean integer")
        if type(self.neuron_reset_generation) is not int or not (
            1 <= self.neuron_reset_generation <= _MAXIMUM_NEURON_RESET_GENERATION
        ):
            raise CanonicalReferenceError("neuron_reset_generation is outside PRNG-001")
        for role, digest_value in (
            ("up_projection_row_sha256", self.up_projection_row_sha256),
            ("gate_projection_row_sha256", self.gate_projection_row_sha256),
            ("down_projection_column_sha256", self.down_projection_column_sha256),
        ):
            _require_sha256(digest_value, role)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NeuronResetEvent:
    """Represent the complete closed deterministic neuron reset event."""

    action_identity_sha256: str
    initialization_event_identity_sha256: str
    policy_identity_sha256: str | None
    parameter_seed: str
    optimizer_variant: OptimizerVariant
    selected_slices: tuple[NeuronResetEventSlice, ...]
    pre_parameter_generation_id: str
    post_parameter_generation_id: str
    pre_neuron_reset_generation_ledger_sha256: str
    post_neuron_reset_generation_ledger_sha256: str
    consumed_versions: ConsumedVersions = field(default_factory=neuron_reset_event_versions)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "consumed_versions",
            snapshot_record_versions(
                self.consumed_versions, neuron_reset_event_versions(self.optimizer_variant)
            ),
        )
        identities = (
            self.action_identity_sha256,
            self.initialization_event_identity_sha256,
            self.pre_parameter_generation_id,
            self.post_parameter_generation_id,
            self.pre_neuron_reset_generation_ledger_sha256,
            self.post_neuron_reset_generation_ledger_sha256,
        )
        for value in identities:
            _require_sha256(value, "neuron reset event identity")
        if self.policy_identity_sha256 is not None:
            _require_sha256(self.policy_identity_sha256, "policy_identity_sha256")
        if (
            type(self.parameter_seed) is not str
            or len(self.parameter_seed) != _PARAMETER_SEED_TEXT_COUNT
            or not self.parameter_seed.startswith("0x")
            or any(
                character not in _LOWER_HEXADECIMAL_DIGITS for character in self.parameter_seed[2:]
            )
        ):
            raise CanonicalReferenceError(
                "parameter_seed must be 0x plus 16 lowercase hexadecimal digits"
            )
        if self.optimizer_variant not in (
            "adamw32",
            "hybrid_blockwise_adamw8bit",
            "muon_hybrid32",
            "muon_hybrid_blockwise8bit",
        ):
            raise CanonicalReferenceError("optimizer_variant is outside OPT-STATE-001")
        if type(self.selected_slices) is not tuple or not self.selected_slices:
            raise CanonicalReferenceError("selected_slices must be a nonempty exact tuple")
        coordinates: list[tuple[int, int]] = []
        for selected_slice in self.selected_slices:
            if type(selected_slice) is not NeuronResetEventSlice:
                raise CanonicalReferenceError("selected_slices must contain exact event slices")
            coordinates.append((selected_slice.block_number, selected_slice.intermediate_index))
        if coordinates != sorted(coordinates) or len(set(coordinates)) != len(coordinates):
            raise CanonicalReferenceError("selected_slices must be numerically sorted and unique")


def _event_slice_document(selected_slice: NeuronResetEventSlice) -> dict[str, object]:
    return {
        "block_number": str(selected_slice.block_number),
        "intermediate_index": str(selected_slice.intermediate_index),
        "neuron_reset_generation": selected_slice.neuron_reset_generation,
        "reset_slice_sha256": {
            "down_projection_column": selected_slice.down_projection_column_sha256,
            "gate_projection_row": selected_slice.gate_projection_row_sha256,
            "up_projection_row": selected_slice.up_projection_row_sha256,
        },
        "update_cohort_ordinal": str(selected_slice.update_cohort_ordinal),
    }


def _event_document(event: NeuronResetEvent) -> dict[str, object]:
    if type(event) is not NeuronResetEvent:
        raise CanonicalReferenceError("event must be an exact NeuronResetEvent")
    return {
        "action_identity_sha256": event.action_identity_sha256,
        **snapshot_record_versions(
            event.consumed_versions, neuron_reset_event_versions(event.optimizer_variant)
        ).document(),
        "optimizer_variant": event.optimizer_variant,
        "initialization_event_identity_sha256": event.initialization_event_identity_sha256,
        "parameter_seed": event.parameter_seed,
        "policy_identity_sha256": event.policy_identity_sha256,
        "post_parameter_generation_id": event.post_parameter_generation_id,
        "post_neuron_reset_generation_ledger_sha256": (
            event.post_neuron_reset_generation_ledger_sha256
        ),
        "pre_parameter_generation_id": event.pre_parameter_generation_id,
        "pre_neuron_reset_generation_ledger_sha256": (
            event.pre_neuron_reset_generation_ledger_sha256
        ),
        "schema": _EVENT_SCHEMA,
        "selected_slices": [_event_slice_document(value) for value in event.selected_slices],
    }


def bind_neuron_reset_event_generation(event: NeuronResetEvent) -> NeuronResetEvent:
    """Derive PROTOCOL-001 reset generation with the post-generation key omitted.

    The canonical reset-generation domain is the literal UTF-8/ASCII prefix below. The remaining
    complete event projection is RFC 8785 encoded; omission is not a null or placeholder field.
    """

    document = _event_document(event)
    del document["post_parameter_generation_id"]
    payload = rfc8785.dumps(cast(Any, document))
    generation = hashlib.sha256(b"kamerton.canonical.reset-generation/v1\0" + payload).hexdigest()
    return replace(event, post_parameter_generation_id=generation)


def encode_neuron_reset_event(event: NeuronResetEvent) -> bytes:
    """Encode one exact closed event as RFC 8785 UTF-8 bytes without a newline."""

    try:
        document = _event_document(event)
        return rfc8785.dumps(cast(Any, document))
    except rfc8785.CanonicalizationError as error:
        raise CanonicalReferenceError(
            "neuron reset event cannot be represented as RFC 8785 JSON"
        ) from error


def neuron_reset_event_sha256(payload: bytes) -> str:
    """Return the lowercase SHA-256 identity of exact event bytes."""

    if type(payload) is not bytes:
        raise CanonicalReferenceError("neuron reset event payload must be exact bytes")
    return hashlib.sha256(payload).hexdigest()


def _canonical_decimal(value: object, role: str) -> int:
    canonical = (
        type(value) is str
        and value != ""
        and value.isascii()
        and value.isdecimal()
        and (value == "0" or value[0] != "0")
    )
    if not canonical:
        raise CanonicalReferenceError(f"{role} must be a canonical unsigned-decimal string")
    return int(cast(str, value))


def _object_without_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    document: dict[str, object] = {}
    for name, value in pairs:
        if name in document:
            raise CanonicalReferenceError(f"duplicate neuron reset event field: {name}")
        document[name] = value
    return document


def _reject_json_number(value: str) -> Never:
    raise CanonicalReferenceError(f"non-integer or non-finite neuron reset event number: {value}")


def _canonical_json_bytes(value: object) -> bytes:
    try:
        return rfc8785.dumps(cast(Any, value))
    except rfc8785.CanonicalizationError as error:
        raise CanonicalReferenceError("neuron reset event is outside RFC 8785 JSON") from error


def _authenticate_event_payload(
    payload: bytes, expected_byte_count: int, expected_sha256: str
) -> None:
    if type(payload) is not bytes:
        raise CanonicalReferenceError("neuron reset event payload must be exact bytes")
    if type(expected_byte_count) is not int or expected_byte_count < 0:
        raise CanonicalReferenceError("expected event byte count must be a nonnegative integer")
    checked_sha256 = _require_sha256(expected_sha256, "expected event SHA-256")
    if len(payload) != expected_byte_count:
        raise CanonicalReferenceError("neuron reset event byte count mismatch")
    if not hmac.compare_digest(neuron_reset_event_sha256(payload), checked_sha256):
        raise CanonicalReferenceError("neuron reset event SHA-256 mismatch")


def _closed_document(value: object, fields: frozenset[str], role: str) -> dict[str, object]:
    if type(value) is not dict:
        raise CanonicalReferenceError(f"{role} must be a JSON object")
    document = cast(dict[str, object], value)
    if frozenset(document) != fields:
        raise CanonicalReferenceError(f"{role} fields are incomplete or unknown")
    return document


def _decode_reset_digests(value: object) -> tuple[str, str, str]:
    document = _closed_document(value, _RESET_DIGEST_FIELDS, "reset_slice_sha256")
    return (
        _require_sha256(document["up_projection_row"], "up_projection_row SHA-256"),
        _require_sha256(document["gate_projection_row"], "gate_projection_row SHA-256"),
        _require_sha256(document["down_projection_column"], "down_projection_column SHA-256"),
    )


def _decode_event_slice(
    graph_configuration: ModelConfiguration, value: object
) -> NeuronResetEventSlice:
    document = _closed_document(value, _SLICE_FIELDS, "neuron reset event slice")
    block_number = _canonical_decimal(document["block_number"], "block_number")
    intermediate_index = _canonical_decimal(document["intermediate_index"], "intermediate_index")
    ordinal = _canonical_decimal(document["update_cohort_ordinal"], "update_cohort_ordinal")
    expected_ordinal = intermediate_update_cohort_ordinal(
        plan_parameter_shapes(graph_configuration), block_number, intermediate_index
    )
    if ordinal != expected_ordinal:
        raise CanonicalReferenceError("update_cohort_ordinal is not derived from its coordinate")
    generation = document["neuron_reset_generation"]
    if type(generation) is not int or not 1 <= generation <= _MAXIMUM_NEURON_RESET_GENERATION:
        raise CanonicalReferenceError("neuron_reset_generation is outside PRNG-001")
    up_digest, gate_digest, down_digest = _decode_reset_digests(document["reset_slice_sha256"])
    return NeuronResetEventSlice(
        block_number=block_number,
        intermediate_index=intermediate_index,
        update_cohort_ordinal=ordinal,
        neuron_reset_generation=generation,
        up_projection_row_sha256=up_digest,
        gate_projection_row_sha256=gate_digest,
        down_projection_column_sha256=down_digest,
    )


def _event_from_document(
    graph_configuration: ModelConfiguration,
    value: object,
) -> NeuronResetEvent:
    document = _closed_document(value, _EVENT_FIELDS, "neuron reset event")
    if document["schema"] != _EVENT_SCHEMA:
        raise CanonicalReferenceError("neuron reset event schema is unsupported")
    optimizer_variant = document["optimizer_variant"]
    if optimizer_variant not in (
        "adamw32",
        "hybrid_blockwise_adamw8bit",
        "muon_hybrid32",
        "muon_hybrid_blockwise8bit",
    ):
        raise CanonicalReferenceError("optimizer_variant is outside OPT-STATE-001")
    raw_slices = document["selected_slices"]
    if type(raw_slices) is not list or not raw_slices:
        raise CanonicalReferenceError("selected_slices must be a nonempty JSON array")
    slices = tuple(_decode_event_slice(graph_configuration, value) for value in raw_slices)
    coordinates = tuple((value.block_number, value.intermediate_index) for value in slices)
    if coordinates != tuple(sorted(coordinates)) or len(set(coordinates)) != len(coordinates):
        raise CanonicalReferenceError("selected_slices must be numerically sorted and unique")
    policy_identity = document["policy_identity_sha256"]
    if policy_identity is not None:
        policy_identity = _require_sha256(policy_identity, "policy_identity_sha256")
    return NeuronResetEvent(
        consumed_versions=consumed_versions_from_document(
            {category: document[category] for category in VERSION_CATEGORIES}
        ),
        action_identity_sha256=_require_sha256(
            document["action_identity_sha256"], "action_identity_sha256"
        ),
        initialization_event_identity_sha256=_require_sha256(
            document["initialization_event_identity_sha256"],
            "initialization_event_identity_sha256",
        ),
        policy_identity_sha256=policy_identity,
        parameter_seed=cast(str, document["parameter_seed"]),
        optimizer_variant=optimizer_variant,
        selected_slices=slices,
        pre_parameter_generation_id=_require_sha256(
            document["pre_parameter_generation_id"], "pre_parameter_generation_id"
        ),
        post_parameter_generation_id=_require_sha256(
            document["post_parameter_generation_id"], "post_parameter_generation_id"
        ),
        pre_neuron_reset_generation_ledger_sha256=_require_sha256(
            document["pre_neuron_reset_generation_ledger_sha256"],
            "pre_neuron_reset_generation_ledger_sha256",
        ),
        post_neuron_reset_generation_ledger_sha256=_require_sha256(
            document["post_neuron_reset_generation_ledger_sha256"],
            "post_neuron_reset_generation_ledger_sha256",
        ),
    )


def decode_neuron_reset_event(
    graph_configuration: ModelConfiguration,
    payload: bytes,
    *,
    parameter_seed_identity: str | None,
    expected_byte_count: int,
    expected_sha256: str,
) -> NeuronResetEvent:
    """Decode the closed event; an explicit expected seed additionally joins state lineage.

    Graph-only consumers have no initialization input and explicitly pass None. The event's
    own seed is always validated by its typed record, never synthesized from the expectation.
    """

    if type(graph_configuration) is not ModelConfiguration:
        raise CanonicalReferenceError("graph_configuration must be an exact ModelConfiguration")
    _authenticate_event_payload(payload, expected_byte_count, expected_sha256)
    if payload.startswith(b"\xef\xbb\xbf"):
        raise CanonicalReferenceError("neuron reset event must not have a UTF-8 BOM")
    try:
        serialized = payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise CanonicalReferenceError("neuron reset event must be strict UTF-8") from error
    try:
        decoded = cast(
            object,
            json.loads(
                serialized,
                object_pairs_hook=_object_without_duplicate_keys,
                parse_constant=_reject_json_number,
                parse_float=_reject_json_number,
            ),
        )
    except json.JSONDecodeError as error:
        raise CanonicalReferenceError("neuron reset event must be valid JSON") from error
    if _canonical_json_bytes(decoded) != payload:
        raise CanonicalReferenceError("neuron reset event bytes must be canonical RFC 8785 JSON")
    event = _event_from_document(graph_configuration, decoded)
    if parameter_seed_identity is not None and event.parameter_seed != parameter_seed_identity:
        raise CanonicalReferenceError("neuron reset event parameter_seed does not match the graph")
    if encode_neuron_reset_event(event) != payload:
        raise CanonicalReferenceError("neuron reset event bytes do not match the typed event")
    return event


__all__ = [
    "NeuronResetEvent",
    "NeuronResetEventSlice",
    "decode_neuron_reset_event",
    "encode_neuron_reset_event",
    "neuron_reset_event_sha256",
]
