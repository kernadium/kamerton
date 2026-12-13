"""Focused wire, validation, and pure-transition tests for the generation ledger leaf."""

from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.configuration import ModelConfiguration, plan_parameter_shapes
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
    advance_neuron_reset_generation_ledger,
    create_neuron_reset_generation_ledger_root,
    decode_neuron_reset_generation_ledger,
    encode_neuron_reset_generation_ledger,
    neuron_reset_generation_ledger_sha256,
    validate_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.ports import OptimizerParameterPlan

_INITIALIZATION_IDENTITY = "01" * 32
_REPEATED_GENERATION = 2
_MAXIMUM_NEURON_RESET_GENERATION = 30_023_997
_ROOT_WIRE = (
    b'{"initialization_event_identity_sha256":"'
    + _INITIALIZATION_IDENTITY.encode("ascii")
    + b'","neuron_reset_generation_entries":[],"schema":"kamerton.'
    b'neuron-reset-generation-ledger/v1"}'
)


def graph_configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=3,
        block_count=2,
        output_width=2,
        rms_epsilon=1.0e-6,
        output_bias=False,
    )


def _parameter_plan() -> OptimizerParameterPlan:
    return plan_parameter_shapes(graph_configuration())


class WhenAnAuthenticatedLedgerRootIsCreated:
    def should_encode_the_exact_empty_v1_bytes_without_a_newline(self) -> None:
        # Given: one valid initialization-event identity
        root = create_neuron_reset_generation_ledger_root(_INITIALIZATION_IDENTITY)

        # When: its sparse root is encoded
        payload = encode_neuron_reset_generation_ledger(_parameter_plan(), root)

        # Then: the complete first wire bytes match the frozen compact representation
        assert payload == _ROOT_WIRE
        assert not payload.endswith(b"\n")
        assert neuron_reset_generation_ledger_sha256(payload) == (
            "3f85cbdb387dbc3f847d1384e2332f9573a90ceda70a29d51b17581a8c47a576"
        )

    def should_round_trip_to_the_same_immutable_value_and_bytes(self) -> None:
        # Given: the exact encoded empty root

        # When: strict decoding and re-encoding are applied
        decoded = decode_neuron_reset_generation_ledger(_parameter_plan(), _ROOT_WIRE)
        repeated = encode_neuron_reset_generation_ledger(_parameter_plan(), decoded)

        # Then: neither the value nor its exact bytes drift
        assert decoded == create_neuron_reset_generation_ledger_root(_INITIALIZATION_IDENTITY)
        assert repeated == _ROOT_WIRE

    @pytest.mark.parametrize(
        "identity",
        (
            pytest.param("01" * 31, id="short"),
            pytest.param("01" * 33, id="long"),
            pytest.param("GG" * 32, id="non-hexadecimal"),
            pytest.param("AB" * 32, id="uppercase"),
        ),
    )
    def should_refuse_an_invalid_initialization_identity(self, identity: str) -> None:
        # Given: an identity outside the exact lowercase SHA-256 grammar
        # When: an authenticated root is requested
        # Then: no ledger value is created
        with pytest.raises(CanonicalReferenceError, match="64-character lowercase SHA-256"):
            create_neuron_reset_generation_ledger_root(identity)


class WhenLedgerWireBytesAreNotTheCanonicalClosedForm:
    @pytest.mark.parametrize(
        ("payload", "message"),
        (
            pytest.param(_ROOT_WIRE + b"\n", "not canonical", id="trailing-newline"),
            pytest.param(_ROOT_WIRE.replace(b"/v1", b"/v2"), "schema is unsupported", id="version"),
            pytest.param(
                _ROOT_WIRE.replace(b',"schema"', b',"unknown":0,"schema"'),
                "fields are incomplete or unknown",
                id="unknown-field",
            ),
            pytest.param(
                b'{"schema":"first","schema":"second"}',
                "strict UTF-8 JSON",
                id="duplicate-field",
            ),
            pytest.param(b"[]", "must be one JSON object", id="array-root"),
            pytest.param(b"\xff", "strict UTF-8 JSON", id="invalid-utf8"),
        ),
    )
    def should_refuse_the_complete_payload(self, payload: bytes, message: str) -> None:
        # Given: one adjacent malformed or noncanonical wire representation
        # When: the closed decoder reads it
        # Then: it refuses rather than normalizing or defaulting the bytes
        with pytest.raises(CanonicalReferenceError, match=message):
            decode_neuron_reset_generation_ledger(_parameter_plan(), payload)

    @pytest.mark.parametrize(
        ("entry_fragment", "message"),
        (
            pytest.param(
                b'{"block_number":0,"intermediate_index":"1","neuron_reset_generation":1}',
                "block_number must be a canonical unsigned-decimal string",
                id="numeric-block",
            ),
            pytest.param(
                b'{"block_number":"00","intermediate_index":"1","neuron_reset_generation":1}',
                "block_number must be a canonical unsigned-decimal string",
                id="leading-zero",
            ),
            pytest.param(
                b'{"block_number":"0","intermediate_index":"1","neuron_reset_generation":true}',
                "neuron_reset_generation must be a non-boolean integer",
                id="boolean-generation",
            ),
            pytest.param(
                b'{"block_number":"0","intermediate_index":"1","neuron_reset_generation":0}',
                "neuron_reset_generation must be a non-boolean integer",
                id="explicit-zero",
            ),
        ),
    )
    def should_refuse_a_noncanonical_or_zero_entry(
        self, entry_fragment: bytes, message: str
    ) -> None:
        # Given: one invalid sparse entry inserted into an otherwise exact root
        payload = _ROOT_WIRE.replace(b"[]", b"[" + entry_fragment + b"]")

        # When: the complete ledger is decoded
        # Then: absent alone can mean prior zero; an invalid explicit entry refuses
        with pytest.raises(CanonicalReferenceError, match=message):
            decode_neuron_reset_generation_ledger(_parameter_plan(), payload)


class WhenLedgerCoordinatesAreValidatedAgainstTheGraph:
    @pytest.mark.parametrize(
        ("entry", "message"),
        (
            pytest.param(
                NeuronResetGenerationEntry(
                    block_number=2, intermediate_index=0, neuron_reset_generation=1
                ),
                "block_number is outside",
                id="block-bound",
            ),
            pytest.param(
                NeuronResetGenerationEntry(
                    block_number=0, intermediate_index=3, neuron_reset_generation=1
                ),
                "intermediate_index is outside",
                id="intermediate-bound",
            ),
        ),
    )
    def should_refuse_an_entry_outside_the_authenticated_graph(
        self, entry: NeuronResetGenerationEntry, message: str
    ) -> None:
        # Given: a structurally valid ledger whose coordinate exceeds its graph
        ledger = NeuronResetGenerationLedger(
            initialization_event_identity_sha256=_INITIALIZATION_IDENTITY,
            neuron_reset_generation_entries=(entry,),
        )

        # When: graph-bound validation executes
        # Then: the foreign coordinate refuses before use
        with pytest.raises(CanonicalReferenceError, match=message):
            validate_neuron_reset_generation_ledger(_parameter_plan(), ledger)

    def should_refuse_unsorted_or_duplicate_sparse_entries(self) -> None:
        # Given: two entries in descending coordinate order
        descending = (
            NeuronResetGenerationEntry(
                block_number=1, intermediate_index=0, neuron_reset_generation=1
            ),
            NeuronResetGenerationEntry(
                block_number=0, intermediate_index=2, neuron_reset_generation=1
            ),
        )

        # When: an immutable ledger value is constructed
        # Then: the value refuses rather than silently sorting its authority bytes
        with pytest.raises(CanonicalReferenceError, match="numerically sorted and unique"):
            NeuronResetGenerationLedger(
                initialization_event_identity_sha256=_INITIALIZATION_IDENTITY,
                neuron_reset_generation_entries=descending,
            )


class WhenSelectedSliceGenerationsAdvance:
    def should_derive_first_repeat_and_multiple_coordinate_generations_purely(self) -> None:
        # Given: an authenticated empty root
        root = create_neuron_reset_generation_ledger_root(_INITIALIZATION_IDENTITY)

        # When: one slice advances twice and then advances beside one new slice
        first = advance_neuron_reset_generation_ledger(_parameter_plan(), root, ((0, 1),))
        repeated = advance_neuron_reset_generation_ledger(_parameter_plan(), first, ((0, 1),))
        multiple = advance_neuron_reset_generation_ledger(
            _parameter_plan(), repeated, ((0, 1), (1, 2))
        )

        # Then: absent means zero only in the authenticated ledger and inputs stay unchanged
        assert root.neuron_reset_generation_entries == ()
        assert first.neuron_reset_generation_entries == (
            NeuronResetGenerationEntry(
                block_number=0, intermediate_index=1, neuron_reset_generation=1
            ),
        )
        assert (
            repeated.neuron_reset_generation_entries[0].neuron_reset_generation
            == _REPEATED_GENERATION
        )
        assert multiple.neuron_reset_generation_entries == (
            NeuronResetGenerationEntry(
                block_number=0, intermediate_index=1, neuron_reset_generation=3
            ),
            NeuronResetGenerationEntry(
                block_number=1, intermediate_index=2, neuron_reset_generation=1
            ),
        )
        assert (
            repeated.neuron_reset_generation_entries[0].neuron_reset_generation
            == _REPEATED_GENERATION
        )

    def should_round_trip_a_multi_coordinate_candidate_byte_exactly(self) -> None:
        # Given: a root advanced at coordinates whose lexical and numeric orders could differ
        root = create_neuron_reset_generation_ledger_root(_INITIALIZATION_IDENTITY)
        candidate = advance_neuron_reset_generation_ledger(
            _parameter_plan(), root, ((0, 2), (1, 0))
        )

        # When: its canonical bytes are decoded and encoded again
        payload = encode_neuron_reset_generation_ledger(_parameter_plan(), candidate)
        decoded = decode_neuron_reset_generation_ledger(_parameter_plan(), payload)

        # Then: the immutable value and all bytes are reproduced exactly
        assert decoded == candidate
        assert encode_neuron_reset_generation_ledger(_parameter_plan(), decoded) == payload

    @pytest.mark.parametrize(
        ("selected", "message"),
        (
            pytest.param((), "nonempty exact tuple", id="empty"),
            pytest.param(((1, 0), (0, 1)), "sorted and distinct", id="unsorted"),
            pytest.param(((0, 1), (0, 1)), "sorted and distinct", id="duplicate"),
            pytest.param(((2, 0),), "block_number is outside", id="block-bound"),
            pytest.param(((0, 3),), "intermediate_index is outside", id="intermediate-bound"),
            pytest.param(((True, 0),), "nonnegative non-boolean", id="boolean-coordinate"),
        ),
    )
    def should_refuse_an_invalid_complete_selection(
        self, selected: tuple[tuple[int, int], ...], message: str
    ) -> None:
        # Given: one invalid complete selection and an unchanged root
        root = create_neuron_reset_generation_ledger_root(_INITIALIZATION_IDENTITY)

        # When: the pure advance validates the whole selection
        # Then: it refuses without changing or populating the input ledger
        with pytest.raises(CanonicalReferenceError, match=message):
            advance_neuron_reset_generation_ledger(_parameter_plan(), root, selected)
        assert root.neuron_reset_generation_entries == ()

    def should_refuse_the_complete_advance_at_the_generation_ceiling(self) -> None:
        # Given: one slice at the last complete PRNG-001 generation
        ceiling = NeuronResetGenerationLedger(
            initialization_event_identity_sha256=_INITIALIZATION_IDENTITY,
            neuron_reset_generation_entries=(
                NeuronResetGenerationEntry(
                    block_number=0,
                    intermediate_index=1,
                    neuron_reset_generation=_MAXIMUM_NEURON_RESET_GENERATION,
                ),
            ),
        )

        # When: another generation is requested
        # Then: the whole pure action refuses and the prior remains at the ceiling
        with pytest.raises(CanonicalReferenceError, match="cannot exceed"):
            advance_neuron_reset_generation_ledger(_parameter_plan(), ceiling, ((0, 1), (1, 2)))
        assert (
            ceiling.neuron_reset_generation_entries[0].neuron_reset_generation
            == _MAXIMUM_NEURON_RESET_GENERATION
        )


def test_should_refuse_a_non_tuple_selection_when_the_runtime_type_is_foreign() -> None:
    # Given: a list cast across the internal typed boundary as a negative control
    root = create_neuron_reset_generation_ledger_root(_INITIALIZATION_IDENTITY)
    foreign_selection = cast(tuple[tuple[int, int], ...], [(0, 1)])

    # When: the pure advance receives it
    # Then: nominal exact-type validation refuses before deriving a generation
    with pytest.raises(CanonicalReferenceError, match="nonempty exact tuple"):
        advance_neuron_reset_generation_ledger(_parameter_plan(), root, foreign_selection)


class WhenALedgerBoundaryValueHasTheWrongRuntimeShape:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("entry-list", id="entry-list"),
            pytest.param("foreign-entry", id="foreign-entry"),
            pytest.param("configuration", id="configuration"),
            pytest.param("ledger", id="ledger"),
        ),
    )
    def should_refuse_without_normalizing_the_runtime_value(self, mutation: str) -> None:
        # Given: one value outside an exact ledger runtime boundary
        parameter_plan = _parameter_plan()
        root = create_neuron_reset_generation_ledger_root(_INITIALIZATION_IDENTITY)

        # When: the corresponding ledger runtime boundary validates it
        # Then: it refuses instead of coercing the foreign representation
        with pytest.raises(CanonicalReferenceError):
            if mutation == "entry-list":
                NeuronResetGenerationLedger(
                    initialization_event_identity_sha256=_INITIALIZATION_IDENTITY,
                    neuron_reset_generation_entries=cast(
                        tuple[NeuronResetGenerationEntry, ...], []
                    ),
                )
            elif mutation == "foreign-entry":
                NeuronResetGenerationLedger(
                    initialization_event_identity_sha256=_INITIALIZATION_IDENTITY,
                    neuron_reset_generation_entries=(cast(NeuronResetGenerationEntry, object()),),
                )
            elif mutation == "configuration":
                validate_neuron_reset_generation_ledger(cast(Any, object()), root)
            elif mutation == "ledger":
                validate_neuron_reset_generation_ledger(
                    parameter_plan, cast(NeuronResetGenerationLedger, object())
                )

    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("canonicalization", id="canonicalization"),
            pytest.param("float", id="float-number"),
            pytest.param("entry-scalar", id="entry-scalar"),
            pytest.param("entry-fields", id="entry-fields"),
            pytest.param("payload", id="payload-type"),
            pytest.param("entries-object", id="entries-object"),
            pytest.param("digest-payload", id="digest-payload-type"),
            pytest.param("coordinate-arity", id="coordinate-arity"),
        ),
    )
    def should_refuse_without_normalizing_the_wire_value(
        self, mutation: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one value outside an exact ledger wire boundary
        parameter_plan = _parameter_plan()
        root = create_neuron_reset_generation_ledger_root(_INITIALIZATION_IDENTITY)

        # When: the corresponding ledger wire boundary decodes or serializes it
        # Then: it refuses instead of coercing the foreign representation
        with pytest.raises(CanonicalReferenceError):
            if mutation == "canonicalization":

                def fail_canonicalization(_document: object) -> bytes:
                    raise rfc8785.CanonicalizationError("injected")

                monkeypatch.setattr(rfc8785, "dumps", fail_canonicalization)
                encode_neuron_reset_generation_ledger(parameter_plan, root)
            elif mutation == "float":
                decode_neuron_reset_generation_ledger(
                    parameter_plan, _ROOT_WIRE.replace(b"[]", b"[1.5]")
                )
            elif mutation == "entry-scalar":
                decode_neuron_reset_generation_ledger(
                    parameter_plan, _ROOT_WIRE.replace(b"[]", b"[1]")
                )
            elif mutation == "entry-fields":
                decode_neuron_reset_generation_ledger(
                    parameter_plan, _ROOT_WIRE.replace(b"[]", b"[{}]")
                )
            elif mutation == "payload":
                decode_neuron_reset_generation_ledger(parameter_plan, cast(bytes, "payload"))
            elif mutation == "entries-object":
                decode_neuron_reset_generation_ledger(
                    parameter_plan, _ROOT_WIRE.replace(b"[]", b"{}")
                )
            elif mutation == "digest-payload":
                neuron_reset_generation_ledger_sha256(cast(bytes, "payload"))
            else:
                coordinate = cast(tuple[tuple[int, int], ...], ((0,),))
                advance_neuron_reset_generation_ledger(parameter_plan, root, coordinate)
