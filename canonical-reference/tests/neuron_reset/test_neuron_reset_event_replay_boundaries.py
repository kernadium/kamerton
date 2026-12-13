"""Closed public-record and semantic boundary controls for neuron reset replay."""

from typing import cast

import pytest

import kamerton_canonical.optimizer.neuron_reset.neuron_reset_event as event_module
from kamerton_canonical.configuration import ModelConfiguration
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset.neuron_reset import (
    NeuronResetRequest,
    NeuronResetResult,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import decode_neuron_reset_event
from tests.neuron_reset.test_neuron_reset_event_replay import (
    _context,
    _decode,
    _document,
    _encode,
    _slices,
    _verify,
)


@pytest.mark.parametrize(
    "expected_seed", (None, "0x0000000000000123"), ids=("graph-only", "authenticated-state")
)
def test_should_decode_the_events_own_seed_when_graph_or_state_authority_is_supplied(
    expected_seed: str | None,
) -> None:
    # Given: authentic canonical event bytes, with either graph-only or expected-state authority.
    graph, *_, result = _context()
    payload = result.event_payload
    # When: the same representation decoder reads the event.
    decoded = decode_neuron_reset_event(
        graph,
        payload,
        parameter_seed_identity=expected_seed,
        expected_byte_count=len(payload),
        expected_sha256=result.event_sha256,
    )
    # Then: the event-owned typed seed and every other field round-trip exactly.
    assert decoded == result.event


@pytest.mark.parametrize(
    "seed", (None, 123, "0x123", "0x000000000000012G"), ids=("null", "integer", "short", "non-hex")
)
@pytest.mark.parametrize(
    "expected_seed", (None, "0x0000000000000123"), ids=("graph-only", "authenticated-state")
)
def test_should_reject_event_before_external_seed_join_when_its_seed_is_malformed(
    seed: object,
    expected_seed: str | None,
) -> None:
    # Given: one malformed seed value inside otherwise well-formed canonical event bytes.
    graph, *_, result = _context()
    document = _document(result.event_payload)
    document["parameter_seed"] = seed
    payload = _encode(document)
    # When: either graph-only or initialization-bearing decoding sees malformed event syntax.
    # Then: typed representation validation still rejects the event's own malformed seed.
    with pytest.raises(
        CanonicalReferenceError,
        match=r"^parameter_seed must be 0x plus 16 lowercase hexadecimal digits$",
    ):
        decode_neuron_reset_event(
            graph,
            payload,
            parameter_seed_identity=expected_seed,
            expected_byte_count=len(payload),
            expected_sha256=event_module.neuron_reset_event_sha256(payload),
        )


def test_should_refuse_a_valid_event_seed_when_authenticated_expected_seed_differs() -> None:
    # Given: a valid event and an independently authenticated but different expected seed.
    graph, *_, result = _context()
    # When: a state consumer makes its mandatory seed join.
    # Then: it cannot adopt the event's seed as its own expected authority.
    with pytest.raises(
        CanonicalReferenceError,
        match=r"^neuron reset event parameter_seed does not match the graph$",
    ):
        decode_neuron_reset_event(
            graph,
            result.event_payload,
            parameter_seed_identity="0x0000000000000124",
            expected_byte_count=len(result.event_payload),
            expected_sha256=result.event_sha256,
        )


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("generation", id="generation"),
        pytest.param("seed", id="seed"),
        pytest.param("variant", id="variant"),
        pytest.param("slices", id="slices"),
    ),
)
def test_should_refuse_event_when_authenticated_semantic_field_drifted(mutation: str) -> None:
    # Given: one valid event with a single authenticated semantic field changed
    graph, *_, result = _context()
    document = _document(result.event_payload)
    if mutation == "generation":
        _slices(document)[0]["neuron_reset_generation"] = 0
    elif mutation == "seed":
        document["parameter_seed"] = "0x0000000000000124"
    elif mutation == "variant":
        document["optimizer_variant"] = "sgd"
    else:
        document["selected_slices"] = []

    # When: the strict decoder materializes the changed document
    # Then: generation, graph seed, optimizer variant, and nonempty selection remain closed
    with pytest.raises(CanonicalReferenceError):
        _decode(graph, _encode(document))


def test_should_refuse_event_when_public_input_is_foreign_or_outside_jcs() -> None:
    # Given: one valid payload plus foreign typed, nonobject, and oversized JSON inputs
    graph, *_, result = _context()
    payload = result.event_payload

    # When: each value crosses the public authenticated event boundary
    # Then: exact graph/bytes, object closure, and the RFC 8785 integer domain are enforced
    with pytest.raises(CanonicalReferenceError, match="exact ModelConfiguration"):
        decode_neuron_reset_event(
            cast(ModelConfiguration, object()),
            payload,
            parameter_seed_identity="0x0000000000000123",
            expected_byte_count=len(payload),
            expected_sha256=result.event_sha256,
        )
    with pytest.raises(CanonicalReferenceError, match="exact bytes"):
        decode_neuron_reset_event(
            graph,
            cast(bytes, bytearray(payload)),
            parameter_seed_identity="0x0000000000000123",
            expected_byte_count=len(payload),
            expected_sha256=result.event_sha256,
        )
    with pytest.raises(CanonicalReferenceError, match="JSON object"):
        _decode(graph, b"[]")
    with pytest.raises(CanonicalReferenceError, match="RFC 8785"):
        _decode(graph, b'{"value":9007199254740992}')


def test_should_refuse_replay_when_exact_records_or_typed_reencoding_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one valid replay pair and an independently drifted typed event encoder
    graph, optimizer, parameters, state, request, result = _context()

    # When: foreign replay records or the drifted encoder cross their exact boundaries
    # Then: neither duck typing nor a typed-to-wire mismatch can be admitted
    with pytest.raises(CanonicalReferenceError, match="exact NeuronResetRequest"):
        _verify(
            graph=graph,
            optimizer=optimizer,
            current=(parameters, state),
            request=cast(NeuronResetRequest, object()),
            expected_result=result,
        )
    with pytest.raises(CanonicalReferenceError, match="exact NeuronResetResult"):
        _verify(
            graph=graph,
            optimizer=optimizer,
            current=(parameters, state),
            request=request,
            expected_result=cast(NeuronResetResult, object()),
        )
    monkeypatch.setattr(event_module, "encode_neuron_reset_event", lambda _: b"drift")
    with pytest.raises(CanonicalReferenceError, match="typed event"):
        _decode(graph, result.event_payload)
