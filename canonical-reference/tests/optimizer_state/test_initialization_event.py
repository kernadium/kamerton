"""Known answer and strict refusals for the initialization-lineage artifact."""

import json
from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol import initialization_event as initialization_event_module
from kamerton_canonical.runner.protocol.initialization_event import (
    InitializationEvent,
    decode_initialization_event,
    encode_initialization_event,
    initialization_event_sha256,
)

_SHA_A = "a" * 64
_SHA_B = "b" * 64
_SHA_C = "c" * 64
_SHA_D = "d" * 64
_SHA_E = "e" * 64
_EXPECTED_BYTE_COUNT = 599
_EXPECTED_SHA256 = "335e713953827f8f827646ab2597206db7cdfd03af17ad521a81f6156f376cd1"


def _event() -> InitializationEvent:
    return InitializationEvent(
        configuration_sha256=_SHA_A,
        parameter_seed=0x0123456789ABCDEF,
        initial_weights_sha256=_SHA_B,
        initial_optimizer_state_tensorpack_sha256=_SHA_C,
        parameter_generation_id=_SHA_D,
        generation_identity_sha256=_SHA_E,
    )


def _payload() -> bytes:
    return encode_initialization_event(_event())


def _decode(payload: bytes) -> InitializationEvent:
    return decode_initialization_event(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=initialization_event_sha256(payload),
    )


def _document() -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(_payload()))


class WhenAnInitializationEventIsPersisted:
    def should_bind_the_complete_lineage_when_bytes_are_canonical(self) -> None:
        # Given: every identity that roots initialization and later neuron reset
        event = _event()

        # When: the event crosses the existing golden-family boundary
        payload = encode_initialization_event(event)

        # Then: its exact bytes and typed round-trip bind the complete lineage
        assert len(payload) == _EXPECTED_BYTE_COUNT
        assert initialization_event_sha256(payload) == _EXPECTED_SHA256
        assert b'"artifact_kind":"initialization_event_v1"' in payload
        assert b'"contract_id":"kamerton:golden:1.0"' in payload
        assert b'"initial_optimizer_state_tensorpack_sha256"' in payload
        assert b'"initial_optimizer_state_sha256"' not in payload
        assert _decode(payload) == event
        assert encode_initialization_event(_decode(payload)) == payload

    @pytest.mark.parametrize(
        ("invalid_event", "message"),
        (
            pytest.param(
                lambda: replace(_event(), configuration_sha256="A" * 64),
                "SHA-256",
                id="configuration",
            ),
            pytest.param(
                lambda: replace(_event(), parameter_seed=True),
                "parameter_seed",
                id="seed-boolean",
            ),
            pytest.param(
                lambda: replace(_event(), initial_weights_sha256="0" * 63),
                "SHA-256",
                id="weights",
            ),
            pytest.param(
                lambda: replace(_event(), initial_optimizer_state_tensorpack_sha256="g" * 64),
                "SHA-256",
                id="optimizer",
            ),
            pytest.param(
                lambda: replace(_event(), parameter_generation_id=""),
                "SHA-256",
                id="generation",
            ),
            pytest.param(
                lambda: replace(_event(), generation_identity_sha256="f" * 65),
                "SHA-256",
                id="generator",
            ),
        ),
    )
    def should_refuse_an_invalid_lineage_field_when_record_is_constructed(
        self, invalid_event: Callable[[], InitializationEvent], message: str
    ) -> None:
        # Given: one required lineage field violates its exact domain

        # When: a caller constructs the immutable record
        # Then: invalid lineage cannot reach persisted bytes
        with pytest.raises(CanonicalReferenceError, match=message):
            invalid_event()


class WhenInitializationEventBytesAreAuthenticated:
    @pytest.mark.parametrize(
        ("field", "replacement", "message"),
        (
            pytest.param(
                "contract_id", "kamerton:golden:1.1", "unsupported", id="adjacent-version"
            ),
            pytest.param("artifact_kind", "initialization_event_v2", "artifact_kind", id="kind"),
            pytest.param("parameter_seed", "0X0123456789abcdef", "parameter_seed", id="seed"),
            pytest.param("parameter_generation_id", "D" * 64, "SHA-256", id="digest"),
        ),
    )
    def should_refuse_an_invalid_closed_value_when_payload_is_canonical(
        self, field: str, replacement: object, message: str
    ) -> None:
        # Given: externally authenticated canonical bytes carry one invalid closed value
        document = _document()
        document[field] = replacement
        payload = rfc8785.dumps(document)

        # When: current-version typed admission is attempted
        # Then: adjacent versions and normalized lookalikes fail closed
        with pytest.raises(CanonicalReferenceError, match=message):
            _decode(payload)

    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("unknown", id="unknown"),
            pytest.param("missing", id="missing"),
        ),
    )
    def should_refuse_open_or_incomplete_fields_when_record_is_closed(self, mutation: str) -> None:
        # Given: an authenticated document adds or omits one field
        document = _document()
        if mutation == "unknown":
            document["unknown"] = "value"
        else:
            del document["initial_weights_sha256"]
        payload = rfc8785.dumps(document)

        # When: the complete current field denominator is checked
        # Then: neither extensions nor defaults are silently admitted
        with pytest.raises(CanonicalReferenceError, match="incomplete or unknown"):
            _decode(payload)

    @pytest.mark.parametrize(
        "payload",
        (
            pytest.param(
                b'{"artifact_kind":"initialization_event_v1",'
                b'"artifact_kind":"initialization_event_v1"}',
                id="duplicate",
            ),
            pytest.param(
                b'{"artifact_kind":"initialization_event_v1","parameter_seed":NaN}',
                id="nonfinite",
            ),
            pytest.param(b"\xef\xbb\xbf{}", id="bom"),
            pytest.param(b"\xff", id="invalid-utf8"),
            pytest.param(_payload() + b"\n", id="noncanonical-newline"),
            pytest.param(
                _payload().replace(b'{"artifact_kind"', b'{ "artifact_kind"'),
                id="noncanonical-spacing",
            ),
        ),
    )
    def should_refuse_noncanonical_json_when_malformed_bytes_are_authenticated(
        self, payload: bytes
    ) -> None:
        # Given: the external identity truthfully names malformed or noncanonical bytes

        # When: parsing continues after authentication
        # Then: duplicate, nonfinite, encoding, BOM, and canonical-byte rules all fire
        with pytest.raises(CanonicalReferenceError):
            _decode(payload)

    def should_refuse_outer_identity_mismatch_when_authentication_precedes_parsing(self) -> None:
        # Given: valid canonical bytes and malformed or mismatching outer metadata
        payload = _payload()

        # When: the authenticated decoder checks external identity
        # Then: type, byte count, digest form, and digest value fail before JSON is trusted
        with pytest.raises(CanonicalReferenceError, match="expected_byte_count"):
            decode_initialization_event(
                payload,
                expected_byte_count=True,
                expected_sha256=initialization_event_sha256(payload),
            )
        with pytest.raises(CanonicalReferenceError, match="byte count mismatch"):
            decode_initialization_event(
                payload,
                expected_byte_count=len(payload) + 1,
                expected_sha256=initialization_event_sha256(payload),
            )
        with pytest.raises(CanonicalReferenceError, match="expected_sha256"):
            decode_initialization_event(
                payload,
                expected_byte_count=len(payload),
                expected_sha256="A" * 64,
            )
        with pytest.raises(CanonicalReferenceError, match="SHA-256 mismatch"):
            decode_initialization_event(
                payload,
                expected_byte_count=len(payload),
                expected_sha256="0" * 64,
            )


def test_should_refuse_foreign_values_when_writer_or_digest_helper_receives_them() -> None:
    # Given: two foreign lookalikes at exact-type API boundaries

    # When: writing or hashing is requested
    # Then: neither value is implicitly converted
    with pytest.raises(CanonicalReferenceError, match="exact type"):
        encode_initialization_event(cast(InitializationEvent, object()))
    with pytest.raises(CanonicalReferenceError, match="exact bytes"):
        initialization_event_sha256(cast(bytes, bytearray()))


class WhenInitializationEventBoundaryBehaviorDrifts:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("canonicalization", id="canonicalization"),
            pytest.param("root", id="non-object-root"),
            pytest.param("payload", id="payload-type"),
            pytest.param("typed-reencode", id="typed-reencode"),
        ),
    )
    def should_refuse_without_emitting_or_admitting_an_event(
        self, mutation: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one drift at the canonical encoding or authenticated decode boundary
        payload = _payload()

        # When: the boundary attempts to encode or decode the event
        # Then: it refuses rather than normalizing the changed representation
        with pytest.raises(CanonicalReferenceError):
            if mutation == "canonicalization":

                def fail_canonicalization(_document: object) -> bytes:
                    raise rfc8785.CanonicalizationError("injected")

                monkeypatch.setattr(rfc8785, "dumps", fail_canonicalization)
                encode_initialization_event(_event())
            elif mutation == "root":
                _decode(b"[]")
            elif mutation == "payload":
                decode_initialization_event(
                    cast(bytes, bytearray(payload)),
                    expected_byte_count=len(payload),
                    expected_sha256=initialization_event_sha256(payload),
                )
            else:
                monkeypatch.setattr(
                    initialization_event_module,
                    "encode_initialization_event",
                    lambda _event_value: b"drift",
                )
                _decode(payload)
