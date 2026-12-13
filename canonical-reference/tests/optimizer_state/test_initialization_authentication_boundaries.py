"""Malformed ordinary initialization inputs and lineage authentication boundaries."""

import hashlib
from dataclasses import replace
from typing import Any, cast

import pytest

from kamerton_canonical.configuration import (
    AuthenticatedInitializationInput,
    InitializationInputError,
    InitializationRecordError,
    decode_initialization_input,
    initialization_input_bytes,
    initialization_input_sha256,
)
from kamerton_canonical.runner.protocol.initialization_record import (
    InitializationRecord,
    decode_initialization_record,
    encode_initialization_record,
    initialization_record,
    initialization_record_sha256,
)
from tests.optimizer_state.test_initialization_records import (
    _configuration,
    _decode_record,
    _mutated_record_payload,
    _parameter_reference,
    _record,
)


@pytest.mark.parametrize("kind", ("input", "record"), ids=("input", "record"))
@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    (
        pytest.param("payload", bytearray(b"{}"), "must be exact bytes", id="payload-type"),
        pytest.param("expected_byte_count", -1, "nonnegative integer", id="negative-count"),
        pytest.param("expected_byte_count", True, "nonnegative integer", id="boolean-count"),
        pytest.param("expected_sha256", "A" * 64, "lowercase SHA-256", id="digest-syntax"),
        pytest.param("expected_sha256", "0" * 64, "SHA-256 mismatch", id="digest-mismatch"),
    ),
)
def test_should_refuse_outer_identity_when_initialization_metadata_is_invalid(
    kind: str, field: str, replacement: object, message: str
) -> None:
    # Given: a valid ordinary input or record with one invalid outer authority field
    payload = (
        initialization_input_bytes(0x0123)
        if kind == "input"
        else encode_initialization_record(_record(training=False))
    )
    arguments: dict[str, Any] = {
        "payload": payload,
        "expected_byte_count": len(payload),
        "expected_sha256": hashlib.sha256(payload).hexdigest(),
    }
    decoder = decode_initialization_input if kind == "input" else decode_initialization_record
    error = InitializationInputError if kind == "input" else InitializationRecordError
    decoder(**arguments)
    arguments[field] = replacement

    # When: public decoding authenticates that single changed field
    # Then: the exact authentication taxonomy refuses before malformed data can be admitted
    with pytest.raises(error, match=message):
        decoder(**arguments)


@pytest.mark.parametrize("kind", ("input", "record"), ids=("input", "record"))
@pytest.mark.parametrize("payload", (b"\xff", b"{"), ids=("invalid-utf8", "invalid-json"))
def test_should_refuse_decoding_when_authenticated_initialization_bytes_are_malformed(
    kind: str, payload: bytes
) -> None:
    # Given: malformed bytes with their honest complete outer identity
    decoder = decode_initialization_input if kind == "input" else decode_initialization_record
    error = InitializationInputError if kind == "input" else InitializationRecordError

    # When: the public decoder parses the byte-authenticated payload
    # Then: decoding errors retain the ordinary initialization error taxonomy
    with pytest.raises(error, match="strict UTF-8 JSON"):
        decoder(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )


@pytest.mark.parametrize("kind", ("input", "record"), ids=("input", "record"))
def test_should_refuse_identity_hashing_when_payload_is_not_exact_bytes(kind: str) -> None:
    # Given: a mutable byte container that must not receive an ordinary immutable byte identity
    payload = bytearray(b"{}")
    digest = initialization_input_sha256 if kind == "input" else initialization_record_sha256
    error = InitializationInputError if kind == "input" else InitializationRecordError

    # When: the public identity helper receives that foreign container
    # Then: it refuses without coercing or modifying the caller's value
    with pytest.raises(error, match="must be exact bytes"):
        digest(cast(bytes, payload))
    assert payload == bytearray(b"{}")


@pytest.mark.parametrize(
    ("path", "replacement", "message"),
    (
        pytest.param(("parameter_tensorpack", "path"), "", "nonempty NUL-free", id="empty-path"),
        pytest.param(
            ("parameter_tensorpack", "path"), "objects/\0bad", "nonempty NUL-free", id="nul-path"
        ),
        pytest.param(
            ("parameter_tensorpack", "byte_count"),
            str(1 << 64),
            "exceeds unsigned 64-bit",
            id="u64-overflow",
        ),
        pytest.param(("parameter_tensorpack", "name"), "Bad", "registered role", id="name"),
        pytest.param(
            ("parameter_tensorpack", "contract_id"), "foreign", "not registered", id="contract"
        ),
        pytest.param(
            ("parameter_tensorpack", "media_type"),
            "application bad",
            "media_type is not canonical",
            id="media-type",
        ),
        pytest.param(
            ("spec_versions", "initialization"), "foreign", "version differs", id="init-semantics"
        ),
        pytest.param(("parameter_tensorpack",), [], "one JSON object", id="reference-array"),
        pytest.param(("parameter_tensorpack",), {}, "incomplete or unknown", id="reference-fields"),
        pytest.param(("spec_versions",), [], "contain strings", id="semantics-array"),
        pytest.param(("spec_versions",), {}, "version differs", id="semantics-fields"),
    ),
)
def test_should_refuse_lineage_when_an_authenticated_nested_value_is_invalid(
    path: tuple[str, ...], replacement: object, message: str
) -> None:
    # Given: one current ordinary lineage record with exactly one malformed nested value
    payload = _mutated_record_payload(path, replacement)

    # When: its honestly authenticated bytes reach ordinary record admission
    # Then: the closed field or leaf contract reports its specific refusal
    with pytest.raises(InitializationRecordError, match=message):
        _decode_record(payload)


@pytest.mark.parametrize(
    "field", ("parameter_tensorpack", "consumed_versions"), ids=("artifact", "prng")
)
def test_should_refuse_record_construction_when_a_nested_reference_has_a_foreign_type(
    field: str,
) -> None:
    # Given: valid lineage and a foreign nested value supplied through its public constructor
    record = _record(training=False)
    payload = encode_initialization_record(record)

    # When: ordinary record construction snapshots the foreign nested reference
    # Then: exact-type admission refuses and leaves the valid source record unchanged
    with pytest.raises(InitializationRecordError, match="exact"):
        replace(record, **cast(dict[str, Any], {field: object()}))
    assert encode_initialization_record(record) == payload


def test_should_refuse_lineage_encoding_when_the_public_record_value_has_a_foreign_type() -> None:
    # Given: a foreign value at the public ordinary-record encoding boundary
    value = object()

    # When: encoding snapshots the supplied record
    # Then: a lookalike-free exact-type refusal prevents any emitted lineage bytes
    with pytest.raises(InitializationRecordError, match="record must use its exact type"):
        encode_initialization_record(cast(InitializationRecord, value))


def test_should_refuse_lineage_composition_when_initialization_input_has_a_foreign_type() -> None:
    # Given: admitted configuration and output references but no authenticated seed authority
    reference = _parameter_reference()

    # When: public composition joins the ordinary initialization inputs
    # Then: it refuses before producing a lineage record from the foreign seed value
    with pytest.raises(InitializationInputError, match="exact AuthenticatedInitializationInput"):
        initialization_record(
            configuration=_configuration(),
            initialization_input=cast(AuthenticatedInitializationInput, object()),
            parameter_tensorpack=reference,
            parameter_generation_id="c" * 64,
            initial_state_tensorpack_or_null=None,
        )


def test_should_refuse_lineage_encoding_when_an_artifact_path_contains_an_unpaired_surrogate() -> (
    None
):
    # Given: a relative path accepted by reference syntax but not representable as Unicode JSON
    record = _record(training=False)
    reference = replace(record.parameter_tensorpack, path="objects/\ud800.tensorpack")
    invalid = replace(record, parameter_tensorpack=reference)

    # When: the real RFC8785 encoder receives the ordinary record through its public boundary
    # Then: encoding failure is translated without modifying or replacing the original lineage
    with pytest.raises(InitializationRecordError, match="cannot be represented as RFC 8785 JSON"):
        encode_initialization_record(invalid)
    assert _decode_record(encode_initialization_record(record)) == record
