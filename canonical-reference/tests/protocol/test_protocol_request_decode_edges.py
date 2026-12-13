"""Decode-boundary regressions for the shared protocol request parser."""

from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.runner.protocol import producer_records, update_records
from kamerton_canonical.runner.protocol.record_errors import RecordAdmissionError
from kamerton_canonical.runner.protocol.request_records import RequestParseError, parse_request
from tests.protocol.protocol_request_support import (
    _FORMAT_FAILURE_EXIT_CODE,
    _assert_wire_refusal,
    _cache_report_document,
    _mutate_wire,
    _producer_report_document,
    _request_document,
    _update_report_document,
)


def _request_with_configuration(configuration: object) -> bytes:
    document = _request_document()
    document["configuration"] = configuration
    return rfc8785.dumps(cast(Any, document))


def _request_with_raw_configuration(configuration: bytes) -> bytes:
    return _request_with_configuration({"note": "replace-me"}).replace(
        b'{"note":"replace-me"}', configuration
    )


@pytest.mark.parametrize(
    "configuration",
    (
        pytest.param(-(2**53) + 1, id="minimum-safe-integer"),
        pytest.param(2**53 - 1, id="maximum-safe-integer"),
    ),
)
def test_should_retain_exact_jcs_boundary_when_safe_integer_is_parsed(
    configuration: int,
) -> None:
    # Given: a closed request whose configuration is at one exact JCS integer boundary
    payload = _request_with_configuration(configuration)

    # When: the shared parser admits the finite RFC 8785 value
    request = parse_request(payload)

    # Then: the exact boundary is retained without normalization
    assert request.configuration_json == str(configuration).encode("ascii")


@pytest.mark.parametrize(
    "payload",
    (
        pytest.param(
            _request_with_raw_configuration(b"-9007199254740992"),
            id="below-minimum-safe-integer",
        ),
        pytest.param(
            _request_with_raw_configuration(b"9007199254740992"),
            id="above-maximum-safe-integer",
        ),
        pytest.param(
            _request_with_raw_configuration(b'{"n":' + (b"9" * 4301) + b"}"),
            id="cpython-integer-digit-limit",
        ),
        pytest.param(
            rfc8785.dumps(cast(Any, _request_document())).replace(
                b'"request_id":"request-1"',
                b'"request_id":"request-1","request\\u005fid":"other"',
            ),
            id="escaped-duplicate-field",
        ),
    ),
)
def test_should_return_typed_format_failure_when_json_decode_boundary_is_invalid(
    payload: bytes,
) -> None:
    # Given: a closed envelope whose JSON spelling crosses a decoder or JCS boundary

    # When: the shared parser decodes the exact request bytes
    # Then: every malformed boundary has the protocol I/O-or-format classification
    with pytest.raises(RequestParseError) as refusal:
        parse_request(payload)
    assert refusal.value.failure_class == "io_or_format_error"


class WhenPersistedProducerRecordsHaveClosedShapes:
    @pytest.mark.parametrize(
        "path,value,message",
        (
            pytest.param(
                ("snapshots",), {}, "producer snapshots must be an array", id="snapshot-array"
            ),
            pytest.param(
                ("snapshots", 0),
                {},
                "producer object fields are incomplete or unknown",
                id="snapshot-fields",
            ),
            pytest.param(
                ("snapshots", 0, "configuration_sha256"),
                "A" * 64,
                "producer snapshot digest is malformed",
                id="snapshot-digest",
            ),
            pytest.param(
                ("snapshots", 0, "input_artifact_identities"),
                None,
                "producer snapshot container type differs",
                id="input-array",
            ),
            pytest.param(
                ("snapshots", 0, "input_artifact_identities"),
                [None],
                "producer snapshot container type differs",
                id="input-object",
            ),
            pytest.param(
                ("snapshots", 0, "target_artifact_identity"),
                [],
                "producer snapshot container type differs",
                id="target-object",
            ),
            pytest.param(
                ("snapshots", 0, "optimizer_state_identity"),
                [],
                "producer snapshot container type differs",
                id="state-object",
            ),
            pytest.param(
                ("snapshots", 0, "prng_identity"),
                [],
                "producer snapshot container type differs",
                id="prng-object",
            ),
            pytest.param(
                ("snapshots", 0, "producer_identity"),
                None,
                "producer snapshot container type differs",
                id="producer-object",
            ),
            pytest.param(
                ("snapshots", 0, "payload_inventory_identity"),
                None,
                "producer snapshot container type differs",
                id="payload-object",
            ),
            pytest.param(
                ("snapshots", 0, "execution_identities"),
                None,
                "producer snapshot container type differs",
                id="execution-object",
            ),
            pytest.param(
                ("snapshots", 0, "snapshot_identity", "phase"),
                1,
                "producer snapshot identity fields must be strings",
                id="phase-type",
            ),
            pytest.param(
                ("snapshots", 0, "execution_identities", "requested_execution", "engine_id"),
                1,
                "producer snapshot execution fields must be strings",
                id="execution-field-type",
            ),
        ),
    )
    def should_refuse_snapshot_representation_before_live_authority(
        self, path: tuple[str | int, ...], value: object, message: str
    ) -> None:
        # Given: one structural mutation of an otherwise closed original cache receipt
        report = _cache_report_document()
        _mutate_wire(report["provenance"], path, value)
        # When: shared snapshot representation is checked
        # Then: it retains the exact format refusal, not a numerical or live-state verdict
        with pytest.raises(RecordAdmissionError) as refusal:
            producer_records.producer_snapshots(report)
        _assert_wire_refusal(refusal.value, 4, message)

    @pytest.mark.parametrize(
        "path,value,message",
        (
            pytest.param(
                ("train_steps",), {}, "producer inline steps must be an array", id="step-array"
            ),
            pytest.param(
                ("train_steps", 0), {}, "producer inline transition fields differ", id="step-fields"
            ),
            pytest.param(
                ("train_steps", 0, "step_ordinal"),
                0,
                "producer inline transition scalar types differ",
                id="ordinal-type",
            ),
            pytest.param(
                ("train_steps", 0, "loss"),
                "0.5",
                "producer inline transition scalar types differ",
                id="loss-type",
            ),
            pytest.param(
                ("train_steps", 0, "input_artifact_identity", "byte_count"),
                1,
                "producer artifact identity fields must be strings",
                id="content-type",
            ),
            pytest.param(
                ("update_evidence", "after"),
                {},
                "producer object fields are incomplete or unknown",
                id="state-fields",
            ),
            pytest.param(
                ("update_evidence", "after", "parameter_generation_id"),
                None,
                "producer generation/configuration identity must be lowercase SHA-256",
                id="generation-type",
            ),
            pytest.param(
                ("update_evidence", "after", "parameters", "sha256"),
                "bad",
                "producer generation/configuration identity must be lowercase SHA-256",
                id="content-digest",
            ),
            pytest.param(
                ("update_evidence", "after", "update_count"),
                "00",
                "producer update count must be canonical UINT64 decimal",
                id="noncanonical-count",
            ),
            pytest.param(
                ("update_evidence", "after", "update_count"),
                "18446744073709551616",
                "producer update count exceeds UINT64",
                id="u64-overflow",
            ),
            pytest.param(
                ("update_evidence", "after", "update_count"),
                "1" * 21,
                "producer update count must be canonical UINT64 decimal",
                id="long-count",
            ),
            pytest.param(
                ("update_evidence", "after", "update_count"),
                8,
                "producer update count must be canonical UINT64 decimal",
                id="count-type",
            ),
        ),
    )
    def should_refuse_closed_update_shape_defects(
        self, path: tuple[str | int, ...], value: object, message: str
    ) -> None:
        # Given: a contiguous train receipt with one malformed persisted field
        report = _update_report_document("train")
        _mutate_wire(report["provenance"], path, value)
        # When: shape admission executes before the semantic state joins
        # Then: the exact malformed field refuses as a format defect
        with pytest.raises(RecordAdmissionError) as refusal:
            update_records.validate_provenance_shape(report)
        _assert_wire_refusal(refusal.value, 4, message)

    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("version", id="version"),
            pytest.param("request", id="request"),
            pytest.param("digest", id="digest"),
            pytest.param("duplicate", id="duplicate"),
            pytest.param("path", id="path"),
            pytest.param("count", id="count"),
            pytest.param("artifact-digest", id="artifact-digest"),
        ),
    )
    def should_refuse_persisted_report_identity_defects(self, mutation: str) -> None:
        # Given: valid report grammar but one invalid retained producer identity
        document = _producer_report_document()
        message = "producer artifact identity is malformed"
        if mutation == "version":
            document["contract_id"] = "future:2"
            message = "unsupported persisted producer report version"
        elif mutation in ("request", "digest"):
            document["request_id" if mutation == "request" else "request_sha256"] = ""
            message = "producer request identity is malformed"
        elif mutation == "duplicate":
            document["inputs"].append(dict(document["inputs"][0]))
            message = "producer artifact roles are repeated"
        else:
            field = {"path": "path", "count": "byte_count", "artifact-digest": "sha256"}[mutation]
            document["inputs"][0][field] = "00" if mutation == "count" else ""
        # When: the immutable wire reader is followed by producer-specific identity admission
        # Then: a locally valid report cannot grant malformed historical authority
        with pytest.raises(RecordAdmissionError) as refusal:
            producer_records.producer_document(rfc8785.dumps(document))
        _assert_wire_refusal(refusal.value, 4, message)

    def should_translate_malformed_report_bytes_and_refuse_missing_cache_snapshot(self) -> None:
        # Given: malformed report bytes, then a valid forward report lacking a snapshot
        with pytest.raises(RecordAdmissionError) as malformed:
            producer_records.producer_document(b"not-json")
        assert malformed.value.exit_code == _FORMAT_FAILURE_EXIT_CODE
        # When: a cache producer is requested from the snapshot-free receipt
        # Then: exactly-one snapshot is enforced separately from general report grammar
        with pytest.raises(RecordAdmissionError) as missing:
            producer_records.cache_producer_document(rfc8785.dumps(_producer_report_document()))
        _assert_wire_refusal(
            missing.value, 4, "forward report requires exactly one native cache snapshot"
        )
