"""Closed frame/control mutations; no runtime, compilation or device access."""

from io import BytesIO
from typing import BinaryIO, cast
from unittest.mock import Mock

import pytest
from kamerton_canonical.configuration.codec import canonical_bytes
from kamerton_python_shared.runner.session_wire import (
    MAXIMUM_FRAME_BYTES,
    SessionCommand,
    SessionError,
    SessionOpen,
    read_frame,
    write_frame,
)

from tests.runner.ordinary.session_test_support import REQUEST, SESSION_ID, opening_payload


class WhenOpenIsReceived:
    def should_retain_exact_request_bytes_and_controls(self) -> None:
        # Given: A canonical OPEN embedding the ordinary request bytes.
        payload = opening_payload()
        # When: The family parser admits the closed controls.
        opening = SessionOpen.parse(payload)
        # Then: The received request and nonce survive without reconstruction or route selection.
        assert opening == SessionOpen(REQUEST, SESSION_ID, 3)

    @pytest.mark.parametrize(
        "field, value",
        (
            pytest.param("sequence", True, id="boolean-sequence"),
            pytest.param("sequence", 1, id="nonzero-sequence"),
            pytest.param("session_work_limit", 0, id="zero-work"),
            pytest.param("session_work_limit", True, id="boolean-work"),
            pytest.param("session_work_limit", -1, id="negative-work"),
            pytest.param("session_id", "A" * 32, id="invalid-nonce"),
            pytest.param("request", [], id="nonobject-request"),
            pytest.param("extra", 1, id="extra-control"),
        ),
    )
    def should_refuse_invalid_controls(self, field: str, value: object) -> None:
        # Given: An adjacent malformed control in an otherwise valid OPEN.
        document = {
            "kind": "open",
            "request": {"verb": "forward"},
            "sequence": 0,
            "session_id": SESSION_ID,
            "session_work_limit": 3,
            field: value,
        }
        # When: The parser receives these actual bytes.
        # Then: No malformed OPEN reaches an engine preparer.
        with pytest.raises(SessionError):
            SessionOpen.parse(canonical_bytes(document))


class WhenFramesAreTransferred:
    def should_preserve_nested_canonical_values_when_response_types_are_narrowed(self) -> None:
        # Given: The nested scalar/array/object values ordinary source and completion frames use.
        stream = BytesIO()
        # When: The typed boundary encodes and reads back the canonical frame.
        write_frame(stream, {"source": {"members": (None, True, 3, 0.5, "x")}})
        stream.seek(0)
        # Then: The typed boundary leaves their actual canonical bytes unchanged.
        assert read_frame(stream) == b'{"source":{"members":[null,true,3,0.5,"x"]}}'

    @pytest.mark.parametrize(
        "value",
        (
            pytest.param(object(), id="unsupported-object"),
            pytest.param(b"bytes", id="bytes"),
            pytest.param({1: "value"}, id="non-string-key"),
            pytest.param(float("nan"), id="nan"),
            pytest.param(float("inf"), id="infinity"),
            pytest.param(1 << 53, id="out-of-domain-integer"),
        ),
    )
    def should_refuse_invalid_nested_values_without_writing_a_response(self, value: object) -> None:
        # Given: A nested value outside the same RFC 8785 admitted domain.
        stream = BytesIO()
        # When: The typed boundary and actual codec authenticate the response.
        with pytest.raises(SessionError) as failure:
            write_frame(stream, {"nested": {"value": value}})
        # Then: It retains transport classification and cannot emit a partial acknowledgement.
        assert failure.value.exit_code == 4
        assert stream.getvalue() == b""

    def should_roundtrip_one_canonical_frame(self) -> None:
        # Given: A protocol-only command and an empty byte stream.
        stream = BytesIO()
        command = {"kind": "empty", "sequence": 1}
        # When: The family writer frames and flushes the command.
        write_frame(stream, command)
        stream.seek(0)
        # Then: The reader consumes one exact frame with no trailing bytes.
        assert SessionCommand.parse(read_frame(stream)) == SessionCommand("empty", 1)
        assert stream.read() == b""

    def should_complete_short_reads_and_writes_without_losing_frame_bytes(self) -> None:
        # Given: Writers and readers that transfer only two bytes per system-facing call.
        storage = BytesIO()
        writer = Mock(spec=BytesIO)
        writer.write.side_effect = lambda payload: storage.write(payload[:2])
        reader = Mock(spec=BytesIO)
        reader.read.side_effect = lambda count: storage.read(min(count, 2))
        # When: The family transport transfers one complete canonical response.
        write_frame(cast(BinaryIO, writer), {"kind": "empty", "sequence": 1})
        storage.seek(0)
        received = read_frame(cast(BinaryIO, reader))
        # Then: Short transfers preserve one exact frame and still flush its writer.
        assert SessionCommand.parse(received) == SessionCommand("empty", 1)
        assert storage.read() == b""
        writer.flush.assert_called_once_with()

    def should_refuse_a_stalled_write_instead_of_claiming_a_complete_response(self) -> None:
        # Given: A control writer that stops making progress.
        writer = Mock(spec=BytesIO)
        writer.write.return_value = 0
        # When: The transport attempts to publish a framed acknowledgement.
        with pytest.raises(SessionError) as failure:
            write_frame(cast(BinaryIO, writer), {"kind": "empty", "sequence": 1})
        # Then: This is a failed I/O transfer, never an acknowledged command.
        assert failure.value.exit_code == 4
        writer.flush.assert_not_called()

    @pytest.mark.parametrize(
        "frame",
        (
            pytest.param(b"", id="missing-length"),
            pytest.param(b"\x00\x00", id="truncated-length"),
            pytest.param(bytes(4), id="zero-length"),
            pytest.param((MAXIMUM_FRAME_BYTES + 1).to_bytes(4, "big"), id="oversize"),
            pytest.param(b"\x00\x00\x00\x03{}", id="truncated-body"),
        ),
    )
    def should_refuse_incomplete_or_unbounded_frames(self, frame: bytes) -> None:
        # Given: A malformed or truncated framed transport.
        stream = BytesIO(frame)
        # When: The reader consumes only its bounded declared extent.
        with pytest.raises(SessionError) as failure:
            read_frame(stream)
        # Then: Transport failure preserves the ordinary I/O classification.
        assert failure.value.exit_code == 4

    @pytest.mark.parametrize(
        "payload",
        (
            pytest.param(b'{"sequence":1,"kind":"empty"}', id="noncanonical-order"),
            pytest.param(b'{"kind":"empty", "sequence":1}', id="whitespace"),
            pytest.param(b'{"kind":"empty","sequence":1,"sequence":1}', id="duplicate-key"),
            pytest.param(b'{"kind":"empty","sequence":true}', id="boolean-sequence"),
            pytest.param(b'{"kind":"run","sequence":1,"work_count":0}', id="zero-run"),
            pytest.param(b'{"kind":"empty","sequence":1,"work_count":1}', id="extra-count"),
        ),
    )
    def should_refuse_noncanonical_or_malformed_commands(self, payload: bytes) -> None:
        # Given: Bytes adjacent to a valid closed command.
        # When: The family parser authenticates lexical and structural controls.
        # Then: Neither a control replay nor a boolean can masquerade as work.
        with pytest.raises(SessionError):
            SessionCommand.parse(payload)
