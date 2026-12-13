"""Pure framed-session integrity controls, not native engine/runtime qualification."""

from copy import deepcopy

import pytest
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    sha256_bytes,
)
from kamerton_benchmark.ordinary.ordinary_session import (
    FrameReader,
    SessionState,
    decode_body,
    encode_frame,
    fresh_session_id,
    open_body,
    received_open_request,
)

_NONCE = "17" * 16
_RAW = canonical_json_bytes({"verb": "train", "synthetic": "é/raw-byte identity"})
_BINDING: JsonObject = {"source_tree": "12" * 20, "source_commit": None}


def _state() -> SessionState:
    state = SessionState.for_request(_RAW, _NONCE, _BINDING, 10)
    state.accept_ready(
        {
            "kind": "ready",
            "sequence": 0,
            "session_id": _NONCE,
            "initial_request_sha256": sha256_bytes(_RAW),
            "source_binding": _BINDING,
            "session_work_limit": 10,
        }
    )
    return state


def test_should_preserve_the_exact_received_open_request_slice_and_fresh_nonce_when_checked() -> (
    None
):
    # Given: a synthetic Unicode request whose encoded bytes differ from ASCII escapes.
    first, second = fresh_session_id(), fresh_session_id()
    body = open_body(_RAW, first, 10)
    # When: shared engine-side framing extracts the original received request slice.
    frame, raw = received_open_request(body)
    # Then: identity binds exact received bytes, not an equivalent reserialization.
    assert raw == _RAW and frame["session_id"] == first and first != second
    assert len(first) == len(_NONCE)
    assert sha256_bytes(raw) == sha256_bytes(_RAW)


def test_should_parse_partial_length_and_body_without_skipping_or_merging_frames_when_checked() -> (
    None
):
    # Given: two real framed bodies arriving one byte at a time.
    bodies = [b'{"kind":"empty","sequence":1}', b'{"kind":"finish","sequence":2}']
    reader = FrameReader()
    observed = []
    # When: the same decoder receives fragmented prefix/body boundaries.
    for value in b"".join(encode_frame(body) for body in bodies):
        observed.extend(reader.feed(bytes([value])))
    # Then: byte framing preserves both exact bodies in order.
    assert observed == bodies
    reader.require_boundary()


@pytest.mark.parametrize(
    "length",
    (0, MAXIMUM_JSON_BYTES + 1, (1 << 32) - 1),
    ids=["case-0-0", "case-1-maximum-json-bytes-1", "case-2-1-32-1"],
)
def test_should_reject_oversized_or_unframed_lengths_before_body_allocation_when_checked(
    length: int,
) -> None:
    # Given: neither a zero body nor library text may be skipped as framing.
    # When: the declared input is submitted to the subject.
    # Then: the assertions below check the documented outcome.
    with pytest.raises(BenchmarkError):
        FrameReader().feed(length.to_bytes(4, "big"))


@pytest.mark.parametrize(
    "payload",
    (b"\xff", b"{}", b'{"a":1,"a":2}', b'{ "a":1}'),
    ids=["case-0-b-xff", "case-1-b", "case-2-b-a-1-a-2", "case-3-b-a-1"],
)
def test_should_reject_encoding_duplicate_or_noncanonical_bodies_when_checked(
    payload: bytes,
) -> None:
    # Given: malformed/noncanonical JSON, except the empty object lacks an OPEN schema.
    # When: the ordinary OPEN decoder receives those exact bytes.
    # Then: each malformed request is refused rather than normalized.
    with pytest.raises(BenchmarkError):
        received_open_request(payload)


def test_should_refuse_a_truncated_frame_at_a_required_boundary_when_checked() -> None:
    # Given: the complete length but an incomplete final body.
    reader = FrameReader()
    reader.feed(b"\x00\x00\x00\x10" + b"short")
    # When: EOF/boundary cannot turn that into a missing optional response.
    # Then: the assertion checks this exact declared outcome.
    with pytest.raises(BenchmarkError):
        reader.require_boundary()


@pytest.mark.parametrize(
    "field",
    ("session_id", "initial_request_sha256", "source_binding", "session_work_limit"),
    ids=[
        "case-0-session-id",
        "case-1-initial-request-sha256",
        "case-2-source-binding",
        "case-3-session-work-limit",
    ],
)
def test_should_reject_a_crossed_ready_binding_when_checked(field: str) -> None:
    # Given: one changed piece of the nonce/request/225 source/work join.
    state = SessionState.for_request(_RAW, _NONCE, _BINDING, 10)
    ready: JsonObject = {
        "kind": "ready",
        "sequence": 0,
        "session_id": _NONCE,
        "initial_request_sha256": sha256_bytes(_RAW),
        "source_binding": deepcopy(_BINDING),
        "session_work_limit": 10,
    }
    ready[field] = (
        {} if field == "source_binding" else 9 if field == "session_work_limit" else "ab" * 32
    )
    # When: no work can proceed under a crossed session.
    # Then: the assertion checks this exact declared outcome.
    with pytest.raises(BenchmarkError):
        state.accept_ready(ready)


def test_should_refuse_run_when_not_ready_or_ack_is_outstanding() -> None:
    # Given: a not-yet-admitted ordinary session.
    state = SessionState.for_request(_RAW, _NONCE, _BINDING, 10)
    with pytest.raises(BenchmarkError):
        state.command("run", 1)
    state = _state()
    state.command("run", 1)
    # When: a second command cannot bypass the first completion fence.
    # Then: the assertion checks this exact declared outcome.
    with pytest.raises(BenchmarkError):
        state.command("empty")


@pytest.mark.parametrize(
    "count", (True, 0, 11, 1 << 53), ids=["case-0-true", "case-1-0", "case-2-11", "case-3-1-53"]
)
def test_should_reject_invalid_work_instead_of_opening_a_cumulative_cap_loophole_when_checked(
    count: int,
) -> None:
    # Given: a successfully admitted READY, so failure cannot come from an earlier guard.
    state = _state()
    # When: RUN count is exact, positive and bounded by remaining allowance.
    # Then: the assertion checks this exact declared outcome.
    with pytest.raises(BenchmarkError, match="RUN work") as caught:
        state.command("run", count)
    assert caught.value.code == "BENCH_SCHEMA_TYPE"


def test_should_enforce_the_same_cumulative_cap_across_multiple_run_frames_when_checked() -> None:
    # Given: seven completed ordinary work units in a ten-unit lifetime.
    state = _state()
    state.command("run", 7)
    state.acknowledge(
        {
            "kind": "completed",
            "sequence": 1,
            "session_id": _NONCE,
            "completed_work": 7,
            "completed_total_work": 7,
        }
    )
    # When: new RUN cannot exceed the remaining three by resetting a per-call counter.
    # Then: the assertion checks this exact declared outcome.
    with pytest.raises(BenchmarkError):
        state.command("run", 4)


@pytest.mark.parametrize(
    "field,value",
    [
        ("session_id", "ab" * 16),
        ("sequence", 2),
        ("completed_work", True),
        ("completed_work", 2),
        ("completed_total_work", 2),
    ],
    ids=[
        "case-0-session-id-ab-16",
        "case-1-sequence-2",
        "case-2-completed-work-true",
        "case-3-completed-work-2",
        "case-4-completed-total-work-2",
    ],
)
def test_should_reject_forged_or_noninteger_completed_work_when_checked(
    field: str, value: JsonValue
) -> None:
    # Given: one ordinary RUN and a crossed/noninteger acknowledgement.
    state = _state()
    state.command("run", 1)
    ack: JsonObject = {
        "kind": "completed",
        "sequence": 1,
        "session_id": _NONCE,
        "completed_work": 1,
        "completed_total_work": 1,
    }
    ack[field] = value
    # When: wrapper freshness or a wrong count cannot establish actual completion.
    # Then: the assertion checks this exact declared outcome.
    with pytest.raises(BenchmarkError):
        state.acknowledge(ack)


def test_should_leave_an_empty_handshake_outside_completed_work_when_checked() -> None:
    # Given: a live admitted session, with no engine work requested.
    state = _state()
    frame = state.command("empty")
    # When: the correct empty acknowledgement arrives.
    state.acknowledge({"kind": "empty", "sequence": 1, "session_id": _NONCE})
    # Then: the raw frame is ordinary session control, not work or timing subtraction.
    assert decode_body(frame[4:]) == {"kind": "empty", "sequence": 1}
    assert state.completed_work == state.attempted_work == 0
