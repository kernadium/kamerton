"""Session protocol evidence: fixed files per session, every byte authenticated by its index.

The bytes are synthetic or come from the fake engine fixtures; nothing here is timing evidence.
"""

import os
from collections.abc import Callable
from pathlib import Path

import pytest
from kamerton_benchmark.adaptive.adaptive_parameters import (
    MAXIMUM_EVIDENCE_BYTES,
    MAXIMUM_EVIDENCE_FILES,
)
from kamerton_benchmark.forward_session.time_budget_session import verify_time_budget_trace
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    parse_json_bytes,
    require_object,
)
from kamerton_benchmark.supervision.session_evidence import (
    EXCHANGE_INDEX,
    RECEIVED_STREAM,
    SENT_STREAM,
    SESSION_EVIDENCE_FILES,
    STDERR_STREAM,
    ExchangeBytes,
    SessionEvidenceWriter,
    read_session_evidence,
    stderr_reference,
)
from ordinary_session_test_support import retain_exchanges, session_fixture

from .support import time_budget_parameters
from .time_budget.test_time_budget_replay import _scored_trace

# Non-exchange files kept by each sample and by the enclosing point outside its samples.
_SAMPLE_OTHER_FILES = 14
_POINT_FILES = 119
# Contract: one calibration session plus the eight scored intervals of a forward point.
_SESSIONS = 1 + 8
# Four separate per-exchange files (sent, received, stderr, response) exceed the file cap at long
# exchange counts, which is why each session packs all exchanges into four fixed files instead.
_PER_EXCHANGE_ARTIFACTS = 4


def _exchange(sequence: int) -> tuple[ExchangeBytes, JsonObject]:
    """Distinct frames matching ordinary session sizes (a 4-byte prefix plus 30-130 bytes)."""
    body = canonical_json_bytes({"kind": "run", "sequence": sequence, "work_count": 1})
    received = canonical_json_bytes({"kind": "completed", "sequence": sequence, "pad": "x" * 60})
    errors = b"" if sequence % 3 else f"warm-up note {sequence}\n".encode()
    channels = ExchangeBytes(
        len(body).to_bytes(4, "big") + body, len(received).to_bytes(4, "big") + received, errors
    )
    return channels, {"sequence_record": sequence, "stderr": stderr_reference(errors)}


@pytest.mark.parametrize(
    "exchanges",
    [
        pytest.param(188, id="188-warm-exchanges"),
        pytest.param(500, id="five-hundred-warm-exchanges"),
    ],
)
def test_should_fit_calibration_and_eight_scored_sessions_when_sessions_are_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exchanges: int
) -> None:
    # Given: one session retained by the worker's own writer; durability is not under test, so
    # the per-append fsync is skipped to keep this count test off the disk.
    monkeypatch.setattr(os, "fsync", lambda _descriptor: None)
    written = [_exchange(sequence) for sequence in range(exchanges)]
    retain_exchanges(tmp_path, written)
    # When: the session's files are counted and read back.
    session_files = sorted(path.name for path in tmp_path.iterdir())
    retained = read_session_evidence(tmp_path)
    session_bytes = sum(path.stat().st_size for path in tmp_path.iterdir())
    # Then: every byte returns in order from four fixed files, and nine such sessions fit within
    # the evidence caps even at exchange counts where four files per exchange would exceed the cap.
    assert [(item.channels, item.record) for item in retained] == written
    assert session_files == sorted((EXCHANGE_INDEX, RECEIVED_STREAM, SENT_STREAM, STDERR_STREAM))
    assert len(session_files) == SESSION_EVIDENCE_FILES
    point_files = _SESSIONS * (len(session_files) + _SAMPLE_OTHER_FILES) + _POINT_FILES
    assert point_files <= MAXIMUM_EVIDENCE_FILES
    assert _SESSIONS * session_bytes < MAXIMUM_EVIDENCE_BYTES
    per_exchange_files = (
        _SESSIONS * (_PER_EXCHANGE_ARTIFACTS * exchanges + _SAMPLE_OTHER_FILES) + _POINT_FILES
    )
    assert per_exchange_files > MAXIMUM_EVIDENCE_FILES


def _flip(name: str) -> Callable[[Path], None]:
    def mutate(directory: Path) -> None:
        payload = bytearray((directory / name).read_bytes())
        payload[len(payload) // 2] ^= 0x01
        (directory / name).write_bytes(bytes(payload))

    return mutate


def _truncate(directory: Path) -> None:
    path = directory / RECEIVED_STREAM
    path.write_bytes(path.read_bytes()[:-1])


def _index_lines(directory: Path) -> list[bytes]:
    return (directory / EXCHANGE_INDEX).read_bytes().split(b"\n")[:-1]


def _write_index(directory: Path, lines: list[bytes]) -> None:
    (directory / EXCHANGE_INDEX).write_bytes(b"".join(line + b"\n" for line in lines))


def _swap(directory: Path) -> None:
    lines = _index_lines(directory)
    lines[2], lines[3] = lines[3], lines[2]
    _write_index(directory, lines)


def _past_end(directory: Path) -> None:
    lines = _index_lines(directory)
    entry = parse_json_bytes(lines[-1], "index line")
    received = entry["received"]
    assert isinstance(received, dict)
    received["byte_count"] = int(str(received["byte_count"])) + 1
    _write_index(directory, [*lines[:-1], canonical_json_bytes(entry)])


def _torn(directory: Path) -> None:
    with (directory / EXCHANGE_INDEX).open("ab") as index:
        index.write(b'{"record":')


def _trailing(directory: Path) -> None:
    with (directory / STDERR_STREAM).open("ab") as stream:
        stream.write(b"late")


@pytest.mark.parametrize(
    "case",
    [
        pytest.param((None, None), id="intact-control"),
        pytest.param((_flip(SENT_STREAM), "digest differs"), id="flipped-sent-byte"),
        pytest.param((_flip(RECEIVED_STREAM), "digest differs"), id="flipped-received-byte"),
        pytest.param((_flip(STDERR_STREAM), "digest differs"), id="flipped-stderr-byte"),
        pytest.param((_truncate, "past the end"), id="truncated-received-stream"),
        pytest.param((_swap, "out of exchange order"), id="swapped-exchange-order"),
        pytest.param((_past_end, "past the end"), id="index-points-past-end"),
        pytest.param((_torn, "torn line"), id="sealed-index-torn-tail"),
        pytest.param((_trailing, "extends past"), id="sealed-stream-trailing-bytes"),
    ],
)
def test_should_refuse_altered_evidence_when_a_retained_session_is_replayed(
    tmp_path: Path, case: tuple[Callable[[Path], None] | None, str | None]
) -> None:
    # Given: a policy-following scored session retained by the worker's writer, then one change.
    mutate, message = case
    document = _scored_trace(tmp_path, [300_000_000] * 30)
    if mutate is not None:
        mutate(tmp_path)
    # When: replay (also the reader that result verification and report reproduction use).
    if message is None:
        record = verify_time_budget_trace(tmp_path, document, time_budget_parameters())
        # Then: the intact control replays to its policy stop.
        assert record["stop"] == "policy_complete"
        return
    # Each altered byte, length, order or boundary is refused.
    with pytest.raises(BenchmarkError, match=message) as caught:
        verify_time_budget_trace(tmp_path, document, time_budget_parameters())
    assert caught.value.code == "BENCH_SESSION_REPLAY"


def test_should_verify_up_to_the_last_complete_exchange_when_the_harness_dies_mid_append(
    tmp_path: Path,
) -> None:
    # Given: five complete exchanges, then a death after part of the sixth reached the streams
    # and the index (no newline: the index line never completed).
    written = [_exchange(sequence) for sequence in range(5)]
    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    writer = SessionEvidenceWriter(descriptor)
    for channels, record in written:
        writer.append(channels, record)
    os.close(descriptor)
    with (tmp_path / SENT_STREAM).open("ab") as stream:
        stream.write(_exchange(5)[0].sent)
    with (tmp_path / EXCHANGE_INDEX).open("ab") as index:
        index.write(b'{"received":{"byte_count":')
    # When: the unsealed evidence is read.
    retained = read_session_evidence(tmp_path, sealed=False)
    # Then: exactly the five complete exchanges verify; the sealed reader refuses the remains.
    assert [(item.channels, item.record) for item in retained] == written
    with pytest.raises(BenchmarkError, match="torn line"):
        read_session_evidence(tmp_path)
    writer.close()


def test_should_keep_completed_exchanges_verifiable_when_the_engine_exits_mid_session(
    tmp_path: Path,
) -> None:
    # Given: the real worker and a fake engine that exits 3 while the second RUN is outstanding.
    with session_fixture(tmp_path, "fail") as (worker, declaration, directory):
        session = worker.ordinary_session(declaration)
        session.run(1)
        # When: the session fails and the worker closes it.
        with pytest.raises(BenchmarkError):
            session.run(1)
        retained = read_session_evidence(directory, sealed=False)
        # Then: READY and the completed RUN verify; the failed RUN left no index line.
        kinds = [require_object(item.record["acknowledgement"], "ACK")["kind"] for item in retained]
        assert kinds == ["ready", "completed"]
        assert len(read_session_evidence(directory)) == len(retained)


def test_should_retain_library_stderr_in_the_stream_when_the_engine_writes_before_ready(
    tmp_path: Path,
) -> None:
    # Given: the real worker and a fake engine that writes 256 KiB to stderr before READY.
    with (
        session_fixture(tmp_path, "stderr") as (worker, declaration, directory),
        worker.ordinary_session(declaration) as session,
    ):
        session.run(declaration.work_limit)
        session.finish()
        # When: the sealed evidence is read back.
        retained = read_session_evidence(directory)
        # Then: READY's slice holds those bytes, and the stream holds every slice in order.
        ready = retained[0]
        assert ready.record["stderr"] == stderr_reference(ready.channels.stderr)
        assert len(ready.channels.stderr) == 256 << 10
        assert (directory / STDERR_STREAM).read_bytes() == b"".join(
            item.channels.stderr for item in retained
        )


def test_should_refuse_a_second_writer_and_a_late_append_when_evidence_is_sealed(
    tmp_path: Path,
) -> None:
    # Given: one sealed session.
    retain_exchanges(tmp_path, [_exchange(0)])
    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    second = SessionEvidenceWriter(descriptor)
    sealed = SessionEvidenceWriter(descriptor)
    sealed.close()
    # When: a second writer and a sealed writer each append.
    # Then: no writer can recreate the files, and a sealed writer appends nothing.
    with pytest.raises(BenchmarkError) as recreated:
        second.append(*_exchange(1))
    with pytest.raises(BenchmarkError) as late:
        sealed.append(*_exchange(1))
    os.close(descriptor)
    second.close()
    assert (recreated.value.code, late.value.code) == ("BENCH_FILE_CREATE", "BENCH_SESSION_ORDER")
    assert len(read_session_evidence(tmp_path)) == 1
