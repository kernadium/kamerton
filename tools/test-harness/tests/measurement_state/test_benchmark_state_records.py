"""Large states stream into the records-only retention, and every state is disposed."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    canonical_json_bytes,
    descriptor_identity,
    load_json,
    read_regular_file,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.machine.measurement_memory import verify_memory_record
from kamerton_benchmark.measurement.measurement_state_records import NOT_MEASURED
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.storage import completion_bytes
from kamerton_benchmark.storage.completion_bytes import (
    open_completion_directory,
    prepare_completion,
)

from measurement_state.state_records_support import records_bundle

__all__ = ["records_bundle"]

_STATE_BYTES = MAXIMUM_JSON_BYTES + 1


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("none", id="stable"),
        pytest.param("write", id="write"),
        pytest.param("replace", id="replace"),
    ],
)
def test_should_stream_final_state_when_selected_state_exceeds_unchanged_reader_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    # Given: one declared TensorPack over 16 MiB and the unchanged capped ordinary reader.
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    state = outputs / "state"
    state.write_bytes(b"x" * _STATE_BYTES)
    (outputs / "report.json").write_bytes(b"{}")
    (tmp_path / "request.json").write_bytes(
        canonical_json_bytes(
            {
                "expected_outputs": [
                    {
                        "path": "outputs/state",
                        "media_type": "application/vnd.kamerton.tensorpack.v1",
                    }
                ]
            }
        )
    )
    with pytest.raises(BenchmarkError, match="file exceeds byte budget"):
        read_regular_file(state)
    hashed: list[int] = []
    reads: list[int] = []
    original = descriptor_identity
    original_read = os.read

    def read(descriptor: int, count: int) -> bytes:
        reads.append(count)
        return original_read(descriptor, count)

    def fingerprint(descriptor: int) -> tuple[int, str]:
        hashed.append(descriptor)
        return original(descriptor)

    monkeypatch.setattr(completion_bytes, "descriptor_identity", fingerprint)
    monkeypatch.setattr(os, "read", read)
    root_fd = open_completion_directory(tmp_path)
    plan = prepare_completion(root_fd, stream_states=True)
    try:
        # When: the existing final drain consumes state without hashing or retaining its payload.
        completed = plan.consume()
        try:
            assert not hashed and completed.files[0].payload == b""
            assert reads and max(reads) <= 1 << 20
            if mutation == "write":
                with state.open("r+b") as stream:
                    stream.write(b"y")
            elif mutation == "replace":
                state.rename(outputs / "old")
                state.write_bytes(b"x" * _STATE_BYTES)
            # Then: only stable consumed bytes can earn a post-clock fingerprint.
            if mutation == "none":
                records = completed.records()
                assert records[0]["byte_count"] == _STATE_BYTES
                assert records[0]["sha256"] == sha256_bytes(b"x" * _STATE_BYTES)
                assert len(hashed) == 1
            else:
                with pytest.raises(BenchmarkError, match="identity changed"):
                    completed.records()
        finally:
            completed.close()
    finally:
        plan.close()
        os.close(root_fd)
    assert MAXIMUM_JSON_BYTES == 16 * 1024 * 1024


@pytest.mark.parametrize(
    "stream,media",
    [
        pytest.param(False, "application/vnd.kamerton.tensorpack.v1", id="retained-state-reader"),
        pytest.param(True, "application/json", id="json-reader"),
    ],
)
def test_should_keep_capped_readers_when_large_file_is_not_selected_transient_tensorpack(
    tmp_path: Path, stream: bool, media: str
) -> None:
    # Given: a large ordinary retained state or a JSON artifact in records-only mode.
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs/state").write_bytes(b"x" * _STATE_BYTES)
    (tmp_path / "request.json").write_bytes(
        canonical_json_bytes({"expected_outputs": [{"path": "outputs/state", "media_type": media}]})
    )
    root_fd = open_completion_directory(tmp_path)
    plan = prepare_completion(root_fd, stream_states=stream)
    try:
        # When: the existing retained-state/JSON capture path reads the file.
        with pytest.raises(BenchmarkError) as caught:
            plan.consume()
        # Then: no global reader or conformance limit has been relaxed.
        assert caught.value.code == "BENCH_JSON_SIZE"
    finally:
        plan.close()
        os.close(root_fd)


def test_should_replay_records_only_when_all_calibration_and_score_states_are_disposed(
    records_bundle: Path,
) -> None:
    # Given: a joined synthetic adaptive diagnostic retaining every attempt's terminal record.
    raw = load_json(records_bundle / "raw.json", "raw")
    point = load_json(records_bundle / "state-point.json", "point")
    samples = list((records_bundle / "samples").iterdir())
    # When: the public hardware-free replay checks retained records and ordinary report joins.
    receipt = verify_result_bundle(records_bundle)
    report = load_json(records_bundle / "report.json", "report")
    # Then: only records survive, observations stay explicit, and no raw-state replay is claimed.
    assert receipt["engine_executed"] is False and raw["publication_eligible"] is False
    assert point["energy_run"] == NOT_MEASURED
    assert require_object(point["matching_reruns"], "repeat intent")["status"] == "pending"
    finished = load_json(records_bundle / "state-point-finished.json", "finished")
    assert finished["matching_reruns"] == report["repeatability"]
    assert require_object(finished["matching_reruns"], "observed repeats")["status"] == "matched"
    assert require_object(require_object(point["machine_state"], "machine")["host"], "host")[
        "power_profile"
    ] == {"value": "performance"}
    assert point["point_record_complete"] is False and report["qualification"] == "unqualified"
    assert samples and [
        path.name for path in (records_bundle / "preparation/outputs").iterdir()
    ] == ["report.json"]
    for sample in samples:
        record = load_json(sample / "state-record.json", "state record")
        verify_memory_record(records_bundle, sample, record["memory"])
        assert record["energy"] == NOT_MEASURED
        assert record["free_space_gate"] is False
        assert require_object(record["power_source"], "power")["state"] == "mains"
        assert record["replay_scope"] == "records_only_not_raw_states"
        assert not any((sample / "inputs").iterdir())
        assert [path.name for path in (sample / "outputs").iterdir()] == ["report.json"]
