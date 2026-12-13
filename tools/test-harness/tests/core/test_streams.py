"""Security and integrity tests for checksum-named streams and digest-only records."""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest
from benchmark_support import write_stream_in_directory
from kamerton_benchmark.jsonio import BenchmarkError, sha256_bytes
from kamerton_benchmark.streams import (
    MAXIMUM_STREAM_BYTES,
    digest_record,
    verify_digest_record,
    verify_stream_record,
    write_stream_record,
)


def test_should_persist_idempotent_checksum_stream_files_when_written_by_descriptor(
    tmp_path: Path,
) -> None:
    # Given: an empty stream directory opened as a nofollow directory descriptor.
    stream_dir = tmp_path / "streams"
    stream_dir.mkdir()
    payload = b"diagnostic line\n\x00\xff"

    # When: writing identical streams through the directory descriptor and replaying them.
    dir_fd = os.open(stream_dir, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        first_empty = write_stream_record(dir_fd, b"")
        second_empty = write_stream_record(dir_fd, b"")
        fd_record = write_stream_record(dir_fd, payload)
    finally:
        os.close(dir_fd)
    replayed_empty = verify_stream_record(stream_dir, first_empty, "empty")
    replayed_payload = verify_stream_record(stream_dir, fd_record, "payload")

    # Then: no inline base64 is emitted, files are single-link checksum-named, and no temps remain.
    assert first_empty == second_empty
    assert "base64" not in first_empty and "base64" not in fd_record
    assert fd_record == {
        "path": f"stream-{sha256_bytes(payload)}.bin",
        "byte_count": len(payload),
        "sha256": sha256_bytes(payload),
    }
    assert replayed_empty == b""
    assert replayed_payload == payload
    retained = sorted(path.name for path in stream_dir.iterdir())
    assert retained == sorted([str(first_empty["path"]), str(fd_record["path"])])
    assert (stream_dir / str(fd_record["path"])).stat().st_nlink == 1


def test_should_refuse_stream_writes_when_target_conflicts_overflows_or_fails_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a stream directory with conflicting regular, symlink, FIFO, and hard-link targets.
    stream_dir = tmp_path / "streams"
    stream_dir.mkdir()
    record = write_stream_in_directory(stream_dir, b"hello")
    stream_file = stream_dir / str(record["path"])
    stream_file.write_bytes(b"HELLO")

    # When: colliding with conflicting content, symlink, FIFO, hardlink, oversize, or open OSError.
    with pytest.raises(BenchmarkError, match="existing checksum stream file differs") as conflict:
        write_stream_in_directory(stream_dir, b"hello")
    stream_file.write_bytes(b"hello")
    alias = stream_dir / "hardlink-alias.bin"
    os.link(stream_file, alias)
    with pytest.raises(BenchmarkError, match="must be a single-link regular file") as write_hlink:
        write_stream_in_directory(stream_dir, b"hello")
    alias.unlink()
    stream_file.unlink()
    os.mkfifo(stream_file)
    with pytest.raises(BenchmarkError, match="must be a single-link regular file") as write_fifo:
        write_stream_in_directory(stream_dir, b"hello")
    stream_file.unlink()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"hello")
    stream_file.symlink_to(outside)
    with pytest.raises(BenchmarkError, match="file is unreadable") as write_symlink:
        write_stream_in_directory(stream_dir, b"hello")
    stream_file.unlink()
    with pytest.raises(
        BenchmarkError, match="engine diagnostic stream exceeds bound"
    ) as oversize_write:
        write_stream_in_directory(stream_dir, b"x" * (MAXIMUM_STREAM_BYTES + 1))

    real_open = os.open

    def fail_temp_open(path: os.PathLike[str] | str, flags: int, *args: int, **kwargs: int) -> int:
        if isinstance(path, str) and path.startswith(".stream-"):
            raise OSError(errno.EACCES, "synthetic unwritable stream directory")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", fail_temp_open)
    with pytest.raises(BenchmarkError, match="cannot create stream file") as create_err:
        write_stream_in_directory(stream_dir, b"fresh")

    # Then: every collision, bound violation, and create error fails closed with no temp left over.
    for failure in (conflict, write_hlink, write_fifo, write_symlink):
        assert failure.value.code == "BENCH_STREAM_IDENTITY"
    assert oversize_write.value.code == "BENCH_ENGINE_OUTPUT"
    assert create_err.value.code == "BENCH_FILE_CREATE"
    assert list(stream_dir.iterdir()) == []


def test_should_refuse_stream_reads_when_metadata_or_filesystem_node_is_invalid(
    tmp_path: Path,
) -> None:
    # Given: a valid stream record alongside size, same-length content, and hostile-node faults.
    stream_dir = tmp_path / "streams"
    stream_dir.mkdir()
    record = write_stream_in_directory(stream_dir, b"hello")
    stream_file = stream_dir / str(record["path"])
    linked_dir = tmp_path / "linked-dir"
    linked_dir.symlink_to(stream_dir)

    # When: exercising every read refusal branch, including distinct size and same-length digest.
    with pytest.raises(BenchmarkError, match="invalid digest for payload sha256") as bad_sha:
        verify_stream_record(stream_dir, {**record, "sha256": "Z" * 64}, "payload")
    with pytest.raises(BenchmarkError, match="path differs") as bad_path:
        verify_stream_record(stream_dir, {**record, "path": "stream-" + "0" * 64 + ".bin"}, "p")
    with pytest.raises(BenchmarkError, match="directory is unreadable") as bad_dir:
        verify_stream_record(linked_dir, record, "payload")
    with pytest.raises(BenchmarkError, match="size differs") as bad_count:
        verify_stream_record(stream_dir, {**record, "byte_count": 4}, "payload")

    stream_file.write_bytes(b"HELLO")
    with pytest.raises(BenchmarkError, match="digest differs") as same_len_mismatch:
        verify_stream_record(stream_dir, record, "payload")
    stream_file.write_bytes(b"hello")

    alias = stream_dir / "hardlink-alias.bin"
    os.link(stream_file, alias)
    with pytest.raises(BenchmarkError, match="must be a single-link regular file") as hardlink_err:
        verify_stream_record(stream_dir, record, "payload")
    alias.unlink()

    stream_file.write_bytes(b"x" * (MAXIMUM_STREAM_BYTES + 1))
    with pytest.raises(BenchmarkError, match="exceeds byte budget") as oversize_disk:
        verify_stream_record(stream_dir, record, "payload")

    stream_file.unlink()
    os.mkfifo(stream_file)
    with pytest.raises(BenchmarkError, match="must be a single-link regular file") as fifo_err:
        verify_stream_record(stream_dir, record, "payload")

    stream_file.unlink()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"hello")
    stream_file.symlink_to(outside)
    with pytest.raises(BenchmarkError, match="file is unreadable") as symlink_file:
        verify_stream_record(stream_dir, record, "payload")

    # Then: every invalid metadata field, size/digest mismatch, and hostile node fails closed.
    for failure in (
        bad_sha,
        bad_path,
        bad_dir,
        bad_count,
        same_len_mismatch,
        hardlink_err,
        oversize_disk,
        fifo_err,
        symlink_file,
    ):
        assert failure.value.code == "BENCH_STREAM_IDENTITY"


def test_should_enforce_digest_only_records_when_inline_base64_or_overflow_is_supplied() -> None:
    # Given: a valid byte payload and an oversized payload for digest-only identity records.
    digest = digest_record(b"home = /usr/bin\n")

    # When: verifying valid, inline-base64, malformed-sha256, and oversized digest records.
    verify_digest_record(digest, "pyvenv")
    with pytest.raises(BenchmarkError, match="fields differ") as inline_base64:
        verify_digest_record({**digest, "base64": "aG9tZSA9IC91c3IvYmluCg=="}, "pyvenv")
    with pytest.raises(BenchmarkError, match="invalid digest for pyvenv sha256") as bad_sha:
        verify_digest_record({**digest, "sha256": "not-a-digest"}, "pyvenv")
    with pytest.raises(
        BenchmarkError, match="byte identity payload exceeds stream bound"
    ) as oversize:
        digest_record(b"x" * (MAXIMUM_STREAM_BYTES + 1))

    # Then: digest records contain only byte_count and sha256 and refuse inline base64 or overflow.
    assert set(digest) == {"byte_count", "sha256"}
    assert inline_base64.value.code == "BENCH_SCHEMA_FIELDS"
    assert bad_sha.value.code == "BENCH_STREAM_IDENTITY"
    assert oversize.value.code == "BENCH_STREAM_IDENTITY"
