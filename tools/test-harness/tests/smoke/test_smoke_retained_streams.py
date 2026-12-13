"""Create-once checksum-named retained stream storage and verifier custody tests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import cast

import pytest
from kamerton_smoke.diagnostic import (
    RULE_DIAGNOSTIC_FIELDS,
    RULE_OUTPUT_IDENTITY,
    diagnostic_bytes,
)
from kamerton_smoke.envelope import JsonObject, SmokeFailure
from kamerton_smoke.process import RULE_OUTPUT_COMPLETE
from kamerton_smoke.runner import run_smoke
from kamerton_smoke.verifier import verify_smoke

_FINAL_ROOT = Path(__file__).resolve().parents[4]
_FIXTURES = _FINAL_ROOT / "tests/conformance/bootstrap/fixtures"
_EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_SMOKE_OK_SHA256 = "5618eadecf51752db8007bedd4c7a79cb67d018ed98814f3868b96b9aa087611"


def _materialize(tmp_path: Path, fixture_name: str = "positive") -> tuple[Path, Path]:
    (tmp_path / "work").mkdir()
    envelope = tmp_path / "envelope.json"
    envelope.write_bytes((_FIXTURES / fixture_name / "envelope.json").read_bytes())
    return envelope, tmp_path / "diagnostic.json"


def test_should_publish_create_once_checksum_stream_files_when_smoke_runs(tmp_path: Path) -> None:
    # Given: a known-good direct-child fixture run in a clean diagnostic directory.
    envelope, diagnostic = _materialize(tmp_path)
    # When: run_smoke writes the diagnostic twice with identical child stream bytes.
    run_smoke(tmp_path, envelope, diagnostic)
    raw_diagnostic = diagnostic.read_text(encoding="utf-8")
    document = cast(JsonObject, json.loads(raw_diagnostic))
    process = cast(JsonObject, document["process"])
    stdout = cast(JsonObject, process["stdout"])
    stderr = cast(JsonObject, process["stderr"])
    stdout_file = tmp_path / str(stdout["retained_path"])
    stderr_file = tmp_path / str(stderr["retained_path"])
    initial_stdout_inode = stdout_file.stat().st_ino
    initial_stderr_inode = stderr_file.stat().st_ino
    run_smoke(tmp_path, envelope, diagnostic)
    receipt = verify_smoke(tmp_path, envelope, diagnostic)
    # Then: JSON holds references/digests, files are checksum-named, and replay keeps inodes.
    assert "base64" not in raw_diagnostic
    assert stdout["retained_path"] == f"streams/{_SMOKE_OK_SHA256}.bin"
    assert stdout["retained_sha256"] == _SMOKE_OK_SHA256
    assert stderr["retained_path"] == f"streams/{_EMPTY_SHA256}.bin"
    assert stderr["retained_sha256"] == _EMPTY_SHA256
    assert stdout_file.read_bytes() == b"smoke-ok\n"
    assert stderr_file.read_bytes() == b""
    assert stdout_file.stat().st_ino == initial_stdout_inode
    assert stderr_file.stat().st_ino == initial_stderr_inode
    assert receipt.stdout_byte_count == len(b"smoke-ok\n")
    assert receipt.stderr_byte_count == 0


def test_should_name_truncated_stream_file_by_retained_prefix_digest_when_output_overflows(
    tmp_path: Path,
) -> None:
    # Given: the output-overflow fixture whose child emits more bytes than maximum_output_bytes.
    envelope, diagnostic = _materialize(tmp_path, "output-overflow")
    # When: run_smoke captures the truncated prefix and verify_smoke evaluates the diagnostic.
    run_smoke(tmp_path, envelope, diagnostic)
    document = cast(JsonObject, json.loads(diagnostic.read_text(encoding="utf-8")))
    process = cast(JsonObject, document["process"])
    stdout = cast(JsonObject, process["stdout"])
    retained_path = tmp_path / str(stdout["retained_path"])
    retained_bytes = retained_path.read_bytes()
    with pytest.raises(SmokeFailure, match="stdout was truncated") as caught:
        verify_smoke(tmp_path, envelope, diagnostic)
    # Then: the stored file uses its retained-prefix digest while verify refuses truncation.
    prefix_digest = hashlib.sha256(retained_bytes).hexdigest()
    assert stdout["truncated"] is True
    assert stdout["retained_sha256"] == prefix_digest
    assert stdout["retained_path"] == f"streams/{prefix_digest}.bin"
    assert stdout["sha256"] != prefix_digest
    assert caught.value.rule_id == RULE_OUTPUT_COMPLETE


@pytest.mark.parametrize(
    ("case_name", "expected_pattern"),
    [
        pytest.param("traversal-path", "retained stream reference is invalid", id="traversal-path"),
        pytest.param("uppercase-sha", "retained stream reference is invalid", id="uppercase-sha"),
        pytest.param(
            "missing-streams-dir",
            "cannot open retained stream directory",
            id="missing-streams-dir",
        ),
        pytest.param(
            "symlink-streams-dir",
            "cannot open retained stream directory",
            id="symlink-streams-dir",
        ),
        pytest.param(
            "missing-stream-file", "cannot read retained stream", id="missing-stream-file"
        ),
        pytest.param(
            "symlink-stream-file", "cannot read retained stream", id="symlink-stream-file"
        ),
        pytest.param("fifo-stream-file", "cannot read retained stream", id="fifo-stream-file"),
        pytest.param(
            "tampered-same-length",
            "retained stream digest differs",
            id="tampered-same-length",
        ),
        pytest.param("exceeds-bound", "retained stream exceeds bound", id="exceeds-bound"),
    ],
)
def test_should_reject_output_identity_when_retained_stream_is_tampered(
    tmp_path: Path,
    case_name: str,
    expected_pattern: str,
) -> None:
    # Given: a valid smoke diagnostic with one retained-stream custody violation introduced.
    envelope, diagnostic = _materialize(tmp_path)
    run_smoke(tmp_path, envelope, diagnostic)
    document = cast(JsonObject, json.loads(diagnostic.read_text(encoding="utf-8")))
    stdout = cast(JsonObject, cast(JsonObject, document["process"])["stdout"])
    streams_dir = tmp_path / "streams"
    stdout_file = tmp_path / str(stdout["retained_path"])
    if case_name == "traversal-path":
        stdout["retained_path"] = "../escape.bin"
        diagnostic.write_bytes(diagnostic_bytes(document))
    elif case_name == "uppercase-sha":
        stdout["retained_sha256"] = _SMOKE_OK_SHA256.upper()
        stdout["retained_path"] = f"streams/{_SMOKE_OK_SHA256.upper()}.bin"
        diagnostic.write_bytes(diagnostic_bytes(document))
    elif case_name == "missing-streams-dir":
        for child in streams_dir.iterdir():
            child.unlink()
        streams_dir.rmdir()
    elif case_name == "symlink-streams-dir":
        relocated = tmp_path / "relocated"
        streams_dir.rename(relocated)
        streams_dir.symlink_to(relocated)
    elif case_name == "missing-stream-file":
        stdout_file.unlink()
    elif case_name == "symlink-stream-file":
        target = tmp_path / "target.bin"
        target.write_bytes(b"smoke-ok\n")
        stdout_file.unlink()
        stdout_file.symlink_to(target)
    elif case_name == "fifo-stream-file":
        stdout_file.unlink()
        os.mkfifo(stdout_file)
    elif case_name == "tampered-same-length":
        stdout_file.write_bytes(b"smoke-NO\n")
    else:
        stdout_file.write_bytes(b"x" * 2000)
    # When: independent replay verification reads and authenticates the stream file.
    with pytest.raises(SmokeFailure, match=expected_pattern) as caught:
        verify_smoke(tmp_path, envelope, diagnostic)
    # Then: every reference, symlink, regularity, digest, and bound violation fails closed.
    assert caught.value.rule_id == RULE_OUTPUT_IDENTITY


@pytest.mark.parametrize(
    ("case_name", "expected_pattern"),
    [
        pytest.param(
            "tampered-existing-file",
            "retained stream content differs",
            id="tampered-existing-file",
        ),
        pytest.param(
            "symlink-streams-dir",
            "cannot open retained stream directory",
            id="symlink-streams-dir",
        ),
        pytest.param(
            "streams-dir-is-file",
            "cannot open retained stream directory",
            id="streams-dir-is-file",
        ),
        pytest.param(
            "existing-symlink-file",
            "cannot write retained stream",
            id="existing-symlink-file",
        ),
        pytest.param(
            "existing-fifo-file",
            "cannot write retained stream",
            id="existing-fifo-file",
        ),
    ],
)
def test_should_refuse_overwrite_when_retained_stream_target_is_unsafe_or_conflicting(
    tmp_path: Path,
    case_name: str,
    expected_pattern: str,
) -> None:
    # Given: a smoke run whose streams target holds conflicting bytes, a symlink, a file, or a FIFO.
    envelope, diagnostic = _materialize(tmp_path)
    streams_dir = tmp_path / "streams"
    target_path = streams_dir / f"{_SMOKE_OK_SHA256}.bin"
    if case_name == "symlink-streams-dir":
        real_dir = tmp_path / "real_streams"
        real_dir.mkdir()
        streams_dir.symlink_to(real_dir)
    elif case_name == "streams-dir-is-file":
        streams_dir.write_bytes(b"not-a-directory")
    else:
        streams_dir.mkdir()
        if case_name == "tampered-existing-file":
            target_path.write_bytes(b"corrupted")
        elif case_name == "existing-symlink-file":
            alias = tmp_path / "alias.bin"
            alias.write_bytes(b"smoke-ok\n")
            target_path.symlink_to(alias)
        else:
            os.mkfifo(target_path)
    # When: run_smoke attempts create-once stream publication for the direct child.
    with pytest.raises(SmokeFailure, match=expected_pattern) as caught:
        run_smoke(tmp_path, envelope, diagnostic)
    # Then: publication refuses with diagnostic-fields and never overwrites conflicting bytes.
    assert caught.value.rule_id == RULE_DIAGNOSTIC_FIELDS
    if case_name == "tampered-existing-file":
        assert target_path.read_bytes() == b"corrupted"
