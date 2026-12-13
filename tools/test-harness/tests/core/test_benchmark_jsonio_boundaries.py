"""Security-boundary tests for benchmark JSON and authenticated local paths."""

from __future__ import annotations

import codecs
import os
import shutil
import subprocess
import sys
from pathlib import Path

import benchmark_support
import fixture_git_support
import pytest
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    canonical_json_bytes,
    descriptor_identity,
    exists_at,
    load_json,
    open_authenticated_directory,
    open_directory_at,
    open_parent_at,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
    resolve_json_pointer,
    validate_artifact_path,
    validate_relative_path,
    verify_executable_descriptor,
    write_new_at,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.streams import verify_stream_record


def test_should_use_fixture_owned_source_when_caller_transport_claims_are_set(
    tmp_path: Path,
) -> None:
    # Given: the actual autouse fixtures, with conflicting claims set before pytest starts.
    root = Path(__file__).resolve().parents[4]
    shutil.copyfile(Path(__file__).parents[1] / "conftest.py", tmp_path / "conftest.py")
    probe = tmp_path / "test_source_transport.py"
    probe.write_text(
        """import os
import pytest
from benchmark_measurement_support import create_measurement_repository
from benchmark_source_support import committed_synthetic_source_identity
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.runtime.source_binding import bound_source_environment

@pytest.fixture(scope="session")
def isolated_session():
    assert not any(name in os.environ for name in (
        "KAMERTON_SOURCE_COMMIT", "KAMERTON_SOURCE_TREE", "KAMERTON_SOURCE_BINDING_REFERENCE"))

def test_owned_source(tmp_path, monkeypatch, isolated_session):
    fake = create_measurement_repository(tmp_path)
    binding = committed_synthetic_source_identity(fake.root, engine_id="dotnet_educational")
    environment = bound_source_environment(os.environ, binding)
    assert environment["KAMERTON_SOURCE_TREE"] == binding["source_tree"]
    monkeypatch.setenv("KAMERTON_SOURCE_TREE", "c" * 40)
    with pytest.raises(BenchmarkError, match="caller source claim differs"):
        bound_source_environment(os.environ, binding)
""",
        encoding="utf-8",
    )
    environment = {
        **os.environ,
        "KAMERTON_SOURCE_COMMIT": "a" * 40,
        "KAMERTON_SOURCE_TREE": "b" * 40,
        "KAMERTON_SOURCE_BINDING_REFERENCE": "TEST_ONLY_FOREIGN_REFERENCE",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONPATH": os.pathsep.join(
            str(root / name)
            for name in (
                ".",
                "tools/test-harness/src",
                "tools/test-harness/tests",
                "tools/quality/src",
                "canonical-reference/src",
                "canonical-reference",
            )
        ),
    }
    # When: a fresh pytest process performs both session and per-test source admission.
    completed = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", str(probe)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        check=False,
        timeout=benchmark_support.LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
    )
    # Then: real fixture Git identity succeeds, while a deliberately introduced conflict refuses.
    assert completed.returncode == 0, (completed.stdout + completed.stderr).decode()


def _tools_locator(root: Path, *, julia: bool) -> tuple[Path, dict[str, str]]:
    host = Path(sys.executable).resolve(strict=True)
    document = {"git_executable": str(host), "schema": "kamerton.coverage-test-tools/v1"}
    if julia:
        document["julia_executable"] = str(host)
    receipt = root / "build/coverage/tmp/test-tools.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_bytes(canonical_json_bytes(dict(document)))
    return receipt, document


@pytest.mark.parametrize("julia", (False, True), ids=("git-only", "git-and-julia"))
def test_should_select_exact_git_when_closed_benchmark_fixture_reads_supported_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, julia: bool
) -> None:
    # Given: canonical local locator bytes and no ambient PATH discovery.
    _receipt, document = _tools_locator(tmp_path, julia=julia)
    monkeypatch.setattr(fixture_git_support, "_REPOSITORY_ROOT", tmp_path)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    # When: the actual fake-repository setup selects its Git command.
    observed = benchmark_support._git_executable()
    # Then: supported optional Julia does not substitute or relax the Git binding.
    assert str(observed) == document["git_executable"]


@pytest.mark.parametrize(
    ("mutation", "expected_pattern"),
    (
        pytest.param("unknown", "schema is invalid", id="unknown"),
        pytest.param("relative", "not a resolved binary", id="relative"),
        pytest.param("symlink", "not a resolved binary", id="symlink"),
        pytest.param("malformed", "staged git locator JSON is invalid", id="malformed"),
    ),
)
def test_should_refuse_locator_when_closed_benchmark_fixture_has_invalid_host_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str, expected_pattern: str
) -> None:
    # Given: one defect in otherwise supported Git+Julia local locator bytes.
    receipt, document = _tools_locator(tmp_path, julia=True)
    if mutation == "unknown":
        document["unknown_executable"] = document["git_executable"]
    elif mutation == "relative":
        document["julia_executable"] = "julia"
    elif mutation == "symlink":
        alias = tmp_path / "alias"
        alias.symlink_to(document["julia_executable"])
        document["julia_executable"] = str(alias)
    payload = b"{" if mutation == "malformed" else canonical_json_bytes(dict(document))
    receipt.write_bytes(payload)
    monkeypatch.setattr(fixture_git_support, "_REPOSITORY_ROOT", tmp_path)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    # When: benchmark fixture setup consumes every field without PATH fallback.
    with pytest.raises(ValueError, match=expected_pattern):
        benchmark_support._git_executable()
    # Then: the retained input remains malformed rather than being rewritten into acceptance.
    assert receipt.read_bytes() == payload


def test_should_preserve_normal_lookup_when_benchmark_fixture_has_no_closed_locator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: ordinary PATH discovery with no local receipt dependency.
    host = Path(sys.executable).resolve(strict=True)
    monkeypatch.setattr(shutil, "which", lambda _name: str(host))
    # When: benchmark fixture setup selects its command.
    observed = benchmark_support._git_executable()
    # Then: the exact discovered host remains the ordinary development behavior.
    assert observed == host
    assert not (tmp_path / "build/coverage/tmp/test-tools.json").exists()


def test_should_reject_unsafe_nodes_when_authenticated_paths_are_traversed(
    tmp_path: Path,
) -> None:
    # Given: relative, empty, linked, duplicate, and multiply-linked filesystem nodes.
    with pytest.raises(BenchmarkError) as relative_error:
        open_authenticated_directory(Path("relative"))
    parent = os.open(tmp_path, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        with pytest.raises(BenchmarkError) as empty_error:
            open_parent_at(parent, (), create=False)
        write_new_at(parent, "created.json", b"{}")
        with pytest.raises(BenchmarkError) as duplicate_error:
            write_new_at(parent, "created.json", b"{}")
        (tmp_path / "target").write_bytes(b"target")
        (tmp_path / "linked").symlink_to("target")
        assert exists_at(parent, "linked") is True
        with pytest.raises(BenchmarkError) as traversal_error:
            open_directory_at(parent, ("target",), create=False)
    finally:
        os.close(parent)
    original = tmp_path / "original"
    alias = tmp_path / "alias"
    original.write_bytes(b"content")
    os.link(original, alias)
    with pytest.raises(BenchmarkError) as read_error:
        read_regular_file(original)
    descriptor = os.open(original, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        with pytest.raises(BenchmarkError) as identity_error:
            descriptor_identity(descriptor)
    finally:
        os.close(descriptor)

    # When: canonical relative and artifact-path rules receive adjacent invalid forms.
    relative_path_errors = []
    for value in ("", "/absolute", "parent/../escape", "./local"):
        with pytest.raises(BenchmarkError) as caught_error:
            validate_relative_path(value, "fixture")
        relative_path_errors.append(caught_error.value.code)
    with pytest.raises(BenchmarkError) as artifact_shape_error:
        validate_artifact_path("../escape", "artifact", 2, 20)
    with pytest.raises(BenchmarkError) as artifact_bound_error:
        validate_artifact_path("one/two/three", "artifact", 2, 20)

    # Then: each failure stays within the public benchmark refusal taxonomy.
    assert relative_error.value.code == "BENCH_STATE_ROOT"
    assert empty_error.value.code == "BENCH_PATH"
    assert duplicate_error.value.code == "BENCH_FILE_CREATE"
    assert traversal_error.value.code == "BENCH_STATE_ROOT"
    assert read_error.value.code == "BENCH_FILE_READ"
    assert identity_error.value.code == "BENCH_FILE_IDENTITY"
    assert relative_path_errors == ["BENCH_PATH"] * 4
    assert artifact_shape_error.value.code == "BENCH_ARTIFACT_PATH"
    assert artifact_bound_error.value.code == "BENCH_ARTIFACT_PATH"


def test_should_reject_malformed_values_when_json_contract_is_evaluated(
    tmp_path: Path,
) -> None:
    # Given: inputs adjacent to every outer JSON encoding and identity boundary.
    malformed = (
        (b"x" * (MAXIMUM_JSON_BYTES + 1), "BENCH_JSON_SIZE"),
        (codecs.BOM_UTF8 + b"{}", "BENCH_JSON_ENCODING"),
        (b"\xff", "BENCH_JSON_INVALID"),
        (b"[]", "BENCH_JSON_OBJECT"),
        (b'{"duplicate":1,"duplicate":2}', "BENCH_JSON_INVALID"),
        (b'{"value":NaN}', "BENCH_JSON_INVALID"),
        (b'{"value":1e999}', "BENCH_JSON_INVALID"),
    )

    # When: parsing, canonicality, scalar types, streams, and pointers are checked.
    observed_codes = []
    for serialized, expected_code in malformed:
        with pytest.raises(BenchmarkError) as caught_error:
            parse_json_bytes(serialized, "fixture")
        observed_codes.append(caught_error.value.code)
        assert caught_error.value.code == expected_code
    noncanonical = tmp_path / "noncanonical.json"
    noncanonical.write_bytes(b'{"value": 1}\n')
    with pytest.raises(BenchmarkError) as canonical_error:
        load_json(noncanonical, "fixture", canonical=True)
    with pytest.raises(BenchmarkError) as fields_error:
        require_exact_fields({"extra": True}, frozenset({"required"}), "fixture")
    type_operations = (
        lambda: require_string(None, "string"),
        lambda: require_integer(True, 0, 1, "integer"),
        lambda: require_object([], "object"),
        lambda: require_array({}, "array"),
    )
    for operation in type_operations:
        with pytest.raises(BenchmarkError) as type_error:
            operation()
        assert type_error.value.code == "BENCH_SCHEMA_TYPE"
    valid_stream = benchmark_support.write_stream_in_directory(tmp_path, b"content")
    assert "base64" not in valid_stream
    assert verify_stream_record(tmp_path, valid_stream, "stream") == b"content"
    for value, expected_code, expected_pattern in (
        ({**valid_stream, "base64": "Y29udGVudA=="}, "BENCH_SCHEMA_FIELDS", "fields differ"),
        ({**valid_stream, "path": "../escape.bin"}, "BENCH_STREAM_IDENTITY", "path differs"),
        ({**valid_stream, "byte_count": 8}, "BENCH_STREAM_IDENTITY", "size differs"),
    ):
        with pytest.raises(BenchmarkError, match=expected_pattern) as stream_err:
            verify_stream_record(tmp_path, value, "stream")
        assert stream_err.value.code == expected_code
    with pytest.raises(BenchmarkError) as pointer_shape_error:
        resolve_json_pointer({"items": [1]}, "items/0")
    with pytest.raises(BenchmarkError) as pointer_lookup_error:
        resolve_json_pointer({"items": [1]}, "/items/not-an-index")
    executable = tmp_path / "not-executable"
    executable.write_bytes(canonical_json_bytes({"value": 1}))
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        executable_verified = verify_executable_descriptor(descriptor, "0" * 64)
    finally:
        os.close(descriptor)

    # Then: malformed forms are rejected and an unexecutable descriptor never authenticates.
    assert canonical_error.value.code == "BENCH_JSON_CANONICAL"
    assert fields_error.value.code == "BENCH_SCHEMA_FIELDS"
    assert pointer_shape_error.value.code == "BENCH_JSON_POINTER"
    assert pointer_lookup_error.value.code == "BENCH_JSON_POINTER"
    assert executable_verified is False


def test_should_preserve_child_directory_when_parent_path_is_replaced(tmp_path: Path) -> None:
    # Given: an owned directory whose public name is renamed and replaced after authentication.
    original, retained = tmp_path / "owned", tmp_path / "retained"
    parent = FileStore(original)
    original.rename(retained)
    original.mkdir()
    # When: the child is opened through the owned parent descriptor and outlives the parent.
    child = parent.child_store(parent.root / "probe")
    parent.close()
    try:
        child.create_once_bytes(child.root / "record", b"owned evidence")
    finally:
        child.close()
    # Then: writes remain in the original authenticated inode, not the replacement pathname.
    assert (retained / "probe/record").read_bytes() == b"owned evidence"
    assert list(original.iterdir()) == []


@pytest.mark.parametrize(
    "fault,code",
    [
        pytest.param("outside", "BENCH_PATH", id="external-path"),
        pytest.param("foreign", "BENCH_PATH", id="foreign-owned-descriptor"),
        pytest.param("escape", "BENCH_PATH", id="parent-traversal"),
        pytest.param("symlink", "BENCH_STATE_ROOT", id="symlink-child"),
    ],
)
def test_should_refuse_child_storage_when_path_is_not_owned_nofollow_directory(
    tmp_path: Path, fault: str, code: str
) -> None:
    # Given: two independent stores and an existing directory outside the selected owner.
    parent, foreign = FileStore(tmp_path / "owned"), FileStore(tmp_path / "foreign")
    outside = tmp_path / "outside"
    outside.mkdir()
    paths = {
        "outside": outside,
        "foreign": foreign.root / "probe",
        "escape": parent.root / "../outside",
        "symlink": parent.root / "linked",
    }
    (parent.root / "linked").symlink_to(outside, target_is_directory=True)
    # When: child storage is requested without permission to follow or escape the owner.
    try:
        with pytest.raises(BenchmarkError) as failure:
            parent.child_store(paths[fault])
    finally:
        parent.close()
        foreign.close()
    # Then: no external directory is written and the specific path refusal remains authoritative.
    assert failure.value.code == code
    assert list(outside.iterdir()) == []


def test_should_refuse_procfs_spelling_when_external_storage_has_no_owner(tmp_path: Path) -> None:
    # Given: an owned directory whose procfs spelling is not an external authenticated root.
    owner = FileStore(tmp_path / "owned")
    # When: the ordinary external constructor receives that symlinked pathname without an owner.
    try:
        with pytest.raises(BenchmarkError) as failure:
            FileStore(owner.root)
    finally:
        owner.close()
    # Then: only explicit owned-child access works; arbitrary procfs paths are still refused.
    assert failure.value.code == "BENCH_STATE_ROOT"
    assert isinstance(failure.value.__cause__, OSError)
