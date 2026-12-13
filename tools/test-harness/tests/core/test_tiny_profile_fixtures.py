"""Custody and refusal tests for checksum-named tiny training profile binary fixtures."""

from __future__ import annotations

import copy
import os
import shutil
from pathlib import Path

import pytest
from benchmark_support import tiny_dotnet_cell
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.ordinary.ordinary_train import INITIAL_ROLES
from kamerton_benchmark.storage.store import FileStore
from ordinary_preparation_support import (
    PROFILE,
    materialize_diagnostic_workload,
    prepare_sample,
    prepare_training,
    tiny_fixture_bytes,
)

_ROOT = Path(__file__).resolve().parents[4]
_EXPECTED_SOURCE_LITERALS = (
    "src/dotnet/Kamerton.Educational.Tests/Forward/ForwardOperationTestContext.cs:89,95"
)
_TINY_FIXTURE_BYTES = 144
_SAMPLE_BYTES = b"kamerton_tpk_sample_bytes"
_SAMPLE_SHA = sha256_bytes(_SAMPLE_BYTES)


def _copy_profile_tree(root: Path) -> Path:
    profile_path = root / PROFILE
    profile_path.parent.mkdir(parents=True)
    source = _ROOT / PROFILE
    profile_path.write_bytes(source.read_bytes())
    shutil.copytree(source.parent / "fixtures", profile_path.parent / "fixtures")
    return profile_path


class _RefuseWorker:
    """Fail immediately if invalid fixture custody ever reaches worker execution."""

    def execute(
        self, relative_work_directory: str, timeout_seconds: int, operation: str = "capabilities"
    ) -> JsonObject:
        raise AssertionError(
            f"invalid tiny fixture reached {operation} in {relative_work_directory} "
            f"with {timeout_seconds}s timeout"
        )


def test_should_verify_committed_checksum_named_binary_fixtures_when_profile_is_loaded() -> None:
    # Given: the committed tiny ordinary training profile and its sibling binary .tpk fixtures.
    profile_path = _ROOT / PROFILE
    profile = load_json(profile_path, "committed tiny profile")
    fixtures = require_object(profile["fixtures"], "fixtures")

    # When: loading both input and target operands through the descriptor-verified reader.
    loaded = {role: tiny_fixture_bytes(profile_path, profile, role) for role in ("input", "target")}

    # Then: source_literals matches, fixtures reference binary packs without base64,
    # and both 144-byte packs verify.
    assert profile["source_literals"] == _EXPECTED_SOURCE_LITERALS
    assert set(fixtures) == {"input", "target"}
    for role, payload in loaded.items():
        entry = require_object(fixtures[role], role)
        digest = sha256_bytes(payload)
        assert set(entry) == {"byte_count", "path", "sha256"}
        assert "base64" not in entry
        assert entry["byte_count"] == len(payload) == _TINY_FIXTURE_BYTES
        assert entry["sha256"] == digest
        assert entry["path"] == f"fixtures/{digest}.tpk"
        assert payload.startswith(b"kamerton_tpk")


@pytest.mark.parametrize(
    ("fixture_entry", "expected_code", "expected_match"),
    (
        (
            {
                "base64": "a2FtZXJ0b25fdHBr",
                "byte_count": len(_SAMPLE_BYTES),
                "sha256": _SAMPLE_SHA,
            },
            "BENCH_SCHEMA_FIELDS",
            "tiny fixture fields differ",
        ),
        (
            {
                "base64": "a2FtZXJ0b25fdHBr",
                "byte_count": len(_SAMPLE_BYTES),
                "path": f"fixtures/{_SAMPLE_SHA}.tpk",
                "sha256": _SAMPLE_SHA,
            },
            "BENCH_SCHEMA_FIELDS",
            "tiny fixture fields differ",
        ),
        (
            {
                "byte_count": len(_SAMPLE_BYTES),
                "path": f"fixtures/{_SAMPLE_SHA}.tpk",
                "sha256": "Z" * 64,
            },
            "BENCH_PROFILE_DIGEST",
            "invalid digest for tiny fixture sha256",
        ),
        (
            {
                "byte_count": 0,
                "path": f"fixtures/{_SAMPLE_SHA}.tpk",
                "sha256": _SAMPLE_SHA,
            },
            "BENCH_SCHEMA_TYPE",
            "tiny fixture byte_count must be an integer in",
        ),
        (
            {
                "byte_count": MAXIMUM_JSON_BYTES + 1,
                "path": f"fixtures/{_SAMPLE_SHA}.tpk",
                "sha256": _SAMPLE_SHA,
            },
            "BENCH_SCHEMA_TYPE",
            "tiny fixture byte_count must be an integer in",
        ),
        (
            {
                "byte_count": True,
                "path": f"fixtures/{_SAMPLE_SHA}.tpk",
                "sha256": _SAMPLE_SHA,
            },
            "BENCH_SCHEMA_TYPE",
            "tiny fixture byte_count must be an integer in",
        ),
        (
            {
                "byte_count": len(_SAMPLE_BYTES),
                "path": "",
                "sha256": _SAMPLE_SHA,
            },
            "BENCH_SCHEMA_TYPE",
            "tiny fixture path must be a nonempty string",
        ),
        (
            {
                "byte_count": len(_SAMPLE_BYTES),
                "path": f"../{_SAMPLE_SHA}.tpk",
                "sha256": _SAMPLE_SHA,
            },
            "BENCH_PROFILE_DIGEST",
            "tiny fixture path differs from sha256",
        ),
    ),
    ids=(
        "inline_base64_only",
        "extra_inline_base64_field",
        "invalid_sha256_digest",
        "zero_byte_count",
        "declared_byte_count_exceeds_budget",
        "boolean_byte_count",
        "empty_path",
        "traversal_path_differs_from_sha256",
    ),
)
def test_should_refuse_inline_base64_or_malformed_fixture_entries_when_parsed(
    tmp_path: Path,
    fixture_entry: JsonObject,
    expected_code: str,
    expected_match: str,
) -> None:
    # Given: a profile directory and one malformed or inline-base64 fixture descriptor.
    profile_path = tmp_path / PROFILE
    profile_path.parent.mkdir(parents=True)
    profile: JsonObject = {"fixtures": {"input": fixture_entry}}

    # When: reading the malformed fixture descriptor.
    with pytest.raises(BenchmarkError, match=expected_match) as caught:
        tiny_fixture_bytes(profile_path, profile, "input")

    # Then: parsing fails closed with the exact expected code and refusal text.
    assert caught.value.code == expected_code


def test_should_refuse_hostile_or_tampered_fixture_files_when_verified(
    tmp_path: Path,
) -> None:
    # Given: a copied tiny profile tree with valid checksum-named binary fixtures.
    profile_path = _copy_profile_tree(tmp_path / "repo")
    profile = load_json(profile_path, "copied tiny profile")
    entry = require_object(require_object(profile["fixtures"], "fixtures")["input"], "input")
    fixture_file = profile_path.parent / str(entry["path"])
    original = fixture_file.read_bytes()

    # When: planting directory symlink, missing/linked fixtures dir, and hostile or tampered files.
    linked_parent = tmp_path / "linked-profiles"
    linked_parent.symlink_to(profile_path.parent)
    with pytest.raises(BenchmarkError, match="tiny profile directory is unreadable") as bad_parent:
        tiny_fixture_bytes(linked_parent / profile_path.name, profile, "input")

    tampered = bytes([original[0] ^ 0xFF]) + original[1:]
    fixture_file.write_bytes(tampered)
    with pytest.raises(BenchmarkError, match="tiny fixture digest differs") as same_len_err:
        tiny_fixture_bytes(profile_path, profile, "input")

    fixture_file.write_bytes(original[:-1])
    with pytest.raises(BenchmarkError, match="tiny fixture size differs") as size_err:
        tiny_fixture_bytes(profile_path, profile, "input")

    fixture_file.write_bytes(b"")
    os.truncate(fixture_file, MAXIMUM_JSON_BYTES + 1)
    with pytest.raises(BenchmarkError, match="tiny fixture exceeds byte budget") as budget_err:
        tiny_fixture_bytes(profile_path, profile, "input")

    fixture_file.write_bytes(original)
    alias = tmp_path / "hardlink-alias.tpk"
    os.link(fixture_file, alias)
    with pytest.raises(BenchmarkError, match="single-link regular file") as hardlink_err:
        tiny_fixture_bytes(profile_path, profile, "input")
    alias.unlink()

    fixture_file.unlink()
    os.mkfifo(fixture_file)
    with pytest.raises(BenchmarkError, match="single-link regular file") as fifo_err:
        tiny_fixture_bytes(profile_path, profile, "input")

    fixture_file.unlink()
    outside_file = tmp_path / "outside.tpk"
    outside_file.write_bytes(original)
    fixture_file.symlink_to(outside_file)
    with pytest.raises(BenchmarkError, match="tiny fixture file is unreadable") as symlink_file:
        tiny_fixture_bytes(profile_path, profile, "input")

    fixture_file.unlink()
    with pytest.raises(BenchmarkError, match="tiny fixture file is unreadable") as missing_file:
        tiny_fixture_bytes(profile_path, profile, "input")

    fixtures_dir = profile_path.parent / "fixtures"
    outside_dir = tmp_path / "outside-fixtures"
    shutil.move(str(fixtures_dir), str(outside_dir))
    with pytest.raises(BenchmarkError, match="tiny fixture directory is unreadable") as missing_dir:
        tiny_fixture_bytes(profile_path, profile, "input")
    fixtures_dir.symlink_to(outside_dir)
    with pytest.raises(BenchmarkError, match="tiny fixture directory is unreadable") as linked_dir:
        tiny_fixture_bytes(profile_path, profile, "input")

    # Then: every hostile directory/file node, budget overflow, and tamper fails closed.
    for failure in (
        bad_parent,
        same_len_err,
        size_err,
        budget_err,
        hardlink_err,
        fifo_err,
        symlink_file,
        missing_file,
        missing_dir,
        linked_dir,
    ):
        assert failure.value.code == "BENCH_PROFILE_DIGEST"


def test_should_refuse_tampered_fixtures_when_preparation_or_materialization_runs(
    tmp_path: Path,
) -> None:
    # Given: a copied tiny profile tree whose input .tpk has a same-length byte tamper.
    repo = tmp_path / "repo"
    profile_path = _copy_profile_tree(repo)
    profile = load_json(profile_path, "copied tiny profile")
    input_entry = require_object(require_object(profile["fixtures"], "fixtures")["input"], "input")
    fixture_file = profile_path.parent / str(input_entry["path"])
    original = fixture_file.read_bytes()
    tampered = bytes([original[0] ^ 0xFF]) + original[1:]
    fixture_file.write_bytes(tampered)
    cell = tiny_dotnet_cell(_ROOT)
    store = FileStore(tmp_path / "state")
    try:
        # When: invoking prepare_training, materialize_diagnostic_workload, and prepare_sample.
        bundle = store.create_directory(Path("bundle"))
        with pytest.raises(BenchmarkError, match="tiny fixture digest differs") as prep_err:
            prepare_training(repo, store, bundle, cell, _RefuseWorker())
        assert not (bundle / "profile.json").exists()

        with pytest.raises(BenchmarkError, match="tiny fixture digest differs") as mat_err:
            materialize_diagnostic_workload(repo, store, Path("diag"), step_count=20)
        assert not (store.root / "diag").exists()

        sample_bundle = store.create_directory(Path("sample-bundle"))
        store.create_once_json(sample_bundle / "profile.json", copy.deepcopy(profile))
        init_outputs = sample_bundle / "preparation/outputs"
        init_outputs.mkdir(parents=True)
        init_records: list[JsonValue] = []
        for initial_name in INITIAL_ROLES.values():
            (init_outputs / initial_name).write_bytes(b"{}")
            init_records.append(
                {
                    "name": initial_name,
                    "path": f"outputs/{initial_name}",
                    "contract_id": "kamerton:engine_protocol:1.0",
                    "media_type": "application/json",
                }
            )
        store.create_once_json(init_outputs / "report.json", {"outputs": init_records})
        shutil.copytree(_ROOT / "benchmarks/profiles/fixtures", sample_bundle / "fixtures")
        clean_sample = store.create_directory(Path("sample-bundle/samples/s0/inputs")).parent
        assert prepare_sample(store, sample_bundle, clean_sample, cell, ("req-0", "A")) == 1
        (sample_bundle / str(input_entry["path"])).write_bytes(tampered)
        sample_dir = store.create_directory(Path("sample-bundle/samples/s1/inputs")).parent
        with pytest.raises(BenchmarkError, match="tiny fixture digest differs") as sample_err:
            prepare_sample(store, sample_bundle, sample_dir, cell, ("req-1", "A"))
    finally:
        store.close()

    # Then: all three live callers refuse the tampered checksum-named binary fixture.
    assert (
        prep_err.value.code == mat_err.value.code == sample_err.value.code == "BENCH_PROFILE_DIGEST"
    )
