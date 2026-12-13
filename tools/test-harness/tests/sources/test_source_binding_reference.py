"""New existing-custody carrier controls; no engine or session is executed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, canonical_json_bytes
from kamerton_benchmark.runtime.source_binding import (
    SOURCE_BINDING_ARTIFACT_PATH,
    SOURCE_BINDING_REFERENCE_VARIABLE,
    bound_source_environment,
    source_projection,
)
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.store import FileStore

_SMALL_ENVIRONMENT_BYTES = 4096


def _projection(*, large: bool = False) -> JsonObject:
    return {
        "source_commit": None,
        "source_tree": "a" * 40,
        "source_object_format": "sha1",
        "source_input_paths": [
            f"src/fixture/{ordinal:06d}/" + "source_component_" * 5 + "/entry.py"
            for ordinal in range(1600 if large else 1)
        ],
        "spec_versions": {"graph": "fixture_graph_v1"},
        "file_format_versions": {"tensorpack": "fixture_tensorpack_v1"},
        "protocol_versions": {"engine": "fixture_protocol_v1"},
    }


def test_should_transport_a_large_projection_when_the_owned_artifact_exceeds_the_environment_limit(
    tmp_path: Path,
) -> None:
    # Given: a synthetic captured projection too large for Linux's single environment-string limit.
    binding = _projection(large=True)
    payload = canonical_json_bytes(source_projection(binding))
    assert len(payload) > 128 * 1024
    store = FileStore(tmp_path / "owned-sample")
    try:
        path = store.root / SOURCE_BINDING_ARTIFACT_PATH
        store.create_once_json(path, source_projection(binding))
        reference = file_record(store.root, path)
        # When: the standard retained-file triple is attached after custody materializes it.
        environment = bound_source_environment({}, binding, source_binding_reference=reference)
        # Then: a small locator preserves all bytes without compression or a new source hash.
        encoded = environment[SOURCE_BINDING_REFERENCE_VARIABLE]
        assert len(encoded.encode()) < _SMALL_ENVIRONMENT_BYTES
        assert json.loads(encoded) == reference
        assert path.read_bytes() == payload
        assert reference["byte_count"] == len(payload)
        assert "KAMERTON_SOURCE_BINDING_JSON" not in environment
    finally:
        store.close()


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("basename", id="foreign-artifact-basename"),
        pytest.param("length", id="wrong-retained-byte-count"),
        pytest.param("hash", id="wrong-retained-artifact-hash"),
        pytest.param("extra", id="unknown-reference-field"),
        pytest.param("text-length", id="noninteger-retained-length"),
        pytest.param("caller", id="conflicting-private-environment-claim"),
    ],
)
def test_should_refuse_a_foreign_locator_when_the_retained_projection_is_bound(
    tmp_path: Path,
    fault: str,
) -> None:
    # Given: a FileStore artifact and independently supplied fixture projection.
    binding = _projection()
    store = FileStore(tmp_path / "owned-sample")
    try:
        path = store.root / SOURCE_BINDING_ARTIFACT_PATH
        store.create_once_json(path, source_projection(binding))
        reference = file_record(store.root, path)
        environment: dict[str, str] = {}
        if fault == "basename":
            reference["path"] = "../source-binding.json"
        elif fault == "length":
            reference["byte_count"] = int(str(reference["byte_count"])) + 1
        elif fault == "hash":
            reference["sha256"] = "b" * 64
        elif fault == "extra":
            reference["source_tree"] = "b" * 40
        elif fault == "text-length":
            reference["byte_count"] = str(reference["byte_count"])
        else:
            environment[SOURCE_BINDING_REFERENCE_VARIABLE] = "unverified-caller-locator"
        # When: a caller changes the basename, length, digest, shape or private transport claim.
        # Then: no locator replaces captured identity or exact artifact authentication.
        with pytest.raises(BenchmarkError) as caught:
            bound_source_environment(environment, binding, source_binding_reference=reference)
        assert caught.value.code == "BENCH_ENGINE_SOURCE"
    finally:
        store.close()


def test_should_claim_no_warm_artifact_when_an_ordinary_invocation_has_no_custody() -> None:
    # Given: an ordinary non-session invocation, not a warm child with FileStore custody.
    binding = _projection()
    # When: the existing default source transport is prepared without an artifact reference.
    environment = bound_source_environment({"LC_ALL": "C.UTF-8"}, binding)
    # Then: it claims no absent artifact, and an unauthenticated caller locator remains refused.
    assert environment == {"LC_ALL": "C.UTF-8", "KAMERTON_SOURCE_TREE": "a" * 40}
    with pytest.raises(BenchmarkError):
        bound_source_environment({SOURCE_BINDING_REFERENCE_VARIABLE: "unowned.json"}, binding)
