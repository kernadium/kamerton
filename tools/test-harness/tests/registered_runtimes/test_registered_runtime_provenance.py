"""Route-specific Julia runtime provenance controls; source-only, no Julia or GPU process."""

from __future__ import annotations

import copy
import os
import shutil
import sys
import tomllib
from pathlib import Path

import pytest
from benchmark_measurement_support import reference
from benchmark_registered_runtime_support import (
    REACTANT_MANIFEST,
    registered_repository,
    retained_binding,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_inputs import _captured_references
from kamerton_benchmark.measurement.measurement_routes import runtime_input_closure
from kamerton_benchmark.runtime.registered_runtime import (
    capture_registered_runtime,
    registered_runtime_source_paths,
    verify_registered_runtime_binding,
)
from kamerton_benchmark.runtime.route_inputs import BINARY_REPLAY_SCOPE
from kamerton_benchmark.runtime.runtime_identity import RuntimeQuery
from kamerton_benchmark.runtime.source_binding import source_projection
from measurement.test_benchmark_measurement_build import located_source_git as source_git_fixture

from registered_runtimes.registered_runtime_gpu_support import gpu_observation

_ROOT = Path(__file__).resolve().parents[4]
_JULIA_TEMPLATE = "src/julia/Kamerton/bin/kamerton-engine-julia.in"
_JULIA_ENTRY = "build/bin/kamerton-engine-julia"
_UNBOUND_MANIFEST = "build/unbound-manifest/Manifest.toml"
registered_source_git = source_git_fixture


def _write_unbound_manifest(root: Path) -> Path:
    manifest = root / _UNBOUND_MANIFEST
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        '[[deps.Kamerton]]\nuuid="shared-control"\nversion="0.1.0"\n'
        '[[deps.ForeignControl]]\nuuid="foreign-control"\nversion="0.1.0"\n',
        encoding="utf-8",
    )
    return manifest


def _real_cpu_execution() -> JsonObject:
    return {
        "engine_id": "julia",
        "backend_id": "cpu_blas",
        "provider_id": "julia_project_owned_blas",
        "device_id": "cpu",
        "target_id": "native",
    }


def _copy_real_file(destination_root: Path, relative: str) -> None:
    target = destination_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_ROOT / relative, target)


def _route_binding(query: RuntimeQuery, producer: JsonObject, identity: JsonObject) -> JsonObject:
    launcher = require_object(identity["launcher"], "launcher")
    execution = require_object(query.execution, "execution")
    entry = query.interpreter.relative_to(query.root).as_posix()
    runtime_identity_path = query.root / "build/runtime-identity.json"
    runtime_identity_path.write_bytes(canonical_json_bytes(identity))
    runtime_inputs = runtime_input_closure(
        query.root,
        query.engine_id,
        [reference(query.root, "build/runtime-identity.json")],
        execution=execution,
    )
    return {
        "repository_root": str(query.root),
        "engine_id": query.engine_id,
        "requested_execution": execution,
        **source_projection(identity),
        "argv": [str(query.interpreter)],
        "environment": dict(query.environment),
        "runtime_inputs": runtime_inputs,
        "build_outputs": [reference(query.root, entry)],
        "producer_identity_sha256": sha256_bytes(canonical_json_bytes(producer)),
        "build_commands": [["/bin/true", "--release"]],
        "build_configuration": {"runtime_identity": identity},
        "executable_sha256": launcher["sha256"],
        "executable_byte_count": launcher["byte_count"],
    }


def _real_cpu_probe_fixture(
    tmp_path: Path, execution: JsonObject, required_sources: tuple[str, ...]
) -> tuple[RuntimeQuery, JsonObject, JsonObject]:
    for relative in ("spec/julia-package-layout.json", _JULIA_TEMPLATE, *required_sources):
        _copy_real_file(tmp_path, relative)
    entry = tmp_path / _JULIA_ENTRY
    entry.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tmp_path / _JULIA_TEMPLATE, entry)
    entry.chmod(0o755)
    host = tmp_path / "build/host/julia"
    host.parent.mkdir(parents=True)
    host.symlink_to(Path(sys.executable).resolve())
    source: JsonObject = {
        "source_commit": "a" * 40,
        "source_tree": "b" * 40,
        "source_object_format": "sha1",
        "source_input_paths": [_JULIA_TEMPLATE],
        "spec_versions": {"graph": "v1"},
        "file_format_versions": {"tensorpack": "v1"},
        "protocol_versions": {"engine": "v1"},
    }
    producer: JsonObject = {
        "implementation": {
            "projection_id": "julia",
            "family_id": "julia",
            "engine_id": "julia",
            "registered": True,
        },
        "source": {
            "commit": source["source_commit"],
            "tree": source["source_tree"],
            "roots": ["src/julia/Kamerton"],
        },
        "toolchain": [{"name": "julia", "version": "1.13.3"}],
        "dependency_locks": {
            "files": [
                {
                    "path": REACTANT_MANIFEST,
                    "sha256": sha256_bytes((tmp_path / REACTANT_MANIFEST).read_bytes()),
                }
            ],
            "absence_reason": None,
        },
        "build_artifacts": {"files": [], "absence_reason": "in-process compilation"},
    }
    query = RuntimeQuery(
        tmp_path,
        entry,
        "julia",
        {
            "PATH": str(host.parent) + os.pathsep + os.environ.get("PATH", ""),
            "OPENBLAS_NUM_THREADS": "1",
        },
        execution=execution,
    )
    return query, producer, source


@pytest.mark.parametrize(
    ("backend", "provider"),
    [
        pytest.param("cpu_blas", "julia_project_owned_blas", id="openblas"),
        pytest.param("reactant_xla", "reactant_project_owned_cpu_optimizer", id="reactant-cpu"),
    ],
)
def test_should_bind_actual_cpu_launcher_identity_and_sources_when_real_repository_files_are_used(
    tmp_path: Path,
    backend: str,
    provider: str,
) -> None:
    # Given: the committed layout, launcher template, Reactant Manifest and host extension sources.
    execution = _real_cpu_execution() | {"backend_id": backend, "provider_id": provider}
    required_sources = registered_runtime_source_paths(_ROOT, "julia", execution)
    assert REACTANT_MANIFEST in required_sources
    assert "src/julia/Kamerton/Project.toml" in required_sources
    assert "src/julia/Kamerton/bin/julia.jl" in required_sources
    assert all(
        path.startswith("src/julia/Kamerton/")
        for path in required_sources
        if path.startswith("src/julia/")
    )
    assert "src/julia/Kamerton/ext/KamertonEnzymeExt.jl" in required_sources
    assert "src/julia/Kamerton/ext/compute/enzyme_cpu_rules.jl" in required_sources
    query, producer, source = _real_cpu_probe_fixture(tmp_path, execution, required_sources)
    # When: capture and binding validation run against the real launcher and package descriptors.
    identity = capture_registered_runtime(query, producer, source)
    binding = _route_binding(query, producer, identity)
    verify_registered_runtime_binding(tmp_path, binding, identity)
    # Then: only the package loaded by the unified launcher comes from its bound Manifest.
    julia_package_version = str(
        tomllib.loads((_ROOT / "src/julia/Kamerton/Project.toml").read_text(encoding="utf-8"))[
            "version"
        ]
    )
    assert identity["packages"] == [
        {
            "name": "Kamerton",
            "uuid": "74d842d5-42a7-4f1e-9ed8-6827a64f8740",
            "version": julia_package_version,
        },
    ]


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("substituted-only", id="unbound-manifest-only"),
        pytest.param("appended-inactive", id="reactant-plus-unbound-manifest"),
    ],
)
def test_should_refuse_unbound_manifest_when_cpu_identity_is_captured_or_validated(
    tmp_path: Path, registered_source_git: None, mode: str
) -> None:
    del registered_source_git
    # Given: a valid OpenBLAS route and a hashed unbound Manifest in its lock roster.
    query, cell, producer, identity = registered_repository(tmp_path)
    unbound_manifest = _write_unbound_manifest(query.root)
    unbound_lock: JsonObject = {
        "path": _UNBOUND_MANIFEST,
        "sha256": sha256_bytes(unbound_manifest.read_bytes()),
    }
    mutated_producer = copy.deepcopy(producer)
    locks = require_object(mutated_producer["dependency_locks"], "locks")
    locks["files"] = (
        [unbound_lock]
        if mode == "substituted-only"
        else [*require_array(locks["files"], "files"), unbound_lock]
    )
    mutated_identity = copy.deepcopy(identity)
    mutated_identity["producer"] = mutated_producer
    binding = retained_binding(query, cell, mutated_identity)
    binding["producer_identity_sha256"] = sha256_bytes(canonical_json_bytes(mutated_producer))
    # When: capture and binding validation authenticate the CPU route's dependency lock.
    with pytest.raises(BenchmarkError, match="actual route Manifest is not bound") as captured:
        capture_registered_runtime(query, mutated_producer, source_projection(identity))
    with pytest.raises(BenchmarkError, match="actual route Manifest is not bound") as validated:
        verify_registered_runtime_binding(query.root, binding, mutated_identity)
    # Then: an unbound Manifest is refused at both capture and validation.
    assert captured.value.code == validated.value.code == "BENCH_RUNTIME_IDENTITY"


@pytest.mark.parametrize(
    "manifest_body",
    [
        pytest.param("[[deps.Other]]", id="missing-package"),
        pytest.param("[deps.Kamerton]", id="not-an-array"),
        pytest.param("[[deps.Kamerton]]\n[[deps.Kamerton]]", id="duplicate-package"),
        pytest.param('[[deps.Kamerton]]\nuuid="shared-control"', id="missing-version"),
        pytest.param('[[deps.Kamerton]]\nversion="0.1.0"', id="missing-uuid"),
    ],
)
def test_should_refuse_capture_and_replay_when_an_authenticated_package_is_invalid(
    tmp_path: Path, registered_source_git: None, manifest_body: str
) -> None:
    del registered_source_git
    query, cell, producer, identity = registered_repository(tmp_path)
    # Given: a malformed package entry with an authenticated manifest hash.
    manifest = query.root / REACTANT_MANIFEST
    manifest.write_text(manifest_body, encoding="utf-8")
    locks = require_object(producer["dependency_locks"], "locks")
    lock = require_object(require_array(locks["files"], "files")[0], "lock")
    lock["sha256"] = sha256_bytes(manifest.read_bytes())
    identity["producer"] = producer
    binding = retained_binding(query, cell, identity)
    binding["producer_identity_sha256"] = sha256_bytes(canonical_json_bytes(producer))
    # When: capture and replay validate the same manifest bytes.
    with pytest.raises(BenchmarkError, match="package") as capture:
        capture_registered_runtime(query, producer, source_projection(identity))
    with pytest.raises(BenchmarkError, match="package") as replay:
        verify_registered_runtime_binding(query.root, binding, identity)
    # Then: both reject the package for the same reason.
    assert capture.value.code == replay.value.code


def test_should_refuse_binary_role_when_julia_host_extension_is_marked_for_omission(
    tmp_path: Path,
) -> None:
    # Given: a real CPU binding with its parsed host extension relabelled as binary.
    execution = _real_cpu_execution()
    sources = registered_runtime_source_paths(_ROOT, "julia", execution)
    query, producer, source = _real_cpu_probe_fixture(tmp_path, execution, sources)
    identity = capture_registered_runtime(query, producer, source)
    binding = _route_binding(query, producer, identity) | {
        "binary_input_replay_scope": BINARY_REPLAY_SCOPE,
        "layout": {"path": "spec/julia-package-layout.json"},
        "training_profile": reference(tmp_path, REACTANT_MANIFEST),
        "qualification_scenario_inputs": [],
        "qualification": None,
    }
    for value in require_array(binding["runtime_inputs"], "runtime"):
        row = require_object(value, "reference")
        if row["path"] == "src/julia/Kamerton/ext/KamertonEnzymeExt.jl":
            row["role"] = "binary_identity"
    # When: capture reference classification and runtime binding validation inspect runtime inputs.
    with pytest.raises(
        BenchmarkError, match="parsed replay input cannot be binary_identity"
    ) as capture_refusal:
        _captured_references(query.root, binding)
    with pytest.raises(
        BenchmarkError, match="late-loaded source input is not retained"
    ) as binding_refusal:
        verify_registered_runtime_binding(query.root, binding, identity)
    # Then: neither capture retention nor binding replay allows omitting the parsed descriptor.
    assert capture_refusal.value.code == "BENCH_ROUTE_INPUT"
    assert binding_refusal.value.code == "BENCH_RUNTIME_IDENTITY"


def test_should_preserve_reactant_manifest_provenance_when_julia_gpu_route_is_captured_or_validated(
    tmp_path: Path, registered_source_git: None
) -> None:
    del registered_source_git
    # Given: the Reactant GPU route with its own Manifest.
    query, producer, identity, _directory = gpu_observation(tmp_path, "julia")
    gpu_execution = require_object(query.execution, "execution")
    gpu_sources = registered_runtime_source_paths(_ROOT, "julia", gpu_execution)
    assert REACTANT_MANIFEST in gpu_sources
    assert all(
        path.startswith("src/julia/Kamerton/")
        for path in gpu_sources
        if path.startswith("src/julia/")
    )
    binding = _route_binding(query, producer, identity)
    # When: the GPU route captures and validates using its Reactant Manifest, then tries another.
    recaptured = capture_registered_runtime(query, producer, source_projection(identity))
    verify_registered_runtime_binding(query.root, binding, identity)
    assert recaptured == identity
    assert identity["packages"] == [
        {"name": "Kamerton", "uuid": "shared-control", "version": "0.1.0"},
    ]
    unbound_manifest = _write_unbound_manifest(query.root)
    foreign_lock: JsonObject = {
        "path": _UNBOUND_MANIFEST,
        "sha256": sha256_bytes(unbound_manifest.read_bytes()),
    }
    existing_locks = require_array(
        require_object(producer["dependency_locks"], "locks")["files"], "files"
    )
    candidates: tuple[list[JsonValue], ...] = ([foreign_lock], [*existing_locks, foreign_lock])
    for files in candidates:
        substituted = copy.deepcopy(producer)
        require_object(substituted["dependency_locks"], "locks")["files"] = files
        substituted_identity = copy.deepcopy(identity)
        substituted_identity["producer"] = substituted
        substituted_binding = copy.deepcopy(binding)
        substituted_binding["build_configuration"] = {"runtime_identity": substituted_identity}
        substituted_binding["producer_identity_sha256"] = sha256_bytes(
            canonical_json_bytes(substituted)
        )
        with pytest.raises(BenchmarkError, match="actual route Manifest is not bound") as captured:
            capture_registered_runtime(query, substituted, source_projection(identity))
        with pytest.raises(BenchmarkError, match="actual route Manifest is not bound") as validated:
            verify_registered_runtime_binding(query.root, substituted_binding, substituted_identity)
        # Then: the GPU route keeps its Reactant Manifest check and refuses the unbound Manifest.
        assert captured.value.code == validated.value.code == "BENCH_RUNTIME_IDENTITY"
