"""Source-only Julia build/runtime identity controls; no Julia or GPU process."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.adaptive.adaptive_history import engine_byte_identity
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_routes import runtime_input_closure
from kamerton_benchmark.runtime import registered_runtime_probe
from kamerton_benchmark.runtime.registered_runtime import (
    registered_runtime_source_paths,
    require_registered_probe,
)
from kamerton_benchmark.runtime.runtime_identity import RuntimeQuery
from kamerton_benchmark.runtime.source_binding import declared_source_inputs, source_components
from kamerton_smoke.input_ownership import input_consumers

_ROOT = Path(__file__).resolve().parents[4]
_CORE = "src/julia/Kamerton"


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cpu_blas", id="cpu-blas-extension"),
        pytest.param("reactant_xla", id="reactant-extension"),
    ],
)
def test_should_bind_changed_extension_bytes_when_existing_runtime_inputs_are_projected(
    tmp_path: Path, backend: str
) -> None:
    # Given: synthetic source files at the existing registered runtime boundary, not a runtime.
    engine = "julia"
    execution: JsonObject = {"engine_id": engine, "backend_id": backend}
    extension = "src/julia/extension.jl"
    template = "src/julia/launcher.in"
    base = "src/julia/base.bin"
    for path, payload in (
        (extension, b"original extension"),
        (template, b"TEST_ONLY launcher"),
        (base, b"retained base"),
    ):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    layout: JsonObject = {
        "engines": [
            {
                "engine_id": engine,
                "executable": {"build_artifact": "build/bin/unused", "source_template": template},
            }
        ],
        "runtime_source_inputs": {
            engine: {
                name: [extension if name == backend else base]
                for name in ("cpu_blas", "reactant_xla")
            },
        },
    }
    (tmp_path / "spec").mkdir()
    (tmp_path / "spec/julia-package-layout.json").write_bytes(canonical_json_bytes(layout))
    references: list[JsonValue] = [
        {
            "path": base,
            "byte_count": len(b"retained base"),
            "sha256": sha256_bytes(b"retained base"),
        }
    ]
    first = runtime_input_closure(tmp_path, engine, references, execution=execution)
    # When: one consumed extension byte changes, without changing binary/build/source-tree claims.
    (tmp_path / extension).write_bytes(b"changed! extension")
    with pytest.raises(BenchmarkError, match="digest differs"):
        runtime_input_closure(tmp_path, engine, first, execution=execution)
    second = runtime_input_closure(tmp_path, engine, references, execution=execution)

    def identity(inputs: list[JsonValue]) -> JsonObject:
        return engine_byte_identity(
            {
                "executable_sha256": "a" * 64,
                "build_outputs": [],
                "runtime_inputs": inputs,
            }
        )

    # Then: stale exact references refuse and fresh references change the existing result identity.
    assert identity(first) != identity(second)
    assert any(cast(JsonObject, row)["path"] == extension for row in second)


@pytest.mark.parametrize(
    "path",
    [
        pytest.param(_CORE + "/ext/runner/reactant_runner_forward.jl", id="reactant"),
        pytest.param(_CORE + "/ext/runner/enzyme_cpu_training.jl", id="enzyme"),
        pytest.param(_CORE + "/src/runner/reactant/reactant_host.jl", id="launcher"),
    ],
)
def test_should_select_the_julia_engine_when_a_late_source_file_changes(path: str) -> None:
    # Given: the same single owner map used by source tooling and rerun selection.
    components = source_components(_ROOT)
    # When: one actually late-loaded backend source changes.
    assert (_ROOT / path).is_file()
    consumers = input_consumers(path, components)
    # Then: the build selects the single Julia engine and its verification tools.
    assert {component for component in consumers if component.startswith("julia")} == {"julia"}
    assert {"quality_tools", "smoke_harness"}.issubset(consumers)


def test_should_include_julia_and_cpp_when_resolving_bridge_toolchain_consumers() -> None:
    # Given: the registered source components.
    components = source_components(_ROOT)
    # When: resolve users of the common CMake toolchain.
    consumers = input_consumers("src/cpp/configuration/cmake/rocm_toolchain.cmake", components)
    # Then: both C++ engines and the Julia bridge consume it.
    assert {"cpp_hip", "cpp_kokkos", "julia"}.issubset(consumers)


def test_should_declare_all_build_inputs_when_traversing_the_unified_launcher() -> None:
    # Given: source-only declarations for the actual quality.jl configured build.
    paths, versions = declared_source_inputs(_ROOT, "julia")
    # When: the engine and launcher's literal includes are independently traversed.
    pending = [_CORE + "/src/Kamerton.jl", _CORE + "/src/runner/reactant/reactant_host.jl"]
    reached: set[str] = set()
    while pending:
        path = pending.pop()
        if path in reached:
            continue
        reached.add(path)
        pending.extend(
            (_ROOT / path).parent.joinpath(name).resolve().relative_to(_ROOT).as_posix()
            for name in re.findall(
                r'^include\("([^"]+)"\)', (_ROOT / path).read_text(), re.MULTILINE
            )
        )
    # Then: every configured source/startup fixture is present, not backend/docs/test unions.
    undeclared_sources = sorted(reached.difference(paths))
    assert not undeclared_sources, undeclared_sources
    assert all((_ROOT / path).is_file() for path in paths)
    assert "src/cpp/configuration/cmake/rocm_toolchain.cmake" in paths
    for project in ("", "/environments/quality", "/environments/reactant"):
        assert _CORE + project + "/Manifest.toml" in paths
    assert _CORE + "/src/fixtures/strict-math-kats.json" in paths
    assert "spec/assets/consumed-versions.json" in paths
    assert not any(
        "/ext/" in path or "/test/" in path or path.startswith("docs/") for path in paths
    )
    assert not any(path.startswith("vendor/") for path in paths)
    assert [path for path in paths if path.endswith(".in") and "/bin/" in path] == [
        _CORE + "/bin/kamerton-engine-julia.in"
    ]
    assert (
        versions["file_format_versions"]
        == json.loads((_ROOT / "spec/assets/consumed-versions.json").read_bytes())[
            "file_format_versions"
        ]
    )


def test_should_refuse_unknown_runtime_context_when_late_sources_are_selected(
    tmp_path: Path,
) -> None:
    # Given: no authenticated engine/backend context, not an environment-selected phase.
    # When: the existing private runtime boundary selects a source closure.
    # Then: missing or foreign context refuses before any launch or device import.
    with pytest.raises(BenchmarkError):
        registered_runtime_source_paths(tmp_path, "julia", None)
    with pytest.raises(BenchmarkError, match="route differs"):
        registered_runtime_source_paths(
            tmp_path, "julia", {"engine_id": "julia", "backend_id": "foreign"}
        )


@pytest.mark.parametrize(
    ("backend", "provider", "device", "extension"),
    [
        ("cpu_blas", "julia_project_owned_blas", "cpu", "KamertonEnzymeExt.jl"),
        ("reactant_xla", "reactant_project_owned_cpu_optimizer", "cpu", "KamertonReactantExt.jl"),
        ("reactant_xla", "reactant_project_owned_optimizer", "gfx1151", "KamertonReactantExt.jl"),
    ],
    ids=("openblas", "reactant-cpu", "reactant-rocm"),
)
def test_should_select_provider_sources_when_admitting_a_julia_route(
    backend: str, provider: str, device: str, extension: str
) -> None:
    # Given: the native protocol target and the distinct device identity of each provider.
    execution: JsonObject = {
        "engine_id": "julia",
        "backend_id": backend,
        "provider_id": provider,
        "target_id": "native",
        "device_id": device,
    }
    query = RuntimeQuery(_ROOT, _ROOT / "not-launched", "julia", {}, execution=execution)
    # When: source-only admission selects its pinned runtime inputs, without starting Julia.
    require_registered_probe(query)
    paths = registered_runtime_source_paths(_ROOT, "julia", execution)
    # Then: the expected extension is a real selected file. A swapped device cannot claim it.
    assert _CORE + "/ext/" + extension in paths and all((_ROOT / path).is_file() for path in paths)
    enzyme_entry = _CORE + "/ext/KamertonEnzymeExt.jl"
    assert enzyme_entry in paths
    includes = re.findall(
        r'^include\("([^"]+)"\)', (_ROOT / enzyme_entry).read_text(), re.MULTILINE
    )
    assert "compute/enzyme_graph_backward.jl" in includes
    assert {_CORE + "/ext/" + name for name in includes}.issubset(paths)
    with pytest.raises(BenchmarkError, match="not admitted"):
        require_registered_probe(
            RuntimeQuery(
                _ROOT,
                query.interpreter,
                "julia",
                {},
                execution={
                    **execution,
                    "device_id": "gfx1151" if device == "cpu" else "cpu",
                },
            )
        )


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(None, id="same-authenticated-version-maps"),
        pytest.param("changed", id="changed-produced-version"),
        pytest.param("missing", id="missing-produced-version"),
        pytest.param("unknown-digest-shape", id="unknown-digest-shape"),
    ],
)
def test_should_join_snapshot_versions_when_the_public_probe_uses_independent_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    # Given: already decoded snapshot/completion boundaries, isolating this existing private join.
    execution: JsonObject = {"engine_id": "julia"}
    source: JsonObject = {
        "spec_versions": {"graph": "fixture_graph_v1"},
        "file_format_versions": {"activation_cache": "activation_cache_v1"},
        "protocol_versions": {"engine": "fixture_engine_v1"},
    }
    snapshot: JsonObject = {
        **source,
        "snapshot_identity": {
            "producer_verb": "forward",
            "phase": "forward",
            "type": "activation_cache_v1",
            "payload_artifact_name": "activation_cache",
        },
        "execution_identities": {
            "requested_execution": execution,
            "resolved_execution": execution,
        },
        "producer_identity": {"fixture": "producer"},
    }
    if fault == "changed":
        snapshot["spec_versions"] = {"graph": "different_graph_v1"}
    elif fault == "missing":
        del snapshot["spec_versions"]
    elif fault == "unknown-digest-shape":
        for field in ("spec_versions", "file_format_versions", "protocol_versions"):
            del snapshot[field]
        snapshot.update(
            {
                "unrecognized_digest_a": "a" * 64,
                "unrecognized_digest_b": "b" * 64,
                "unrecognized_digest_c": "c" * 64,
            }
        )

    def completed(_directory: Path, *, generic: bool, accept_records: bool) -> JsonObject:
        assert generic and not accept_records  # A live probe reads every payload's bytes.
        return {}

    def decoded(_report: JsonObject) -> list[JsonObject]:
        return [snapshot]

    monkeypatch.setattr(registered_runtime_probe, "consume_completion", completed)
    monkeypatch.setattr(registered_runtime_probe, "_snapshot_decoder", (decoded, RuntimeError))
    # When: the actual probe join compares snapshot maps against independently captured source.
    # Then: neither version relabelling nor unknown digest fields reach an admitted producer.
    if fault is None:
        assert registered_runtime_probe._snapshot_producer(tmp_path, execution, source) == {
            "fixture": "producer"
        }
    else:
        with pytest.raises(BenchmarkError):
            registered_runtime_probe._snapshot_producer(tmp_path, execution, source)


@pytest.mark.parametrize(
    "loader",
    [
        pytest.param(None, id="template-default"),
        pytest.param("@:@stdlib", id="explicit-supported-loader"),
        pytest.param("/unbound/environment:@:@stdlib", id="conflicting-loader"),
    ],
)
def test_should_enforce_the_configured_loader_when_registered_julia_sources_are_bound(
    tmp_path: Path, loader: str | None
) -> None:
    # Given: the existing private launch environment and an otherwise valid shipping CPU route.
    environment = {} if loader is None else {"JULIA_LOAD_PATH": loader}
    execution: JsonObject = {
        "engine_id": "julia",
        "backend_id": "cpu_blas",
        "provider_id": "julia_project_owned_blas",
        "target_id": "native",
        "device_id": "cpu",
    }
    query = RuntimeQuery(
        tmp_path,
        tmp_path / "never-launched",
        "julia",
        environment,
        execution=execution,
    )
    # When: the same admission guard that precedes the public runtime probe executes.
    # Then: a caller override is either the actual supported loader or an explicit refusal.
    if loader not in (None, "@:@stdlib"):
        with pytest.raises(BenchmarkError, match="conflicting JULIA_LOAD_PATH") as caught:
            require_registered_probe(query)
        assert caught.value.code == "BENCH_RUNTIME_IDENTITY"
    else:
        require_registered_probe(query)
        template = (_ROOT / (_CORE + "/bin/kamerton-engine-julia.in")).read_text()
        assert template.index("export JULIA_LOAD_PATH=@:@stdlib") < template.index("exec julia")
        layout = json.loads((_ROOT / "spec/julia-package-layout.json").read_bytes())
        routes = layout["runtime_source_inputs"]["julia"]
        reactant_extension = _CORE + "/ext/KamertonReactantExt.jl"
        assert reactant_extension in routes["reactant_xla"]
        assert reactant_extension not in routes["cpu_blas"]


def test_should_refuse_a_symlinked_source_parent_when_runtime_inputs_are_captured(
    tmp_path: Path,
) -> None:
    # Given: a source-owned relative runtime path whose parent aliases another namespace.
    root = tmp_path / "source"
    root.mkdir()
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "extension.jl").write_bytes(b"unbound source")
    (root / "escaped").symlink_to(foreign, target_is_directory=True)
    (root / "base.bin").write_bytes(b"base")
    (root / "launcher.in").write_bytes(b"TEST_ONLY launcher")
    (root / "spec").mkdir()
    layout: JsonObject = {
        "engines": [
            {
                "engine_id": "julia",
                "executable": {"build_artifact": "unused", "source_template": "launcher.in"},
            }
        ],
        "runtime_source_inputs": {
            "julia": {"cpu_blas": ["base.bin"], "reactant_xla": ["escaped/extension.jl"]},
        },
    }
    (root / "spec/julia-package-layout.json").write_bytes(canonical_json_bytes(layout))
    references: list[JsonValue] = [
        {
            "path": "base.bin",
            "byte_count": 4,
            "sha256": sha256_bytes(b"base"),
        }
    ]
    # When: the existing capture boundary would append that mandatory source artifact.
    # Then: no parent symlink bypasses the retained namespace/source guard.
    with pytest.raises(BenchmarkError, match="runtime source traverses a symlink") as caught:
        runtime_input_closure(
            root,
            "julia",
            references,
            execution={"engine_id": "julia", "backend_id": "reactant_xla"},
        )
    assert caught.value.code == "BENCH_ROUTE_INPUT"
