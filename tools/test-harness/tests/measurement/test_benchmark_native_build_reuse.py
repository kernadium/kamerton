"""Check whether same-campaign HIP points can reuse an authenticated build."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
)
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.measurement_build import (
    native_build_reuse_identity,
    native_builds_match,
)
from kamerton_benchmark.models import BenchmarkCell
from kamerton_benchmark.results import build_origin
from kamerton_benchmark.results import verify as result_verify
from kamerton_benchmark.runtime import route_inputs, runtime_identity
from kamerton_benchmark.runtime.route_inputs import cpp_build_intent, make_cpp_build_intent
from kamerton_benchmark.storage.store import FileStore


def _native_reuse_binding() -> JsonObject:
    return {
        "source_commit": "a" * 40,
        "source_tree": "b" * 40,
        "source_object_format": "sha1",
        "source_input_paths": ["src/cpp/hip/kernel.cpp"],
        "spec_versions": {},
        "file_format_versions": {},
        "protocol_versions": {},
        "engine_id": "cpp_hip",
        "repository_root": "/synthetic/repository",
        "layout": {"path": "spec/cpp-package-layout.json", "sha256": "c" * 64},
        "route": {"target": "gpu"},
        "engine_registry_sha256": "d" * 64,
        "quality_registry_sha256": "e" * 64,
        "build_commands": [["cmake", "--build", "build/cpp-hip"]],
        "build_configuration": {"optimized": True},
        "runtime_inputs": [
            {
                "path": "build/cpp-hip/compiler-source-inputs.json",
                "byte_count": 10,
                "sha256": "f" * 64,
            }
        ],
        "build_outputs": [{"path": "build/cpp-hip/hip", "byte_count": 4, "sha256": "1" * 64}],
        "argv": ["/synthetic/repository/build/cpp-hip/hip"],
        "environment": {"PATH": "/synthetic/tools"},
        "executable_byte_count": 4,
        "executable_sha256": "1" * 64,
        "build_timeout_seconds": 60,
    }


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        pytest.param("source_tree", "2" * 40, id="source"),
        pytest.param("build_commands", [["cmake", "--build", "other"]], id="invocation"),
        pytest.param("environment", {"PATH": "/different"}, id="environment"),
        pytest.param(
            "runtime_inputs",
            [
                {
                    "path": "build/cpp-hip/compiler-source-inputs.json",
                    "byte_count": 10,
                    "sha256": "3" * 64,
                }
            ],
            id="toolchain",
        ),
        pytest.param(
            "build_outputs",
            [{"path": "build/cpp-hip/hip", "byte_count": 4, "sha256": "4" * 64}],
            id="binary",
        ),
    ],
)
def test_should_reject_native_build_reuse_when_authenticated_input_differs(
    field: str, replacement: JsonValue
) -> None:
    # Given: one complete successful HIP build identity and one changed required input.
    original = _native_reuse_binding()
    current = dict(original)
    current[field] = replacement
    # When: the strict identity projection is compared.
    # Then: no change to source/tool/invocation/environment/target/binary is ignored.
    assert not native_builds_match(original, current)


def test_should_accept_native_build_reuse_when_complete_receipt_identity_matches() -> None:
    # Given: complete same-route HIP evidence with a retained compiler dependency receipt.
    original = _native_reuse_binding()
    current = dict(original)
    # When: every authenticated build input and output is byte-identical.
    # Then: the candidate remains eligible for origin validation by the campaign store.
    assert native_build_reuse_identity(original) == native_build_reuse_identity(current)
    assert native_builds_match(original, current)


def test_should_refuse_native_build_reuse_when_origin_or_receipt_is_absent() -> None:
    # Given: a candidate with either an untrusted chained origin or no compiler receipt.
    chained = _native_reuse_binding()
    chained["build_origin"] = {"bundle_path": "../../other-campaign"}
    missing = _native_reuse_binding()
    missing["runtime_inputs"] = []
    # When: each candidate is considered for reuse.
    # Then: neither can authorize a build skip.
    assert native_build_reuse_identity(chained) is None
    assert native_build_reuse_identity(missing) is None


def _native_reuse_query(
    tmp_path: Path,
) -> tuple[measurement_routes._NativeBuildReuseQuery, JsonObject, JsonObject, Path]:
    root = tmp_path / "repository"
    store_root = tmp_path / "state"
    origin_bundle = store_root / f"results/job-1/origin/result-{'a' * 64}"
    origin_bundle.mkdir(parents=True)
    (root / "spec").mkdir(parents=True)
    (root / "spec/engines.json").write_bytes(b"engine registry")
    (root / "spec/quality-gates.json").write_bytes(b"quality registry")
    executable = root / "build/cpp-hip/hip"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"hip-image")
    source: JsonObject = {
        "source_commit": "a" * 40,
        "source_tree": "b" * 40,
        "source_object_format": "sha1",
        "source_input_paths": ["src/cpp/hip/kernel.cpp"],
        "spec_versions": {},
        "file_format_versions": {},
        "protocol_versions": {},
    }
    runtime: list[JsonValue] = [
        {
            "path": "build/cpp-hip/compiler-source-inputs.json",
            "byte_count": 10,
            "sha256": "f" * 64,
        }
    ]
    commands: list[JsonValue] = [["cmake", "--build", "build/cpp-hip"]]
    configuration: JsonObject = {"optimized": True, **source}
    layout: JsonObject = {"path": "spec/cpp-package-layout.json", "sha256": "c" * 64}
    route: JsonObject = {"target": "gpu"}
    environment = {"PATH": "/synthetic/tools"}

    def registry_sha(name: str) -> str:
        return hashlib.sha256((root / "spec" / name).read_bytes()).hexdigest()

    current: JsonObject = {
        **source,
        "engine_id": "cpp_hip",
        "repository_root": str(root),
        "layout": layout,
        "route": route,
        "engine_registry_sha256": registry_sha("engines.json"),
        "quality_registry_sha256": registry_sha("quality-gates.json"),
        "build_commands": commands,
        "build_configuration": configuration,
        "runtime_inputs": runtime,
        "build_outputs": [],
        "argv": [str(executable)],
        "environment": cast(JsonObject, environment),
        "executable_byte_count": len(executable.read_bytes()),
        "executable_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
        "build_timeout_seconds": 60,
    }
    cell = SimpleNamespace(engine_id="cpp_hip", cell_id="current", requested_execution={})
    query = measurement_routes._NativeBuildReuseQuery(
        root,
        cast(BenchmarkCell, cell),
        {"build_outputs": []},
        source,
        layout,
        route,
        environment,
        (str(executable),),
        runtime,
        None,
        True,
        60,
        (origin_bundle, current, "campaign-1"),
        "campaign-1",
        cast(FileStore, SimpleNamespace(root=store_root)),
    )
    identity: JsonObject = {
        "campaign_id": "campaign-1",
        "job_id": "job-1",
        "cell_id": "origin",
        "result_identity": "a" * 64,
    }
    return query, current, identity, executable


@pytest.mark.parametrize("native_intent", [False, True], ids=["literal", "cold-intent"])
def test_should_select_same_campaign_origin_when_every_native_build_identity_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_intent: bool
) -> None:
    # Given: an immutable original result in the same campaign and current HIP inputs matching it.
    query, original, identity, executable = _native_reuse_query(tmp_path)
    if native_intent:
        relative_image = executable.relative_to(query.root).as_posix()
        monkeypatch.setattr(route_inputs, "cpp_output_path", lambda *_: relative_image)
        declaration: JsonObject = {
            "build_intent": make_cpp_build_intent(
                query.root,
                "cpp_hip",
                query.source,
                require_array(original["build_commands"], "commands"),
            ),
            "argv": list(query.prefix),
            "environment": cast(JsonObject, query.environment),
            "runtime_inputs": [],
            "qualification": None,
            "gpu_device_path": "/sys/class/drm/card1/device",
        }
        intent = cpp_build_intent(declaration, "cpp_hip", "forward", SESSION_BASIS)
        assert intent is not None
        original["build_outputs"] = [
            {
                "path": relative_image,
                "byte_count": original["executable_byte_count"],
                "sha256": original["executable_sha256"],
            }
        ]
        monkeypatch.setattr(
            measurement_routes,
            "runtime_input_references",
            lambda *_args, **_kwargs: original["runtime_inputs"],
        )
        query = replace(query, declaration=declaration, intent=intent, runtime=[])
    monkeypatch.setattr(result_verify, "verify_result_bundle", lambda _path: identity)
    monkeypatch.setattr(
        measurement_routes,
        "registered_build_commands",
        lambda _root, _engine, **_kwargs: original["build_commands"],
    )

    def build_config(
        _commands: list[JsonValue],
        *,
        measured: bool,
        producer: object = None,
        standalone_cpu: bool = False,
    ) -> JsonObject:
        del measured
        del producer
        del standalone_cpu
        return {"optimized": True}

    monkeypatch.setattr(measurement_routes, "build_configuration", build_config)
    # When: the live route evaluates the existing completed origin.
    reference = measurement_routes._eligible_build_origin(query)
    # Then: it emits only a reference to the original receipt, not new success logs.
    assert reference == {
        "bundle_path": "results/job-1/origin/result-" + "a" * 64,
        "binding_sha256": hashlib.sha256(canonical_json_bytes(original)).hexdigest(),
        **identity,
    }


def test_should_skip_registered_hip_build_when_authenticated_origin_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the campaign selector granted a complete HIP origin and exact registry inputs.
    commands: list[JsonValue] = [["cmake", "--build", "build/cpp-hip"]]

    def build_commands(
        _root: Path, _engine: str, *, standalone_cpu: bool = False
    ) -> list[JsonValue]:
        assert standalone_cpu is False
        return commands

    monkeypatch.setattr(measurement_routes, "registered_build_commands", build_commands)

    def build_config(
        _commands: list[JsonValue],
        *,
        measured: bool,
        producer: object = None,
        standalone_cpu: bool = False,
    ) -> JsonObject:
        del measured
        del producer
        del standalone_cpu
        return {"optimized": True}

    monkeypatch.setattr(measurement_routes, "build_configuration", build_config)
    monkeypatch.setattr(
        measurement_routes,
        "_registered_build",
        lambda *_args, **_kwargs: pytest.fail("authenticated HIP reuse launched a build"),
    )
    query = runtime_identity.RuntimeQuery(
        tmp_path,
        Path("/bin/true"),
        "cpp_hip",
        {},
        tmp_path / "campaign" / "build-logs/runtime",
    )
    # When: the existing supervised build adapter handles the authenticated hit.
    configuration, retained_commands, runtime = measurement_routes._execute_route_build(
        query,
        [],
        measurement_routes._RouteBuildOptions(
            measured=True, timeout_seconds=60, reuse_native_build=True
        ),
    )
    # Then: current registry/configuration are retained without synthetic execution evidence.
    assert configuration == {"optimized": True}
    assert retained_commands == commands
    assert runtime is None
    assert not (tmp_path / "campaign" / "build-logs/0000/command.json").exists()


def test_should_replay_original_build_receipt_when_point_references_same_campaign_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an origin result and a reused point linking its immutable binding within one store.
    query, original, identity, _executable = _native_reuse_query(tmp_path)
    assert query.build_origin is not None
    assert query.storage_owner is not None
    origin_bundle = query.build_origin[0]
    store_root = query.storage_owner.root
    source_binding = dict(original)
    (origin_bundle / "binding.json").write_bytes(canonical_json_bytes(source_binding))
    reference = {
        "bundle_path": origin_bundle.relative_to(store_root).as_posix(),
        "binding_sha256": hashlib.sha256(canonical_json_bytes(source_binding)).hexdigest(),
        **identity,
    }
    current = {
        **original,
        "build_origin": reference,
        "build_campaign_id": identity["campaign_id"],
    }
    current_bundle = store_root / "work/job-1/current/result-current"
    current_bundle.mkdir(parents=True)
    monkeypatch.setattr(result_verify, "verify_result_bundle", lambda _path: identity)
    original_log_calls: list[tuple[Path, JsonObject, int]] = []

    def verify_original_logs(bundle: Path, binding: JsonObject, timeout_seconds: int) -> None:
        original_log_calls.append((bundle, binding, timeout_seconds))

    monkeypatch.setattr(build_origin, "verify_build_responses", verify_original_logs)
    # When: replay validates the source result, immutable binding, and original command/logs.
    build_origin.verify_build_receipt(
        current_bundle,
        current,
        query.build_timeout,
        {
            "campaign_id": "campaign-1",
            "job_id": "job-1",
            "cell_id": "current",
        },
    )
    # Then: the reused point is bound to the original success evidence, never a new receipt.
    assert original_log_calls == [
        (origin_bundle, source_binding, source_binding["build_timeout_seconds"])
    ]


@pytest.mark.parametrize(
    "change",
    [
        pytest.param("environment", id="environment"),
        pytest.param("binary", id="binary"),
        pytest.param("cross_campaign", id="cross-campaign"),
        pytest.param("untrusted_origin", id="untrusted-origin"),
        pytest.param("missing_origin", id="missing-origin"),
    ],
)
def test_should_rebuild_when_native_origin_or_live_inputs_are_not_attested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    # Given: a candidate origin with one stale input or a failed immutable-result check.
    query, original, identity, executable = _native_reuse_query(tmp_path)
    monkeypatch.setattr(result_verify, "verify_result_bundle", lambda _path: identity)
    monkeypatch.setattr(
        measurement_routes,
        "registered_build_commands",
        lambda _root, _engine, **_kwargs: original["build_commands"],
    )

    def build_config(
        _commands: list[JsonValue], *, measured: bool, standalone_cpu: bool = False
    ) -> JsonObject:
        del measured
        del standalone_cpu
        return {"optimized": True}

    monkeypatch.setattr(measurement_routes, "build_configuration", build_config)
    if change == "environment":
        query = replace(query, environment={"PATH": "/changed"})
    elif change == "binary":
        executable.write_bytes(b"changed-image")
    elif change == "missing_origin":
        query = replace(query, build_origin=None)
    elif change == "cross_campaign":
        query = replace(query, campaign_id="another-campaign")
    else:

        def refuse_origin(_path: Path) -> JsonObject:
            raise BenchmarkError("BENCH_BUNDLE_DIGEST", "untrusted origin")

        monkeypatch.setattr(result_verify, "verify_result_bundle", refuse_origin)
    # When: the current route asks whether it can skip its registered build.
    reference = measurement_routes._eligible_build_origin(query)
    # Then: the caller receives no reuse authority and follows the ordinary build path.
    assert reference is None
