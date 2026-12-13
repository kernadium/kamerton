"""Synthetic runtime custody controls; never interpreted-route qualification evidence."""

from __future__ import annotations

import copy
import dataclasses
import sys
from pathlib import Path

import pytest
from benchmark_measurement_support import synthetic_qualification
from benchmark_source_support import declare_synthetic_inputs, stage_fixture_git
from benchmark_support import run_git
from kamerton_benchmark.comparison.identity import PINNED_TORCH_VERSION, PYTORCH_ENGINE_ID
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_STRING_CHARACTERS,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    parse_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.publication.same_computation import (
    ROOTS_PATH,
    child_affinity,
    same_computation,
)
from kamerton_benchmark.runtime import interpreted_runtime, runtime_identity
from kamerton_benchmark.runtime.interpreted_runtime import (
    capture_runtime_identity,
    has_interpreted_admission,
    interpreted_build_configuration,
    query_runtime_identity,
    retained_runtime_identity,
    verify_interpreted_binding,
    verify_runtime_identity,
    verify_runtime_producer,
    verify_runtime_query_receipt,
)
from kamerton_benchmark.runtime.interpreted_runtime_contract import interpreted_route_contract
from kamerton_benchmark.runtime.route_inputs import qualification_artifacts
from kamerton_benchmark.runtime.runtime_identity import RuntimeQuery
from kamerton_benchmark.runtime.source_binding import bound_source_environment, source_projection
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_smoke.process import CapturedStream, ProcessResult, TerminationStage


@pytest.mark.parametrize(
    "mode",
    ["valid", "binary_brace_sidecar", "oversized_capability", "mutation", "duplicate"],
    ids=["valid", "binary-brace-sidecar", "oversized-capability", "mutation", "duplicate"],
)
def test_should_select_one_runtime_when_capability_evidence_uses_sidecar_payload(
    tmp_path: Path, mode: str
) -> None:
    # Given: synthetic file custody with a detached sidecar payload beside capability.json.
    outputs = tmp_path / "probe/capabilities/outputs"
    payloads = outputs / "payloads"
    payloads.mkdir(parents=True)
    sidecar_bytes = (
        b"{non-json binary sidecar" + b"x" * MAXIMUM_JSON_STRING_CHARACTERS
        if mode == "binary_brace_sidecar"
        else b"r" * (MAXIMUM_JSON_STRING_CHARACTERS + 4)
    )
    sidecar_digest = sha256_bytes(sidecar_bytes)
    sidecar_path = payloads / sidecar_digest
    sidecar_path.write_bytes(sidecar_bytes)
    capability_path = outputs / "capability.json"
    capability_document: JsonObject = (
        {"oversized_field": "a" * (MAXIMUM_JSON_STRING_CHARACTERS + 1)}
        if mode == "oversized_capability"
        else {
            "prepared_build_roster": {
                "path": f"payloads/{sidecar_digest}",
                "byte_count": str(len(sidecar_bytes)),
                "sha256": sidecar_digest,
            }
        }
    )
    capability_path.write_bytes(canonical_json_bytes(capability_document))
    identity: JsonObject = {"kind": "interpreted_runtime", "TEST_ONLY": "selector control"}
    identity_path = tmp_path / "identity.json"
    identity_path.write_bytes(canonical_json_bytes(identity))
    capability = file_record(tmp_path, capability_path)
    references: list[JsonValue] = [
        capability,
        file_record(tmp_path, sidecar_path),
        file_record(tmp_path, identity_path),
    ]
    if mode == "mutation":
        capability["sha256"] = "0" * 64
    elif mode == "duplicate":
        other = tmp_path / "duplicate.json"
        other.write_bytes(canonical_json_bytes(identity))
        references.append(file_record(tmp_path, other))
    # When: the retained runtime identity is read from the authenticated references.
    # Then: detached sidecars authenticate cleanly while oversized JSON strings refuse.
    if mode in {"valid", "binary_brace_sidecar"}:
        assert retained_runtime_identity(tmp_path, references) == identity
    else:
        with pytest.raises(BenchmarkError) as caught:
            retained_runtime_identity(tmp_path, references)
        assert (
            caught.value.code
            == {
                "mutation": "BENCH_ROUTE_INPUT",
                "duplicate": "BENCH_RUNTIME_IDENTITY",
                "oversized_capability": "BENCH_JSON_STRUCTURE",
            }[mode]
        )


@pytest.mark.parametrize(
    "engine,admitted",
    [
        pytest.param("python_triton", True, id="admitted-triton"),
        pytest.param("python_jax", True, id="preview-jax"),
        pytest.param("python_iree", True, id="preview-iree"),
        pytest.param("julia", False, id="registered-julia-is-not-interpreted"),
        pytest.param("unregistered_engine", False, id="unregistered-engine-id"),
        pytest.param("cpp_hip", False, id="native-hip"),
    ],
)
def test_should_select_interpreted_branch_when_fixed_admission_exists(
    engine: str, admitted: bool
) -> None:
    # Given: installed query/launch admissions, not caller-selected routes.
    # When: the admission reader checks the selected engine.
    # Then: only that table entry selects the interpreted build-absence path.
    assert has_interpreted_admission(engine) is admitted


def synthetic_interpreted_producer(
    root: Path, engine_id: str, source: JsonObject
) -> tuple[JsonObject, list[JsonValue]]:
    """Build a synthetic benchmark-contract producer and lock files without Git setup."""
    contract = interpreted_route_contract(engine_id)
    lock_files: list[JsonValue] = []
    for lock_path in contract.lock_paths:
        payload = f"synthetic package lock for {lock_path}; no engine was executed\n".encode()
        lock = root / lock_path
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_bytes(payload)
        lock_files.append({"path": lock_path, "sha256": sha256_bytes(payload)})
    package_rows: dict[str, JsonObject] = {
        name: {"name": name, "version": "1.0"} for name in contract.runtime_packages
    }
    if engine_id == PYTORCH_ENGINE_ID:
        package_rows["torch"]["version"] = PINNED_TORCH_VERSION
    packages: list[JsonValue] = [package_rows[name] for name in contract.runtime_packages]
    toolchain_rows: dict[str, JsonObject] = {
        **package_rows,
        "CPython": {"name": "CPython", "version": "3.14.0"},
    }
    if contract.runtime_check == "torch_hip":
        toolchain_rows["HIP"] = {"name": "HIP", "version": "7.14.0"}
    for prefix in contract.device_package_prefixes:
        device_name = prefix + "synthetic"
        toolchain_rows[device_name] = {"name": device_name, "version": "1.0"}
    toolchain: list[JsonValue] = [toolchain_rows[name] for name in sorted(toolchain_rows)]
    producer: JsonObject = {
        "implementation": contract.expected_implementation(),
        "source": {
            "commit": source["source_commit"],
            "tree": source["source_tree"],
            "roots": list(contract.source_roots),
        },
        "toolchain": toolchain,
        "dependency_locks": {"files": lock_files, "absence_reason": None},
        "build_artifacts": contract.expected_build_artifacts(),
    }
    return producer, packages


def runtime_control(
    root: Path, *, engine_id: str = "python_triton"
) -> tuple[JsonObject, list[JsonValue]]:
    """An explicitly synthetic package/source attestation with real lock files."""
    contract = interpreted_route_contract(engine_id)
    producer, packages = synthetic_interpreted_producer(
        root, engine_id, {"source_commit": "a" * 40, "source_tree": "b" * 40}
    )
    registry = root / "spec/quality-gates.json"
    if not registry.exists():
        registry.parent.mkdir(parents=True, exist_ok=True)
        registry.write_bytes(canonical_json_bytes({"components": []}))
    declare_synthetic_inputs(root, engine_id, contract.lock_paths)
    if not (root / ".git").exists():
        run_git(root, "init", "--quiet")
        run_git(root, "config", "user.name", "Synthetic runtime fixture")
        run_git(root, "config", "user.email", "runtime@example.invalid")
    stage_fixture_git(root)
    run_git(root, "add", ".")
    run_git(root, "commit", "--quiet", "--allow-empty", "-m", "synthetic consumed runtime source")
    source = runtime_identity.source_identity(root, engine_id=engine_id)
    consumed = require_array(source["source_input_paths"], "actual synthetic source inputs")
    assert all(lock_path in consumed for lock_path in contract.lock_paths)
    assert (
        f"src/python/{engine_id.removeprefix('python_')}/src/kamerton_{engine_id.removeprefix('python_')}/__init__.py"
        in consumed
    )
    require_object(producer["source"], "source").update(
        commit=source["source_commit"], tree=source["source_tree"]
    )
    return producer, packages


_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def runtime_binding(identity: JsonObject) -> JsonObject:
    executable = require_object(identity["executable"], "executable")
    argv = [require_object(identity["launch"], "launch")["path"], "-m", "kamerton_triton.runner"]
    environment = bound_source_environment({}, source_projection(identity))
    computation = same_computation(environment, list(map(str, argv)), child_affinity(), None, [])
    return {
        "same_computation": computation,
        "execution_settings_sha256": computation["execution_settings_sha256"],
        "tuning_choices_sha256": computation["tuning_choices_sha256"],
        "engine_id": identity["engine_id"],
        **source_projection(identity),
        "argv": [
            require_object(identity["launch"], "launch")["path"],
            "-m",
            "kamerton_triton.runner",
        ],
        "environment": dict[str, JsonValue](
            bound_source_environment({}, source_projection(identity))
        ),
        "build_commands": [],
        "build_outputs": [],
        "build_configuration": interpreted_build_configuration(identity),
        "executable_sha256": executable["sha256"],
        "executable_byte_count": executable["byte_count"],
    }


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("interpreter", id="changed-interpreter-digest"),
        pytest.param("package", id="changed-package-version"),
        pytest.param("tree", id="changed-source-tree"),
    ],
)
def test_should_refuse_runtime_binding_when_authenticated_launch_tuple_changes(
    tmp_path: Path,
    field: str,
) -> None:
    # Given: a real interpreter hash but explicitly synthetic package/source authority.
    producer, packages = runtime_control(tmp_path)
    expected = capture_runtime_identity(tmp_path, Path(sys.executable), producer, packages)
    actual = copy.deepcopy(expected)
    # When: one required binding changes.
    if field == "interpreter":
        require_object(actual["executable"], "executable")["sha256"] = "0" * 64
    elif field == "package":
        require_object(require_array(actual["packages"], "packages")[0], "package")["version"] = (
            "2.0"
        )
    else:
        actual["source_tree"] = "c" * 40
    # Then: the unchanged tuple binds; every mutation remains unbound.
    verify_runtime_identity(expected, copy.deepcopy(expected))
    with pytest.raises(BenchmarkError, match="tuple changed"):
        verify_runtime_identity(expected, actual)


def test_should_preserve_build_absence_when_interpreted_records_bind_real_launcher(
    tmp_path: Path,
) -> None:
    # Given: no persisted application artifact, with real interpreter and lock bytes.
    producer, packages = runtime_control(tmp_path)
    identity = capture_runtime_identity(tmp_path, Path(sys.executable), producer, packages)
    binding = runtime_binding(identity)
    # When: the same source/runtime identity joins the launch and producer.
    verify_runtime_producer(identity, producer)
    verify_interpreted_binding(binding, identity)
    # Then: neither a native build artifact nor an optimized compilation is invented.
    assert identity["kind"] == "interpreted_runtime"
    assert require_object(identity["build_artifacts"], "build absence")["files"] == []
    assert "optimized" not in require_object(binding["build_configuration"], "configuration")
    binding["build_outputs"] = [{"path": "fake-app", "sha256": "a" * 64}]
    with pytest.raises(BenchmarkError, match="build absence differs"):
        verify_interpreted_binding(binding, identity)


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("lock", id="changed-lock-bytes"),
        pytest.param("artifact", id="fabricated-build-artifact"),
        pytest.param("package", id="unattested-package-version"),
    ],
)
def test_should_refuse_runtime_capture_when_attestation_is_not_complete(
    tmp_path: Path,
    fault: str,
) -> None:
    # Given: an otherwise joined synthetic interpreter/package/lock tuple.
    producer, packages = runtime_control(tmp_path)
    contract = interpreted_route_contract("python_triton")
    # When: a lock changes, an application artifact is fabricated, or a version lacks attestation.
    if fault == "lock":
        (tmp_path / contract.lock_paths[0]).write_bytes(b"different lock")
    elif fault == "artifact":
        require_object(producer["build_artifacts"], "build")["files"] = [{"path": "fake-app"}]
    else:
        first_package = require_object(packages[0], "package")
        packages = [{**first_package, "version": "2.0"}, *packages[1:]]
    # Then: capture refuses rather than using a weaker identity.
    with pytest.raises(BenchmarkError):
        capture_runtime_identity(tmp_path, Path(sys.executable), producer, packages)


def successful_query(producer: JsonObject, packages: list[JsonValue]) -> ProcessResult:
    payload = canonical_json_bytes({"packages": packages, "toolchain": producer["toolchain"]})
    return ProcessResult(
        123,
        0,
        None,
        False,
        TerminationStage.NONE,
        1,
        True,
        CapturedStream(payload, len(payload), sha256_bytes(payload), False),
        CapturedStream(b"", 0, sha256_bytes(b""), False),
    )


@pytest.mark.parametrize("timeout_seconds", [90, 900], ids=["default", "caller-bound"])
def test_should_retain_fixed_query_when_actual_supervisor_result_joins_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timeout_seconds: int,
) -> None:
    # Given: a planted supervisor result, not a real package query or qualification receipt.
    producer, packages = runtime_control(tmp_path)
    result = successful_query(producer, packages)
    invocations: list[tuple[str, ...]] = []

    def control(argv: tuple[str, ...], root: Path, timeout: int, maximum: int) -> ProcessResult:
        assert root == tmp_path and timeout == timeout_seconds * 1000 and maximum == 4 * 1024 * 1024
        invocations.append(argv)
        return result

    monkeypatch.setattr(interpreted_runtime, "run_direct_child", control)
    query = RuntimeQuery(
        tmp_path,
        Path(sys.executable),
        "python_triton",
        {},
        tmp_path / "build/query",
        timeout_seconds=timeout_seconds,
    )
    # When: the fixed route-owned query consumes the supervised streams.
    identity = query_runtime_identity(query)
    binding = runtime_binding(identity) | {"repository_root": str(tmp_path)}
    verify_runtime_query_receipt(tmp_path / "build/query", binding, identity)
    # Then: exact argv and complete streams are retained; tampering fails replay.
    assert len(invocations) == 1 and invocations[0][-2] == "-c"
    assert "importlib.metadata" in invocations[0][-1]
    assert "kamerton_triton" not in invocations[0][-1]
    assert "producer_facts" not in invocations[0][-1]
    (tmp_path / "build/query/stdout").write_bytes(b"different stream")
    with pytest.raises(BenchmarkError, match="stream differs"):
        verify_runtime_query_receipt(tmp_path / "build/query", binding, identity)


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("exit", id="unsuccessful-query"),
        pytest.param("truncation", id="truncated-query-stream"),
        pytest.param("unknown-route", id="unsupported-query-route"),
    ],
)
def test_should_refuse_runtime_query_when_actual_result_cannot_bind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    # Given: explicit failing synthetic supervisor controls, never physical evidence.
    producer, packages = runtime_control(tmp_path)
    result = successful_query(producer, packages)
    result = dataclasses.replace(result, exit_code=1) if fault == "exit" else result
    if fault == "truncation":
        result = dataclasses.replace(
            result, stdout=dataclasses.replace(result.stdout, truncated=True)
        )
    monkeypatch.setattr(interpreted_runtime, "run_direct_child", lambda *_args: result)
    # When: the fixed query attempts to bind the selected route and supervisor result.
    engine = "unregistered_engine" if fault == "unknown-route" else "python_triton"
    # Then: failures and unsupported query entrypoints remain unbound.
    with pytest.raises(BenchmarkError):
        query_runtime_identity(RuntimeQuery(tmp_path, Path(sys.executable), engine, {}))


def test_should_refuse_reverification_when_live_interpreted_tuple_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an authenticated retained tuple, no fabricated application build.
    producer, packages = runtime_control(tmp_path)
    identity = capture_runtime_identity(tmp_path, Path(sys.executable), producer, packages)
    payload = canonical_json_bytes(identity)
    (tmp_path / "identity.json").write_bytes(payload)
    references: list[JsonValue] = [
        {"path": "identity.json", "byte_count": len(payload), "sha256": sha256_bytes(payload)}
    ]
    assert retained_runtime_identity(tmp_path, references) == identity
    (tmp_path / ROOTS_PATH).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / ROOTS_PATH).write_bytes((_REPOSITORY_ROOT / ROOTS_PATH).read_bytes())
    binding = runtime_binding(identity) | {
        "runtime_inputs": references,
        "qualification": None,
        "requested_execution": {"engine_id": identity["engine_id"], "target_id": "gpu"},
        "route": {"engine_id": identity["engine_id"], "target_id": "gpu", "status": "implemented"},
    }
    monkeypatch.setattr(
        runtime_identity,
        "source_identity",
        lambda _root, **_options: source_projection(identity),
    )
    monkeypatch.setattr(measurement_routes, "query_runtime_identity", lambda _query: identity)
    # When: the measurement-time reverify executes the SAME tuple query.
    measurement_routes.reverify_measurement_route(
        tmp_path, binding, log_directory=tmp_path / "build/recheck-control"
    )
    # Then: a changed actual tree is refused even though retained bytes still authenticate.
    changed = identity | {"source_tree": "c" * 40}
    monkeypatch.setattr(measurement_routes, "query_runtime_identity", lambda _query: changed)
    with pytest.raises(BenchmarkError, match="tuple changed"):
        measurement_routes.reverify_measurement_route(
            tmp_path, binding, log_directory=tmp_path / "build/recheck-control"
        )


def test_should_require_same_runtime_in_every_record_when_interpreted_qualification_is_joined(
    tmp_path: Path,
) -> None:
    # Given: explicitly labelled synthetic verdict/READY/landing controls, never actual acceptance.
    producer, packages = runtime_control(tmp_path)
    identity = capture_runtime_identity(tmp_path, Path(sys.executable), producer, packages)
    binding = synthetic_qualification(tmp_path) | runtime_binding(identity)
    locator = require_object(binding["qualification"], "synthetic locator")
    joined: tuple[str, ...] = ("engine_id", "source_commit", "source_tree", "executable_sha256")
    joined += ("execution_settings_sha256", "tuning_choices_sha256")
    for field in joined:
        locator[field] = binding[field]
    references = qualification_artifacts(locator)
    for value in references:
        reference = require_object(value, "synthetic reference")
        path = tmp_path / str(reference["path"])
        document = parse_json_bytes(path.read_bytes(), "synthetic record")
        document.update({field: locator[field] for field in joined})
        document["runtime_identity"] = identity
        payload = canonical_json_bytes(document)
        path.write_bytes(payload)
        reference.update(byte_count=len(payload), sha256=sha256_bytes(payload))
    # When: every named record joins the actual interpreted identity and explicit build absence.
    assert measurement_routes.accepted_route_evidence_bound(tmp_path, binding) is True
    # Then: one mismatched runtime record refuses, despite its independently correct file digest.
    reference = require_object(references[-1], "landing reference")
    path = tmp_path / str(reference["path"])
    document = parse_json_bytes(path.read_bytes(), "synthetic landing")
    document["runtime_identity"] = identity | {"source_tree": "c" * 40}
    payload = canonical_json_bytes(document)
    path.write_bytes(payload)
    reference.update(byte_count=len(payload), sha256=sha256_bytes(payload))
    with pytest.raises(BenchmarkError, match="named record runtime tuple differs"):
        measurement_routes.accepted_route_evidence_bound(tmp_path, binding)
