"""Synthetic Julia GPU metadata controls, never physical runtime or numerical qualification."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import pytest
from benchmark_registered_runtime_support import REACTANT_MANIFEST
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.runtime import registered_runtime_gpu
from kamerton_benchmark.runtime.interpreted_runtime import query_runtime_identity
from kamerton_benchmark.runtime.registered_runtime import (
    capture_registered_runtime,
    require_registered_probe,
)
from kamerton_benchmark.runtime.registered_runtime_probe import verify_registered_probe
from kamerton_benchmark.runtime.runtime_identity import RuntimeQuery
from kamerton_benchmark.runtime.source_binding import source_projection
from measurement.test_benchmark_measurement_build import located_source_git as source_git_fixture

from registered_runtimes.registered_runtime_gpu_support import (
    gpu_observation,
    probe_replay_binding,
    public_gpu_probe,
    save_evidence,
    verify_gpu_fixture,
)

registered_source_git = source_git_fixture


@pytest.mark.parametrize(
    ("route", "device", "engine", "refusal"),
    [
        (("cpu_blas", "julia_project_owned_blas"), "cpu", "julia", None),
        (("cpu_blas", "julia_project_owned_blas"), "cpu", "foreign", "route is not admitted"),
        (
            ("reactant_xla", "reactant_project_owned_optimizer"),
            "cpu",
            "julia",
            "route is not admitted",
        ),
        (
            ("reactant_xla", "reactant_project_owned_optimizer"),
            "gfx1151",
            "julia",
            "GPU assessment",
        ),
    ],
    ids=("cpu", "foreign-engine", "wrong-device", "gpu"),
)
def test_should_require_gpu_evidence_when_the_complete_cpu_route_does_not_match(
    tmp_path: Path, route: tuple[str, str], device: str, engine: str, refusal: str | None
) -> None:
    # Given: a route request with no device evidence.
    backend, provider = route
    identity: JsonObject = {
        "engine_id": "julia",
        "requested_execution": {
            "engine_id": engine,
            "target_id": "native",
            "backend_id": backend,
            "provider_id": provider,
            "device_id": device,
        },
        "producer": {},
    }
    # When: the verifier decides whether a GPU observation is required.
    # Then: only the matching CPU route may proceed without one.
    if refusal is None:
        registered_runtime_gpu.verify_registered_gpu_observation(
            tmp_path, identity, {}, {}, authenticate_live_files=False
        )
        execution = require_object(identity["requested_execution"], "execution")
        execution["target_id"] = "gpu"
        with pytest.raises(BenchmarkError, match="route is not admitted"):
            registered_runtime_gpu.verify_registered_gpu_observation(
                tmp_path, identity, {}, {}, authenticate_live_files=False
            )
    else:
        with pytest.raises(BenchmarkError, match=refusal):
            registered_runtime_gpu.verify_registered_gpu_observation(
                tmp_path, identity, {}, {}, authenticate_live_files=False
            )


@pytest.mark.parametrize(
    "stage", [pytest.param("build", id="pre-clock"), pytest.param("recheck", id="post-execution")]
)
def test_should_refuse_changed_runtime_before_new_query_when_gpu_public_probe_is_replayed(
    tmp_path: Path, registered_source_git: None, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    del registered_source_git
    # Given: actual synthetic public init/forward/capability receipts, not physical GPU proof.
    query, identity, directory, binding = public_gpu_probe(tmp_path, "julia", hardlink_runtime=True)
    verify_registered_probe(directory, binding, identity, authenticate_live_files=True)
    inputs = require_array(binding["runtime_inputs"], "retained runtime")
    (query.root / "build/observed-runtime.so").write_bytes(b"changed HIP bytes, same path/version")

    def forbidden_build(*_args: object, **_kwargs: object) -> None:
        pytest.fail("new build/engine launch reached before retained runtime authentication")

    monkeypatch.setattr(measurement_routes, "_registered_build", forbidden_build)
    monkeypatch.setattr(measurement_routes, "query_runtime_identity", forbidden_build)
    # When: the normal pre-clock route build prepares to admit the unchanged tuple.
    with pytest.raises(BenchmarkError, match="actual observed HIP runtime digest differs") as error:
        if stage == "build":
            measurement_routes._execute_route_build(
                query,
                inputs,
                measurement_routes._RouteBuildOptions(
                    measured=False, timeout_seconds=query.timeout_seconds
                ),
            )
        else:
            measurement_routes.reverify_measurement_route(
                query.root, binding, log_directory=query.root / "build/forbidden-new-probe"
            )
    # Then: actual old evidence is replayed before a clock or new engine/build can run.
    assert error.value.code == "BENCH_RUNTIME_IDENTITY"


def test_should_replay_retained_gpu_probe_when_original_host_libraries_are_unavailable(
    tmp_path: Path, registered_source_git: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del registered_source_git
    # Given: retained real synthetic public receipts, but the original host libraries are gone.
    query, identity, directory, binding = public_gpu_probe(tmp_path, "julia")
    (query.root / "build/observed-runtime.so").unlink()
    (query.root / "build/reactant-hip-target/libkamerton_reactant_hip_target.so").unlink()

    def forbidden_host_hash(*_args: object, **_kwargs: object) -> None:
        pytest.fail("offline replay consulted a live runtime or shim file")

    monkeypatch.setattr(registered_runtime_gpu, "regular_descriptor_identity", forbidden_host_hash)
    # When: the ordinary public-probe receipt verifier runs hardware-free replay.
    verify_registered_probe(directory, binding, identity, authenticate_live_files=False)
    # Then: joins and receipts still authenticate without any present-day runtime-byte claim.
    assert load_json(directory / "runtime-identity.json", "retained runtime") == identity


def test_should_refuse_gpu_public_probe_and_replay_when_only_host_capabilities_are_returned(
    gpu_metadata: tuple[RuntimeQuery, JsonObject, JsonObject, Path],
) -> None:
    # Given: a real synthetic public executable, but no actual GPU capability observation.
    query, producer, identity, _metadata = gpu_metadata
    directory = query.root / "build/public-gpu-refusal"
    # When: actual init, cached forward and capabilities execute through the normal live path.
    with pytest.raises(
        BenchmarkError, match="GPU runtime observation belongs to another target"
    ) as live:
        query_runtime_identity(replace(query, log_directory=directory))
    assert not (directory / "runtime-identity.json").exists()
    (directory / "runtime-identity.json").write_bytes(canonical_json_bytes(identity))
    binding = probe_replay_binding(query, identity, producer)
    with pytest.raises(
        BenchmarkError, match="GPU runtime observation belongs to another target"
    ) as replay:
        verify_registered_probe(directory, binding, identity, authenticate_live_files=False)
    # Then: removing either live or replay GPU admission makes this planted substitution pass.
    assert live.value.code == replay.value.code == "BENCH_RUNTIME_IDENTITY"


@pytest.fixture(
    params=[
        pytest.param("julia", id="reactant-gpu"),
    ]
)
def gpu_metadata(
    tmp_path: Path, request: pytest.FixtureRequest, registered_source_git: None
) -> tuple[RuntimeQuery, JsonObject, JsonObject, Path]:
    del registered_source_git
    return gpu_observation(tmp_path, str(request.param))


def test_should_join_existing_gpu_facts_when_shipping_producer_and_target_agree(
    gpu_metadata: tuple[RuntimeQuery, JsonObject, JsonObject, Path],
) -> None:
    # Given: synthetic retained producer and capability metadata for one existing GPU route.
    query, producer, identity, directory = gpu_metadata
    # When: admission and the retained-join helper used after public protocol execution run.
    require_registered_probe(query)
    verify_gpu_fixture(query, identity, directory)
    # Then: runtime-package and family facts stay route-specific, not a host producer relabeling.
    scope = require_object(producer["implementation"], "scope")
    assert scope["family_id"] == "julia"
    assert [
        require_object(row, "package")["name"]
        for row in require_array(identity["packages"], "packages")
    ] == ["Kamerton"]


@pytest.mark.parametrize(
    "fault,message",
    [
        pytest.param("family", "Julia producer scope differs", id="other-engine-producer"),
        pytest.param("lock", "actual route Manifest is not bound", id="other-route-manifest"),
    ],
)
def test_should_refuse_capture_when_gpu_producer_is_from_another_scope(
    gpu_metadata: tuple[RuntimeQuery, JsonObject, JsonObject, Path], fault: str, message: str
) -> None:
    # Given: a valid synthetic GPU producer with one host/other-family substitution.
    query, producer, identity, _directory = gpu_metadata
    changed = copy.deepcopy(producer)
    if fault == "family":
        require_object(changed["implementation"], "scope")["family_id"] = "other_engine"
    else:
        other_lock = "build/unbound-manifest/Manifest.toml"
        other_manifest = query.root / other_lock
        other_manifest.parent.mkdir(parents=True, exist_ok=True)
        other_manifest.write_text(
            '[[deps.Kamerton]]\nuuid="shared-control"\nversion="0.1.0"\n'
            '[[deps.ForeignControl]]\nuuid="foreign-control"\nversion="0.1.0"\n',
            encoding="utf-8",
        )
        require_object(
            require_array(require_object(changed["dependency_locks"], "locks")["files"], "files")[
                0
            ],
            "lock",
        )["path"] = other_lock
        # Existing generic lock authentication stays in force before route selection.
        require_object(
            require_array(require_object(changed["dependency_locks"], "locks")["files"], "files")[
                0
            ],
            "lock",
        )["sha256"] = sha256_bytes(other_manifest.read_bytes())
    # When: independent source plus the existing producer scope/lock gate is applied.
    with pytest.raises(BenchmarkError, match=message) as failure:
        capture_registered_runtime(query, changed, source_projection(identity))
    # Then: substituting a host or sibling producer never supplies GPU admission.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"


@pytest.mark.parametrize(
    "fault,message",
    [
        pytest.param("schema", "GPU assessment does not bind", id="host-evidence-schema"),
        pytest.param("assessment", "GPU assessment does not bind", id="changed-assessment"),
        pytest.param("target", "GPU runtime observation belongs", id="other-executed-device"),
        pytest.param("predicate", "GPU target was not affirmatively", id="unobserved-target"),
        pytest.param("toolchain", "GPU producer lacks", id="host-only-toolchain"),
        pytest.param("ordinal", "GPU hardware ordinal is invalid", id="invalid-device-ordinal"),
        pytest.param(
            "synthetic-runtime", "GPU executed runtime differs", id="synthetic-only-runtime"
        ),
        pytest.param("report-device", "GPU runtime observation belongs", id="report-device"),
        pytest.param("report-predicate", "GPU target was not affirmatively", id="report-predicate"),
        pytest.param(
            "report-predicate-device", "GPU target predicate belongs", id="report-predicate-device"
        ),
        pytest.param(
            "missing-predicate", "GPU target was not affirmatively", id="missing-predicate-field"
        ),
    ],
)
def test_should_refuse_gpu_join_when_observed_target_or_runtime_facts_change(
    gpu_metadata: tuple[RuntimeQuery, JsonObject, JsonObject, Path], fault: str, message: str
) -> None:
    # Given: synthetic already-authenticated metadata with one specific observation mutation.
    query, _producer, identity, directory = gpu_metadata
    evidence = load_json(directory / "capabilities/outputs/capability.json", "GPU control")
    if fault == "schema":
        evidence["schema"] = "kamerton.julia_capability_evidence/v1"
    elif fault == "target":
        require_object(
            require_object(evidence["device_key"], "device")["target_identity"], "target"
        )["value"] = "other-target"
    elif fault == "predicate":
        require_object(
            require_array(evidence["provider_predicates"], "predicates")[0], "predicate"
        )["predicate_value"] = False
    elif fault == "toolchain":
        require_object(identity["producer"], "producer")["toolchain"] = [
            {"name": "julia", "version": "1.13.1"}
        ]
    elif fault == "ordinal":
        require_object(evidence["target_join"], "join")["hip_device_ordinal"] = "-1"
    elif fault == "synthetic-runtime":
        evidence["executed_runtime_identity"] = "TEST_ONLY fabricated runtime"
    elif fault == "missing-predicate":
        evidence["provider_predicates"] = [{}]
    elif fault.startswith("report-"):
        path = directory / "capabilities/outputs/report.json"
        report = load_json(path, "GPU report control")
        capabilities = require_object(report["capabilities"], "capabilities")
        mutations: dict[str, tuple[str, str, JsonValue]] = {
            "report-device": ("device_rows", "device_id", "other"),
            "report-predicate": ("predicate_rows", "predicate_value", False),
            "report-predicate-device": ("predicate_rows", "device_id", "other"),
        }
        field, key, value = mutations[fault]
        require_object(require_array(capabilities[field], "rows")[0], "row")[key] = value
        path.write_bytes(canonical_json_bytes(report))
    save_evidence(directory, evidence)
    if fault == "assessment":
        evidence["assessment_identity"] = "0" * 64
        (directory / "capabilities/outputs/capability.json").write_bytes(
            canonical_json_bytes(evidence)
        )
    # When: the public snapshot producer must join the observed GPU evidence.
    with pytest.raises(BenchmarkError, match=message) as failure:
        verify_gpu_fixture(query, identity, directory)
    # Then: no host fallback, stale assessment, runtime omission or target substitution passes.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"


@pytest.mark.parametrize(
    "fault,message",
    [
        pytest.param("pjrt", "Reactant PJRT/HIP runtime join differs", id="different-pjrt-device"),
        pytest.param(
            "runtime", "Reactant PJRT/HIP runtime join differs", id="different-runtime-version"
        ),
        pytest.param("shim", "Reactant observation shim is not", id="unloaded-shim"),
        pytest.param("target", "Reactant PJRT/HIP runtime join differs", id="target-value"),
        pytest.param(
            "runtime-path", "observed HIP runtime path is invalid", id="relative-runtime-path"
        ),
        pytest.param("shim-path", "Reactant observation shim is not", id="other-shim-path"),
        pytest.param(
            "runtime-bytes",
            "actual observed HIP runtime digest differs",
            id="changed-runtime-bytes",
        ),
        pytest.param("shim-bytes", "actual observed shim digest differs", id="changed-shim-bytes"),
        pytest.param(
            "runtime-type",
            "actual observed HIP runtime cannot be authenticated",
            id="nonregular-runtime",
        ),
    ],
)
def test_should_refuse_reactant_join_when_pjrt_runtime_or_loaded_shim_differs(
    tmp_path: Path, registered_source_git: None, fault: str, message: str
) -> None:
    del registered_source_git
    # Given: a synthetic Reactant capability record with one changed existing target-join field.
    query, _producer, identity, directory = gpu_observation(tmp_path, "julia")
    evidence = load_json(directory / "capabilities/outputs/capability.json", "GPU control")
    join = require_object(evidence["target_join"], "join")
    if fault == "runtime-type":
        path = Path(str(join["runtime_path"]))
        path.unlink()
        path.mkdir()
    elif fault.endswith("-bytes"):
        path = (
            Path(str(join["runtime_path"]))
            if fault == "runtime-bytes"
            else query.root / str(join["shim_path"])
        )
        path.write_bytes(b"changed actual bytes without changing recorded path or version")
    else:
        key, value = {
            "pjrt": ("pjrt_local_hardware_id", "1"),
            "runtime": ("runtime_version", "70200000"),
            "shim": ("shim_sha256", "f" * 64),
            "target": ("target_value", "gfx0000"),
            "runtime-path": ("runtime_path", "build/observed-runtime.so"),
            "shim-path": ("shim_path", "build/other-shim.so"),
        }[fault]
        join[key] = value
    save_evidence(directory, evidence)
    # When: actual producer/runtime/target facts are joined under the existing record grammar.
    with pytest.raises(BenchmarkError, match=message) as failure:
        verify_gpu_fixture(query, identity, directory)
    # Then: the specific mismatch is refused, without inventing a new runtime identity field.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"


def test_should_refuse_capture_when_actual_reactant_manifest_bytes_change(
    tmp_path: Path, registered_source_git: None
) -> None:
    del registered_source_git
    # Given: authenticated Reactant metadata whose actual route Manifest becomes stale.
    query, producer, identity, _directory = gpu_observation(tmp_path, "julia")
    manifest = query.root / REACTANT_MANIFEST
    manifest.write_bytes(manifest.read_bytes() + b"# changed locked closure\n")
    # When: capture must reauthenticate actual route bytes, not only the producer path.
    with pytest.raises(BenchmarkError, match="runtime lock identity differs") as failure:
        capture_registered_runtime(query, producer, source_projection(identity))
    # Then: unchanged package/version claims cannot bless a changed Manifest.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"


def test_should_refuse_gpu_join_when_provider_predicates_member_is_absent(
    gpu_metadata: tuple[RuntimeQuery, JsonObject, JsonObject, Path],
) -> None:
    # Given: an otherwise authenticated GPU observation with the whole predicate member absent.
    query, _producer, identity, directory = gpu_metadata
    evidence = load_json(directory / "capabilities/outputs/capability.json", "GPU control")
    del evidence["provider_predicates"]
    save_evidence(directory, evidence)
    # When: the actual existing GPU join checks the retained public observation.
    with pytest.raises(BenchmarkError, match="GPU target was not affirmatively") as failure:
        verify_gpu_fixture(query, identity, directory)
    # Then: absence is a typed runtime refusal, never an unchecked KeyError.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"
