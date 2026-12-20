"""Synthetic retained runtime custody and first-use CLI controls, not engine qualification."""

import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from benchmark_registered_runtime_support import registered_repository
from kamerton_benchmark import cli
from kamerton_benchmark.comparison.route_authority import COMPARISON_LAYOUT_PATH
from kamerton_benchmark.forward_session import plan_preparation, runtime_observation
from kamerton_benchmark.forward_session.plan_preparation import (
    SessionSettings,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
    validate_public_document,
)
from kamerton_benchmark.machine.measurement_cpu import _window
from kamerton_benchmark.runtime import interpreted_runtime, runtime_identity
from kamerton_benchmark.runtime.interpreted_runtime import query_runtime_identity
from kamerton_benchmark.runtime.interpreted_runtime_contract import interpreted_route_contract
from kamerton_benchmark.runtime.runtime_identity import RuntimeQuery
from kamerton_benchmark.runtime.source_binding import bound_source_environment
from kamerton_benchmark.storage.queue_authority import machine_lock
from meas_policy_test_support import load_synthetic_session_settings
from measurement.test_benchmark_measurement_build import located_source_git as source_git_fixture
from python_producer_source_test_support import stage_layout_input_tree
from registered_runtimes.test_interpreted_runtime import (
    successful_query,
    synthetic_interpreted_producer,
)

_ROOT = Path(__file__).resolve().parents[4]
registered_source_git = source_git_fixture


def _settings(name: str = "python-jax-cpu") -> SessionSettings:
    return load_synthetic_session_settings(Path(f"benchmarks/plans/{name}-forward-session.json"))


def _source() -> JsonObject:
    return {
        "source_commit": "a" * 40,
        "source_tree": "b" * 40,
        "source_object_format": "sha1",
        "source_input_paths": ["synthetic.py"],
        "spec_versions": {"synthetic": "1"},
        "file_format_versions": {"synthetic": "1"},
        "protocol_versions": {"engine": "1"},
    }


@pytest.fixture
def retained_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> tuple[SessionSettings, Path, JsonObject, JsonObject]:
    """Real query-capture/receipt readers with an explicitly synthetic supervisor result."""
    plan = getattr(request, "param", "benchmarks/plans/python-jax-cpu-forward-session.json")
    settings, source = load_synthetic_session_settings(Path(plan)), _source()
    if settings.engine_id == "python_pytorch":
        source["source_tree"] = stage_layout_input_tree(
            tmp_path, COMPARISON_LAYOUT_PATH, (_ROOT / COMPARISON_LAYOUT_PATH).read_bytes()
        )
        source["source_input_paths"] = [COMPARISON_LAYOUT_PATH]
    producer, packages = synthetic_interpreted_producer(tmp_path, settings.engine_id, source)
    base = {"PATH": "/usr/bin", "PYTHONPATH": "synthetic-import-roots"}
    monkeypatch.setattr(runtime_identity, "source_identity", lambda *_args, **_kwargs: source)
    monkeypatch.setattr(runtime_observation, "source_identity", lambda *_args, **_kwargs: source)
    monkeypatch.setattr(interpreted_runtime, "capture_source_binding", lambda *_args: source)
    monkeypatch.setattr(
        interpreted_runtime, "run_direct_child", lambda *_args: successful_query(producer, packages)
    )
    directory = tmp_path / "build/observation"
    query = RuntimeQuery(
        tmp_path,
        Path(sys.executable),
        settings.engine_id,
        bound_source_environment(base, source),
        directory / "runtime-query",
    )
    identity = query_runtime_identity(query)
    (directory / "source.json").write_bytes(canonical_json_bytes(source))
    path = directory / "runtime-identity.json"
    path.write_bytes(canonical_json_bytes(identity))
    monkeypatch.setattr(
        runtime_observation,
        "runtime_outputs",
        lambda *_args: (
            [sys.executable, *interpreted_route_contract(settings.engine_id).launch_suffix],
            [],
            [],
        ),
    )
    monkeypatch.setattr(runtime_observation, "runtime_environment", lambda *_args: base.copy())

    def supervised_producer(
        _root: Path, observed_directory: Path, execution: JsonObject, observed_identity: JsonObject
    ) -> JsonObject:
        assert observed_directory == directory and observed_identity == identity
        if execution != settings.execution:
            raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "supervised forward route differs")
        return producer

    monkeypatch.setattr(runtime_observation, "python_forward_producer", supervised_producer)
    monkeypatch.setattr(
        runtime_observation,
        "verify_route_probe",
        lambda *_args, **_kwargs: {"status": "implemented"},
    )

    # A preparation call must never fall back to the launching query.
    def forbidden(*_args: object) -> JsonObject:
        raise AssertionError("launch-free preparation attempted an engine query")

    monkeypatch.setattr(runtime_observation, "query_runtime_identity", forbidden)
    return settings, path, producer, cast(JsonObject, base)


@pytest.mark.parametrize(
    "retained_python",
    (
        "benchmarks/plans/python-jax-cpu-forward-session.json",
        "benchmarks/plans/comparison-anchors/pytorch_cpu_bf16.json",
    ),
    ids=("registered", "unranked-comparison"),
    indirect=True,
)
def test_should_replay_full_producer_and_query_receipt_when_observation_is_authenticated(
    tmp_path: Path,
    retained_python: tuple[SessionSettings, Path, JsonObject, JsonObject],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a retained ordinary runtime query with authenticated host/lock/source bytes.
    settings, path, producer, base = retained_python
    guard_calls: list[tuple[Path, Path, JsonObject, JsonObject]] = []
    monkeypatch.setattr(
        "kamerton_benchmark.runtime.pytorch_fp32_replay.check_public_forwards",
        lambda root, directory, execution, identity: guard_calls.append(
            (root, directory, execution, identity)
        ),
    )
    # When: launch-free preparation replays that observation.
    observed = runtime_observation.authenticate_runtime_observation(
        tmp_path, settings, path, cast(dict[str, str], base)
    )
    # Then: interpreted build absence and the full producer digest bind, never a host/script hash.
    assert observed["build_outputs"] == []
    assert observed["producer_identity_sha256"] == sha256_bytes(canonical_json_bytes(producer))
    assert (
        observed["producer_identity_sha256"]
        != require_object(require_object(observed["identity"], "identity")["executable"], "host")[
            "sha256"
        ]
    )
    assert observed["reference"] in require_array(observed["inputs"], "inputs")
    assert guard_calls == (
        [(tmp_path, path.parent, settings.execution, observed["identity"])]
        if settings.engine_id == "python_pytorch"
        else []
    )


@pytest.mark.parametrize(
    "fault",
    (None, "route", "source", "malformed"),
    ids=("valid", "route", "source", "malformed"),
)
def test_should_require_existing_public_probe_replay_when_registered_julia_runtime_is_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registered_source_git: None,
    fault: str | None,
) -> None:
    del registered_source_git
    # Given: synthetic Julia public facts with real wrapper, source and Manifest authentication.
    query, _cell, producer, identity = registered_repository(tmp_path)
    settings = _settings("julia-cpu")
    settings = replace(
        settings, document=settings.document | {"requested_execution": query.execution}
    )
    directory = query.root / "build/retained-public-probe"
    directory.mkdir()
    source = runtime_identity.source_identity(query.root, engine_id=query.engine_id)
    (directory / "source.json").write_bytes(canonical_json_bytes(source))
    path = directory / "runtime-identity.json"
    if fault == "route":
        require_object(identity["requested_execution"], "execution")["device_id"] = "other"
    elif fault == "source":
        identity["source_tree"] = "c" * 40
    elif fault == "malformed":
        identity.pop("producer")
    path.write_bytes(canonical_json_bytes(identity))
    monkeypatch.setattr(
        runtime_observation, "runtime_environment", lambda *_args: query.environment
    )
    replayed: list[Path] = []

    def replay(
        directory: Path, binding: JsonObject, actual: JsonObject, *, authenticate_live_files: bool
    ) -> None:
        assert authenticate_live_files and actual == identity
        assert binding["producer_identity_sha256"] == sha256_bytes(canonical_json_bytes(producer))
        replayed.append(directory)

    monkeypatch.setattr(runtime_observation, "verify_registered_probe", replay)
    monkeypatch.setattr(
        runtime_observation,
        "verify_route_probe",
        lambda *_args, **_kwargs: {"status": "implemented"},
    )
    # When: preparation authenticates retained Julia facts without ever launching the fake engine.
    # Then: valid retained facts replay once; malformed or mismatched facts are refused.
    if fault is None:
        observed = runtime_observation.authenticate_runtime_observation(
            query.root, settings, path, {}
        )
        assert observed["argv"] == [str(query.interpreter)]
        assert (
            observed["producer_identity_sha256"]
            != require_object(require_array(observed["build_outputs"], "outputs")[0], "launcher")[
                "sha256"
            ]
        )
        assert replayed == [directory]
    else:
        with pytest.raises(BenchmarkError):
            runtime_observation.authenticate_runtime_observation(query.root, settings, path, {})
        assert replayed == []


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("source", id="source"),
        pytest.param("host", id="host"),
        pytest.param("packages", id="packages"),
        pytest.param("engine", id="engine"),
        pytest.param("environment", id="environment"),
        pytest.param("stdout", id="stdout"),
        pytest.param("stderr", id="stderr"),
        pytest.param("truncated", id="truncated"),
        pytest.param("route", id="route"),
        pytest.param("forward-producer", id="forward-producer"),
        pytest.param("capability", id="capability"),
    ],
)
def test_should_refuse_retained_observations_when_evidence_is_mismatched_or_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retained_python: tuple[SessionSettings, Path, JsonObject, JsonObject],
    fault: str,
) -> None:
    # Given: one mutated retained observation; receipt and public-join readers stay real.
    settings, path, producer, base = retained_python
    directory = path.parent
    if fault == "source":
        source = _source() | {"source_tree": "c" * 40}
        (directory / "source.json").write_bytes(canonical_json_bytes(source))
    elif fault in {"host", "packages", "engine"}:
        identity = load_json(path, "identity")
        if fault == "host":
            require_object(identity["executable"], "host")["sha256"] = "0" * 64
        elif fault == "packages":
            identity["packages"] = [{"name": "other", "version": "2"}]
        else:
            identity["engine_id"] = "python_iree"
        path.write_bytes(canonical_json_bytes(identity))
    elif fault in {"environment", "truncated"}:
        receipt = directory / "runtime-query/process.json"
        document = load_json(receipt, "receipt")
        if fault == "environment":
            document["argv"] = ["unobserved-host"]
        else:
            require_object(document["stdout"], "stream")["truncated"] = True
        receipt.write_bytes(canonical_json_bytes(document))
    elif fault in {"stdout", "stderr"}:
        (directory / "runtime-query" / fault).write_bytes(b"truncated or injected bytes")
    elif fault == "route":
        document = deepcopy(settings.document)
        require_object(document["requested_execution"], "execution")["backend_id"] = "other"
        settings = replace(settings, document=document)
    elif fault == "forward-producer":
        monkeypatch.setattr(
            runtime_observation,
            "python_forward_producer",
            lambda *_args: producer | {"toolchain": [{"name": "changed", "version": "1"}]},
        )
    else:
        monkeypatch.setattr(
            runtime_observation,
            "verify_route_probe",
            lambda *_args, **_kwargs: {"status": "not_started"},
        )
    # When: authenticating the mutated retained observation without launching an engine.
    with pytest.raises(BenchmarkError):
        runtime_observation.authenticate_runtime_observation(
            tmp_path, settings, path, cast(dict[str, str], base)
        )
    # Then: no malformed observation becomes a ready plan and failure evidence stays intact.
    assert path.exists()  # Failure evidence is preserved.


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("julia-cpu", id="julia-cpu"),
        pytest.param("julia-reactant-cpu", id="julia-reactant-cpu"),
        pytest.param("julia-gpu", id="julia-gpu"),
        pytest.param("python-jax-cpu", id="python-jax-cpu"),
        pytest.param("python-iree-cpu", id="python-iree-cpu"),
        pytest.param("python-triton-gpu", id="python-triton-gpu"),
    ],
)
def test_should_require_explicit_observation_when_runtime_preparation_runs_without_launch(
    name: str,
) -> None:
    # Given: a runtime route settings file with no retained observation input.
    settings = _settings(name)
    # When: launch-free authentication runs without a retained runtime observation path.
    with pytest.raises(BenchmarkError, match="observe-session-runtime first") as caught:
        runtime_observation.authenticate_runtime_observation(_ROOT, settings, None, {})
    # Then: authentication refuses with BENCH_RUNTIME_IDENTITY.
    assert caught.value.code == "BENCH_RUNTIME_IDENTITY"


def test_should_admit_reactant_cpu_when_the_committed_route_requests_it() -> None:
    # Given: the registered Reactant CPU route.
    execution = _settings("julia-reactant-cpu").execution
    # When: check ordinary runtime admission.
    runtime_observation.require_runtime_route(execution)
    # Then: changing just its device does not admit a GPU route.
    with pytest.raises(BenchmarkError, match="requested Julia runtime route is not admitted"):
        runtime_observation.require_runtime_route(execution | {"device_id": "gfx1151"})


def _first_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, list[RuntimeQuery]]:
    settings = _settings()
    path = tmp_path / "settings.json"
    path.write_bytes(canonical_json_bytes(settings.document))
    settings = replace(settings, path=path)
    monkeypatch.setattr(plan_preparation, "load_session_settings", lambda *_args: settings)
    monkeypatch.setattr(
        plan_preparation,
        "_write_workload",
        lambda *_args: {"path": "workload.json", "sha256": "a" * 64, "byte_count": 1},
    )
    monkeypatch.setattr(plan_preparation, "_child_environment", lambda *_args: {"PATH": "/usr/bin"})
    monkeypatch.setattr(runtime_observation, "runtime_route", lambda *_args: {"target_id": "cpu"})
    monkeypatch.setattr(
        runtime_observation,
        "runtime_outputs",
        lambda *_args: ([sys.executable, "-m", "kamerton_jax.runner"], [], []),
    )
    monkeypatch.setattr(
        runtime_observation, "runtime_environment", lambda *_args: {"PATH": "/usr/bin"}
    )
    monkeypatch.setattr(runtime_observation, "source_identity", lambda *_args, **_kwargs: _source())
    monkeypatch.setattr(runtime_observation, "_guard_observation", lambda *_args: None)
    monkeypatch.setattr(runtime_observation, "_observe_python", lambda *_args: None)
    seen: list[RuntimeQuery] = []

    def query(context: RuntimeQuery) -> JsonObject:
        seen.append(context)
        return {"kind": "interpreted_runtime", "engine_id": "python_jax"}

    monkeypatch.setattr(runtime_observation, "query_runtime_identity", query)
    return tmp_path / "machine.lock", seen


def test_should_observe_first_use_when_no_prior_plan_or_benchmark_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: installed-runtime/source observations are stubbed; no benchmark folder exists.
    lock, seen = _first_use(tmp_path, monkeypatch)
    # When: the explicit launching command runs under the real common lock.
    result = runtime_observation.observe_session_runtime(tmp_path, Path("settings.json"), lock)
    # Then: only the existing runtime kind is retained, with explicit no-timing/publication claims.
    assert len(seen) == 1 and seen[0].execution is None
    reference = require_object(result["runtime_observation"], "observation")
    assert load_json(tmp_path / str(reference["path"]), "runtime")["kind"] == "interpreted_runtime"
    assert result["engine_executed"] is True and result["timed"] is False
    assert result["publication_eligible"] is False
    validate_public_document(
        _ROOT,
        "command-envelope.schema.json",
        {
            "schema": cli.COMMAND_SCHEMA,
            "command": "observe-session-runtime",
            "status": "success",
            "data": result,
            "errors": [],
        },
    )


def test_should_refuse_observation_when_machine_lock_is_already_held(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: another owner holds the actual common lock.
    lock, seen = _first_use(tmp_path, monkeypatch)
    # When: observe_session_runtime attempts to start while the lock is held.
    with machine_lock(lock), pytest.raises(BenchmarkError, match="resource is locked"):
        runtime_observation.observe_session_runtime(tmp_path, Path("settings.json"), lock)
    # Then: no engine query, prior benchmark dependency or disposable failed evidence was created.
    assert seen == [] and not (tmp_path / "build/benchmark/runtime-observations").exists()


def test_should_preserve_failed_guard_evidence_when_shared_resources_are_unfit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the shared resource boundary refuses this observation attempt.
    lock, seen = _first_use(tmp_path, monkeypatch)

    def refuse(*_args: object) -> None:
        raise BenchmarkError("BENCH_MEAS_FITNESS", "synthetic competing resource")

    monkeypatch.setattr(runtime_observation, "_guard_observation", refuse)
    # When: observe_session_runtime runs under unfit shared resources.
    with pytest.raises(BenchmarkError, match="competing resource"):
        runtime_observation.observe_session_runtime(tmp_path, Path("settings.json"), lock)
    # Then: its folder remains, but no complete observation marker or engine query exists.
    folders = list((tmp_path / "build/benchmark/runtime-observations").iterdir())
    assert len(folders) == 1 and not (folders[0] / "runtime-identity.json").exists()
    assert seen == []


def _busy_boundary() -> JsonObject:
    busy_window = _window(
        {
            "utc": "2026-11-19T00:00:00+00:00",
            "monotonic_ns": "0",
            "proc_stat": "cpu 0 0 0 0 0 0 0 0",
        },
        {
            "utc": "2026-11-19T00:00:10+00:00",
            "monotonic_ns": "10000000000",
            "proc_stat": "cpu 80 0 0 20 0 0 0 0",
        },
    )
    return {
        "lock": {"valid": True},
        "host": {
            "power_profile": {"status": "observed", "value": "performance"},
            "mains": {"status": "online"},
            "processor_use": busy_window,
        },
        "gpu": {"applicable": False},
    }


def test_should_enforce_prep_timeout_and_override_when_observing_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a controlled runtime setup with real _guard_observation over an 80% busy CPU window.
    real_guard = runtime_observation._guard_observation
    lock, seen = _first_use(tmp_path, monkeypatch)
    boundary = _busy_boundary()
    monkeypatch.setattr(runtime_observation, "_guard_observation", real_guard)
    monkeypatch.setattr(
        runtime_observation, "session_start_boundary", lambda *_args, **_kwargs: boundary
    )
    with pytest.raises(BenchmarkError) as bad_check:
        runtime_observation.observe_session_runtime(
            tmp_path,
            Path("settings.json"),
            lock,
            options=runtime_observation.ObservationOptions(
                fitness_overrides=("load_average_1m_max=off",),
            ),
        )
    assert bad_check.value.code == "BENCH_ARGUMENTS"
    assert not (tmp_path / "build/benchmark/runtime-observations").exists()
    with pytest.raises(BenchmarkError):
        runtime_observation.observe_session_runtime(tmp_path, Path("settings.json"), lock)
    assert seen == []
    # When: passing cpu_busy_percent_max=off, observation passes and uses prep timeout 600s.
    result = runtime_observation.observe_session_runtime(
        tmp_path,
        Path("settings.json"),
        lock,
        options=runtime_observation.ObservationOptions(
            fitness_overrides=("cpu_busy_percent_max=off",),
        ),
    )
    # Then: prep timeout and fitness-overrides.json match declared values.
    expected_prep_timeout = 600
    assert len(seen) == 1 and seen[0].timeout_seconds == expected_prep_timeout
    obs_dir = (tmp_path / str(require_object(result["runtime_observation"], "obs")["path"])).parent
    overrides_doc = load_json(obs_dir / runtime_observation.FITNESS_OVERRIDES_ARTIFACT, "overrides")
    assert overrides_doc == {
        "schema": runtime_observation.FITNESS_OVERRIDES_SCHEMA,
        "fitness_overrides": {"cpu_busy_percent_max": "off"},
    }


def test_should_refuse_deleted_fitness_overrides_when_retained_session_start_was_unfit(
    tmp_path: Path,
    retained_python: tuple[SessionSettings, Path, JsonObject, JsonObject],
) -> None:
    # Given: a retained observation from an 80% busy host carrying fitness-overrides.json.
    settings, path, _producer, base = retained_python
    directory = path.parent
    (directory / "session-start.json").write_bytes(canonical_json_bytes(_busy_boundary()))
    overrides_path = directory / runtime_observation.FITNESS_OVERRIDES_ARTIFACT
    overrides_path.write_bytes(
        canonical_json_bytes(
            {
                "schema": runtime_observation.FITNESS_OVERRIDES_SCHEMA,
                "fitness_overrides": {"cpu_busy_percent_max": "off"},
            }
        )
    )
    authenticated = runtime_observation.authenticate_runtime_observation(
        tmp_path, settings, path, cast(dict[str, str], base)
    )
    assert authenticated["fitness_overrides"] == {"cpu_busy_percent_max": "off"}
    # When: deleting fitness-overrides.json without changing the unfit session-start.json.
    overrides_path.unlink()
    # Then: authenticating the retained observation refuses against strict default thresholds.
    with pytest.raises(BenchmarkError, match="cpu_busy_exceeded") as failure:
        runtime_observation.authenticate_runtime_observation(
            tmp_path, settings, path, cast(dict[str, str], base)
        )
    assert failure.value.code == "BENCH_MEAS_FITNESS"
