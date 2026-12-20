"""Observation-to-plan path custody with real FileStores, source bytes and depth admission."""

import shutil
from contextlib import closing
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.forward_session import plan_preparation, runtime_observation
from kamerton_benchmark.forward_session.plan_preparation import PreparationOptions, SessionSettings
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement.measurement_work import (
    _MAXIMUM_BUNDLE_DEPTH,
    StorageContext,
    preflight_measurement,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.runtime import interpreted_runtime, runtime_identity
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.store import FileStore
from meas_policy_test_support import install_synthetic_meas_policy

from .preparation.plan_preparation_support import _answer_root
from .test_runtime_observation import _ROOT
from .test_runtime_observation import retained_python as retained_python_fixture

retained_python = retained_python_fixture


def _copy_plan_inputs(root: Path) -> None:
    shutil.copytree(_answer_root(root / "answer-stage"), root, dirs_exist_ok=True)
    for name in (
        "spec/engines.json",
        "spec/quality-gates.json",
        "spec/python-package-layout.json",
        "spec/decisions/SCEN-001.json",
        "benchmarks/forward-session-settings.json",
        "benchmarks/route-names.json",
        "benchmarks/comparison-anchors.json",
    ):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_ROOT / name, target)
    install_synthetic_meas_policy(root)


def _observe_synthetic_forward(
    _query: runtime_identity.RuntimeQuery,
    _cell: object,
    storage: StorageContext,
    _identity: JsonObject,
    _deadline: int,
) -> None:
    """Supply only the engine output; production storage and path checks remain real."""
    storage.store.create_directory(Path("forward/outputs"))
    storage.store.create_once_json(
        storage.store.root / "forward/outputs/report.json", {"synthetic": True}
    )
    storage.store.create_directory(Path("capabilities/outputs/payloads"))
    storage.store.create_once_bytes(
        storage.store.root / f"capabilities/outputs/payloads/{'a' * 64}", b"payload"
    )


def _bind_observed_python_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retained_python: tuple[SessionSettings, Path, JsonObject, JsonObject],
) -> tuple[SessionSettings, Path]:
    settings, retained, producer, base = retained_python
    _copy_plan_inputs(tmp_path)
    settings_path = tmp_path / "settings.json"
    settings_path.write_bytes(settings.path.read_bytes())
    source = load_json((retained.parent / "source.json").resolve(), "synthetic source")
    observations_root = tmp_path / "build/benchmark/runtime-observations"

    def observed_producer(
        _root: Path, observed_directory: Path, execution: JsonObject, _observed_identity: JsonObject
    ) -> JsonObject:
        assert observed_directory.parent == observations_root
        assert execution == settings.execution
        return producer

    monkeypatch.setattr(plan_preparation, "source_identity", lambda *_args, **_kwargs: source)
    monkeypatch.setattr(
        plan_preparation, "_child_environment", lambda *_args: cast(dict[str, str], base)
    )
    monkeypatch.setattr(
        plan_preparation,
        "observe_sensor",
        lambda *_args, **_kwargs: {"status": "observed", "value": "performance"},
    )
    monkeypatch.setattr(plan_preparation, "built_outputs", lambda *_args, **_kwargs: ([], []))
    monkeypatch.setattr(
        runtime_observation, "query_runtime_identity", interpreted_runtime.query_runtime_identity
    )
    monkeypatch.setattr(runtime_observation, "_guard_observation", lambda *_args: None)
    monkeypatch.setattr(runtime_observation, "_observe_python", _observe_synthetic_forward)
    monkeypatch.setattr(runtime_observation, "python_forward_producer", observed_producer)
    return settings, settings_path


def test_should_prepare_observed_runtime_when_depth_is_nine_and_a_tenth_component_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retained_python: tuple[SessionSettings, Path, JsonObject, JsonObject],
) -> None:
    # Given: real answer bytes, FileStores, runtime receipts and path inventory. Only SDK/engine
    # facts and machine fitness are synthetic; no path/depth/budget/preparation owner is mocked.
    _settings, settings_path = _bind_observed_python_environment(
        tmp_path, monkeypatch, retained_python
    )
    # When: production observation and preparation collect/retain the real file paths.
    result = runtime_observation.observe_session_runtime(
        tmp_path, settings_path, tmp_path / "machine.lock"
    )
    observation = require_object(result["runtime_observation"], "observation")
    with closing(FileStore(tmp_path / "build/benchmark/state")) as history:
        prepared = plan_preparation.prepare_session_plan(
            tmp_path,
            settings_path,
            tmp_path / "machine.lock",
            history,
            options=PreparationOptions(runtime_observation=Path(str(observation["path"]))),
        )
        plan_path = tmp_path / str(require_object(prepared["plan"], "plan")["path"])
        document = load_json(plan_path, "prepared plan")
        cell = require_object(require_array(document["cells"], "cells")[0], "cell")
        binding = require_object(cell["route_binding"], "binding")
        references = require_array(binding["runtime_inputs"], "runtime inputs")
        # Then: actual route-inputs capture fits nine, including capability payload sidecars.
        depths = [
            len(Path("route-inputs", str(require_object(row, "input")["path"])).parts)
            for row in references
        ]
        assert max(depths) == _MAXIMUM_BUNDLE_DEPTH
        assert (
            tmp_path / str(require_object(prepared["correctness_plan"], "twin")["path"])
        ).is_file()
        # A real tenth component must still fire the production preflight depth guard.
        directory = (tmp_path / str(observation["path"])).parent
        with closing(FileStore(directory)) as store:
            store.create_directory(Path("extra/capabilities/outputs/payloads"))
            store.create_once_bytes(
                store.root / f"extra/capabilities/outputs/payloads/{'b' * 64}", b"extra"
            )
        references.append(
            file_record(tmp_path, directory / f"extra/capabilities/outputs/payloads/{'b' * 64}")
        )
        invalid = tmp_path / "build/tenth-component-plan.json"
        invalid.write_bytes(canonical_json_bytes(document))
        plan = load_plan(tmp_path, invalid)
        with pytest.raises(BenchmarkError) as caught:
            preflight_measurement(tmp_path, plan, plan.cells[0], history)
        assert caught.value.code == "BENCH_ARTIFACT_DEPTH"


def test_should_carry_observed_fitness_overrides_when_preparing_plans(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retained_python: tuple[SessionSettings, Path, JsonObject, JsonObject],
) -> None:
    # Given: a Python route observed with --fitness-check cpu_busy_percent_max=off.
    _settings, settings_path = _bind_observed_python_environment(
        tmp_path, monkeypatch, retained_python
    )
    observed = runtime_observation.observe_session_runtime(
        tmp_path,
        settings_path,
        tmp_path / "machine.lock",
        options=runtime_observation.ObservationOptions(
            fitness_overrides=("cpu_busy_percent_max=off",),
        ),
    )
    obs_path = Path(str(require_object(observed["runtime_observation"], "observation")["path"]))
    # When: preparing the session plan without repeating --fitness-check.
    with closing(FileStore(tmp_path / "build/benchmark/state")) as history:
        prepared = plan_preparation.prepare_session_plan(
            tmp_path,
            settings_path,
            tmp_path / "machine.lock",
            history,
            options=PreparationOptions(runtime_observation=obs_path),
        )
        # Then: both plan.json and correctness-plan.json inherit the observation's fitness override.
        for plan_key in ("plan", "correctness_plan"):
            document = load_json(
                tmp_path / str(require_object(prepared[plan_key], plan_key)["path"]),
                plan_key,
            )
            fitness = require_object(
                require_object(document["measurement_parameters"], "parameters")["fitness"],
                "fitness",
            )
            assert fitness["fitness_overrides"] == {
                "cpu_busy_percent_max": {"default": "5", "value": "off"}
            }
        # Re-passing a conflicting override on plan preparation refuses with BENCH_ARGUMENTS.
        with pytest.raises(BenchmarkError) as conflict:
            plan_preparation.prepare_session_plan(
                tmp_path,
                settings_path,
                tmp_path / "machine.lock",
                history,
                options=PreparationOptions(
                    runtime_observation=obs_path,
                    fitness_overrides=("cpu_busy_percent_max=80",),
                ),
            )
        assert conflict.value.code == "BENCH_ARGUMENTS"
