"""Committed forward-session settings become runnable plans only with this machine's own build."""

import shutil
from collections.abc import Callable
from contextlib import closing
from copy import deepcopy
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session import plan_preparation
from kamerton_benchmark.forward_session.plan_preparation import (
    PLAN_DIRECTORY,
    PreparationOptions,
    SessionSettings,
    prepare_session_plan,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_object,
)
from kamerton_benchmark.publication.same_computation import PHASE_VARIABLE, STORE_VARIABLE

from ..test_plan_settings import _change_warm_minimum, _settings_copy, _write
from .plan_preparation_support import (
    _folder_bytes,
    _history,
    _prepared_root,
    _record,
    _stub_plan_files,
)

_ROOT = Path(__file__).resolve().parents[5]
# The real closed-environment builder, kept before any test stubs it.
_CHILD_ENVIRONMENT = plan_preparation._child_environment


def test_should_refuse_a_relative_lock_before_writing_when_preparing(tmp_path: Path) -> None:
    # Given: valid settings and a lock path that depends on the working directory.
    path = _write(tmp_path, _settings_copy())
    # When: a plan is prepared.
    with pytest.raises(BenchmarkError) as caught:
        prepare_session_plan(
            tmp_path, path.relative_to(tmp_path), Path("machine.lock"), _history(tmp_path)
        )
    # Then: it refuses and no plan directory exists.
    assert caught.value.code == "BENCH_MEASUREMENT_LOCK"
    assert not (tmp_path / PLAN_DIRECTORY).exists()


@pytest.mark.parametrize(
    ("engine_plan", "device"),
    [
        ("mojo-max", None),
        ("cpp-hip", None),
        ("cpp-kokkos", None),
        ("mojo-max", Path("relative/device")),
        ("mojo-max", Path("/var/not-sysfs")),
        ("dotnet-optimized", Path("/sys/devices/gpu")),
    ],
    ids=(
        "gpu-missing",
        "hip-gpu-missing",
        "kokkos-gpu-missing",
        "gpu-relative",
        "gpu-outside-sysfs",
        "cpu-with-gpu",
    ),
)
def test_should_refuse_a_wrong_gpu_observation_when_preparing(
    tmp_path: Path, engine_plan: str, device: Path | None
) -> None:
    # Given: a real CPU/GPU setting with a missing, misplaced or inapplicable GPU observation.
    document = load_json(_ROOT / f"benchmarks/plans/{engine_plan}-forward-session.json", "settings")
    path = _write(tmp_path, document)
    # When: preparation validates the machine choices before reading outputs or writing plans.
    with closing(_history(tmp_path)) as history, pytest.raises(BenchmarkError):
        prepare_session_plan(
            tmp_path,
            path.relative_to(tmp_path),
            tmp_path / "lock",
            history,
            options=PreparationOptions(gpu_device_path=device),
        )
    # Then: no prepared folder exists, even though the engine itself is an admitted route.
    assert not (tmp_path / PLAN_DIRECTORY).exists()


def test_should_bind_the_gpu_observation_when_preparing_a_gpu_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a GPU plan using the existing immutable preparation machinery.
    _path, lock = _prepared_root(tmp_path, monkeypatch)
    document = load_json(_ROOT / "benchmarks/plans/mojo-max-forward-session.json", "settings")
    path = _write(tmp_path, document)
    _stub_plan_files(monkeypatch)
    observed: list[JsonObject] = []

    def plan_document(
        _settings: SessionSettings,
        binding: JsonObject,
        _workload: JsonObject,
        _machine: JsonObject,
        **_keywords: object,
    ) -> JsonObject:
        observed.append(deepcopy(binding))
        return {
            "plan_id": "plan",
            "measurement_parameters": _settings.document["measurement_parameters"],
        }

    monkeypatch.setattr(plan_preparation, "build_plan_document", plan_document)
    # When: the selected observation directory changes, without changing portable settings.
    with closing(_history(tmp_path)) as history:
        first = prepare_session_plan(
            tmp_path,
            path.relative_to(tmp_path),
            lock,
            history,
            options=PreparationOptions(gpu_device_path=Path("/sys/devices/first-gpu")),
        )
        second = prepare_session_plan(
            tmp_path,
            path.relative_to(tmp_path),
            lock,
            history,
            options=PreparationOptions(gpu_device_path=Path("/sys/devices/second-gpu")),
        )
    # Then: each route and immutable binding carry their own observation, never a silent default.
    assert [row["gpu_device_path"] for row in observed] == [
        "/sys/devices/first-gpu",
        "/sys/devices/second-gpu",
    ]
    assert first["binding"] != second["binding"]
    binding = load_json(
        tmp_path / str(require_object(first["binding"], "binding")["path"]), "binding"
    )
    assert (
        require_object(binding["machine"], "machine")["gpu_device_path"] == "/sys/devices/first-gpu"
    )


def test_should_report_the_existing_plans_when_an_identical_binding_is_prepared_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: plans already prepared for this settings, source, build and machine.
    path, lock = _prepared_root(tmp_path, monkeypatch)
    seen = _stub_plan_files(monkeypatch)
    first = prepare_session_plan(tmp_path, path.relative_to(tmp_path), lock, _history(tmp_path))
    before = _folder_bytes(tmp_path)
    # When: the identical binding is prepared again.
    again = prepare_session_plan(tmp_path, path.relative_to(tmp_path), lock, _history(tmp_path))
    # Then: nothing is written; the same plans are checked again and reported as existing.
    assert (first["existing"], again["existing"]) == (False, True)
    assert {name: again[name] for name in ("plan", "correctness_plan", "binding")} == {
        name: first[name] for name in ("plan", "correctness_plan", "binding")
    }
    assert _folder_bytes(tmp_path) == before
    assert [cell for cell, _store in seen] == ["plan.json", "correctness-plan.json"] * 2


def test_should_reuse_cpp_intent_when_only_unbound_future_build_products_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: actual registered selectors and settings, with labelled source/machine seams only.
    _path, lock = _prepared_root(tmp_path, monkeypatch)
    document = load_json(_ROOT / "benchmarks/plans/cpp-hip-forward-session.json", "settings")
    path = _write(tmp_path, document)
    for relative in ("spec/cpp-package-layout.json", "spec/quality-gates.json"):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_ROOT / relative, target)
    source: JsonObject = {
        "source_commit": None,
        "source_tree": "a" * 40,
        "source_object_format": "sha1",
        "source_input_paths": ["TEST_ONLY-source"],
        "spec_versions": {},
        "file_format_versions": {},
        "protocol_versions": {},
    }
    monkeypatch.setattr(plan_preparation, "source_identity", lambda *_args, **_kwargs: source)
    ordinary_binding = plan_preparation._route_binding
    _stub_plan_files(monkeypatch)
    monkeypatch.setattr(plan_preparation, "_route_binding", ordinary_binding)
    options = PreparationOptions(gpu_device_path=Path("/sys/devices/TEST_ONLY-GPU"))
    with closing(_history(tmp_path)) as history:
        first = prepare_session_plan(
            tmp_path, path.relative_to(tmp_path), lock, history, options=options
        )
        before = _folder_bytes(tmp_path)
        recorded = load_json(
            tmp_path / str(require_object(first["binding"], "binding")["path"]), "intent binding"
        )
        intent = require_object(recorded["build_intent"], "intent")
        image = tmp_path / str(intent["output_path"])
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"TEST_ONLY new image after preparation")
        (image.parent / "compiler-source-inputs.json").write_bytes(b"TEST_ONLY new proof bytes")
        # When: the source/recipe/machine declaration is prepared again, not an old image promise.
        again = prepare_session_plan(
            tmp_path, path.relative_to(tmp_path), lock, history, options=options
        )
    # Then: the same immutable intent files are reused and no build/product identity was invented.
    assert first["existing"] is False and again["existing"] is True
    assert first["binding"] == again["binding"] and _folder_bytes(tmp_path) == before
    assert "build_outputs" not in recorded and "runtime_inputs" not in recorded


def _other_lock(_monkeypatch: pytest.MonkeyPatch, lock: Path) -> Path:
    return lock.with_name("other.lock")


def _rebuilt_engine(monkeypatch: pytest.MonkeyPatch, lock: Path) -> Path:
    built = ([_record("engine.dll", "f")], [_record("global.json", "e")])
    monkeypatch.setattr(plan_preparation, "built_outputs", lambda *_arguments, **_keywords: built)
    monkeypatch.setattr(
        plan_preparation,
        "_route_binding",
        lambda *_arguments, **_keywords: {"build_outputs": [_record("engine.dll", "f")]},
    )
    return lock


def _other_runtime_input(monkeypatch: pytest.MonkeyPatch, lock: Path) -> Path:
    built = ([_record("engine.dll", "d")], [_record("global.json", "f")])
    monkeypatch.setattr(plan_preparation, "built_outputs", lambda *_arguments, **_keywords: built)
    return lock


def _other_power_profile(monkeypatch: pytest.MonkeyPatch, lock: Path) -> Path:
    observed = {"status": "observed", "value": "balanced"}
    monkeypatch.setattr(plan_preparation, "observe_sensor", lambda _path, **_keywords: observed)
    return lock


def _other_environment(monkeypatch: pytest.MonkeyPatch, lock: Path) -> Path:
    environment = {"PATH": "/usr/local/bin:/usr/bin"}
    monkeypatch.setattr(plan_preparation, "_child_environment", lambda _root: environment)
    return lock


def _other_measurement_policy(_monkeypatch: pytest.MonkeyPatch, lock: Path) -> Path:
    _change_warm_minimum(lock.parent)
    return lock


@pytest.mark.parametrize(
    "change",
    [
        _other_lock,
        _rebuilt_engine,
        _other_runtime_input,
        _other_power_profile,
        _other_environment,
        _other_measurement_policy,
    ],
    ids=[
        "other_lock",
        "rebuilt_engine",
        "other_runtime_input",
        "other_power_profile",
        "other_environment",
        "other_measurement_policy",
    ],
)
def test_should_prepare_a_folder_of_its_own_when_any_part_of_the_binding_differs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[pytest.MonkeyPatch, Path], Path],
) -> None:
    # Given: plans prepared for one binding of the same settings and engine source.
    path, lock = _prepared_root(tmp_path, monkeypatch)
    _stub_plan_files(monkeypatch)
    first = prepare_session_plan(tmp_path, path.relative_to(tmp_path), lock, _history(tmp_path))
    before = _folder_bytes(tmp_path)
    # When: one part of the machine or build binding changes and the plan is prepared again.
    other = change(monkeypatch, lock)
    second = prepare_session_plan(tmp_path, path.relative_to(tmp_path), other, _history(tmp_path))
    # Then: the new binding gets a new folder; the earlier folder is untouched.
    assert (first["existing"], second["existing"]) == (False, False)
    first_folder = Path(str(require_object(first["plan"], "plan")["path"])).parent
    second_folder = Path(str(require_object(second["plan"], "plan")["path"])).parent
    assert first_folder != second_folder
    assert first_folder.name[:-12] == second_folder.name[:-12]
    assert {
        name: data for name, data in _folder_bytes(tmp_path).items() if name in before
    } == before


def test_should_record_no_machine_local_tuning_setting_when_the_shell_sets_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an operator shell naming a tuning store and phase, and the real child environment.
    path, lock = _prepared_root(tmp_path, monkeypatch)
    _stub_plan_files(monkeypatch)
    monkeypatch.setattr(plan_preparation, "_child_environment", _CHILD_ENVIRONMENT)
    monkeypatch.setenv(STORE_VARIABLE, str(tmp_path / "store"))
    monkeypatch.setenv(PHASE_VARIABLE, "replay")
    routed: list[JsonObject] = []

    def route_binding(
        _root: Path,
        _storage: object,
        _settings: SessionSettings,
        child: JsonObject,
        **_keywords: object,
    ) -> JsonObject:
        routed.append(deepcopy(child))
        return {"build_outputs": [_record("engine.dll", "d")]}

    monkeypatch.setattr(plan_preparation, "_route_binding", route_binding)
    # When: the plan is prepared.
    prepared = prepare_session_plan(tmp_path, path.relative_to(tmp_path), lock, _history(tmp_path))
    # Then: neither the machine binding nor the route environment records either setting.
    binding = load_json(
        tmp_path / str(require_object(prepared["binding"], "binding")["path"]), "binding"
    )
    assert len(routed) == 1
    recorded = [require_object(binding["machine"], "machine")["environment"], *routed]
    assert all(
        name not in require_object(environment, "environment")
        for environment in recorded
        for name in (STORE_VARIABLE, PHASE_VARIABLE)
    )
    assert require_object(recorded[0], "environment")["PYTHONPATH"]
