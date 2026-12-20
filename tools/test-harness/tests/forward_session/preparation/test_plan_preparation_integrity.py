"""A prepared plan folder is never rewritten, and changed or incomplete bytes are refused."""

import json
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session import plan_preparation
from kamerton_benchmark.forward_session.plan_preparation import (
    PLAN_DIRECTORY,
    SessionSettings,
    prepare_session_plan,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_object,
)
from kamerton_benchmark.storage.store import FileStore

from .plan_preparation_support import (
    _folder_bytes,
    _history,
    _prepared_root,
    _record,
    _stub_plan_files,
)


def _without_binding(folder: Path) -> None:
    (folder / "binding.json").unlink()


def _other_binding(folder: Path) -> None:
    binding = load_json(folder / "binding.json", "binding")
    binding["settings_sha256"] = "0" * 64
    (folder / "binding.json").write_text(json.dumps(binding))


def _other_decision_binding(folder: Path) -> None:
    binding = load_json(folder / "binding.json", "binding")
    require_object(binding["decision_digests"], "decisions")["MEAS-001"] = "0" * 64
    (folder / "binding.json").write_text(json.dumps(binding))


@pytest.mark.parametrize(
    "changed_file",
    ["plan.json", "correctness-plan.json", "seed.json", "workload.json", "route/witness.json"],
    ids=["plan", "correctness-plan", "seed", "workload", "route-witness"],
)
def test_should_refuse_changed_generated_bytes_when_the_input_binding_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed_file: str
) -> None:
    # Given: actual immutable preparation, with machine/build and plan admission stubbed.
    path, lock = _prepared_root(tmp_path, monkeypatch)
    seen = _stub_plan_files(monkeypatch)

    def write_workload(_root: Path, store: FileStore, *_arguments: object) -> JsonObject:
        for name in ("seed.json", "workload.json", "route/witness.json"):
            store.create_once_json(store.root / name, {"input": "original"})
        return {}

    monkeypatch.setattr(plan_preparation, "_write_workload", write_workload)
    with closing(_history(tmp_path)) as history:
        first = prepare_session_plan(tmp_path, path, lock, history)
        folder = (tmp_path / str(require_object(first["plan"], "plan")["path"])).parent
        binding = (folder / "binding.json").read_bytes()
        changed = load_json(folder / changed_file, "generated file")
        changed["plan_id" if changed_file.endswith("plan.json") else "input"] = "changed"
        (folder / changed_file).write_text(json.dumps(changed))
        before = _folder_bytes(tmp_path)
        preflights = len(seen)
        # When: input settings/build/machine still match, but one valid JSON payload changed.
        with pytest.raises(BenchmarkError, match="never rewritten") as caught:
            prepare_session_plan(tmp_path, path, lock, history)
    # Then: refusal precedes preflight and preserves all files, including the original binding.
    assert caught.value.code == "BENCH_SESSION_SETTINGS"
    assert len(seen) == preflights
    assert (folder / "binding.json").read_bytes() == binding
    assert _folder_bytes(tmp_path) == before


@pytest.mark.parametrize(
    "damage",
    ["missing-inventory", "truncated", "missing-plan", "extra", "symlink"],
    ids=["missing-inventory", "truncated", "missing-plan", "extra", "symlink"],
)
def test_should_refuse_incomplete_generated_inventory_when_reusing_a_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    # Given: the existing completion record must cover exactly the generated files.
    path, lock = _prepared_root(tmp_path, monkeypatch)
    _stub_plan_files(monkeypatch)
    with closing(_history(tmp_path)) as history:
        first = prepare_session_plan(tmp_path, path, lock, history)
        folder = (tmp_path / str(require_object(first["plan"], "plan")["path"])).parent
        if damage == "missing-inventory":
            binding = load_json(folder / "binding.json", "binding")
            del binding["prepared_files"]
            (folder / "binding.json").write_text(json.dumps(binding))
        elif damage == "truncated":
            (folder / "binding.json").write_text("{")
        elif damage == "missing-plan":
            (folder / "correctness-plan.json").unlink()
        elif damage == "symlink":
            (folder / "plan.json").unlink()
            (folder / "plan.json").symlink_to("correctness-plan.json")
        else:
            (folder / "extra.json").write_text("{}")
        before = _folder_bytes(tmp_path)
        # When: preparation tries to reuse the same input identity.
        with pytest.raises(BenchmarkError, match="never rewritten") as caught:
            prepare_session_plan(tmp_path, path, lock, history)
    # Then: incomplete or changed output membership is never silently repaired.
    assert caught.value.code == "BENCH_SESSION_SETTINGS"
    assert _folder_bytes(tmp_path) == before


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(_without_binding, id="interrupted"),
        pytest.param(_other_binding, id="altered"),
        pytest.param(_other_decision_binding, id="altered-decision"),
    ],
)
def test_should_never_rewrite_a_folder_when_it_exists_without_this_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: Callable[[Path], None]
) -> None:
    # Given: the folder this binding names exists, but it does not record exactly this binding.
    path, lock = _prepared_root(tmp_path, monkeypatch)
    _stub_plan_files(monkeypatch)
    first = prepare_session_plan(tmp_path, path.relative_to(tmp_path), lock, _history(tmp_path))
    damage(tmp_path / Path(str(require_object(first["plan"], "plan")["path"])).parent)
    before = _folder_bytes(tmp_path)
    # When: the same binding is prepared again.
    with pytest.raises(BenchmarkError) as caught:
        prepare_session_plan(tmp_path, path.relative_to(tmp_path), lock, _history(tmp_path))
    # Then: the folder is refused, not completed or overwritten.
    assert caught.value.code == "BENCH_SESSION_SETTINGS"
    assert "never rewritten" in str(caught.value)
    assert _folder_bytes(tmp_path) == before


def test_should_refuse_the_plan_when_the_build_changes_while_it_is_prepared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the built files read for the folder's name differ from those the route then binds.
    path, lock = _prepared_root(tmp_path, monkeypatch)
    _stub_plan_files(monkeypatch)
    monkeypatch.setattr(
        plan_preparation,
        "_route_binding",
        lambda *_arguments, **_keywords: {"build_outputs": [_record("engine.dll", "f")]},
    )
    # When: the plan is prepared.
    with pytest.raises(BenchmarkError) as caught:
        prepare_session_plan(tmp_path, path.relative_to(tmp_path), lock, _history(tmp_path))
    # Then: it refuses and leaves no folder behind.
    assert caught.value.code == "BENCH_ENGINE_BUILD"
    assert list((tmp_path / PLAN_DIRECTORY).iterdir()) == []


def test_should_remove_only_its_own_incomplete_files_when_preparation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a sibling plan from earlier and a preparation that fails after writing a file.
    path, lock = _prepared_root(tmp_path, monkeypatch)
    sibling = tmp_path / PLAN_DIRECTORY / "earlier-plan"
    sibling.mkdir(parents=True)

    def failing(
        root: Path,
        directory: Path,
        _settings: SessionSettings,
        _identity: JsonObject,
        _history: FileStore,
    ) -> None:
        (root / directory / "workload.json").write_text("{}")
        raise BenchmarkError("BENCH_ENGINE_BUILD", "build the engine before preparing its plan")

    monkeypatch.setattr(plan_preparation, "_prepare", failing)
    # When: the plan is prepared.
    with pytest.raises(BenchmarkError):
        prepare_session_plan(tmp_path, path.relative_to(tmp_path), lock, _history(tmp_path))
    # Then: its partial directory is gone, so a corrected retry can proceed; earlier plans stay.
    assert [entry.name for entry in (tmp_path / PLAN_DIRECTORY).iterdir()] == ["earlier-plan"]


def test_should_preflight_both_plans_against_the_runs_history_when_preparing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: preparation with the build-dependent parts stubbed and the state store of the run.
    path, lock = _prepared_root(tmp_path, monkeypatch)
    history = _history(tmp_path)
    seen = _stub_plan_files(monkeypatch)
    # When: the plan is prepared.
    prepare_session_plan(tmp_path, path.relative_to(tmp_path), lock, history)
    # Then: the timed plan and its twin were checked against that store's measurement history.
    assert seen == [("plan.json", history), ("correctness-plan.json", history)]
