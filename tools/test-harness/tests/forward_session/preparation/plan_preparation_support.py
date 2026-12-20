"""Shared fixtures of the plan-preparation tests: a prepared repository and the stored answers."""

import os
import shutil
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from kamerton_benchmark.forward_session import plan_preparation
from kamerton_benchmark.forward_session.plan_preparation import (
    PLAN_DIRECTORY,
)
from kamerton_benchmark.jsonio import (
    JsonObject,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.storage.store import FileStore

from ..test_plan_settings import _settings_copy, _write

_ROOT = Path(__file__).resolve().parents[5]


# The real closed-environment builder, kept before any test stubs it.
_CHILD_ENVIRONMENT = plan_preparation._child_environment


def _history(tmp_path: Path) -> FileStore:
    return FileStore(tmp_path / "build/benchmark/state")


def _record(name: str, digit: str) -> JsonObject:
    return {"path": name, "byte_count": 10, "sha256": digit * 64}


def _prepared_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Settings in a scratch checkout, with this machine's and this build's parts stubbed."""
    path = _write(tmp_path, _settings_copy())
    monkeypatch.setattr(
        plan_preparation, "source_identity", lambda _root, **_keywords: {"source_tree": "a" * 40}
    )
    monkeypatch.setattr(
        plan_preparation,
        "observe_sensor",
        lambda _path, **_keywords: {"status": "observed", "value": "performance"},
    )
    monkeypatch.setattr(
        plan_preparation,
        "built_outputs",
        lambda *_arguments, **_keywords: (
            [_record("engine.dll", "d")],
            [_record("global.json", "e")],
        ),
    )
    # The stubbed outputs are records, not built files, so there is no embedded tree to read.
    monkeypatch.setattr(plan_preparation, "require_current_build", lambda *_arguments: None)
    monkeypatch.setattr(plan_preparation, "_child_environment", lambda _root: {"PATH": "/usr/bin"})
    return path, tmp_path / "machine.lock"


def _stub_plan_files(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, FileStore]]:
    """Write placeholder plans whose route binds the stubbed build; record every preflight."""
    parameters = require_object(_settings_copy()["measurement_parameters"], "parameters")
    seen: list[tuple[str, FileStore]] = []

    def route_binding(*_arguments: object, **_keywords: object) -> JsonObject:
        return {"build_outputs": [_record("engine.dll", "d")]}

    def plan_document(*_arguments: object, **_keywords: object) -> JsonObject:
        return {"plan_id": "plan", "measurement_parameters": deepcopy(parameters)}

    def preflight(_root: Path, _plan: SimpleNamespace, cell: str, store: FileStore) -> None:
        seen.append((cell, store))

    monkeypatch.setattr(plan_preparation, "_write_workload", lambda *_arguments: {})
    monkeypatch.setattr(plan_preparation, "_route_binding", route_binding)
    monkeypatch.setattr(plan_preparation, "build_plan_document", plan_document)
    monkeypatch.setattr(
        plan_preparation, "load_plan", lambda _root, plan: SimpleNamespace(cells=[plan.name])
    )
    monkeypatch.setattr(plan_preparation, "preflight_measurement", preflight)
    return seen


def _folder_bytes(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted((root / PLAN_DIRECTORY).rglob("*"))
        if path.is_file()
    }


def _stored_answers() -> Path:
    """Where this checkout's stored answers are: KAMERTON_ANSWERS_ROOT, or the checkout itself."""
    return Path(os.environ.get("KAMERTON_ANSWERS_ROOT", str(_ROOT)))


def _answer_root(tmp_path: Path, answers: Path | None = None) -> Path:
    """Copy only the stored answers the batch-4 case needs, so the workload uses real bytes.

    The answers go into ``answers`` when it is given (a separate answers folder), otherwise into
    the repository copy itself; the locator always stays in the repository.
    """
    root = tmp_path / "repository"
    source = _stored_answers()
    locator = load_json(_ROOT / "spec/canonical-reference-status.json", "locator")
    suite = require_object(locator["suite_manifest"], "suite")
    paths = [Path(str(suite["path"]))]
    rows = require_array(load_json(source / str(suite["path"]), "suite")["cases"], "cases")
    case = next(
        require_object(row, "case")
        for row in rows
        if require_object(row, "case").get("roster_id") == "2a"
        and require_object(row, "case").get("numeric_mode") == "bf16"
    )
    case_path = Path("docs/evidence/goldens/v1") / str(
        require_object(case["manifest"], "m")["path"]
    )
    paths.append(case_path)
    paths.extend(
        Path("docs/evidence/goldens/v1") / str(require_object(row, "artifact")["path"])
        for row in require_array(load_json(source / case_path, "case")["artifacts"], "artifacts")
    )
    destination = root if answers is None else answers
    for relative in paths:
        (destination / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, destination / relative)
    locator_path = root / "spec/canonical-reference-status.json"
    locator_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_ROOT / "spec/canonical-reference-status.json", locator_path)
    return root
