"""The workload binds the stored answers' own bytes, and the command reports a closed envelope."""

from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session import plan_preparation
from kamerton_benchmark.forward_session.plan_preparation import (
    PLAN_DIRECTORY,
    load_session_settings,
)
from kamerton_benchmark.jsonio import (
    JsonObject,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.runtime.route_inputs import authenticated_reference
from kamerton_benchmark.storage.store import FileStore

from ..test_plan_settings import _settings_copy, _write
from .plan_preparation_support import _answer_root

_ROOT = Path(__file__).resolve().parents[5]


def test_should_bind_the_cases_own_bytes_when_the_workload_is_written(tmp_path: Path) -> None:
    # Given: the stored answers of the canonical batch-4 BF16 case, copied unchanged.
    root = _answer_root(tmp_path)
    path = _write(root, _settings_copy())
    settings = load_session_settings(root, path.relative_to(root))
    directory = PLAN_DIRECTORY / "workload-only"
    (root / directory).mkdir(parents=True)
    # When: the workload is written.
    with closing(FileStore(root / directory)) as store:
        reference = plan_preparation._write_workload(root, store, directory, settings)
    # Then: every forward reads the case's own logical input, with the case's model and seed.
    workload = load_json(root / str(reference["path"]), "workload")
    steps = require_array(workload["steps"], "steps")
    assert len(steps) == plan_preparation._ORDERED_STEPS
    assert all(step == steps[0] for step in steps)
    model = require_object(workload["model_configuration"], "model")
    assert (model["model_width"], model["block_count"]) == (64, 3)
    seed = load_json(root / directory / "seed.json", "seed")
    assert seed == {"parameter_seed": "0x0000000000000123"}
    assert require_object(steps[0], "step")["input"] != require_object(steps[0], "step")["target"]


def test_should_read_the_answers_from_their_own_folder_when_answers_root_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a checkout without stored answers, and the answers in their own folder, named by
    # KAMERTON_ANSWERS_ROOT, as on a fresh clone with the answers downloaded beside it
    answers = tmp_path / "answers"
    root = _answer_root(tmp_path, answers)
    monkeypatch.setenv("KAMERTON_ANSWERS_ROOT", str(answers))
    assert not (root / "docs").exists()
    path = _write(root, _settings_copy())
    settings = load_session_settings(root, path.relative_to(root))
    directory = PLAN_DIRECTORY / "workload-only"
    (root / directory).mkdir(parents=True)
    # When: the workload is written
    with closing(FileStore(root / directory)) as store:
        reference = plan_preparation._write_workload(root, store, directory, settings)
    # Then: it reads the answers there, and copies the bytes every forward needs into the plan's
    # own folder, so later reads never leave the checkout
    workload = load_json(root / str(reference["path"]), "workload")
    step = require_object(require_array(workload["steps"], "steps")[0], "step")
    for record in (step["input"], step["target"], workload["freeze_selection"]):
        assert Path(str(require_object(record, "record")["path"])).parent == directory
        authenticated_reference(root, require_object(record, "record"))


@pytest.mark.parametrize(
    "status", [pytest.param("success", id="success"), pytest.param("error", id="error")]
)
def test_should_match_the_public_envelope_when_the_command_reports(status: str) -> None:
    # Given: a success and a refusal of the new command, shaped as the command line prints them.
    data: JsonObject = {
        "kind": "prepare_session_plan",
        **{
            name: {
                "path": f"build/benchmark/plans/p/{name}.json",
                "byte_count": 10,
                "sha256": digit * 64,
            }
            for name, digit in (
                ("plan", "a"),
                ("correctness_plan", "b"),
                ("binding", "d"),
                ("settings", "c"),
            )
        },
        "existing": False,
        "policy": "session_time_budget",
        "calibration_session_work_limit": 2147483647,
    }
    envelope: JsonObject = {
        "schema": "kamerton.benchmark-command-envelope/v1",
        "command": "prepare-session-plan",
        "status": status,
        "data": data if status == "success" else None,
        "errors": []
        if status == "success"
        else [{"code": "BENCH_ENGINE_BUILD", "message": "build first"}],
    }
    # When: the published schema checks it.
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    # Then: both the result and the refusal are admitted unchanged.
    assert envelope["command"] == "prepare-session-plan"
