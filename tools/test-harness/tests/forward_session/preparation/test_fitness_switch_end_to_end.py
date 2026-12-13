"""A changed fitness check travels from the preparation command to the refusal to publish.

Three real links, each the public one: `prepare-session-plan --fitness-check` (with synthetic build,
workload and machine custody only, as `preparation_support` states), the stored plan read by the
public loader, and a queued run whose published result `verify-report --require-publishable`
judges. The run uses the fake-engine route of the measurement tests (a stubbed registered build and
no native engine); the publication step, the report builder and the loader are not replaced.
"""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import run_queued_job, stub_build
from benchmark_measurement_support import create_measurement_repository
from kamerton_benchmark.cli import main
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.storage.store import FileStore

from .preparation_support import synthetic_custody

_ROOT = Path(__file__).resolve().parents[5]
_SETTINGS = _ROOT / "benchmarks/plans/dotnet-educational-forward-session.json"
_CHANGED = "gpu_busy_percent_max"


def _prepare(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *switches: str,
) -> tuple[int, JsonObject, Path]:
    """Run the real preparation command with these `--fitness-check` items."""
    tmp_path.mkdir()
    fake, _settings, arguments = synthetic_custody(tmp_path, monkeypatch, _SETTINGS)
    items = [item for switch in switches for item in ("--fitness-check", switch)]
    code = main([*arguments, *items])
    envelope = json.loads(capsys.readouterr().out)
    return code, envelope, fake.root


def _fitness(plan_parameters: JsonValue) -> JsonObject:
    return require_object(require_object(plan_parameters, "parameters")["fitness"], "fitness")


def test_should_store_the_changed_checks_in_the_plan_when_the_command_is_given_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: the real preparation command asked to raise one check and switch another off
    code, envelope, root = _prepare(
        tmp_path / "prepared",
        monkeypatch,
        capsys,
        "cpu_busy_percent_max=50",
        f"{_CHANGED}=off",
    )
    # When: the plan it wrote is read back by the public loader
    data = require_object(envelope["data"], "data")
    plan = load_plan(root, root / str(require_object(data["plan"], "plan")["path"]))
    recorded = require_object(_fitness(plan.measurement_parameters)["fitness_overrides"], "records")
    # Then: both changes are recorded with the default each replaced
    assert code == 0 and sorted(recorded) == ["cpu_busy_percent_max", _CHANGED]
    assert recorded["cpu_busy_percent_max"] == {"default": "5", "value": "50"}
    assert recorded[_CHANGED] == {"default": "5", "value": "off"}


def test_should_store_no_record_when_the_command_is_given_no_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: the real preparation command without any switch
    code, envelope, root = _prepare(tmp_path / "prepared", monkeypatch, capsys)
    # When: the plan it wrote is read back
    data = require_object(envelope["data"], "data")
    plan = load_plan(root, root / str(require_object(data["plan"], "plan")["path"]))
    # Then: no check is recorded as changed
    assert code == 0 and "fitness_overrides" not in _fitness(plan.measurement_parameters)


def test_should_refuse_a_check_the_plan_does_not_carry_when_the_command_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a check name that is no threshold of the plan
    # When: the real preparation command is given it
    code, envelope, _root = _prepare(tmp_path / "prepared", monkeypatch, capsys, "made_up_max=1")
    # Then: the command refuses and writes no success envelope
    assert code != 0 and envelope["status"] == "error"


def _publish_with_recorded_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    recorded: JsonObject,
) -> tuple[int, JsonObject, JsonObject]:
    """A queued fake-engine run whose plan carries these recorded changes, then the real
    `verify-report --require-publishable` on its result: exit code, envelope and report.

    The changes are copied by hand from the stored session plan's record (default from the fake
    plan, value from the record), so a change of that record's shape needs this helper changed
    too."""
    tmp_path.mkdir()
    fake = create_measurement_repository(tmp_path)
    document = load_json(fake.plan, "plan")
    fitness = _fitness(document["measurement_parameters"])
    if recorded:
        fitness["fitness_overrides"] = {
            name: {"default": fitness[name], "value": require_object(row, "record")["value"]}
            for name, row in recorded.items()
        }
    fake.plan.write_bytes(canonical_json_bytes(document))
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        store.add_job(
            load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="switch"
        )
        result = run_queued_job(fake.root, store)
        published = str(require_array(result["result_bundles"], "bundles")[0])
    bundle = fake.root / "build/benchmark" / published
    capsys.readouterr()
    code = main(
        [
            "verify-report",
            "--repository-root",
            str(fake.root),
            "--bundle",
            str(bundle),
            "--require-publishable",
            "--json",
        ]
    )
    envelope = json.loads(capsys.readouterr().out)
    return code, envelope, load_json(bundle / "report.json", "report")


def test_should_refuse_to_publish_when_the_stored_plan_recorded_a_changed_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: the change as the real preparation command stored it in the plan
    _code, envelope, root = _prepare(tmp_path / "prepared", monkeypatch, capsys, f"{_CHANGED}=off")
    data = require_object(envelope["data"], "data")
    stored = load_plan(root, root / str(require_object(data["plan"], "plan")["path"]))
    recorded = require_object(_fitness(stored.measurement_parameters)["fitness_overrides"], "r")
    # When: a queued run carries that record to a published result, and the real
    # publication step judges the result
    code, refusal, report = _publish_with_recorded_checks(
        tmp_path / "run", monkeypatch, capsys, recorded
    )
    # Then: the report names the changed check among its reasons, and the publication step
    # refuses with the check, its default and its new value
    assert f"fitness_check_changed_{_CHANGED}" in str(report["reason"])
    error = require_object(require_array(refusal["errors"], "errors")[0], "error")
    assert code == 1 and error["code"] == "BENCH_PUBLICATION_INELIGIBLE"
    assert f"machine fitness checks were changed: {_CHANGED} (default 5, new off)" in str(
        error["message"]
    )


def test_should_not_blame_a_fitness_check_when_the_plan_recorded_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: the same run with no change recorded (the control of the test above)
    # When: the real publication step judges its result
    code, refusal, report = _publish_with_recorded_checks(tmp_path / "run", monkeypatch, capsys, {})
    # Then: no changed check is named; whatever else keeps the result from publication stays
    error = require_object(require_array(refusal["errors"], "errors")[0], "error")
    assert "fitness_check_changed" not in str(report["reason"])
    assert code == 1 and "fitness checks were changed" not in str(error["message"])
