"""A developer may change a named machine fitness check; the result is then never publishable."""

from __future__ import annotations

import argparse
import copy
import json
import os
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from benchmark_measurement_support import create_measurement_repository, healthy_boundary
from benchmark_support import FakeRepository
from kamerton_benchmark import cli
from kamerton_benchmark.cli import main
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.machine import measurement_fitness
from kamerton_benchmark.machine.measurement_cpu import PROCESSOR_WINDOW_LIMIT
from kamerton_benchmark.machine.measurement_fitness import assess_fitness
from kamerton_benchmark.measurement import measurement_execution
from kamerton_benchmark.measurement.measurement_parameters import (
    parse_fitness_overrides,
    validate_measurement_parameters,
)
from kamerton_benchmark.measurement.measurement_report import RAW_SCHEMA, REPORT_SCHEMA
from kamerton_benchmark.models import BenchmarkPlan, load_plan
from kamerton_benchmark.publication import cli as publication_cli
from kamerton_benchmark.publication.assessment import assess_documents
from kamerton_benchmark.storage.store import FileStore

from measurement.test_benchmark_session_fitness import (
    _cpu_selected_plan,
    _retained_host,
    _run_cell,
    _script_processor_windows,
)


def _overridden(plan: BenchmarkPlan, **values: str) -> BenchmarkPlan:
    """The plan as `prepare-session-plan --fitness-check NAME=VALUE` records it."""
    parameters = copy.deepcopy(require_object(plan.measurement_parameters, "parameters"))
    fitness = require_object(parameters["fitness"], "fitness")
    fitness["fitness_overrides"] = {
        name: {"default": fitness[name], "value": value} for name, value in values.items()
    }
    return replace(plan, measurement_parameters=parameters)


def _admit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, busy: list[int], **values: str
) -> JsonObject | None:
    """Run admission on scripted CPU windows; return the retained host if the run got to build."""
    fake = create_measurement_repository(tmp_path)
    plan = _overridden(_cpu_selected_plan(fake), **values)
    _script_processor_windows(monkeypatch, busy)
    monkeypatch.setattr(measurement_fitness, "observe_fitness", lambda *_args: healthy_boundary())

    def stop_build(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("TEST_ONLY_BUILD_STOP")

    monkeypatch.setattr(measurement_execution, "prepare_measurement_route", stop_build)
    store = FileStore(fake.root / "build/override")
    try:
        with pytest.raises(RuntimeError, match="TEST_ONLY_BUILD_STOP"):
            _run_cell(fake, plan, store, "override")
        return _retained_host(store)
    finally:
        store.close()


def test_should_refuse_busy_cpu_when_no_check_is_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the default limit of 5 and a host busy for the whole wait limit.
    busy_windows = [6] * PROCESSOR_WINDOW_LIMIT
    # When: the run is admitted.
    with pytest.raises(BenchmarkError, match="cpu_busy_exceeded") as refusal:
        _admit(tmp_path, monkeypatch, busy_windows)
    # Then: the run stops (control for the changed cases below).
    assert refusal.value.code == "BENCH_MEAS_FITNESS"


@pytest.mark.parametrize("value", ["off", "50"], ids=["switched-off", "raised"])
def test_should_proceed_when_the_cpu_check_is_off_or_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    # Given: a host busy for the whole wait limit and the CPU check changed to the value.
    busy_windows = [6] * PROCESSOR_WINDOW_LIMIT
    # When: the run is admitted.
    host = _admit(tmp_path, monkeypatch, busy_windows, cpu_busy_percent_max=value)
    # Then: admission reaches the build and retains the host.
    assert host is not None


def test_should_refuse_when_the_cpu_limit_is_lowered_below_the_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: windows of 3 percent, which pass the default 5 but not a lowered 2.
    busy_windows = [3] * PROCESSOR_WINDOW_LIMIT
    # When: the run is admitted with the limit lowered to 2.
    with pytest.raises(BenchmarkError, match="cpu_busy_exceeded") as refusal:
        _admit(tmp_path, monkeypatch, busy_windows, cpu_busy_percent_max="2")
    # Then: the lowered limit refuses the run.
    assert refusal.value.code == "BENCH_MEAS_FITNESS"


def _gpu_boundary(busy: int, clients: int) -> JsonObject:
    boundary = healthy_boundary()
    boundary["gpu"] = {
        "applicable": True,
        "busy_percent": {"status": "observed", "value": busy},
        "competing_accelerator_processes": {"status": "observed", "value": clients},
        "resolved_device_identity": "/sys/gpu0",
    }
    return boundary


def _thresholds(tmp_path: Path, **values: str) -> JsonObject:
    tmp_path.mkdir(parents=True, exist_ok=True)
    plan = _overridden(_cpu_selected_plan(create_measurement_repository(tmp_path)), **values)
    return require_object(require_object(plan.measurement_parameters, "p")["fitness"], "fitness")


def _codes(boundary: JsonObject, thresholds: JsonObject) -> list[str]:
    """Complaints at the start boundary; the synthetic host has no CPU window, so skip that one."""
    result = assess_fitness(boundary, boundary, thresholds)
    return [
        str(code)
        for code in require_array(result["complaint_codes"], "complaint codes")
        if "cpu_busy" not in str(code)
    ]


def test_should_record_each_changed_check_when_other_checks_stay_at_default(
    tmp_path: Path,
) -> None:
    # Given: GPU busy and a competing client, both over the default limits.
    boundary = _gpu_boundary(busy=60, clients=1)
    default_codes = _codes(boundary, _thresholds(tmp_path / "default"))
    # When: only the GPU busy limit is raised.
    raised = _thresholds(tmp_path / "raised", gpu_busy_percent_max="90")
    raised_codes = _codes(boundary, raised)
    # Then: the unnamed client check keeps its default, and the record names the change.
    assert default_codes == [
        "busy_percent_exceeded",
        "competing_accelerator_processes_exceeded",
    ]
    assert raised_codes == ["competing_accelerator_processes_exceeded"]
    assert (
        assess_fitness(boundary, boundary, raised)["overridden_checks"]
        == raised["fitness_overrides"]
    )
    overrides = require_object(raised["fitness_overrides"], "overrides")
    assert overrides["gpu_busy_percent_max"] == {
        "default": raised["gpu_busy_percent_max"],
        "value": "90",
    }


def test_should_complain_again_when_the_gpu_limit_is_lowered_for_a_lighter_load(
    tmp_path: Path,
) -> None:
    # Given: a light GPU load that passes the default limit.
    quiet = _gpu_boundary(busy=3, clients=0)
    # When: the same load meets a lowered limit.
    lowered = _thresholds(tmp_path / "lowered", gpu_busy_percent_max="2")
    # Then: only the lowered limit complains.
    assert _codes(quiet, _thresholds(tmp_path / "default")) == []
    assert _codes(quiet, lowered) == ["busy_percent_exceeded"]


def test_should_ignore_an_unreadable_sensor_when_its_check_is_off(tmp_path: Path) -> None:
    # Given: a GPU busy sensor that cannot be read.
    blind = _gpu_boundary(busy=0, clients=0)
    require_object(blind["gpu"], "gpu")["busy_percent"] = {"status": "unassessable", "value": None}
    # When: the check is switched off.
    switched_off = _thresholds(tmp_path / "off", gpu_busy_percent_max="off")
    # Then: the unreadable sensor no longer complains; with the default it does.
    assert _codes(blind, _thresholds(tmp_path / "default")) == ["busy_percent_unassessable"]
    assert _codes(blind, switched_off) == []


def test_should_never_ignore_the_lock_when_a_check_is_changed(tmp_path: Path) -> None:
    # Given: a lock that changed between the two boundaries and every changeable check off.
    boundary = healthy_boundary()
    other = copy.deepcopy(boundary)
    other["lock"] = {"inode": 2, "valid": True}
    off = _thresholds(
        tmp_path, cpu_busy_percent_max="off", mains_required="off", gpu_busy_percent_max="off"
    )
    # When: the two boundaries are assessed.
    codes = assess_fitness(boundary, other, off, check_start=False)["complaint_codes"]
    # Then: the lock change still complains.
    assert codes == ["lock_identity_changed"]


@pytest.mark.parametrize(
    "item",
    [
        pytest.param("unknown_check=5", id="unknown-check"),
        pytest.param("lock_identity=/x", id="lock-identity"),
        pytest.param("correctness=off", id="correctness"),
        pytest.param("source_identity=off", id="source-identity"),
        pytest.param("power_profile=off", id="power-profile"),
        pytest.param("cpu_busy_percent_max", id="no-value"),
        pytest.param("cpu_busy_percent_max=fast", id="not-a-number"),
        pytest.param("cpu_busy_percent_max=-1", id="negative"),
        pytest.param("mains_required=5", id="mains-needs-off"),
    ],
)
def test_should_refuse_the_item_when_it_names_an_unknown_unchangeable_or_malformed_check(
    item: str,
) -> None:
    # Given: an option naming a check that does not exist, cannot change, or has a bad value.
    options = [item]
    # When: the option is parsed.
    with pytest.raises(BenchmarkError) as refusal:
        parse_fitness_overrides(options)
    # Then: it is refused as an argument error.
    assert refusal.value.code in {"BENCH_ARGUMENTS", "BENCH_MEAS_PARAMETERS"}


def test_should_refuse_the_second_item_when_a_check_is_given_twice() -> None:
    # Given: the same check named twice with different values.
    options = ["cpu_busy_percent_max=1", "cpu_busy_percent_max=2"]
    # When: the options are parsed.
    with pytest.raises(BenchmarkError) as refusal:
        parse_fitness_overrides(options)
    # Then: the repeat is refused as an argument error.
    assert refusal.value.code == "BENCH_ARGUMENTS"


def test_should_parse_the_values_when_checks_are_switched_off_raised_or_lowered() -> None:
    # Given: one check switched off and one set to a fractional limit.
    options = ["cpu_busy_percent_max=off", "gpu_busy_percent_max=0.5"]
    # When: the options are parsed.
    parsed = parse_fitness_overrides(options)
    # Then: each check keeps its text value.
    assert parsed == {"cpu_busy_percent_max": "off", "gpu_busy_percent_max": "0.5"}


def test_should_refuse_a_forged_default_when_recorded_values_are_validated_for_replay(
    tmp_path: Path,
) -> None:
    # Given: a plan whose recorded CPU limit was changed, which validates as recorded.
    plan = _overridden(
        _cpu_selected_plan(create_measurement_repository(tmp_path)), cpu_busy_percent_max="50"
    )
    parameters = require_object(plan.measurement_parameters, "parameters")
    validate_measurement_parameters(parameters)
    fitness = require_object(parameters["fitness"], "fitness")
    overrides = require_object(fitness["fitness_overrides"], "overrides")
    # When: the recorded default of the changed check is forged and the record is validated again.
    require_object(overrides["cpu_busy_percent_max"], "override")["default"] = "99"
    with pytest.raises(BenchmarkError, match="default") as refusal:
        validate_measurement_parameters(parameters)
    # Then: the forged default is refused.
    assert refusal.value.code == "BENCH_MEAS_PARAMETERS"


def _criterion9(raw: JsonObject) -> str:
    report: JsonObject = {
        "schema": REPORT_SCHEMA,
        "report_kind": "benchmark",
        "qualification": "qualified",
    }
    raw.update(schema=RAW_SCHEMA, decision_digests={})
    require_object(raw["measurement_parameters"], "p")["measurement_basis"] = SESSION_BASIS
    result = assess_documents(raw, report, {})
    assert result["publishable"] is False
    criteria = result["criteria"]
    assert isinstance(criteria, list)
    return str(require_object(criteria[8], "criterion")["status"])


def test_should_refuse_publication_when_any_check_is_changed(tmp_path: Path) -> None:
    # Given: one raw record with no changed check and one with the CPU check raised.
    unchanged: JsonObject = {"measurement_parameters": {"fitness": {}}}
    changed: JsonObject = {
        "measurement_parameters": {"fitness": _thresholds(tmp_path, cpu_busy_percent_max="50")}
    }
    # When: the publication criterion that covers the machine fitness is assessed for each.
    unchanged_status = _criterion9(unchanged)
    changed_status = _criterion9(changed)
    # Then: only the record with no changed check passes.
    assert unchanged_status == "passed"
    assert changed_status != "passed"


def _write_plan_with_changed_checks(fake: FakeRepository, **values: str) -> None:
    plan = load_json(fake.plan, "plan")
    fitness = require_object(
        require_object(plan["measurement_parameters"], "parameters")["fitness"], "fitness"
    )
    if values:
        fitness["fitness_overrides"] = {
            name: {"default": fitness[name], "value": value} for name, value in values.items()
        }
    fake.plan.write_bytes(canonical_json_bytes(plan))


def _run_preview_with_changed_checks(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], **values: str
) -> str:
    """What `run` prints first (standard error) for a queued plan with these checks changed."""
    fake = create_measurement_repository(tmp_path)
    _write_plan_with_changed_checks(fake, **values)
    common = ["--repository-root", os.fspath(fake.root), "--json"]
    queue = ["queue", "add", "--plan", os.fspath(fake.plan), "--expected-revision", "0"]
    assert main([*queue, "--client-request-id", "q", "--actor", "operator", *common]) == 0
    queued = require_object(json.loads(capfd.readouterr().out), "envelope")
    job_id = str(require_object(queued["data"], "data")["job_id"])
    assert main(["run", "--job-id", job_id, "--dry-run", *common]) == 0
    return capfd.readouterr().err


def test_should_name_every_changed_check_first_when_a_run_starts(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: the two checks changed in a queued plan.
    changed_checks = {"gpu_busy_percent_max": "50", "load_average_1m_max": "off"}
    # When: the run starts.
    first_output = _run_preview_with_changed_checks(tmp_path, capfd, **changed_checks)
    # Then: its first line says not publishable and names each check, default and new value.
    first_line = first_output.splitlines()[0]
    assert first_line.startswith("NOT PUBLISHABLE")
    assert "gpu_busy_percent_max (default 5, new 50)" in first_line
    assert "load_average_1m_max (default 1.5, new off)" in first_line


def test_should_name_every_changed_check_first_when_a_real_run_starts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    request: pytest.FixtureRequest,
) -> None:
    # Given: one queued job whose plan changes two checks, and a stub in place of the job's work.
    fake = create_measurement_repository(tmp_path)
    _write_plan_with_changed_checks(fake, gpu_busy_percent_max="50", load_average_1m_max="off")
    store = FileStore(fake.root / "build/benchmark")
    request.addfinalizer(store.close)
    store.add_job(load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add")
    worked: list[str] = []

    def work(*_args: object, **_kwargs: object) -> JsonObject:
        worked.append(capfd.readouterr().err)  # What was printed before the job's work began.
        return {"status": "succeeded"}

    monkeypatch.setattr(cli, "run_job", work)
    arguments = argparse.Namespace(
        job_id=None,
        dry_run=False,
        expected_revision=1,
        client_request_id="run",
        actor="operator",
        retry_abandoned=False,
        retry_when_busy=False,
    )

    # When: the run starts.
    cli._run_command(arguments, fake.root, store)

    # Then: the first line, before any work, says not publishable and names each check.
    first_line = worked[0].splitlines()[0]
    assert first_line.startswith("NOT PUBLISHABLE")
    assert "gpu_busy_percent_max (default 5, new 50)" in first_line
    assert "load_average_1m_max (default 1.5, new off)" in first_line


def test_should_print_no_notice_when_no_check_is_changed(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: a queued plan with no changed check.
    changed_checks: dict[str, str] = {}
    # When: the run starts.
    first_output = _run_preview_with_changed_checks(tmp_path, capfd, **changed_checks)
    # Then: nothing is printed to standard error.
    assert first_output == ""


def _raw_with(**values: str) -> JsonObject:
    fitness: JsonObject = {"cpu_busy_percent_max": "10"}
    if values:
        fitness["fitness_overrides"] = {
            name: {"default": "10", "value": value} for name, value in values.items()
        }
    return {"measurement_parameters": {"fitness": fitness}}


def _verify_for_publication(
    monkeypatch: pytest.MonkeyPatch, raw: JsonObject, tmp_path: Path
) -> JsonObject:
    """The `verify-report --require-publishable` step on a bundle whose raw record is given."""
    monkeypatch.setattr(
        publication_cli,
        "assess_result_bundle",
        lambda *_args, **_kwargs: {"publishable": True},
    )
    monkeypatch.setattr(publication_cli, "load_json", lambda *_args, **_kwargs: raw)
    arguments = argparse.Namespace(
        bundle=tmp_path,
        assessment=None,
        require_publishable=True,
        hardware_limits=None,
        hardware_device=None,
    )
    with closing(FileStore(tmp_path / "state")) as store:
        return publication_cli._verify(arguments, tmp_path, store)


def test_should_refuse_to_publish_when_a_result_has_a_changed_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: a raw record with two changed checks.
    raw = _raw_with(cpu_busy_percent_max="50", mains_required="off")
    # When: the report is verified for publication.
    with pytest.raises(BenchmarkError, match="not publishable") as refusal:
        _verify_for_publication(monkeypatch, raw, tmp_path)
    # Then: it is refused, naming each check with its default and new value.
    assert refusal.value.code == "BENCH_PUBLICATION_INELIGIBLE"
    assert "cpu_busy_percent_max (default 10, new 50)" in str(refusal.value)
    assert "mains_required" in str(refusal.value)


def test_should_accept_for_publication_when_a_result_has_no_changed_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: a raw record with no changed check.
    raw = _raw_with()
    # When: the report is verified for publication.
    assessment = _verify_for_publication(monkeypatch, raw, tmp_path)
    # Then: the assessment is returned unchanged.
    assert assessment == {"publishable": True}
