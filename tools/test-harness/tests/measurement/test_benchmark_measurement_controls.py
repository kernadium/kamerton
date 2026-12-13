"""Synthetic firing guards for benchmark measurement controls; NO engine qualification evidence."""

from __future__ import annotations

import copy
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path

import pytest
from benchmark_measurement_support import (
    create_measurement_repository,
    healthy_boundary,
    measurement_parameters,
    synthetic_qualification,
)
from benchmark_worker_support import _execute_script
from kamerton_benchmark import cli
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
    validate_public_document,
)
from kamerton_benchmark.machine.exclusive_gpu import exclusive_gpu_lease
from kamerton_benchmark.machine.measurement_fitness import (
    assess_environment,
    assess_fitness,
    diagnostic_environment,
)
from kamerton_benchmark.measurement import measurement_completion
from kamerton_benchmark.measurement.measurement_admission import verify_untimed_response
from kamerton_benchmark.measurement.measurement_inputs import verify_route_inputs
from kamerton_benchmark.measurement.measurement_report import (
    derive_measurement_report,
    measurement_campaign,
)
from kamerton_benchmark.measurement.measurement_routes import accepted_route_evidence_bound
from kamerton_benchmark.models import _parse_cells, load_plan
from kamerton_benchmark.storage.queue_authority import machine_lock
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision import worker

import measurement.test_benchmark_measurement_execution as measurement_fixtures

measured_bundle = measurement_fixtures.measured_bundle


@pytest.mark.parametrize(
    "landed_scenario",
    [pytest.param(False, id="no-claim"), pytest.param(True, id="landed-case1b")],
)
def test_should_keep_training_unverified_when_preview_claim_is_missing_or_graph_only(
    measured_bundle: Path, tmp_path: Path, landed_scenario: bool
) -> None:
    # Given: synthetic observations with either no claim or complete labelled case1b records.
    raw = copy.deepcopy(load_json(measured_bundle / "raw.json", "raw"))
    binding = require_object(raw["binding"], "binding")
    if landed_scenario:
        binding.update(synthetic_qualification(tmp_path))
        training_label = "training numerics not verified (forward/backward verified)"
        baseline_usage = "internal_only_no_publication"
    else:
        assert binding["qualification"] is None
        training_label = "training numerics not verified"
        baseline_usage = "diagnostic_only_no_accepted_route_baseline"
    binding["engine_status"] = "preview"
    binding["prior_accepted_route_evidence_bound"] = accepted_route_evidence_bound(
        tmp_path, binding
    )
    require_object(raw["requested_execution"], "execution")["compute_dtype"] = "bf16"
    # When: the descriptive projection preserves route evidence without upgrading training.
    report = derive_measurement_report(raw, policy_root=measured_bundle / "route-inputs")
    # Then: a graph-only claim binds an internal baseline, never training or publication.
    assert report["measured_workload_evidence_bound"] is False
    assert report["training_numerics_label"] == training_label
    assert report["qualification"] == "unqualified" and report["publication_eligible"] is False
    assert binding["engine_status"] == "preview"
    assert report["prior_accepted_route_evidence_bound"] is landed_scenario
    assert report["baseline_usage"] == baseline_usage


@pytest.mark.parametrize(
    "fault",
    [pytest.param("json", id="malformed-json"), pytest.param("filesystem", id="filesystem")],
)
def test_should_keep_independent_job_when_first_plan_load_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    # Given: two real queued jobs and a first-plan read/parser fault, not an engine receipt.
    fake = create_measurement_repository(tmp_path)
    store = FileStore(fake.root / "build/benchmark")
    plan = load_plan(fake.root, fake.plan)
    for ordinal in range(2):
        store.add_job(plan, expected_revision=ordinal, client_request_id=f"add-{ordinal}")
    original = load_plan
    reads = 0
    completed: list[str] = []

    def load(root: Path, path: Path) -> object:
        nonlocal reads
        reads += 1
        if reads == 1:
            if fault == "filesystem":
                raise OSError("TEST_ONLY unreadable plan")
            parse_json_bytes(b"{broken", "TEST_ONLY malformed plan")
        return original(root, path)

    def run(
        _root: Path, _store: FileStore, job: JsonObject, _attempt: str, **_kwargs: object
    ) -> JsonObject:
        completed.append(str(job["job_id"]))
        return {"status": "succeeded", "TEST_ONLY_STUB": True}

    monkeypatch.setattr(cli, "load_plan", load)
    monkeypatch.setattr(cli, "run_job", run)
    arguments = Namespace(
        job_id=None,
        dry_run=False,
        expected_revision=2,
        client_request_id="run",
        actor="operator",
        retry_abandoned=False,
        retry_when_busy=False,
    )
    # When: production dispatch records the first failure and proceeds to independent work.
    with pytest.raises(BenchmarkError, match="terminal attempts/results retained"):
        cli._run_command(arguments, fake.root, store)
    # Then: the genuine failed terminal attempt remains and the second job was attempted once.
    assert completed == [str(store.jobs()[1]["job_id"])]
    attempts = list((store.root / "attempts").rglob("*.json"))
    assert any(load_json(path, "attempt").get("status") == "failed" for path in attempts)
    store.close()


def test_should_reject_long_training_as_short_when_actual_report_has_n_steps(
    measured_bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the actual fake producer's valid train-session report, not a changed metadata count.
    raw = load_json(measured_bundle / "raw.json", "raw")
    interval = require_object(
        require_array(
            require_object(raw["train_session"], "train_session")["intervals"], "intervals"
        )[0],
        "interval",
    )
    sample = require_object(interval["sample"], "session sample")
    report = load_json(
        measured_bundle / "samples" / str(sample["sample_id"]) / "outputs/report.json",
        "retained train report",
        canonical=True,
    )

    # When: replay's real arm guard is asked to admit that multi-step report as completed=1.
    def refuse() -> None:
        with pytest.raises(BenchmarkError, match="differs from acknowledged work"):
            measurement_completion.verify_arm_step_count(report, 1, expected_completed=1)

    refuse()
    # Then: removing this exact guard makes the same planted refusal fail.
    monkeypatch.setattr(measurement_completion, "verify_arm_step_count", lambda *_args, **_kw: None)
    with pytest.raises(pytest.fail.Exception):
        refuse()


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("engine", id="engine"),
        pytest.param("route", id="route"),
        pytest.param("absolute", id="absolute-layout"),
        pytest.param("parent", id="parent-layout"),
        pytest.param("executable", id="executable"),
    ],
)
def test_should_refuse_retained_route_when_cell_or_build_join_is_changed(
    measured_bundle: Path, mutation: str
) -> None:
    # Given: authentic retained route inputs and a cell recovered from its exact plan.
    raw = load_json(measured_bundle / "raw.json", "raw")
    binding = copy.deepcopy(require_object(raw["binding"], "binding"))
    plan = load_json(measured_bundle / "plan.json", "plan")
    cell = _parse_cells(
        plan["cells"],
        inference=False,
        parameters=require_object(plan["measurement_parameters"], "parameters"),
    )[0]
    if mutation == "engine":
        binding["engine_id"] = "wrong-engine"
    elif mutation == "route":
        binding["route"] = {"backend_id": "wrong-backend"}
    elif mutation in {"absolute", "parent"}:
        require_object(binding["layout"], "layout")["path"] = (
            "/spec/dotnet-package-layout.json"
            if mutation == "absolute"
            else "../spec/dotnet-package-layout.json"
        )
    else:
        binding["executable_sha256"] = "f" * 64
    # When: the actual hardware-free replay joins it to retained registries and build output.
    with pytest.raises(BenchmarkError):
        verify_route_inputs(measured_bundle, binding, cell, measured=True)
    # Then: no live build, discovery, or process is needed to reject the substitution.
    assert binding != raw["binding"]


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("status", "failed", id="status"),
        pytest.param("exit_code", 1, id="exit"),
        pytest.param("duration_ns", 1, id="clock"),
        pytest.param("descendant_cleanup_status", "cleanup_failed", id="cleanup"),
    ],
)
@pytest.mark.parametrize(
    "directory",
    [
        pytest.param("capabilities", id="capabilities"),
        pytest.param("preparation", id="preparation"),
    ],
)
def test_should_refuse_terminal_response_when_untimed_admission_or_preparation_changes(
    measured_bundle: Path, tmp_path: Path, field: str, value: JsonValue, directory: str
) -> None:
    # Given: a retained real worker response from the explicitly fake transaction.
    response = load_json(measured_bundle / directory / "worker-response.json", "response")
    response[field] = value
    (tmp_path / "worker-response.json").write_bytes(canonical_json_bytes(response))
    # When: replay checks the same untimed terminal predicate used by both stages.
    with pytest.raises(BenchmarkError, match="untimed admission/preparation did not join"):
        verify_untimed_response(tmp_path)
    # Then: a failed, timed or incompletely cleaned response never becomes admission evidence.
    assert response[field] == value


@pytest.mark.parametrize(
    "boundary", [pytest.param("before", id="before"), pytest.param("after", id="after")]
)
def test_should_gate_only_pre_start_load_and_busy_when_temperatures_change(
    tmp_path: Path, boundary: str
) -> None:
    # Given: synthetic healthy power/lock/GPU endpoints with severe diagnostic temperatures.
    before, after = healthy_boundary(), healthy_boundary()
    for row in (before, after):
        require_object(row["host"], "host")["temperature"] = {"maximum_millicelsius": 150000}
        row["gpu"] = {
            "applicable": True,
            "resolved_device_identity": "TEST_ONLY_GPU",
            "busy_percent": {"value": 0},
            "edge_millicelsius": {"value": 150000},
            "competing_accelerator_processes": {"value": 0},
        }
    selected = before if boundary == "before" else after
    require_object(require_object(selected["host"], "host")["load"], "load")[
        "load_average_1m_milli"
    ] = 9000
    require_object(require_object(selected["gpu"], "gpu")["busy_percent"], "busy")["value"] = 100
    # When: the asymmetric start gate assesses both retained endpoints.
    result = assess_fitness(
        before,
        after,
        require_object(measurement_parameters(tmp_path / "lock")["fitness"], "fitness"),
    )
    # Then: after-run load/busy and all temperatures are diagnostic, not new fitness limits.
    assert result["satisfies_explicit_unselected_thresholds"] is (boundary == "after")
    assert not any(
        "temperature" in str(code) for code in require_array(result["complaint_codes"], "codes")
    )


def test_should_observe_named_host_sources_when_fake_sysfs_has_usb_power_and_cpu_sensors(
    tmp_path: Path,
) -> None:
    # Given: explicit fake sysfs values, not actual host/GPU fitness evidence.
    values = {
        "class/platform-profile/platform-profile-0/profile": "performance",
        "class/power_supply/USB/type": "USB",
        "class/power_supply/USB/online": "1",
        "class/hwmon/hwmon0/name": "k10temp",
        "class/hwmon/hwmon0/temp1_label": "Tctl",
        "class/hwmon/hwmon0/temp1_input": "74000",
        "devices/system/cpu/cpufreq/policy0/scaling_cur_freq": "3000000",
    }
    for name, value in values.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value, encoding="ascii")
    # When: the same bounded interval reader observes those actual paths.
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    with exclusive_gpu_lease("diagnostic-env-test", lock_path=gpu_lock):
        result = diagnostic_environment(tmp_path)
    # Then: class profile, USB power, k10temp and CPU frequency are correctly named.
    assert require_object(result["power_profile"], "profile")["value"] == "performance"
    assert require_object(result["mains"], "mains")["status"] == "online"
    assert [
        require_object(value, "sensor")["value"]
        for value in require_array(result["sensors"], "sensors")
    ] == [74000, 3000000]


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("missing", id="missing"),
        pytest.param("mains", id="mains"),
        pytest.param("profile", id="profile"),
    ],
)
def test_should_reject_in_window_power_when_an_interval_is_missing_or_changes(
    mutation: str,
) -> None:
    # Given: a synthetic positive interval summary, not a physical measurement.
    observed: JsonObject = {
        "poll_count": 3,
        "profile_values": ["performance"],
        "profile_assessable": True,
        "mains_online_throughout": True,
    }
    assert assess_environment(observed, "performance") == []
    if mutation == "missing":
        observed["poll_count"] = 0
    elif mutation == "mains":
        observed["mains_online_throughout"] = False
    else:
        observed["profile_values"] = ["performance", "balanced"]
    # When: the report's same in-window guard checks the changed observations.
    failures = assess_environment(observed, "performance")
    # Then: boundary health cannot rescue an intervening unassessable/battery/profile change.
    assert failures


def test_should_reject_rank_when_a_nested_cell_report_has_an_extra_label(
    measured_bundle: Path,
) -> None:
    # Given: the real closed public campaign projection from synthetic worker evidence.
    campaign = measurement_campaign([load_json(measured_bundle / "report.json", "report")])
    require_object(require_array(campaign["cell_reports"], "reports")[0], "report")["rank"] = 1
    envelope: JsonObject = {
        "command": "report",
        "data": campaign,
        "errors": [],
        "schema": "kamerton.benchmark-command-envelope/v1",
        "status": "success",
    }
    # When: the ordinary public schema evaluates a planted nested ranking label.
    with pytest.raises(BenchmarkError) as failure:
        validate_public_document(
            Path(__file__).resolve().parents[4], "command-envelope.schema.json", envelope
        )
    # Then: the closed cell schema, not presentation code, refuses it.
    assert failure.value.code == "BENCH_PUBLIC_SCHEMA"


@pytest.mark.parametrize(
    "fault", [pytest.param("overflow", id="overflow"), pytest.param("cleanup", id="cleanup")]
)
def test_should_retain_fault_bytes_when_worker_terminal_path_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    # Given: a real dependency-free child, with a cleanup fault injected only for that control.
    relative_path = (
        "tools/quality/src:tools/test-harness/src:tools/test-harness/tests:"
        "canonical-reference/src:canonical-reference"
    )
    monkeypatch.setenv("PYTHONPATH", relative_path)
    if fault == "cleanup":
        monkeypatch.setattr(
            worker,
            "terminate_descendants",
            lambda *_args, **_kwargs: "linux_subreaper_procfs_cleanup_failed",
        )
    source = "import os\nprint(os.environ['PYTHONPATH'], flush=True)\n" + (
        "import sys\nsys.stdout.buffer.write(b'x' * 1100000)\n"
        if fault == "overflow"
        else "print('retained failure output')\n"
    )
    # When: the existing worker refuses its terminal overflow/cleanup path.
    with pytest.raises(BenchmarkError):
        _execute_script(tmp_path, fault, source, timeout_ms=3000)
    # Then: captured bounded bytes and honest incomplete-stream/cleanup facts survive the refusal.
    work = tmp_path / f"bundle-{fault}/work"
    report = load_json(work / "worker-failure.json", "failure")
    stdout = (work / "failure-stdout.bin").read_bytes()
    assert require_object(report["stdout"], "stdout")["sha256"] == sha256_bytes(stdout)
    assert stdout.startswith((relative_path + "\n").encode())
    assert report["streams_complete"] is (fault != "overflow")
    assert report["publication_eligible"] is False and stdout


def test_should_collect_failures_serially_when_two_queued_jobs_are_dispatched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: two real queued intents; the stub provides no hardware or accepted result.
    fake = create_measurement_repository(tmp_path)
    store = FileStore(fake.root / "build/benchmark")
    plan = load_plan(fake.root, fake.plan)
    for ordinal in range(2):
        store.add_job(plan, expected_revision=ordinal, client_request_id=f"add-{ordinal}")
    calls: list[str] = []
    active, maximum = 0, 0

    def run(
        _root: Path, _store: FileStore, job: JsonObject, _attempt: str, **_keywords: object
    ) -> JsonObject:
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        calls.append(str(job["job_id"]))
        active -= 1
        if len(calls) == 1:
            raise BenchmarkError("BENCH_JOB_FAILED", "TEST_ONLY injected first job failure")
        return {"status": "succeeded", "TEST_ONLY_STUB": True}

    monkeypatch.setattr(cli, "run_job", run)
    arguments = Namespace(
        job_id=None,
        dry_run=False,
        expected_revision=2,
        client_request_id="run",
        actor="operator",
        retry_abandoned=False,
        retry_when_busy=False,
    )
    # When: the actual serial dispatcher sees one failure followed by independent work.
    with pytest.raises(BenchmarkError, match="terminal attempts/results retained"):
        cli._run_command(arguments, fake.root, store)
    # Then: each job runs once in queue order, never concurrently; overall success is refused.
    assert calls == [str(job["job_id"]) for job in store.jobs()]
    assert maximum == 1
    store.close()


def test_should_refuse_held_plan_lock_before_attempt_mutation_when_dispatch_is_called(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the explicit plan's real shared lock, not an ambient lock override.
    fake = create_measurement_repository(tmp_path)
    store = FileStore(fake.root / "build/benchmark")
    plan = load_plan(fake.root, fake.plan)
    store.add_job(plan, expected_revision=0, client_request_id="add")
    arguments = Namespace(
        job_id=None,
        dry_run=False,
        expected_revision=1,
        client_request_id="run",
        actor="operator",
        retry_abandoned=False,
        retry_when_busy=False,
    )
    monkeypatch.setattr(cli, "run_job", lambda *_args, **_kwargs: {"TEST_ONLY_STUB": True})
    before = store.queue_path.read_bytes()

    def refuse() -> None:
        with pytest.raises(BenchmarkError, match="locked"):
            cli._run_command(arguments, fake.root, store)

    # When: dispatch attempts to overlap the independent owner.
    with machine_lock(
        Path(str(require_object(plan.measurement_parameters, "parameters")["lock_identity"]))
    ):
        refuse()
        assert store.queue_path.read_bytes() == before
        # Then: removing the exact plan-lock guard makes the same refusal assertion fail.
        monkeypatch.setattr(cli, "machine_lock", lambda _path: nullcontext(None))
        with pytest.raises(pytest.fail.Exception):
            refuse()
    store.close()
