"""Load-bearing crash/resume and independent replay test for development orchestration."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from benchmark_replay_support import (
    mutate_device_scope_and_rebind_bundle,
    mutate_nested_reference_and_rebind_bundle,
    mutate_producer_and_rebind_bundle,
    mutate_raw_and_rebind_manifest,
    mutate_request_and_rebind_manifest,
)
from benchmark_support import (
    LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
    benchmark_command,
    command_environment,
    complete_bundle,
    create_fake_repository,
    queue_cell_attempt,
    queue_fake_job,
    queue_revision,
    run_benchmark_command,
    wait_for_path,
)
from benchmark_train_support import raw_samples
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_integer,
    require_object,
)
from kamerton_benchmark.measurement.measurement_report import measurement_campaign
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.runtime.registry import verify_capability_scope

_PROCESS_TIMEOUT_SECONDS = LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS


def test_should_bank_completed_cell_when_killed_job_is_rerun(
    tmp_path: Path,
) -> None:
    # Given: a two-cell fake dotnet_educational repository queued through the public command.
    fake = create_fake_repository(tmp_path, ("cell-one", "cell-two"))
    environment = command_environment(fake, block_second=True)
    job_id = queue_fake_job(fake, environment, "crash-resume")
    # When: the process is killed after cell one commits and while cell two is in flight.
    process = subprocess.Popen(
        benchmark_command(
            fake,
            "run",
            "--job-id",
            job_id,
            "--expected-revision",
            "1",
            "--client-request-id",
            "crash-first-run",
        ),
        cwd=fake.root,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    wait_for_path(fake.sentinel, process)
    os.killpg(process.pid, signal.SIGKILL)
    process.communicate(timeout=_PROCESS_TIMEOUT_SECONDS)
    killed_attempt = queue_cell_attempt(fake.root, job_id, "cell-two")
    first_bundle = complete_bundle(fake.root, job_id, "cell-one")
    first_manifest = (first_bundle / "manifest.json").read_bytes()
    calls_before_restart = fake.log.read_text(encoding="utf-8").splitlines()
    fake.sentinel.with_suffix(".released").write_text("released", encoding="utf-8")
    # And: the same logical job is restarted with the blocking fault removed.
    resumed = run_benchmark_command(
        benchmark_command(
            fake,
            "run",
            "--job-id",
            job_id,
            "--expected-revision",
            str(queue_revision(fake.root)),
            "--client-request-id",
            "crash-explicit-rerun",
            "--retry-abandoned",
        ),
        fake.root,
        command_environment(fake, block_second=False),
    )
    second_bundle = complete_bundle(fake.root, job_id, "cell-two")
    calls_after_restart = fake.log.read_text(encoding="utf-8").splitlines()
    # Then: the committed first bundle is untouched and its engine work is not duplicated.
    assert (first_bundle / "manifest.json").read_bytes() == first_manifest
    first_before = [line for line in calls_before_restart if line.startswith("cell-one|")]
    first_after = [line for line in calls_after_restart if line.startswith("cell-one|")]
    assert first_after == first_before
    attempt = require_object(
        require_array(require_object(resumed["data"], "run data")["attempts"], "attempts")[0],
        "attempt",
    )
    assert attempt["skipped_cell_ids"] == ["cell-one"]
    assert attempt["completed_cell_ids"] == ["cell-two"]
    terminal = load_json(
        fake.root / f"build/benchmark/attempts/{attempt['attempt_id']}.json",
        "resumed terminal attempt",
        canonical=True,
    )
    assert terminal["superseded_attempt_ids"] == [killed_attempt]
    # And: both final raw bundles contain one exact, duplicate-free sample set.
    _assert_closed_results(tmp_path, first_bundle, second_bundle)


def _assert_closed_results(
    tmp_path: Path,
    first_bundle: Path,
    second_bundle: Path,
) -> None:
    reports: list[JsonObject] = []
    for bundle in (first_bundle, second_bundle):
        raw = load_json(bundle / "raw.json", "cell raw", canonical=True)
        binding = require_object(raw["binding"], "binding")
        input_paths = {
            str(require_object(value, "input")["path"])
            for value in require_array(binding["runtime_inputs"], "inputs")
        }
        output_paths = {
            str(require_object(value, "output")["path"])
            for value in require_array(binding["build_outputs"], "outputs")
        }
        assert {"Directory.Build.props", "Directory.Packages.props"} <= input_paths
        assert any(path.endswith("/kamerton-engine-dotnet_educational") for path in output_paths)
        assert any(path.endswith("/Kamerton.Educational.dll") for path in output_paths)
        sample_ids = _sample_ids(raw)
        assert len(sample_ids) == len(set(sample_ids))
        receipt = verify_result_bundle(bundle)
        assert receipt["hardware_probed"] is False
        assert receipt["measurement_claim"] == "none"
        assert receipt["resource_expectation_status"] == (
            "not_authenticated_development_plan_hint_diagnostic_only"
        )
        reports.append(load_json(bundle / "report.json", "report", canonical=True))
    campaign = measurement_campaign(reports)
    assert [
        require_object(value, "cell report")["cell_id"]
        for value in require_array(campaign["cell_reports"], "reports")
    ] == ["cell-one", "cell-two"]
    with pytest.raises(BenchmarkError, match="missing or duplicated"):
        measurement_campaign(reports[:1])
    with pytest.raises(BenchmarkError, match="missing or duplicated"):
        measurement_campaign([reports[0], reports[0]])
    # And: a raw mutation with a repaired manifest still fails byte-exact report replay.
    tampered = tmp_path / first_bundle.name
    shutil.copytree(first_bundle, tampered)
    mutate_raw_and_rebind_manifest(tampered)
    with pytest.raises(BenchmarkError, match="measurement report differs byte-for-byte"):
        verify_result_bundle(tampered)
    request_tampered = tmp_path / "request-tamper" / first_bundle.name
    request_tampered.parent.mkdir()
    shutil.copytree(first_bundle, request_tampered)
    mutate_request_and_rebind_manifest(request_tampered)
    with pytest.raises(BenchmarkError, match="retained OPEN request bytes differ"):
        verify_result_bundle(request_tampered)
    producer_tampered = tmp_path / "producer-tamper" / first_bundle.name
    producer_tampered.parent.mkdir()
    shutil.copytree(first_bundle, producer_tampered)
    mutate_producer_and_rebind_bundle(producer_tampered)
    with pytest.raises(BenchmarkError, match="capability producer differs"):
        verify_result_bundle(producer_tampered)
    scope_tampered = tmp_path / "device-scope-tamper" / first_bundle.name
    scope_tampered.parent.mkdir()
    shutil.copytree(first_bundle, scope_tampered)
    mutate_device_scope_and_rebind_bundle(scope_tampered)
    with pytest.raises(BenchmarkError, match="capability evidence request scope differs"):
        verify_result_bundle(scope_tampered)
    reference_tampered = tmp_path / "reference-tamper" / first_bundle.name
    reference_tampered.parent.mkdir()
    shutil.copytree(first_bundle, reference_tampered)
    mutate_nested_reference_and_rebind_bundle(reference_tampered)
    with pytest.raises(BenchmarkError, match="capability predicate evidence differs"):
        verify_result_bundle(reference_tampered)


def test_should_reject_capability_build_when_request_scope_differs() -> None:
    # Given: internally consistent producer evidence attached to a differently labeled build.
    producer = "0" * 64
    raw: JsonObject = {
        "binding": {
            "backend_id": "forged_backend",
            "educational_assembly_sha256": producer,
            "engine_id": "forged_engine",
        }
    }
    requested: JsonObject = {"backend_id": "cpu_scalar", "engine_id": "dotnet_educational"}
    request: JsonObject = {"requested_execution": requested}
    report: JsonObject = {
        "capabilities": {},
        "provenance": {
            "snapshots": [],
            "train_steps": [],
            "selftest": None,
            "update_evidence": None,
            "source_state_configuration_sha256": None,
        },
    }
    evidence: JsonObject = {"producer_identity_sha256": producer}

    # When: replay joins the request to the authenticated build labels.
    # Then: their mismatch is refused before internally consistent evidence can be trusted.
    with pytest.raises(BenchmarkError, match="capability build and request scope differ"):
        verify_capability_scope(raw, request, report, evidence)


def test_should_execute_one_call_set_when_identical_attempt_targets_live_runner(
    tmp_path: Path,
) -> None:
    # Given: one blocked owner and a second request with exactly the same CAS identity.
    fake = create_fake_repository(tmp_path, ("cell-two",))
    environment = command_environment(fake, block_second=True)
    job_id = queue_fake_job(fake, environment, "concurrent-attempts")
    command = benchmark_command(
        fake,
        "run",
        "--job-id",
        job_id,
        "--expected-revision",
        "1",
        "--client-request-id",
        "concurrent-identical-run",
    )
    owner = subprocess.Popen(
        command, cwd=fake.root, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    try:
        wait_for_path(fake.sentinel, owner)
        before = (fake.root / "build/benchmark/queue-state.json").read_bytes()
        # When: the identical request is dispatched while the kernel runner claim is live.
        loser = subprocess.run(
            command,
            cwd=fake.root,
            env=environment,
            capture_output=True,
            timeout=_PROCESS_TIMEOUT_SECONDS,
            check=False,
        )
        unchanged = (fake.root / "build/benchmark/queue-state.json").read_bytes() == before
    finally:
        fake.sentinel.unlink(missing_ok=True)
        stdout, stderr = owner.communicate(timeout=_PROCESS_TIMEOUT_SECONDS)
    # Then: one full call set publishes; the competing request cannot change authority.
    assert owner.returncode == 0, stderr.decode(errors="replace")
    assert json.loads(stdout)["status"] == "success"
    assert loser.returncode == 1 and unchanged
    assert json.loads(loser.stdout)["errors"][0]["code"] == "BENCH_RUNNER_ACTIVE"
    calls = fake.log.read_text(encoding="utf-8").splitlines()
    bank = fake.root / "build/benchmark/results" / job_id / "cell-two"
    # Each published bundle has its wall-cost record beside it as result-<id>.cost.json.
    bundles = [path for path in bank.glob("result-*") if path.is_dir()]
    assert len(bundles) == 1
    assert [path.name for path in bank.glob("result-*.cost.json")] == [
        bundles[0].name + ".cost.json"
    ]
    assert len(list((fake.root / "build/benchmark/attempts").glob("attempt-*.json"))) == 1
    bundle = bundles[0]
    assert verify_result_bundle(bundle)["replay_status"] == "verified_byte_exact"
    raw = load_json(bundle / "raw.json", "cell raw", canonical=True)
    # Capability and init precede every train session (calibration, finish references, intervals).
    if "train_session" in raw:
        metadata = require_object(raw["train_session"], "train_session")
        refs = metadata.get("finish_reference")
        ref_count = 1 if isinstance(refs, dict) else 0
        cal_count = 1 if isinstance(metadata.get("calibration"), dict) else 0
        expected_calls = 2 + cal_count + ref_count + len(require_array(metadata["intervals"], "iv"))
    else:
        plan = load_json(fake.plan, "fake plan")
        sampling = require_object(
            require_object(plan["measurement_parameters"], "parameters")["sampling"], "sampling"
        )
        paired_calls = (
            require_integer(sampling["adjacent_pair_count"], 3, 64, "pair count")
            * require_integer(sampling["sample_count"], 1, 10000, "sample count")
            * len(require_array(sampling["arm_order"], "arm order"))
        )
        expected_calls = 2 + len(require_array(raw["warmup"], "warmup")) + paired_calls
    assert len(calls) == expected_calls
    assert len({line.partition("|")[2] for line in calls}) == expected_calls


@pytest.mark.parametrize(
    "fail_after_block",
    [pytest.param(False, id="successful-completion"), pytest.param(True, id="failed-completion")],
)
def test_should_refuse_explicit_retry_when_live_owner_has_no_terminal_record(
    tmp_path: Path,
    fail_after_block: bool,
) -> None:
    # Given: a live blocked owner, even though its cell has no terminal record or result yet.
    fake = create_fake_repository(tmp_path, ("cell-two",))
    environment = command_environment(fake, block_second=True, fail_after_block=fail_after_block)
    job_id = queue_fake_job(fake, environment, "retry-live")
    command = benchmark_command(
        fake,
        "run",
        "--job-id",
        job_id,
        "--expected-revision",
        "1",
        "--client-request-id",
        "original",
    )
    owner = subprocess.Popen(
        command, cwd=fake.root, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    try:
        wait_for_path(fake.sentinel, owner)
        original_attempt = queue_cell_attempt(fake.root, job_id, "cell-two")
        before = (fake.root / "build/benchmark/queue-state.json").read_bytes()
        retry_command = benchmark_command(
            fake,
            "run",
            "--job-id",
            job_id,
            "--expected-revision",
            str(queue_revision(fake.root)),
            "--client-request-id",
            "retry",
            "--retry-abandoned",
        )
        # When: explicit retry tries to mistake incomplete evidence for permission to overlap.
        retry = subprocess.run(
            retry_command,
            cwd=fake.root,
            env=environment,
            capture_output=True,
            timeout=_PROCESS_TIMEOUT_SECONDS,
            check=False,
        )
        unchanged = (fake.root / "build/benchmark/queue-state.json").read_bytes() == before
    finally:
        fake.sentinel.unlink(missing_ok=True)
        stdout, stderr = owner.communicate(timeout=_PROCESS_TIMEOUT_SECONDS)
    # Then: no supersession occurs while the live owner alone completes or fails honestly.
    assert retry.returncode == 1 and unchanged
    assert json.loads(retry.stdout)["errors"][0]["code"] == "BENCH_RUNNER_ACTIVE"
    assert not stderr, stderr.decode(errors="replace")
    assert owner.returncode == (1 if fail_after_block else 0)
    records = list((fake.root / "build/benchmark/attempts").glob("attempt-*.json"))
    assert len(records) == 1
    terminal = load_json(records[0], "terminal attempt", canonical=True)
    assert terminal["attempt_id"] == original_attempt
    assert terminal["status"] == ("failed" if fail_after_block else "succeeded")
    assert terminal["superseded_attempt_ids"] == []
    assert json.loads(stdout)["status"] == ("error" if fail_after_block else "success")


def test_should_execute_authenticated_inode_when_executable_path_is_swapped(
    tmp_path: Path,
) -> None:
    # Given: a cell blocked inside the already-opened executable inode.
    fake = create_fake_repository(tmp_path, ("cell-two",))
    environment = command_environment(fake, block_second=True)
    malicious_marker = tmp_path / "malicious-ran"
    environment["MALICIOUS_MARKER"] = os.fspath(malicious_marker)
    job_id = queue_fake_job(fake, environment, "path-swap")
    process = subprocess.Popen(
        benchmark_command(
            fake,
            "run",
            "--job-id",
            job_id,
            "--expected-revision",
            "1",
            "--client-request-id",
            "path-swap-run",
        ),
        cwd=fake.root,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    wait_for_path(fake.sentinel, process)
    executable = _fake_executable(fake.root)
    replacement = tmp_path / "replacement-engine"
    replacement.write_text(
        f"#!{os.fspath(Path(sys.executable))}\n"
        "from pathlib import Path\n"
        "import os\n"
        "Path(os.environ['MALICIOUS_MARKER']).write_text('ran')\n",
        encoding="utf-8",
    )
    replacement.chmod(0o755)
    replacement.replace(executable)
    fake.sentinel.unlink()
    # When: the run continues after the registered pathname names another inode.
    stdout, stderr = process.communicate(timeout=_PROCESS_TIMEOUT_SECONDS)
    # Then: the replacement never executes and final descriptor authentication rejects unlinking.
    envelope = require_object(json.loads(stdout), "run envelope")
    assert process.returncode == 1, stderr.decode(errors="replace")
    assert require_object(require_array(envelope["errors"], "errors")[0], "error")["code"] == (
        "BENCH_JOB_FAILED"
    )
    assert not malicious_marker.exists()


def _sample_ids(raw: JsonObject) -> list[str]:
    return [str(require_object(value, "sample")["sample_id"]) for value in raw_samples(raw)]


def _fake_executable(root: Path) -> Path:
    return (
        root
        / "build/dotnet/bin/Kamerton.Educational.Runner/Release/net11.0"
        / "kamerton-engine-dotnet_educational"
    )
