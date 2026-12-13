"""Actual host launch/refusal/guard controls, never native hardware measurements."""

import json
import os
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from kamerton_benchmark.hardware_limits import acquisition
from kamerton_benchmark.hardware_limits.__main__ import main
from kamerton_benchmark.hardware_limits.acquisition import acquire_native_probe, resource_guard
from kamerton_benchmark.hardware_limits.context import relevant_environment
from kamerton_benchmark.hardware_limits.errors import (
    NATIVE_CAPABILITY_REFUSAL_EXIT_CODE,
    ConfigurationError,
)

from hardware_limits.hardware_limits_cpu_support import recompute_measurement_binding_sha256
from hardware_limits.hardware_limits_fitness_support import (
    POSTFLIGHT_FAILURE_CASES,
    apply_unfit_postflight,
)
from hardware_limits.test_hardware_limits_context import create_native_acquisition_plan


def _argv(plan: acquisition.Acquisition, receipt: Path) -> list[str]:
    return [
        "hardware_limits",
        "acquire",
        "--target",
        "cpu",
        "--repository-root",
        str(plan.repository_root),
        "--executable",
        str(plan.executable),
        "--report",
        str(plan.report),
        "--receipt",
        str(receipt),
        "--common-lock",
        str(plan.common_lock),
        "--timing-marker",
        str(plan.timing_marker),
        "--timeout-seconds",
        str(plan.timeout_seconds),
        "--",
        *plan.native_arguments,
    ]


def test_should_bind_openmp_before_exec_when_the_actual_native_child_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: inherited contradictory settings and a child that reads its actual launch environment.
    monkeypatch.setenv("OMP_PROC_BIND", "FALSE")
    monkeypatch.setenv("OMP_NUM_THREADS", "999")
    tail = (
        "names=['OMP_PROC_BIND','OMP_PLACES','OMP_DYNAMIC',"
        "'OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']\n"
        "(root/'launch.json').write_text(__import__('json').dumps("
        "{k:os.environ[k] for k in names}))\n"
    )
    plan = create_native_acquisition_plan(tmp_path, monkeypatch, tail)
    # When: the unchanged real subprocess boundary executes that isolated fixture.
    receipt = acquire_native_probe(plan)
    # Then: library-load-time controls match the explicit selected CPUs and thread count.
    observed = json.loads((plan.repository_root / "launch.json").read_text())
    assert observed == {
        "OMP_PROC_BIND": "true",
        "OMP_PLACES": "{0},{2}",
        "OMP_DYNAMIC": "false",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
    }
    assert receipt["exit_code"] == 0


def test_should_bind_launch_spelling_when_the_actual_native_environment_contract_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the current actual native validator and an actual isolated acquisition plan.
    plan = create_native_acquisition_plan(tmp_path, monkeypatch, "")
    native = (
        Path(__file__).resolve().parents[4]
        / "tools/test-harness/probes/hardware_limits/cpu/src/identity.cpp"
    ).read_text()
    required = dict(re.findall(r'\{"(OMP_DYNAMIC|OMP_PROC_BIND)",\s*"([^"]+)"\}', native))
    # When: the same launch adapter used before exec constructs its environment.
    environment = acquisition.native_execution_environment(plan)
    # Then: native literal changes cannot drift from Python launch spelling unnoticed.
    assert required == {"OMP_DYNAMIC": "false", "OMP_PROC_BIND": "true"}
    assert {name: environment[name] for name in required} == required


@pytest.mark.parametrize(
    "threads",
    (
        pytest.param("1", id="fewer-threads-than-selected-cpus"),
        pytest.param("3", id="more-threads-than-selected-cpus"),
        pytest.param("two", id="nondecimal-thread-count"),
    ),
)
def test_should_refuse_mismatched_threads_when_the_cpu_set_is_bound_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threads: str
) -> None:
    # Given: two selected CPUs and one independently invalid explicit thread count.
    plan = create_native_acquisition_plan(tmp_path, monkeypatch, "")
    arguments = list(plan.native_arguments)
    arguments[arguments.index("--threads") + 1] = threads
    plan = replace(plan, native_arguments=tuple(arguments))
    # When: actual acquisition plans its pre-exec CPU binding.
    with pytest.raises(ConfigurationError, match="thread count must equal") as failure:
        acquire_native_probe(plan)
    # Then: that exact branch fires before the child or its report exists.
    assert str(failure.value) == "CPU launch thread count must equal its selected CPU set"
    assert not (plan.repository_root / "owned.pid").exists() and not plan.report.exists()


@pytest.mark.parametrize(
    "native_exit,prefix,expected",
    [
        pytest.param(
            5,
            "capability_refused:bf16_cblas_entrypoint_unavailable:missing",
            5,
            id="honest-bf16-unavailable",
        ),
        pytest.param(1, "failed:native bug", 1, id="native-failure"),
        pytest.param(5, "arbitrary crash", 1, id="exit-five-without-refusal-proof"),
        pytest.param(
            5,
            "warning: library notice\ncapability_refused:gpu_device_unavailable:no GPU",
            5,
            id="warning-before-refusal-record",
        ),
        pytest.param(
            5,
            "capability_refused:first:one\ncapability_refused:second:two",
            1,
            id="ambiguous-multiple-refusal-records",
        ),
    ],
)
def test_should_retain_non_success_receipts_when_native_work_cannot_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_exit: int, prefix: str, expected: int
) -> None:
    # Given: an actual child refuses/fails without publishing any successful roof report.
    tail = f"report.unlink()\nprint({prefix!r},file=sys.stderr)\nraise SystemExit({native_exit})\n"
    plan = create_native_acquisition_plan(tmp_path, monkeypatch, tail)
    receipt_path = plan.repository_root / "refusal.json"
    monkeypatch.setattr(sys, "argv", _argv(plan, receipt_path))
    # When: the actual standalone CLI owns acquisition and durable receipt publication.
    code = main()
    # Then: actual exit/streams/context survive, but no nonexistent report becomes a measured model.
    receipt = json.loads(receipt_path.read_bytes())
    assert code == expected
    assert receipt["exit_code"] == native_exit and prefix in receipt["stderr"]
    assert receipt["publication_eligible"] is False and receipt["outcome"] == "completed"
    assert receipt["status"] == (
        "honestly_refused" if expected == NATIVE_CAPABILITY_REFUSAL_EXIT_CODE else "failed"
    )
    assert receipt["argv"][0] == str(plan.executable)
    assert not plan.report.exists()


def test_should_refuse_missing_memory_observation_when_memavailable_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a permitted synthetic plan but an actual proc-reader seam with no available-memory row.
    plan = create_native_acquisition_plan(tmp_path, monkeypatch, "")
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=acquisition._LIVE_DISK_BYTES),
    )
    read_text = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *args, **kwargs: (
            "MemTotal: 1234 kB\n"
            if path == Path("/proc/meminfo")
            else read_text(path, *args, **kwargs)
        ),
    )
    # When: resource admission examines the absent observation, without trying next() on no row.
    with pytest.raises(ConfigurationError, match="MemAvailable"):
        resource_guard(plan, launching=False)
    # Then: no native child or successful report exists.
    assert not plan.report.exists() and not (plan.repository_root / "owned.pid").exists()


def test_should_retain_joined_failure_receipt_when_the_actual_child_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real isolated child exceeds its explicit deadline after recording its owned PID.
    plan = replace(
        create_native_acquisition_plan(tmp_path, monkeypatch, "time.sleep(60)\n"), timeout_seconds=1
    )
    receipt_path = plan.repository_root / "interrupted.json"
    monkeypatch.setattr(sys, "argv", _argv(plan, receipt_path))
    # When: CLI acquisition drains and terminates the exact owned process group.
    code = main()
    # Then: its non-success receipt is durable and no surviving child escapes cleanup.
    receipt = json.loads(receipt_path.read_bytes())
    assert code == 1 and receipt["outcome"] == "timed_out"
    assert receipt["status"] == "failed" and receipt["publication_eligible"] is False
    assert receipt["process_id"] == int((plan.repository_root / "owned.pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(receipt["process_id"], 0)


def test_should_retain_actual_completion_when_postflight_report_verification_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real child exits zero but leaves a malformed report, not an admitted measurement.
    plan = create_native_acquisition_plan(tmp_path, monkeypatch, "report.write_text('{}')\n")
    receipt_path = plan.repository_root / "invalid-report-receipt.json"
    monkeypatch.setattr(sys, "argv", _argv(plan, receipt_path))
    # When: the actual CLI attempts postflight verification after joining the native child.
    code = main()
    # Then: the receipt retains the real exit/PID/argv, not a fictitious not-started usage error.
    receipt = json.loads(receipt_path.read_bytes())
    assert code == 1 and receipt["exit_code"] == 0 and receipt["status"] == "failed"
    assert receipt["outcome"] == "completed" and receipt["admission_failure"]
    assert receipt["argv"][0] == str(plan.executable)
    assert receipt["process_id"] == int((plan.repository_root / "owned.pid").read_text())
    assert receipt["context"]["before"] and receipt["publication_eligible"] is False
    with pytest.raises(ProcessLookupError):
        os.kill(receipt["process_id"], 0)


@pytest.mark.parametrize(
    "case_id",
    [
        pytest.param("temperature-only", id="temperature-only"),
        pytest.param("drift-only", id="drift-only"),
        pytest.param("memory-only", id="memory-only"),
        pytest.param("swap-only", id="swap-only"),
        pytest.param("combined-all-four", id="combined-all-four"),
    ],
)
def test_should_mark_failed_fitness_when_the_actual_completed_probe_retains_an_unfit_postflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_id: str
) -> None:
    # Given: a complete independently rebound report honestly retaining unfit postflight values.
    case = POSTFLIGHT_FAILURE_CASES[case_id]
    plan = create_native_acquisition_plan(tmp_path, monkeypatch, "")
    seed = json.loads((plan.repository_root / "seed.json").read_bytes())
    apply_unfit_postflight(seed, case)
    identity = recompute_measurement_binding_sha256(seed)
    seed["measurement_binding"]["sha256"] = identity
    for role in ("compute", "memory_bandwidth"):
        seed[role]["measurement_binding_sha256"] = identity
    (plan.repository_root / "seed.json").write_text(json.dumps(seed))
    receipt_path = plan.repository_root / "unfit-receipt.json"
    monkeypatch.setattr(sys, "argv", _argv(plan, receipt_path))
    # When: actual acquisition verifies the completed native report and postflight fitness.
    code = main()
    # Then: native completion is preserved and admission_failure names every failing condition.
    receipt = json.loads(receipt_path.read_bytes())
    assert code == 1 and receipt["exit_code"] == 0 and receipt["status"] == "failed"
    failure_text = str(receipt["admission_failure"])
    assert "postflight fitness failed" in failure_text
    for token in case.expected_tokens:
        assert token in failure_text
    for token in case.absent_tokens:
        assert token not in failure_text
    assert receipt["outcome"] == "completed" and receipt["publication_eligible"] is False


def test_should_record_gomp_controls_when_inherited_native_environment_is_retained() -> None:
    # Given: inherited libgomp controls can influence the actual loaded OpenMP runtime.
    environment = {"GOMP_CPU_AFFINITY": "0 2", "GOMP_SPINCOUNT": "1000", "UNRELATED": "omit"}
    # When: the existing context owner selects relevant execution settings.
    observed = relevant_environment(environment)
    # Then: inherited GOMP controls participate in the context instead of disappearing.
    assert observed == {"GOMP_CPU_AFFINITY": "0 2", "GOMP_SPINCOUNT": "1000"}
