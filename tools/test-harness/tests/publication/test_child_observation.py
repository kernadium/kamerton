"""Actual root-PID observations and refusal controls, not engine qualification."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from benchmark_worker_support import _execute_script
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.publication.child_observation import (
    DIRECT_SCOPE,
    SCHEMA,
    ChildAffinityObserver,
    observed_cpus,
    require_bound_observations,
)
from kamerton_benchmark.publication.same_computation import same_computation


def _binding(cpus: list[int]) -> JsonObject:
    return {
        "requested_execution": {"engine_id": "TEST_ONLY_FAKE"},
        "same_computation": same_computation({}, ["fixture"], cpus, None, ()),
    }


def test_should_observe_the_actual_pid_when_a_fast_owned_child_executes(tmp_path: Path) -> None:
    # Given: an actual Linux worker/guard and an empty fake engine, not inherited metadata.
    # When: the same production supervisor launches, drains and joins that child.
    response = _execute_script(tmp_path, "affinity", "pass\n", timeout_ms=2000)
    # Then: a real positive PID and post-exec kernel sample bind to the launch CPU set.
    cpus = observed_cpus(response["child_affinity_observation"])
    assert cpus == sorted(os.sched_getaffinity(0))
    require_bound_observations(_binding(cpus), response)


def test_should_refuse_the_actual_rebinding_when_a_child_restricts_its_cpu_set(
    tmp_path: Path,
) -> None:
    # Given: a real child that changes its own CPU set, not a taskset launcher string.
    parent = sorted(os.sched_getaffinity(0))
    assert len(parent) > 1
    source = (
        "import os,time\nos.sched_setaffinity(0,{min(os.sched_getaffinity(0))})\ntime.sleep(0.06)\n"
    )
    # When: production supervision observes the narrowed set or the change between samples.
    response = _execute_script(tmp_path, "rebound", source, timeout_ms=2000)
    # Then: inherited parent affinity cannot masquerade as the actual child's set.
    with pytest.raises(BenchmarkError):
        require_bound_observations(_binding(parent), response)


def test_should_stop_kernel_reads_when_an_owned_pid_has_been_reaped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: deterministic kernel observations and an exec-close receipt.
    calls: list[int] = []

    def observe(pid: int) -> set[int]:
        calls.append(pid)
        return {16, 17}

    monkeypatch.setattr(os, "sched_getaffinity", observe)
    observer = ChildAffinityObserver()
    observer.watch(123, lambda: True)
    # When: one observation precedes reap and another poll follows it.
    observer.poll()
    observer.reaped()
    observer.poll()
    # Then: no reused or controller PID is read after the owned lifetime.
    assert calls == [123]
    assert observed_cpus(observer.record()) == [16, 17]


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("absent", id="absent"),
        pytest.param("changed", id="changed"),
        pytest.param("duplicate", id="duplicate"),
        pytest.param("pid", id="pid"),
        pytest.param("scope", id="scope"),
        pytest.param("binding", id="binding"),
    ],
)
def test_should_refuse_missing_or_different_evidence_when_observations_are_bound(
    fault: str,
) -> None:
    # Given: a synthetic closed receipt, with exactly one adjacent identity/semantic fault.
    record: JsonObject = {
        "schema": SCHEMA,
        "status": "observed",
        "process_id": 123,
        "cpus": [16, 17],
        "sample_count": 1,
        "consistent": True,
        "scope": DIRECT_SCOPE,
    }
    response: JsonObject = {"child_affinity_observation": record}
    binding = _binding([16, 17])
    if fault == "absent":
        response.clear()
    elif fault == "changed":
        record["consistent"] = False
    elif fault == "duplicate":
        record["cpus"] = [16, 16]
    elif fault == "pid":
        record["process_id"] = 0
    elif fault == "scope":
        record["scope"] = "inherited_controller_set"
    else:
        binding["same_computation"] = same_computation({}, ["fixture"], [16], None, ())
    # When: the real live/replay common guard evaluates it.
    # Then: neither a changed set, guessed PID, digest rewrite nor missing report gains credit.
    with pytest.raises(BenchmarkError):
        require_bound_observations(binding, response)
