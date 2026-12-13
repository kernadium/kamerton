"""Kernel-observed root PID affinity, never an inherited-controller substitution."""

from __future__ import annotations

import os
from collections.abc import Callable

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
)
from .same_computation import verify_same_computation

SCHEMA = "kamerton.child-affinity-observation/v1"
POST_EXEC_SCOPE = "owned_root_pid_post_exec_samples_not_continuous_or_descendant_threads"
DIRECT_SCOPE = "direct_child_pid_after_spawn_not_continuous_or_descendant_threads"
_FIELDS = frozenset(
    {"schema", "status", "process_id", "cpus", "sample_count", "consistent", "scope"}
)


class ChildAffinityObserver:
    """Sample only the still-owned, not-yet-reaped root after its exec-close receipt."""

    def __init__(self) -> None:
        self._pid: int | None = None
        self._executed: Callable[[], bool] = lambda: False
        self._cpus: list[int] | None = None
        self._samples = 0
        self._consistent = True
        self._reaped = False
        self._unavailable = False

    def watch(self, pid: int, executed: Callable[[], bool]) -> None:
        if self._pid is not None:
            raise BenchmarkError("BENCH_CHILD_AFFINITY", "observer already owns a child")
        self._pid, self._executed = pid, executed

    def reaped(self) -> None:
        self._reaped = True

    def poll(self) -> None:
        if self._pid is None or self._reaped or not self._executed():
            return
        try:
            cpus = sorted(os.sched_getaffinity(self._pid))
            if not cpus:
                raise ValueError("empty child CPU set")
        except OSError, AttributeError, ValueError:
            self._unavailable = True
            return
        self._samples += 1
        if self._cpus is None:
            self._cpus = cpus
        elif self._cpus != cpus:
            self._consistent = False

    def record(self) -> JsonObject:
        cpus: list[JsonValue] | None = None if self._cpus is None else list(self._cpus)
        return {
            "schema": SCHEMA,
            "status": "observed"
            if self._cpus is not None and not self._unavailable
            else "unavailable",
            "process_id": self._pid,
            "cpus": cpus,
            "sample_count": self._samples,
            "consistent": self._consistent,
            "scope": POST_EXEC_SCOPE,
        }


def observed_cpus(value: JsonValue) -> list[int]:
    record = require_object(value, "child affinity observation")
    require_exact_fields(record, _FIELDS, "child affinity observation")
    if (
        record["schema"] != SCHEMA
        or record["status"] != "observed"
        or record["scope"] not in (POST_EXEC_SCOPE, DIRECT_SCOPE)
        or record["consistent"] is not True
    ):
        raise BenchmarkError(
            "BENCH_CHILD_AFFINITY", "actual child affinity is unavailable or changed"
        )
    require_integer(record["process_id"], 1, (1 << 31) - 1, "owned child PID")
    require_integer(record["sample_count"], 1, (1 << 53) - 1, "affinity sample count")
    cpus = [
        require_integer(cpu, 0, (1 << 20) - 1, "child CPU")
        for cpu in require_array(record["cpus"], "observed child CPU set")
    ]
    if not cpus or cpus != sorted(set(cpus)):
        raise BenchmarkError(
            "BENCH_CHILD_AFFINITY", "actual child CPU set is empty or noncanonical"
        )
    return cpus


def require_bound_observations(binding: JsonObject, response: JsonObject) -> None:
    settings = require_object(
        verify_same_computation(binding.get("same_computation"))["execution_settings"],
        "bound execution settings",
    )
    cpus = observed_cpus(response.get("child_affinity_observation"))
    if cpus != settings["child_affinity"]:
        raise BenchmarkError(
            "BENCH_SAME_COMPUTATION", "actual engine child CPU set differs from binding"
        )
