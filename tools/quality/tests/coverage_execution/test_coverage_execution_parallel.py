"""Concurrent coverage children with coordinator-only custody and ordered publication."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from threading import Barrier, Event, get_ident
from typing import cast

import pytest
from kamerton_quality import resource_classification
from kamerton_quality.coverage_execution import coverage_execution, coverage_execution_dependencies
from kamerton_quality.coverage_execution import coverage_execution_parallel as parallel
from kamerton_quality.coverage_julia import coverage_julia_input


def _commands(*identifiers: str) -> tuple[Mapping[str, object], ...]:
    return tuple(
        {"id": identifier, "argv": [identifier], "expected_exit": 0} for identifier in identifiers
    )


def _state(root: Path) -> coverage_execution._RunState:
    return coverage_execution._RunState(
        root, coverage_execution.default_coverage_paths(root), {}, False
    )


def test_should_preserve_part_boundary_when_selected_collector_finishes(tmp_path: Path) -> None:
    # Given: One registered collector, with actual child launch isolated from this host control.
    state = _state(tmp_path)
    commands = _commands("rust_llvm_cov_json")
    boundaries: list[bool] = []
    callbacks = parallel.Callbacks(
        lambda _state, _command, final: boundaries.append(final),
        lambda _state, command: (tuple(cast(list[str], command["argv"])), 0),
        lambda _state, _command, _exit, final: boundaries.append(final),
        lambda _state, _command: None,
    )
    # When: The same resource-aware executor completes the selected subset.
    errors = parallel.collect_selected_parts(
        state, commands, frozenset({"rust_llvm_cov_json"}), (), callbacks=callbacks
    )
    # Then: A selected part never invokes the fresh-full verification/publication boundary.
    assert not errors and boundaries == [False, False]


def test_should_select_complete_rust_unit_when_current_registry_is_read() -> None:
    # Given: The actual registered source, not a second collector command roster.
    root = Path(__file__).resolve().parents[4]
    # When: Part capture resolves the existing protected collector command list.
    commands = coverage_execution_dependencies.registered_part_commands(root, "rust")
    # Then: All Rust engines remain one complete registered LLVM coverage unit.
    assert [row["id"] for row in commands] == ["rust_llvm_cov_json"]


def test_should_bind_successful_selected_raw_when_another_unit_fails(tmp_path: Path) -> None:
    # Given: Independent selected commands with one real child failure.
    state = _state(tmp_path)
    commands = _commands("python_coverage_run", "cpp_coverage_build")
    bound: list[str] = []

    def finish(_state: object, command: Mapping[str, object], _exit: int, _final: bool) -> None:
        if command["id"] == "python_coverage_run":
            raise ValueError("original independent failure")

    callbacks = parallel.Callbacks(
        lambda *_args: None,
        lambda _state, command: ((str(command["id"]),), 0),
        finish,
        lambda _state, command: bound.append(str(command["id"])),
    )
    # When: The selected executor finishes the other unit instead of abandoning its evidence.
    errors = parallel.collect_selected_parts(
        state, commands, frozenset(str(row["id"]) for row in commands), (), callbacks=callbacks
    )
    # Then: Failed evidence is not bound, while successful independent evidence retains custody.
    assert len(errors) == 1 and str(errors[0]) == "original independent failure"
    assert bound == ["cpp_coverage_build"]
    assert state.observations[0]["status"] == "failed"
    assert state.observations[1]["observed_exit"] == 0


def test_should_refuse_changed_selected_raw_when_unrelated_family_files_are_absent(
    tmp_path: Path,
) -> None:
    # Given: A real selected output and no Python or .NET raw files.
    path = tmp_path / parallel._raw_paths()["rust_llvm_cov_json"]
    path.parent.mkdir(parents=True)
    path.write_bytes(b"original raw")
    bindings: dict[str, str] = {}
    # When: The part binder captures the actual output, then that output is changed.
    parallel.bind_selected_raw(tmp_path, "rust_llvm_cov_json", bindings)
    path.write_bytes(b"changed raw")
    # Then: The original selected chain refuses changed bytes rather than blessing new evidence.
    with pytest.raises(ValueError, match="selected raw output changed"):
        parallel.bind_selected_raw(tmp_path, None, bindings)


def test_should_require_every_julia_suite_when_converting_native_counters() -> None:
    # Given: all Julia commands, including both CPU providers and the ROCm bridge.
    commands = _commands(*coverage_julia_input.JULIA_COMMAND_IDS)
    # When: the existing dependency graph resolves the converter's actual producers.
    dependencies = coverage_execution_dependencies.command_dependencies(
        commands, dotnet_active=False
    )
    # Then: collection waits for every counter producer, and no suite races cleanup.
    expected = {
        "julia_shared_line_coverage",
        "julia_reactant_host_line_coverage",
        "julia_reactant_line_coverage",
        "julia_cpu_blas_line_coverage",
        "julia_reactant_cpu_line_coverage",
    }
    assert dependencies["julia_native_lcov"] == frozenset(expected)
    assert all("julia_coverage_clean" in dependencies[suite] for suite in expected)
    assert "julia_reactant_bridge_coverage_build" in dependencies["julia_reactant_line_coverage"]


def test_should_overlap_independent_children_when_coordinator_retains_ordered_custody(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Independent Python and native collectors; callbacks must stay on the owner thread.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 2)
    state = _state(tmp_path)
    commands = _commands("python_coverage_run", "cpp_coverage_build", "coverage_verify")
    barrier = Barrier(2, timeout=3)
    coordinator = get_ident()
    bound: list[str] = []
    callback_threads: list[int] = []
    child_threads: list[int] = []

    def prepare(_state: object, _command: object, _final: bool) -> None:
        callback_threads.append(get_ident())

    def launch(_state: object, command: Mapping[str, object]) -> parallel.LaunchResult:
        child_threads.append(get_ident())
        if command["id"] != "coverage_verify":
            barrier.wait()
        else:
            assert bound == ["python_coverage_run", "cpp_coverage_build"]
        return tuple(cast(list[str], command["argv"])), 0

    def finish(_state: object, _command: object, _exit: int, _final: bool) -> None:
        callback_threads.append(get_ident())

    def bind(_state: object, command: Mapping[str, object]) -> None:
        callback_threads.append(get_ident())
        bound.append(str(command["id"]))

    # When: Both collectors run before the dependent final verification.
    errors = parallel.collect_independent_commands(
        state,
        commands,
        callbacks=parallel.Callbacks(prepare, launch, finish, bind),
    )
    # Then: Launches overlap, existing successful row shape/order survive, and state has one owner.
    assert not errors
    assert set(callback_threads) == {coordinator} and coordinator not in child_threads
    assert bound == [command["id"] for command in commands]
    assert state.observations == [
        {"id": command["id"], "argv": command["argv"], "observed_exit": 0} for command in commands
    ]


def test_should_collect_original_failures_when_completions_arrive_out_of_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: The later native failure completes before the earlier Python launch exception.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 2)
    state = _state(tmp_path)
    commands = _commands("python_coverage_run", "cpp_coverage_build", "coverage_verify")
    native_finished = Event()
    original = FileNotFoundError("planted original launch error")
    native_error = ValueError("planted native exit")

    def launch(_state: object, command: Mapping[str, object]) -> parallel.LaunchResult:
        if command["id"] == "python_coverage_run":
            assert native_finished.wait(3)
            raise original
        native_finished.set()
        return tuple(cast(list[str], command["argv"])), 7

    def finish(_state: object, _command: object, _exit: int, _final: bool) -> None:
        raise native_error

    # When: Collection encounters both independent failures.
    errors = parallel.collect_independent_commands(
        state,
        commands,
        callbacks=parallel.Callbacks(lambda *_args: None, launch, finish, lambda *_args: None),
    )
    # Then: Original error identity and registry order survive; verification has no fake exit.
    assert errors == (original, native_error)
    assert [row["id"] for row in state.observations] == [command["id"] for command in commands]
    assert [row.get("observed_exit") for row in state.observations] == [None, 7, None]
    assert state.observations[-1]["status"] == "unavailable"
    assert state.observations[-1]["blocked_by"] == ["cpp_coverage_build", "python_coverage_run"]
    assert "observed_exit" not in state.observations[-1]


def test_should_fail_publication_when_ordered_binding_guard_rejects_completed_raw(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Successful independent children but the original raw-binding guard rejects one.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 2)
    state = _state(tmp_path)
    commands = _commands("python_coverage_run", "cpp_coverage_build", "coverage_verify")
    original = ValueError("planted changed raw")
    launched: list[str] = []

    def launch(_state: object, command: Mapping[str, object]) -> parallel.LaunchResult:
        launched.append(str(command["id"]))
        return tuple(cast(list[str], command["argv"])), 0

    def bind(_state: object, command: Mapping[str, object]) -> None:
        if command["id"] == "python_coverage_run":
            raise original

    # When: Ordered coordinator binding encounters the original refusal.
    errors = parallel.collect_independent_commands(
        state,
        commands,
        callbacks=parallel.Callbacks(lambda *_args: None, launch, lambda *_args: None, bind),
    )
    # Then: Independent evidence is retained but the final publication never launches.
    assert errors == (original,)
    assert sorted(launched) == ["cpp_coverage_build", "python_coverage_run"]
    assert state.observations[0]["observed_exit"] == 0
    assert state.observations[0]["status"] == "failed"
    assert state.observations[-1]["status"] == "unavailable"


def test_should_exclude_shared_writers_when_independent_native_work_overlaps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Shared Python writers and independent native CPU work waiting on the first writer.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 3)
    state = _state(tmp_path)
    commands = _commands("python_coverage_run", "python_triton_coverage_run", "cpp_coverage_build")
    native_started = Event()
    launched: list[str] = []

    def launch(_state: object, command: Mapping[str, object]) -> parallel.LaunchResult:
        identifier = str(command["id"])
        if identifier == "cpp_coverage_build":
            native_started.set()
        if identifier == "python_coverage_run":
            assert native_started.wait(3)
        launched.append(identifier)
        return (identifier,), 0

    # When: The scheduler has capacity for all three children.
    errors = parallel.collect_independent_commands(
        state,
        commands,
        callbacks=parallel.Callbacks(
            lambda *_args: None, launch, lambda *_args: None, lambda *_args: None
        ),
    )
    # Then: Native work overlaps while the shared coverage database remains serial.
    assert not errors
    assert launched.index("cpp_coverage_build") < launched.index("python_coverage_run")
    assert launched.index("python_coverage_run") < launched.index("python_triton_coverage_run")


def test_should_serialize_device_children_when_cpu_work_can_run_independently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Actual Triton/Rust GPU collectors and an independent CPU child probing overlap.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 3)
    state = _state(tmp_path)
    commands = _commands("python_triton_coverage_run", "rust_llvm_cov_json", "cpp_coverage_build")
    first_started = Event()
    second_started = Event()
    release = Event()

    def launch(_state: object, command: Mapping[str, object]) -> parallel.LaunchResult:
        identifier = str(command["id"])
        if identifier == "python_triton_coverage_run":
            first_started.set()
            assert release.wait(3)
        elif identifier == "rust_llvm_cov_json":
            second_started.set()
        else:
            assert first_started.wait(3)
            try:
                assert not second_started.wait(0.05)
            finally:
                release.set()
        return (identifier,), 0

    # When: All three children are considered with three worker slots.
    errors = parallel.collect_independent_commands(
        state,
        commands,
        callbacks=parallel.Callbacks(
            lambda *_args: None, launch, lambda *_args: None, lambda *_args: None
        ),
    )
    # Then: The CPU child overlaps the first GPU child but the second GPU child waits.
    assert not errors and first_started.is_set() and second_started.is_set() and release.is_set()


@pytest.mark.parametrize(
    ("identifiers", "resource"),
    (
        pytest.param(
            ("python_coverage_run", "python_harness_coverage_run"),
            "python-coverage-database",
            id="python-append-database",
        ),
        pytest.param(
            ("dotnet_coverlet_educational_json", "dotnet_coverlet_optimized_json"),
            "dotnet-output",
            id="coverlet-merge-output",
        ),
        pytest.param(("rust_llvm_cov_json",), "rust-target", id="cargo-instrumented-target"),
        pytest.param(
            (
                "cpp_coverage_test",
                "cpp_kokkos_coverage_test",
                "rust_llvm_cov_json",
                "python_triton_coverage_run",
                "python_iree_coverage_run",
                "julia_reactant_line_coverage",
            ),
            "gpu",
            id="all-actual-coverage-device-consumers",
        ),
    ),
)
def test_should_identify_actual_shared_consumers_when_resource_tokens_are_assigned(
    identifiers: Sequence[str],
    resource: str,
) -> None:
    # Given: Existing command identities for the shared artifact or device.
    commands = _commands(*identifiers)
    # When: The scheduler derives resources for those commands.
    resources = tuple(resource_classification.coverage_resources(command) for command in commands)
    # Then: Every actual consumer holds the required token.
    assert all(resource in required for required in resources)
    assert not resource_classification.coverage_resources({"id": "cpp_coverage_build"})
    for cpu_suite in ("julia_cpu_blas_line_coverage", "julia_reactant_cpu_line_coverage"):
        assert "gpu" not in resource_classification.coverage_resources({"id": cpu_suite})
    assert "gpu" not in resource_classification.coverage_resources(
        {"id": "python_jax_coverage_run"}
    )


@pytest.mark.parametrize(
    ("cpus", "workers"),
    (
        pytest.param(4, 4, id="restricted-four-cpus"),
        pytest.param(16, 16, id="sixteen-cpus"),
        pytest.param(32, 16, id="thirty-two-cpus"),
        pytest.param(64, 16, id="bounded-wide-host"),
    ),
)
def test_should_bound_family_children_when_parent_affinity_changes(
    monkeypatch: pytest.MonkeyPatch,
    cpus: int,
    workers: int,
) -> None:
    # Given: An actual-affinity query with the specified available CPU count and no setting.
    monkeypatch.delenv(resource_classification.SIDE_BY_SIDE_SETTING, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(cpus)))
    # When: The default child bound is calculated without changing any child configuration.
    observed = resource_classification.worker_count()
    # Then: Sixteen side by side by default, never more lanes than CPUs.
    assert observed == workers


@pytest.mark.parametrize(
    ("setting", "workers"),
    (
        pytest.param("1", 1, id="one-at-a-time"),
        pytest.param("3", 3, id="lowered"),
        pytest.param("16", 16, id="approved-ceiling"),
    ),
)
def test_should_follow_side_by_side_setting_when_it_is_within_the_approved_range(
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    workers: int,
) -> None:
    # Given: A wide host and an explicit side-by-side setting.
    monkeypatch.setenv(resource_classification.SIDE_BY_SIDE_SETTING, setting)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(32)))
    # When: The child bound is calculated.
    observed = resource_classification.worker_count()
    # Then: The setting decides the lane count.
    assert observed == workers


@pytest.mark.parametrize(
    "setting",
    (
        pytest.param("0", id="zero"),
        pytest.param("17", id="above-approved-ceiling"),
        pytest.param("", id="empty"),
        pytest.param("four", id="words"),
        pytest.param("+3", id="signed"),
        pytest.param(" 3", id="padded"),
    ),
)
def test_should_refuse_side_by_side_setting_when_it_is_not_one_to_sixteen(
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
) -> None:
    # Given: A side-by-side setting outside the approved whole numbers 1..16.
    monkeypatch.setenv(resource_classification.SIDE_BY_SIDE_SETTING, setting)
    # When: The child bound is calculated.
    with pytest.raises(ValueError, match="must be a whole number from 1 to 16"):
        # Then: The run refuses instead of guessing a lane count.
        resource_classification.worker_count()
