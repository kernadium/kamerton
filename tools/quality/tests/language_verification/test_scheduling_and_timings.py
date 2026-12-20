"""Per-command wall-clock timings and parallel CPU/GPU language scheduling."""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_quality import (
    cli,
    gate_execution,
    gate_registry,
    machine_concurrency,
    resource_classification,
)
from kamerton_quality.coverage_core import coverage_gate
from kamerton_quality.coverage_execution import coverage_execution, coverage_execution_parallel
from kamerton_quality.coverage_rust import coverage_rust_environment
from kamerton_quality.development.development_runtime import RuntimeIdentity
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets
from kamerton_quality.language_verification import (
    model,
    release,
    results,
    scheduling,
    session,
    state,
    workflow,
)

from tools.quality.tests.build_frontdoor.fail_fast.fail_fast_test_support import (
    setup_release_context,
)

_ROOT = Path(__file__).resolve().parents[4]
_RUNTIME = RuntimeIdentity("sha256:" + "1" * 64, {"python": "fixture"}, "kernel", "driver")


def _component(
    identifier: str,
    *,
    gates: Mapping[str, tuple[tuple[str, ...], ...]] | None = None,
) -> QualityComponent:
    return QualityComponent(
        identifier,
        "interpreted",
        Path(identifier),
        dict(gates) if gates is not None else {"test": (("test",),)},
        SourceBudgets(450, 80, 300, 10),
    )


def _session(
    tmp_path: Path, *, coverage_failure: Mapping[str, object] | None = None
) -> session.Session:
    native = cast(
        coverage_execution._RunState,
        SimpleNamespace(root=tmp_path, paths=object(), journal_started=False),
    )
    return session.Session(
        native,
        _RUNTIME,
        {},
        (),
        tmp_path / "build/attempt",
        (),
        coverage_failure=coverage_failure,
    )


def test_should_record_per_command_wall_times_when_release_runs_coverage_and_ordinary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Release runs coverage commands via the parallel collector and ordinary gates via CLI.
    setup_release_context(monkeypatch)
    output = tmp_path / "build/release"
    cov_state = coverage_execution._RunState(
        tmp_path, coverage_execution.default_coverage_paths(tmp_path), {}, False
    )
    cov_commands: list[Mapping[str, object]] = [
        {"id": "coverage_census", "argv": ["census"], "expected_exit": 0},
        {"id": "cpp_coverage_build", "argv": ["cmake", "--build"], "expected_exit": 0},
    ]

    def collect(
        _root: Path,
        *,
        observe: Callable[[Sequence[Mapping[str, object]]], None],
        preflight: Callable[[str], None],
        log_directory: Path,
        **_kwargs: object,
    ) -> int:
        preflight("source_runtime_admitted")
        preflight("coverage_collection")

        def launch(
            _state: object, command: Mapping[str, object]
        ) -> coverage_execution_parallel.LaunchResult:
            time.sleep(0.01)
            return tuple(cast(list[str], command["argv"])), 0

        callbacks = coverage_execution_parallel.Callbacks(
            lambda *_: None, launch, lambda *_: None, lambda *_: None
        )
        errors = coverage_execution_parallel.collect_independent_commands(
            cov_state, cov_commands, callbacks=callbacks, log_directory=log_directory
        )
        assert not errors
        observe(tuple(dict(row) for row in cov_state.observations))
        return 0

    def ordinary(_covered: object) -> bool:
        release.record_ordinary_command(
            {
                "component_id": "docs_site",
                "gate_id": "test",
                "command_index": 0,
                "argv": ["node", "--test"],
                "observed_exit": 0,
                "elapsed_seconds": 0.25,
            }
        )
        release.record_ordinary_command(
            {
                "component_id": "quality_tools",
                "gate_id": "lint",
                "command_index": 0,
                "argv": ["ruff", "check"],
                "observed_exit": 0,
                "elapsed_seconds": 0.125,
            }
        )
        return True

    monkeypatch.setattr(coverage_execution, "_run_execute_locked", collect)
    # When: Integrated release executes both stages.
    status = release.run(tmp_path, ordinary, output)
    report = gate_registry.load_json_object(output / "report.json")
    # Then: Both coverage_commands and ordinary record finite non-negative wall times,
    # while coverage state.observations itself stays COV-001 schema-pure.
    assert status == 0
    assert all("elapsed_seconds" not in row for row in cov_state.observations)
    cov_rows = cast(list[Mapping[str, object]], report["coverage_commands"])
    assert [row["id"] for row in cov_rows] == ["coverage_census", "cpp_coverage_build"]
    for row in cov_rows:
        elapsed = row["elapsed_seconds"]
        assert isinstance(elapsed, float) and elapsed >= 0.0
    ordinary_report = cast(Mapping[str, object], report["ordinary"])
    expected_ordinary_elapsed = 0.375
    assert ordinary_report["status"] == "passed"
    assert ordinary_report["elapsed_seconds"] == expected_ordinary_elapsed
    ord_rows = cast(list[Mapping[str, object]], ordinary_report["commands"])
    assert [(row["component_id"], row["gate_id"]) for row in ord_rows] == [
        ("docs_site", "test"),
        ("quality_tools", "lint"),
    ]


def test_should_classify_live_repository_languages_when_splitting_cpu_and_gpu_buckets() -> None:
    # Given: The live quality registry and COV-001 coverage specification.
    components = gate_registry.validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)
    ordered = model.languages(components)
    # When: Each language is classified from its registered ordinary and coverage resources.
    cpu = [
        lang.language_id
        for lang in ordered
        if not resource_classification.language_uses_gpu(
            lang.components,
            root=_ROOT,
            part_id=lang.part_id,
            collects_coverage=lang.part_id is not None,
        )
    ]
    gpu = [lang.language_id for lang in ordered if lang.language_id not in cpu]
    # Then: Independent CPU-only families separate cleanly from GPU-consuming families.
    assert cpu == ["dotnet", "shared_python_tooling", "docs_site"]
    assert gpu == ["rust", "cpp", "julia", "python", "mojo"]


def test_should_fail_closed_to_gpu_when_coverage_registry_is_unreadable(tmp_path: Path) -> None:
    # Given: A collecting language whose COV-001 definition is absent.
    language = model.Language("dotnet", (_component("dotnet_educational"),))
    # When: Classification tries to verify coverage commands.
    uses_gpu = resource_classification.language_uses_gpu(
        language.components,
        root=tmp_path,
        part_id="dotnet",
        collects_coverage=True,
    )
    # Then: Classification fails closed to GPU serialization rather than assuming CPU-only.
    assert uses_gpu is True


def _write_ordinary_log(lang_dir: Path, component_id: str) -> None:
    (lang_dir / "ordinary.jsonl").write_text(
        json.dumps(
            {
                "component_id": component_id,
                "gate_id": "test",
                "command_index": 0,
                "elapsed_seconds": 0.05,
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _run_mixed_languages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ordered: tuple[model.Language, ...],
    *,
    workers: int,
    require_overlap: bool,
) -> tuple[int, dict[str, object]]:
    monkeypatch.setattr(resource_classification, "worker_count", lambda: workers)
    attempt = tmp_path / f"build/attempt-{workers}"
    attempt.mkdir(parents=True)
    current = replace(_session(tmp_path, coverage_failure={"step": "suspended"}), attempt=attempt)
    document: dict[str, object] = {"quick_globals": ({"check_id": "format", "status": "passed"},)}
    gpu_active = 0
    peak_gpu = 0
    gpu_order: list[str] = []
    dotnet_finished = False
    smoke_saw_dotnet_done = False
    overlap_barrier = threading.Barrier(2, timeout=5.0)
    lock = threading.Lock()

    def collect(
        language: model.Language, sess: session.Session, _comparison: str
    ) -> results.Collected:
        nonlocal gpu_active, peak_gpu, dotnet_finished, smoke_saw_dotnet_done
        lang_dir = sess.attempt / language.language_id
        lang_dir.mkdir(exist_ok=True)
        _write_ordinary_log(lang_dir, language.components[0].component_id)
        if language.language_id in {"rust", "mojo"}:
            with lock:
                gpu_active += 1
                peak_gpu = max(peak_gpu, gpu_active)
                gpu_order.append(language.language_id)
            try:
                if require_overlap and language.language_id == "rust":
                    overlap_barrier.wait()
                time.sleep(0.02)
            finally:
                with lock:
                    gpu_active -= 1
        elif language.language_id == "docs_site" and require_overlap:
            overlap_barrier.wait()
        elif language.language_id == "dotnet":
            time.sleep(0.03)
            with lock:
                dotnet_finished = True
        elif language.language_id == "shared_python_tooling":
            with lock:
                smoke_saw_dotnet_done = dotnet_finished
        passed = language.language_id != "mojo"
        errors = () if passed else ("mojo failed",)
        return results.Collected(language, lang_dir, passed, None, errors, _RUNTIME)

    monkeypatch.setattr(state, "select_passes", lambda *_args: ({}, {}))
    monkeypatch.setattr(session, "require_unchanged", lambda *_args: _RUNTIME)
    monkeypatch.setattr(
        session, "finish_owned_round", lambda *_args, **_kwargs: {"status": "not_started"}
    )
    monkeypatch.setattr(coverage_gate, "load_coverage_decision", lambda *_args: {})
    monkeypatch.setattr(workflow, "_collect", collect)
    monkeypatch.setattr(
        results,
        "finish",
        lambda observed, *_args: (
            {},
            {
                row.language.language_id: {
                    "status": "passed" if row.ordinary_passed else "failed",
                    "errors": list(row.errors),
                }
                for row in observed
            },
        ),
    )
    status = workflow._execute(current, ordered, "base", None, document)
    assert peak_gpu == 1 and gpu_order == ["rust", "mojo"] and smoke_saw_dotnet_done
    return status, document


def test_should_overlap_cpu_families_beside_serialized_gpu_queue_when_verdicts_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Two CPU-only families (dotnet, docs_site), one consumer (shared_python_tooling),
    # and two GPU families (rust, mojo), with coverage suspended so classification uses gates.
    components = (
        _component("dotnet_educational"),
        _component("rust_burn", gates={"test": (("cargo", "test", "--features", "rocm"),)}),
        _component("mojo", gates={"test": (("mojo", "test"),)}),
        _component("smoke_harness"),
        _component("docs_site"),
    )
    ordered = model.languages(components)
    # When: Executed sequentially (workers=1) and in parallel (workers=4).
    seq_status, seq_doc = _run_mixed_languages(
        tmp_path, monkeypatch, ordered, workers=1, require_overlap=False
    )
    par_status, par_doc = _run_mixed_languages(
        tmp_path, monkeypatch, ordered, workers=4, require_overlap=True
    )
    # Then: Parallel CPU+GPU produces identical status, canonical language order, and verdicts,
    # and records per-command wall times in report.json.
    assert par_status == seq_status == 1
    assert par_doc["status"] == seq_doc["status"] == "failed"
    assert list(cast(Mapping[str, object], par_doc["languages"]).keys()) == [
        "dotnet",
        "rust",
        "mojo",
        "shared_python_tooling",
        "docs_site",
    ]
    assert par_doc["languages"] == seq_doc["languages"]
    timings = cast(Mapping[str, object], par_doc["command_timings"])
    by_lang = cast(Mapping[str, Mapping[str, object]], timings["languages"])
    assert set(by_lang) == {"dotnet", "rust", "mojo", "shared_python_tooling", "docs_site"}
    expected_docs_elapsed = 0.05
    assert by_lang["docs_site"]["ordinary_elapsed_seconds"] == expected_docs_elapsed


def test_should_never_overlap_timing_exclusive_work_when_cpu_and_gpu_families_run_in_parallel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A shared LaneCoordinator bound across a CPU family with an exclusive timing step
    # and a GPU family running shared steps.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 4)
    coordinator = machine_concurrency.LaneCoordinator(
        memory_gate=machine_concurrency.MemoryGate(
            reserve_bytes=1, read_available=lambda: 100 * 1024**3
        )
    )
    components = (
        _component("rust_burn", gates={"test": (("cargo", "test", "--features", "rocm"),)}),
        _component("docs_site"),
    )
    ordered = model.languages(components)
    attempt = tmp_path / "build/attempt"
    attempt.mkdir(parents=True)
    current = replace(_session(tmp_path, coverage_failure={"step": "suspended"}), attempt=attempt)
    active = 0
    peak_during_exclusive = 0
    lock = threading.Lock()

    def collect(
        language: model.Language, _sess: session.Session, _comparison: str
    ) -> results.Collected:
        nonlocal active, peak_during_exclusive
        exclusive = language.language_id == "docs_site"
        for _ in range(3):
            with machine_concurrency.acquire_active(exclusive=exclusive):
                with lock:
                    active += 1
                    if exclusive:
                        peak_during_exclusive = max(peak_during_exclusive, active)
                time.sleep(0.015)
                with lock:
                    active -= 1
        return results.Collected(language, attempt / language.language_id, True, None, (), _RUNTIME)

    # When: Both families run under the shared coordinator.
    context = scheduling.ScheduleContext(ordered, {}, current, "base", {})
    with machine_concurrency.using_coordinator(coordinator):
        observed = scheduling.collect_scheduled(context, collect)
    # Then: Exclusive timing never overlaps with concurrent work and order is canonical.
    assert peak_during_exclusive == 1
    assert [row.language.language_id for row in observed] == ["rust", "docs_site"]


def test_should_forward_ordinary_gate_timings_when_cli_check_runs_under_release_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: _execute_check runs under release.capturing_ordinary_commands().
    monkeypatch.setattr(cli, "require_comparison_ref", lambda _ref: "base")
    component = _component("docs_site")
    monkeypatch.setattr(cli, "validate_quality_registry", lambda *_args: (component,))
    monkeypatch.setattr(cli, "load_engine_ids", lambda *_args: ())
    monkeypatch.setattr(cli, "run_source_tree_checks", lambda *_args: True)
    monkeypatch.setattr(cli.architecture_edges, "run_gate", lambda *_args: True)
    monkeypatch.setattr(cli, "verify_dependency_inventory", lambda *_args: None)
    monkeypatch.setattr(cli, "check_dependency_document", lambda *_args: None)
    monkeypatch.setattr(
        coverage_rust_environment, "registered_gate_inputs", lambda *_args, **_kwargs: {}
    )

    def fake_run_gates(
        _root: Path,
        _components: Sequence[QualityComponent],
        _cargo: Mapping[str, str],
        _comparison: str,
        *,
        recording: gate_registry.GateRecording | None = None,
    ) -> bool:
        assert recording is not None and recording.observe is not None
        row = gate_execution.GateRow(component, "test", 0, ("node", "--test"))
        recording.observe(row, {"observed_exit": 0, "elapsed_seconds": 0.42})
        return True

    monkeypatch.setattr(cli, "run_registered_gates", fake_run_gates)
    args = argparse.Namespace(
        repository_root=tmp_path,
        require_complete=False,
        comparison_ref="base",
        fail_fast=False,
        release_output=None,
    )
    # When: _execute_check runs inside capturing_ordinary_commands().
    with release.capturing_ordinary_commands() as captured:
        passed, count = cli._execute_check(args)
    # Then: Per-command wall-clock timing was captured cleanly without --fail-fast.
    assert passed is True and count == 1
    assert captured == [
        {
            "component_id": "docs_site",
            "gate_id": "test",
            "command_index": 0,
            "argv": ["node", "--test"],
            "observed_exit": 0,
            "elapsed_seconds": 0.42,
        }
    ]
