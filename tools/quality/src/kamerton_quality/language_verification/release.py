"""Fresh full collection and ordinary CI under one source/runtime context and lock."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path

from .. import fail_fast as _fail_fast
from .. import (
    integrated_gpu_authority,
    machine_concurrency,
    resource_classification,
    unrun_tests,
)
from ..coverage_core import coverage_gate
from ..coverage_evidence import coverage_observations, coverage_parts_annex, coverage_raw_reuse
from ..coverage_execution import (
    coverage_execution,
    coverage_execution_dependencies,
    coverage_execution_parallel,
    coverage_outer,
)
from ..decision_contracts import numerics_profile_check
from ..development import development_runtime
from ..gate_registry import (
    CoveredTests,
    approved_duplicate_tests,
    load_json_object,
    validate_quality_registry,
)
from . import session

# The coverage stage writes this receipt with its commands, input digest and reuse context.
_RUNNER_RECEIPT = "build/coverage/runner-observations.json"
Ordinary = Callable[[CoveredTests | None], bool]
_ORDINARY_COMMANDS: ContextVar[list[Mapping[str, object]] | None] = ContextVar(
    "kamerton_release_ordinary_commands", default=None
)


def is_capturing_ordinary_commands() -> bool:
    return _ORDINARY_COMMANDS.get() is not None


def record_ordinary_command(row: Mapping[str, object]) -> None:
    sink = _ORDINARY_COMMANDS.get()
    if sink is not None:
        sink.append(dict(row))


@contextmanager
def capturing_ordinary_commands() -> Iterator[list[Mapping[str, object]]]:
    captured: list[Mapping[str, object]] = []
    token = _ORDINARY_COMMANDS.set(captured)
    try:
        yield captured
    finally:
        _ORDINARY_COMMANDS.reset(token)


def _sum_elapsed(rows: list[Mapping[str, object]]) -> float:
    total = 0.0
    for row in rows:
        value = row.get("elapsed_seconds")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            total += float(value)
    return total


def _timed_coverage_rows(
    observations: list[Mapping[str, object]], timings: Mapping[str, float]
) -> list[Mapping[str, object]]:
    return [
        (
            {**row, "elapsed_seconds": timings[str(row["id"])]}
            if isinstance(row.get("id"), str) and str(row["id"]) in timings
            else dict(row)
        )
        for row in observations
    ]


def _context(root: Path) -> Mapping[str, object]:
    components = validate_quality_registry(root / "spec/quality-gates.json", root)
    runtime = development_runtime.observe_runtime(root, components)
    if runtime is None or not runtime.complete():
        raise session.AdmissionError("release runtime admission unavailable")
    return {
        "source": dict(coverage_raw_reuse.source_environment(root, os.environ)),
        "runtime": asdict(runtime),
    }


def _unchanged(root: Path, before: Mapping[str, object]) -> Mapping[str, object]:
    after = _context(root)
    if after != before:
        raise session.AdmissionError(
            "release source/runtime changed between covered and ordinary stages"
        )
    return after


def run(root: Path, ordinary: Ordinary, output: Path, *, fail_fast: bool = False) -> int:
    """Read no development state or prior runner receipt; every release row is fresh."""
    resource_classification.worker_count()  # invalid lane settings refuse before launch
    machine_concurrency.memory_reserve_bytes()
    if (
        output.exists()
        or output.is_symlink()
        or not output.is_relative_to(root / "build")
        or output.parent.resolve() != output.parent
    ):
        raise ValueError("release requires a fresh contained report directory")
    output.mkdir(parents=True)
    report: dict[str, object] = {
        "schema": "kamerton.language-release/v1",
        "status": "failed",
        "coverage": {"status": "unavailable"},
        "ordinary": {"status": "unavailable"},
    }
    with (
        coverage_outer.outer_run_lock(root),
        integrated_gpu_authority.integrated_run(root, fail_fast=fail_fast),
    ):
        try:
            return _execute(root, ordinary, report, output, fail_fast=fail_fast)
        except session.AdmissionError as error:
            report["admission_error"] = f"{type(error).__name__}: {error}"
            return 1
        except Exception as error:
            report["orchestration_error"] = f"{type(error).__name__}: {error}"
            return 1
        finally:
            coverage_gate.write_canonical_json(output / "report.json", report)


def _record_coverage_fail_fast(
    root: Path, report: dict[str, object], observations: list[Mapping[str, object]]
) -> int:
    report["ordinary"] = {
        "status": "unavailable",
        "disposition": "stopped_fail_fast",
        "reason": "stopped after coverage failure (--fail-fast)",
    }
    first_cov, stopped_cov = _fail_fast.first_failed_coverage_row(observations)
    try:
        ordinary_rows = _fail_fast.component_row_count(
            validate_quality_registry(root / "spec/quality-gates.json", root),
            pre_push=True,
        )
    except Exception:
        ordinary_rows = 0
    early = _fail_fast.early_stop_document(
        first_cov or "coverage", max(1, stopped_cov + ordinary_rows)
    )
    report.update(stopped_early=True, fail_fast=early, summary=early["summary"])
    print(str(early["summary"]), file=sys.stderr, flush=True)
    return 1


def _execute(
    root: Path,
    ordinary: Ordinary,
    report: dict[str, object],
    output: Path,
    *,
    fail_fast: bool = False,
) -> int:
    report["phase"] = "full_policy_admission"
    coverage_parts_annex.refuse_full_run_annex(root)
    report["phase"] = "source_runtime_identity"
    before = _context(root)
    report["before"] = before
    report["phase"] = "coverage_command_registry"
    commands = coverage_execution_dependencies.registered_commands(root)
    observations: list[Mapping[str, object]] = []
    coverage_timings: dict[str, float] = {}
    admitted = False

    step = "source_runtime_admission"

    def preflight(value: str) -> None:
        nonlocal admitted, step
        if value == "source_runtime_admitted":
            admitted = True
        else:
            step = value

    covered = 1
    # Release keeps every command log in its report folder: coverage commands here, the
    # ordinary commands in command-logs beside it.
    coverage_logs = output / "coverage-command-logs"
    try:
        coverage_logs.mkdir()
        with coverage_execution_parallel.capturing_command_timings() as captured_timings:
            covered = coverage_execution._run_execute_locked(
                root,
                observe=observations.extend,
                preflight=preflight,
                log_directory=coverage_logs,
                fail_fast=fail_fast,
            )
            coverage_timings.update(captured_timings)
        report["coverage"] = {
            "status": "passed" if covered == 0 else "failed",
            "observed_exit": covered,
        }
    except Exception as error:
        report["coverage"] = {
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
            "step": step,
        }
    report["coverage_commands"] = _timed_coverage_rows(observations, coverage_timings)
    report["phase"] = "post_coverage_source_runtime_verification"
    _unchanged(root, before)
    required = coverage_execution_dependencies.preflight_command_ids(commands)
    passed = {row.get("id") for row in observations if row.get("observed_exit") == 0}
    report["coverage_preflight"] = {
        "status": "passed" if passed >= required else "failed",
        "failed_or_unavailable_steps": sorted(required - passed),
        "setup_step": step if not observations else None,
    }
    if not admitted:
        report["ordinary"] = {
            "status": "unavailable",
            "reason": "current source/runtime admission did not complete",
        }
        return 1
    if fail_fast and covered != 0:
        return _record_coverage_fail_fast(root, report, observations)
    tests = _covered_tests(root, observations) if covered == 0 else None
    return _ordinary_stage(
        _OrdinaryStageContext(root, before, report, fail_fast),
        lambda: ordinary(tests),
        covered == 0,
    )


def _covered_tests(root: Path, observations: list[Mapping[str, object]]) -> CoveredTests | None:
    """This run's coverage stage as the proof its approved duplicate test rows reuse."""
    try:
        receipt = load_json_object(root / _RUNNER_RECEIPT)
        approved = approved_duplicate_tests(root)
    except OSError, ValueError:
        return None  # no reuse; every test row runs
    proof: Mapping[str, object] | None = None
    if receipt.get("status") == "passed" and receipt.get("commands") == observations:
        proof = {
            "commands": receipt["commands"],
            "coverage_input_sha256": receipt.get("coverage_input_sha256"),
        }

    def require_same_context() -> None:
        current = coverage_observations.current_reuse_context(root)
        coverage_observations.validate_reuse_context(receipt.get("test_reuse_context"), current)

    return CoveredTests(approved, proof, require_same_context)


@dataclass(frozen=True, slots=True)
class _OrdinaryStageContext:
    root: Path
    before: Mapping[str, object]
    report: dict[str, object]
    fail_fast: bool


def _ordinary_stage(
    context: _OrdinaryStageContext,
    ordinary: Callable[[], bool],
    covered: bool,
) -> int:
    root, before, report = context.root, context.before, context.report
    report["phase"] = "ordinary_ci"
    ordinary_passed = False
    with (
        _fail_fast.capturing_early_stop() as captured_stops,
        capturing_ordinary_commands() as ordinary_commands,
    ):
        try:
            ordinary_passed = ordinary()
            ordinary_report: dict[str, object] = {
                "status": "passed" if ordinary_passed else "failed"
            }
        except Exception as error:
            ordinary_report = {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            }
    if ordinary_commands:
        ordinary_report["commands"] = list(ordinary_commands)
        ordinary_report["elapsed_seconds"] = _sum_elapsed(ordinary_commands)
    report["ordinary"] = ordinary_report
    if context.fail_fast and not ordinary_passed and captured_stops:
        early = dict(captured_stops[-1])
        report.update(stopped_early=True, fail_fast=early, summary=early["summary"])
        print(str(early["summary"]), file=sys.stderr, flush=True)
    report["phase"] = "unrun_test_files"
    unrun_passed = False
    try:
        findings = unrun_tests.find_findings(root)
        unrun_passed = not findings
        report["unrun_tests"] = {
            "status": "passed" if unrun_passed else "failed",
            "findings": findings,
        }
    except Exception as error:
        report["unrun_tests"] = {
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
        }
    report["phase"] = "numerics_profile"
    numerics_passed = False
    try:
        profile = numerics_profile_check.validate_numerics_generation_profile(root)
        numerics_passed = True
        report["numerics_profile"] = {
            "status": "passed",
            "profile_id": profile.profile_id,
            "cpython": profile.cpython,
            "numpy": profile.numpy,
            "glibc": profile.glibc,
        }
    except Exception as error:
        report["numerics_profile"] = {
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
        }
    report["phase"] = "final_source_runtime_verification"
    report["after"] = _unchanged(root, before)
    report["status"] = (
        "passed" if covered and ordinary_passed and unrun_passed and numerics_passed else "failed"
    )
    report["phase"] = "finished"
    return 0 if report["status"] == "passed" else 1
