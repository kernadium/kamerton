"""Docs-site rendering tests for configured time-budget wording on budget-exceeded rows."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, canonical_json_bytes
from kamerton_benchmark.preview.preview_routes import EXECUTION_MODE_CAPTION, registered_routes
from kamerton_benchmark.publication.public_rows.output_check import (
    forward_output_check,
    training_output_check,
)
from kamerton_benchmark.publication.public_rows.routes import public_result_routes
from kamerton_quality.coverage_execution.coverage_environment_hosts import selected_test_executable
from kamerton_quality.docs_site.facts.spec_views import route_records
from kamerton_quality.docs_site.results import ResultsPin, read_preview_results

ROOT = Path(__file__).resolve().parents[5]


def _git(checkout: Path, *arguments: str) -> str:
    return subprocess.run(
        [selected_test_executable(ROOT, "git"), *arguments],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _base_row(profile_id: str, operation: str, budget_seconds: int) -> JsonObject:
    version = "0.1.0"
    return {
        "format_version": 1,
        "kamerton_version": version,
        "profile_id": profile_id,
        "route": {
            "engine_id": "cpp_hip",
            "backend_id": "rocm_hip",
            "provider_id": "hipblaslt",
            "plan_id": "cpp-hip-forward-session",
            "name": "C++ HIP",
            "ranked": True,
            "target": "GPU",
            "number_type": "bf16",
        },
        "operation": operation,
        "outcome": "ran_unusable",
        "measurements": {
            "reason_code": "did_not_finish_within_time_budget",
            "budget_seconds": budget_seconds,
        },
        "output_check": (
            forward_output_check(
                outcome="not_checked",
                reason_code="no_reference_check_recorded",
                tolerance_status=None,
            )
            if operation == "forward"
            else training_output_check()
        ),
    }


def test_should_render_actual_time_budget_wording_when_budget_exceeded_rows_are_projected(
    tmp_path: Path, v010_root: Path
) -> None:
    # Given: a pinned results checkout carrying 1-hour training, 30-minute forward, and 2-hour rows.
    checkout = tmp_path / "results"
    checkout.mkdir()
    _git(checkout, "init", "-q")
    _git(checkout, "config", "user.name", "Preview Test")
    _git(checkout, "config", "user.email", "preview-test@example.invalid")
    rows = (
        _base_row("network_2_batch16384_adamw32", "ordinary_train_session_completed_work_v1", 3600),
        _base_row("diagnostic_network_2_batch16384_existing_2a_streams", "forward", 1800),
        _base_row("diagnostic_network_2_batch1_existing_2a_streams", "forward", 7200),
    )
    results_dir = checkout / "results"
    results_dir.mkdir()
    for row in rows:
        payload = canonical_json_bytes(row)
        (results_dir / f"{hashlib.sha256(payload).hexdigest()}.json").write_bytes(payload)
    _git(checkout, "add", "results")
    _git(checkout, "commit", "-q", "-m", "Add time-budget preview rows")
    pin = ResultsPin(checkout, _git(checkout, "rev-parse", "HEAD"))
    # When: projecting the pinned results commit for the docs site and repository front page.
    projected = read_preview_results(v010_root, pin)
    # Then: every row renders its own actual configured budget with no timing number.
    for page in (projected.markdown(), projected.markdown(repository_front_page=True)):
        assert "not measured: did not finish within the 1-hour time budget" in page
        assert "not measured: did not finish within the 30-minute time budget" in page
        assert "not measured: did not finish within the 2-hour time budget" in page
        assert EXECUTION_MODE_CAPTION in page
    engines_by_plan = {row.identity.plan_id: row.engine for row in projected.rows}
    assert all(
        "(compiled)" not in route.name and "(eager)" not in route.name
        for route in public_result_routes(ROOT)
    )
    assert engines_by_plan["julia-cpu-forward-session"] == (
        "Kamerton's Julia Enzyme + OpenBLAS (eager) engine"
    )
    assert engines_by_plan["julia-reactant-cpu-forward-session"] == (
        "Kamerton's Julia Reactant (compiled) engine"
    )
    assert engines_by_plan["julia-gpu-forward-session"] == (
        "Kamerton's Julia Reactant (compiled) engine"
    )
    assert engines_by_plan["rust-burn-cpu-forward-session"] == "Kamerton's Rust Burn (eager) engine"
    assert engines_by_plan["rust-burn-rocm-forward-session"] == "Kamerton's Rust Burn engine"
    assert engines_by_plan["pytorch_cpu_bf16"] == "PyTorch (eager) (unranked comparison)"


@pytest.mark.parametrize(
    ("mutator", "expected_code", "expected_message"),
    [
        pytest.param(
            lambda entry: entry.__setitem__("execution_mode", "jit"),
            "BENCH_PREVIEW_ROUTE_NAME",
            "invalid execution_mode 'jit'",
            id="unknown-execution-mode",
        ),
        pytest.param(
            lambda entry: entry.__setitem__("unexpected", "value"),
            "BENCH_SCHEMA_FIELDS",
            "unexpected fields: unexpected",
            id="unexpected-field",
        ),
        pytest.param(
            lambda entry: entry.pop("name"),
            "BENCH_SCHEMA_FIELDS",
            "missing fields: name",
            id="missing-field",
        ),
    ],
)
def test_should_refuse_invalid_route_mode_or_extra_field_when_reading_route_names(
    tmp_path: Path,
    mutator: Callable[[dict[str, str]], object],
    expected_code: str,
    expected_message: str,
) -> None:
    # Given: a route-names.json entry with an invalid execution_mode, extra field, or missing field.
    benchmarks = tmp_path / "benchmarks"
    benchmarks.mkdir()
    (benchmarks / "plans").mkdir()
    entry: dict[str, str] = {
        "engine_id": "rust_burn",
        "backend_id": "burn_flex",
        "family": "Rust",
        "name": "Rust Burn",
        "device": "CPU",
    }
    mutator(entry)
    document = {
        "schema": "kamerton.route-names/v1",
        "family_order": ["Rust"],
        "routes": [entry],
    }
    (benchmarks / "route-names.json").write_text(json.dumps(document), encoding="utf-8")
    # When: both preview_routes and docs-site spec_views load route-names.json via one validator.
    # Then: both fail closed naming the exact offending field or execution mode.
    with pytest.raises(BenchmarkError, match=expected_message) as preview_caught:
        registered_routes(tmp_path)
    assert preview_caught.value.code == expected_code
    with pytest.raises(ValueError, match=expected_message):
        route_records(tmp_path)


def _commit_rows_to_preview(
    tmp_path: Path, name: str, rows: list[JsonObject], *, repo_root: Path = ROOT
) -> str:
    checkout = tmp_path / name
    checkout.mkdir()
    _git(checkout, "init", "-q")
    _git(checkout, "config", "user.name", "Preview Test")
    _git(checkout, "config", "user.email", "preview-test@example.invalid")
    results_dir = checkout / "results"
    results_dir.mkdir()
    for row in rows:
        payload = canonical_json_bytes(row)
        (results_dir / f"{hashlib.sha256(payload).hexdigest()}.json").write_bytes(payload)
    _git(checkout, "add", "results")
    _git(checkout, "commit", "-q", "-m", "Add exported rows")
    pin = ResultsPin(checkout, _git(checkout, "rev-parse", "HEAD"))
    return read_preview_results(repo_root, pin).markdown()


def test_should_render_first_attempt_failure_cause_when_preview_row_was_retried(
    tmp_path: Path, v010_root: Path
) -> None:
    # Given: a pinned results checkout with a second-attempt row after a first-attempt crash.
    row = _base_row("diagnostic_network_2_batch1_existing_2a_streams", "forward", 600)
    row["outcome"] = "preview"
    row["measurements"] = {
        "median": "5000000",
        "unit": "ns/forward",
        "spread_range_over_median": "0.02",
        "repeat_count": 9,
    }
    row["prior_attempt"] = {
        "retry_trigger": "crash",
        "cause": "engine exited unexpectedly",
    }
    # When: projecting the pinned results commit into Markdown.
    page = _commit_rows_to_preview(tmp_path, "retry-results", [row], repo_root=v010_root)
    # Then: the row states that the first attempt failed and gives the exact cause.
    assert "first attempt failed (crash: engine exited unexpectedly)" in page


def test_should_render_training_skip_and_unavailable_comparison_when_projecting_docs_site(
    tmp_path: Path, v010_root: Path
) -> None:
    # Given: one training row skipped after an answer-checked > 600 s forward pass, and one
    # executed training row whose matching forward comparison was unavailable (answer check failed).
    skipped = _base_row(
        "network_2_batch16384_adamw32",
        "ordinary_train_session_completed_work_v1",
        600,
    )
    skipped["outcome"] = "did_not_run"
    skipped["measurements"] = {
        "reason_code": "not_attempted_at_this_size",
        "forward_evidence": {
            "forward_profile_id": "diagnostic_network_2_batch16384_existing_2a_streams",
            "forward_pass_median_ns": "605000000000",
            "forward_pass_limit_seconds": 600,
            "forward_report_sha256": "d" * 64,
        },
    }
    if "run_context" in skipped and isinstance(skipped["run_context"], dict):
        skipped["run_context"]["command"] = {"status": "not_recorded", "template_id": None}
    unavailable = _base_row(
        "network_2_batch16384_adamw32",
        "ordinary_train_session_completed_work_v1",
        600,
    )
    unavailable["outcome"] = "preview"
    unavailable["measurements"] = {
        "median": "5000000",
        "unit": "ns/training-step",
        "spread_range_over_median": "0.02",
        "repeat_count": 9,
    }
    unavailable["forward_comparison"] = {
        "status": "unavailable",
        "reason_code": "matching_forward_answer_check_not_passed",
        "forward_profile_id": "diagnostic_network_2_batch16384_existing_2a_streams",
    }
    # When: projecting each pinned results checkout into docs-site Markdown.
    skipped_page = _commit_rows_to_preview(
        tmp_path, "fwd-skip-results", [skipped], repo_root=v010_root
    )
    unavail_page = _commit_rows_to_preview(
        tmp_path, "fwd-unavail-results", [unavailable], repo_root=v010_root
    )
    # Then: skipped row displays "not attempted at this size" + linked forward evidence;
    # unavailable comparison row explains why forward comparison was unavailable, never "too slow".
    assert "not attempted at this size" in skipped_page
    assert "605" in skipped_page and "dddddddddddd" in skipped_page
    assert "forward comparison unavailable:" in unavail_page
    assert "did not pass its answer check" in unavail_page
    assert "too slow" not in skipped_page.casefold()
    assert "too slow" not in unavail_page.casefold()
