"""Tests for release run-duration receipt binding and method-page elapsed-time HTML rendering."""

from __future__ import annotations

import html
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes
from kamerton_benchmark.route_runner.summary import SummaryContext, build_summary
from kamerton_quality.docs_site.results import (
    EngineElapsedDuration,
    ResultsPin,
    RunDurationsSummary,
    format_run_durations_method_html,
    read_preview_results,
)

from tools.quality.tests.docs_site.results.test_preview_results import checkout
from tools.quality.tests.docs_site.results.test_run_duration_summaries import sample_summary_docs
from tools.quality.tests.docs_site.results_test_support import stage_cli_docs_release_fixture

__all__ = ["checkout"]

_NS_PER_SECOND = 1_000_000_000


def _stage_release_fixture_with_loose_siblings(
    tmp_path: Path, checkout: Path
) -> tuple[Path, ResultsPin, str, Path, Path, list[str]]:
    repository, data, source = stage_cli_docs_release_fixture(
        tmp_path, checkout, include_run_durations=False
    )
    assert data.hardware_limits_path is not None
    unrelated_dir = tmp_path / "copied-hw-dir"
    unrelated_dir.mkdir()
    copied_hw = unrelated_dir / "hardware-probe-evidence.json"
    copied_hw.write_bytes(data.hardware_limits_path.read_bytes())
    fwd_doc, _ = sample_summary_docs()
    jan_2025: JsonObject = {
        **fwd_doc,
        "started_at_utc": "2025-01-10T08:00:00Z",
        "finished_at_utc": "2025-01-10T08:00:30Z",
        "wall_duration_ns": 30 * _NS_PER_SECOND,
        "routes": [
            {"route_id": "cpp-hip", "status": "succeeded", "wall_duration_ns": 30 * _NS_PER_SECOND}
        ],
    }
    for loose_parent in (unrelated_dir, checkout.parent):
        loose_dir = loose_parent / "run-durations"
        loose_dir.mkdir(exist_ok=True)
        (loose_dir / "jan-2025.json").write_bytes(canonical_json_bytes(jan_2025) + b"\n")
    release_pin = ResultsPin(
        checkout, data.revision, source.revision, hardware_limits_path=copied_hw
    )
    complete_only = read_preview_results(repository, release_pin, requirement="complete")
    assert (
        complete_only.complete
        and complete_only.metadata_complete
        and complete_only.run_durations is None
    )
    executed = sorted(
        {
            row.reproduction.route
            for row in complete_only.rows
            if row.status in {"preview", "ran_unusable"}
        }
    )
    console_lines = [f"10:00:00Z FINAL benchmark on {source.revision}"]
    for idx, route_id in enumerate(executed):
        console_lines.append(f"10:{idx:02d}:00Z fwd-b1-{route_id}: start; AC 1")
        console_lines.append(f"10:{idx:02d}:30Z fwd-b1-{route_id}: exit 0")
    console_lines.append("11:00:00Z FINAL benchmark finished")
    sibling_console = checkout.parent / "benchmark.console"
    sibling_console.write_text("\n".join(console_lines) + "\n", encoding="utf-8")
    return repository, release_pin, source.revision, unrelated_dir, sibling_console, executed


def test_should_ignore_loose_siblings_when_release_receipts_are_console_or_unbound(
    tmp_path: Path, checkout: Path
) -> None:
    # Given: a complete release fixture beside loose run-durations/jan-2025.json and console.
    repository, release_pin, source_rev, unrelated_dir, sibling_console, _executed = (
        _stage_release_fixture_with_loose_siblings(tmp_path, checkout)
    )
    # When: release mode reads loose siblings, an unbound JSON receipt, or a console log.
    # Then: loose siblings are ignored and unbound JSON or console receipts fail closed.
    with pytest.raises(ValueError, match="require verified run-duration records"):
        read_preview_results(repository, release_pin, requirement="release")
    bad_explicit = ResultsPin(
        checkout,
        release_pin.revision,
        source_rev,
        hardware_limits_path=release_pin.hardware_limits_path,
        run_durations_paths=(unrelated_dir / "run-durations" / "jan-2025.json",),
    )
    with pytest.raises(ValueError, match="source_commit"):
        read_preview_results(repository, bad_explicit, requirement="release")
    with pytest.raises(ValueError, match="verified JSON run-duration summaries, not console logs"):
        read_preview_results(
            repository,
            ResultsPin(
                checkout,
                release_pin.revision,
                source_rev,
                hardware_limits_path=release_pin.hardware_limits_path,
                run_durations_paths=(sibling_console,),
            ),
            requirement="release",
        )


def test_should_accept_real_build_summary_when_release_receipt_binds_source_commit(
    tmp_path: Path, checkout: Path
) -> None:
    # Given: a release fixture with loose jan-2025 & console siblings plus a real build_summary.
    repository, release_pin, source_rev, _unrelated_dir, _sibling_console, executed = (
        _stage_release_fixture_with_loose_siblings(tmp_path, checkout)
    )
    total_seconds = 30 * len(executed)
    real_summary, _ = build_summary(
        SummaryContext("all", "auto", None, None, len(executed), source_commit=source_rev),
        [
            {"route_id": route_id, "status": "succeeded", "wall_duration_ns": 30 * _NS_PER_SECOND}
            for route_id in executed
        ],
        wall_duration_ns=total_seconds * _NS_PER_SECOND,
        started_at_utc="2026-12-08T10:00:00Z",
        finished_at_utc=f"2026-12-08T10:{total_seconds // 60:02d}:{total_seconds % 60:02d}Z",
    )
    assert real_summary["source_commit"] == source_rev
    real_summary_path = tmp_path / "real-routes-summary.json"
    real_summary_path.write_bytes(canonical_json_bytes(real_summary) + b"\n")
    # When: reading release results with the explicit JSON receipt while loose siblings remain.
    genuine = read_preview_results(
        repository,
        ResultsPin(
            checkout,
            release_pin.revision,
            source_rev,
            hardware_limits_path=release_pin.hardware_limits_path,
            run_durations_paths=(real_summary_path,),
        ),
        requirement="release",
    )
    # Then: release accepts the verified JSON receipt and covers every executed route.
    assert genuine.run_durations is not None
    assert genuine.run_durations.total_elapsed_ns == total_seconds * _NS_PER_SECOND
    assert {item.route_id for item in genuine.run_durations.engine_durations} == set(executed)


@pytest.mark.parametrize(
    "summary",
    [
        pytest.param(
            RunDurationsSummary(
                total_elapsed_ns=120 * _NS_PER_SECOND,
                engine_durations=(
                    EngineElapsedDuration("cpp-hip", "C++ HIP", 90 * _NS_PER_SECOND, 3),
                ),
                source_basis="test",
            ),
            id="single-run",
        ),
        pytest.param(
            RunDurationsSummary(
                total_elapsed_ns=120 * _NS_PER_SECOND,
                engine_durations=(
                    EngineElapsedDuration("cpp-hip", "C++ HIP", 90 * _NS_PER_SECOND, 3),
                ),
                source_basis="test",
                excludes_inter_run_waits=True,
            ),
            id="excludes-inter-run-waits",
        ),
        pytest.param(
            RunDurationsSummary(
                total_elapsed_ns=120 * _NS_PER_SECOND,
                engine_durations=(
                    EngineElapsedDuration("cpp-hip", "C++ HIP", 90 * _NS_PER_SECOND, 4),
                ),
                source_basis="test",
                active_attempt_elapsed_ns=150 * _NS_PER_SECOND,
                initial_attempt_count=3,
                followup_elapsed_ns=30 * _NS_PER_SECOND,
                followup_attempt_count=1,
            ),
            id="with-followups",
        ),
    ],
)
def test_should_explain_fresh_starts_and_compiling_when_formatting_method_elapsed_times(
    summary: RunDurationsSummary,
) -> None:
    # Given: a run-durations summary covering each of the three method-page lead variants.
    expected = (
        "An engine's time here includes every fresh start, with its loading and compiling, "
        "so it shows how long a full run takes, not how fast the engine computes."
    )
    # When: rendering the method-page Run elapsed times HTML section.
    rendered = html.unescape(format_run_durations_method_html(summary))
    # Then: every lead variant states that engine elapsed time is full-run time, not compute speed.
    assert expected in rendered
