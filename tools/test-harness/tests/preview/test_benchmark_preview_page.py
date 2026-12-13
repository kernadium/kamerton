"""The preview results page shows every route with its number and caveats in one row."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_benchmark.cli import main
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, JsonValue, require_object
from kamerton_benchmark.preview.preview_page import TITLE_LINE, render_preview_page
from kamerton_benchmark.preview.preview_results import Cell, collect_cells, failure_words
from kamerton_benchmark.preview.preview_routes import (
    Network,
    Route,
    format_route_table_name,
    registered_routes,
)
from kamerton_benchmark.storage.store import FileStore

from preview.preview_page_support import (
    COMPLETE,
    FIRST_RUN_UNIX_MS,
    HIDDEN_SPREAD,
    HIDDEN_STOPPED,
    NETWORK_1,
    RUN_IDENTITY,
    RUN_SPACING_MS,
    SOURCE_ROOT,
    SPREAD_ONLY,
    STOPPED_SET,
    THREADS,
    create_preview_repository,
    record_jobs,
    write_json,
    write_route,
)

_NETWORKS = [Network("Network 1", NETWORK_1), Network("Network 2", "network_2_suffix")]
_ROUTE = Route("rust-burn-cpu-forward-session", "Rust", "Rust Burn", "CPU", 5)
_PLAN = f"{_ROUTE.plan_id}-{NETWORK_1}"


def _page(first: Cell, second: Cell | None = None) -> str:
    cells = {
        (_ROUTE.plan_id, "Network 1"): first,
        (_ROUTE.plan_id, "Network 2"): second or Cell(None, None, "no run yet", None),
    }
    return render_preview_page([_ROUTE], _NETWORKS, cells)


def _row(page: str) -> str:
    rows = [line for line in page.splitlines() if line.startswith("| Rust Burn |")]
    assert len(rows) == 1
    return rows[0]


@pytest.mark.parametrize(
    ("first", "time", "caveat"),
    [
        pytest.param(
            Cell(COMPLETE, 1, None, "correctness run passed"),
            "| 2.61 | no result |",
            "Network 1: outputs not checked against the reference (0 values compared); "
            "repeat runs gave identical outputs; correctness run passed",
            id="complete-observed",
        ),
        pytest.param(
            Cell({**COMPLETE, "reason": "fitness_check_changed_temperature"}, 1, None, None),
            "| 2.61 |",
            "machine check changed: temperature",
            id="changed-machine-check",
        ),
        pytest.param(
            Cell(SPREAD_ONLY, 1, None, None),
            "| 18.1 |",
            "intervals varied 18.5% (limit 10%)",
            id="spread-only",
        ),
        pytest.param(
            Cell(STOPPED_SET, 1, None, None),
            "| 7.67 |",
            "partial estimate, 5 of 8 intervals (stopped at the evidence limit); "
            "intervals varied 0.8%",
            id="stopped-set",
        ),
        pytest.param(
            Cell(HIDDEN_STOPPED, 1, None, None),
            "| not shown |",
            "time not shown: the report's spread, machine-check or session-count rule was not "
            "met; outputs not checked against the reference (0 values compared); "
            "partial estimate, 5 of 8 intervals (stopped at the evidence limit); "
            "too few intervals to judge the spread; 1 session did not settle "
            "during warm-up; 1 session slowed down during warm-up",
            id="hidden-stopped-set",
        ),
        pytest.param(
            Cell(HIDDEN_SPREAD, 1, None, None),
            "| not shown |",
            "intervals varied 13.9% (limit 10%)",
            id="hidden-spread",
        ),
        pytest.param(
            Cell(None, None, "last run failed: the engine stopped before finishing its work", None),
            "| no result | no result |",
            "CPU Network 1: last run failed: the engine stopped before finishing its work"
            "<br>CPU Network 2: no run yet",
            id="no-result",
        ),
    ],
)
def test_should_keep_time_and_caveat_in_one_row_when_report_has_this_shape(
    first: Cell, time: str, caveat: str
) -> None:
    # Given: one route whose first network cell carries a real retained report shape.
    # When: the page is rendered.
    row = _row(_page(first))

    # Then: the shown time and its plain-English caveat sit in the same table row.
    assert time in row
    assert caveat in row


@pytest.mark.parametrize(
    ("report", "threads", "cpu_set"),
    [
        pytest.param(
            {**COMPLETE, "engine_thread_use": THREADS},
            "| Network 1: 7.981<br>Network 2: no result |",
            "CPUs 16-31",
            id="recorded",
        ),
        pytest.param(
            COMPLETE,
            "| Network 1: not recorded<br>Network 2: no result |",
            "CPU set the engines ran on: not recorded",
            id="older-report",
        ),
    ],
)
def test_should_show_threads_and_cpu_set_when_report_records_engine_thread_use(
    report: JsonObject, threads: str, cpu_set: str
) -> None:
    # Given: a CPU route report with or without its engine thread-use record.
    # When: the page is rendered.
    page = _page(Cell(report, 1, None, None))

    # Then: the threads column and the CPU-set line read the record, or say it is missing.
    assert threads in _row(page)
    assert cpu_set in page
    assert page.startswith(TITLE_LINE + "\n")


_RECORDED = Cell({**COMPLETE, **RUN_IDENTITY}, 1, None, None)
_OLDER = Cell(COMPLETE, 1, None, None)


@pytest.mark.parametrize(
    ("second", "lines"),
    [
        pytest.param(
            _RECORDED,
            [
                "- Machine: CPU AMD RYZEN AI MAX+ PRO 395 w/ Radeon 8060S (16 cores, 32 logical "
                "CPUs); GPU PCI device 1002:1586 revision d1.",
                "- CPU set the engines ran on: CPUs 16-31: 8 of 16 cores.",
                "- Source commits: 111111111111; source trees: 222222222222.",
            ],
            id="recorded",
        ),
        pytest.param(
            _OLDER,
            [
                "- Machine: CPU AMD RYZEN AI MAX+ PRO 395 w/ Radeon 8060S (16 cores, 32 logical "
                "CPUs) (1 older report does not record it); GPU PCI device 1002:1586 revision d1.",
                "- CPU set the engines ran on: CPUs 16-31: 8 of 16 cores (1 older report does not "
                "record it).",
                "- Source commits: 111111111111 (1 older report does not record it); "
                "source trees: 222222222222.",
            ],
            id="recorded-and-older",
        ),
    ],
)
def test_should_state_machine_cpu_set_and_commit_when_reports_record_them(
    second: Cell, lines: list[str]
) -> None:
    # Given: one report with the session-start run identity, beside a second report.
    # When: the page is rendered.
    page = _page(_RECORDED, second).splitlines()

    # Then: the top lines name the machine, the engine CPUs with cores, and the commit.
    assert [line for line in lines if line not in page] == []


def test_should_say_not_recorded_when_only_older_reports_are_shown() -> None:
    # Given: a report from before the run identity was recorded.
    # When: the page is rendered.
    page = _page(_OLDER).splitlines()

    # Then: each top line says so rather than guessing from the current machine.
    assert "- Machine: CPU and GPU model not recorded in the result reports." in page
    assert "- CPU set the engines ran on: not recorded in the result reports." in page
    assert (
        "- Source commits: not recorded in the result reports; source trees: 222222222222." in page
    )


def test_should_order_rows_by_family_then_engine_when_plan_files_sort_otherwise(
    tmp_path: Path,
) -> None:
    # Given: plan files whose file names sort GPU Rust, then .NET, then CPU Rust.
    root = tmp_path / "repository"
    write_json(
        root / "benchmarks/route-names.json",
        {
            "schema": "kamerton.route-names/v1",
            "family_order": [".NET", "Rust"],
            "routes": [
                {
                    "engine_id": "rust_burn",
                    "backend_id": "gpu",
                    "family": "Rust",
                    "name": "Rust Burn",
                    "device": "GPU",
                },
                {
                    "engine_id": "rust_burn",
                    "backend_id": "cpu",
                    "family": "Rust",
                    "name": "Rust Burn",
                    "device": "CPU",
                },
                {
                    "engine_id": "dotnet_optimized",
                    "backend_id": "simd",
                    "family": ".NET",
                    "name": ".NET optimized",
                    "device": "CPU",
                },
                {
                    "engine_id": "rust_cubecl",
                    "backend_id": "hip",
                    "family": "Rust",
                    "name": "Rust CubeCL",
                    "device": "GPU",
                },
            ],
        },
    )
    write_route(root, "a-forward-session", "rust_burn", "gpu", "gpu")
    write_route(root, "b-forward-session", "rust_cubecl", "hip", "hip")
    write_route(root, "c-forward-session", "dotnet_optimized", "simd")
    write_route(root, "d-forward-session", "rust_burn", "cpu")

    # When: the registered routes are read.
    routes = registered_routes(root)

    # Then: language family first, then engine name, then CPU before GPU.
    assert [route.plan_id for route in routes] == [
        "c-forward-session",
        "d-forward-session",
        "a-forward-session",
        "b-forward-session",
    ]


def test_should_name_every_registered_route_when_reading_the_repository() -> None:
    # Given: the committed forward-session settings files.
    plans = sorted((SOURCE_ROOT / "benchmarks/plans").glob("*-forward-session.json"))

    # When: the registered routes are read with their display names.
    routes = registered_routes(SOURCE_ROOT)

    # Then: each plan has one row whose name and device pair is unique and not an internal id.
    assert len(routes) == len(plans)
    assert {route.plan_id: route.device for route in routes if route.engine_id == "julia"} == {
        "julia-cpu-forward-session": "CPU",
        "julia-reactant-cpu-forward-session": "CPU",
        "julia-gpu-forward-session": "GPU",
    }
    assert len({(route.name, route.device) for route in routes}) == len(routes)
    assert all("_" not in route.name for route in routes)


def test_should_refuse_the_page_when_a_registered_route_has_no_name(tmp_path: Path) -> None:
    # Given: a repository whose one route is missing from the names file.
    root = create_preview_repository(tmp_path)
    write_route(root, "unnamed-forward-session", "rust_burn", "unnamed_backend")

    # When: the registered routes are read.
    with pytest.raises(BenchmarkError) as refusal:
        registered_routes(root)

    # Then: the page is refused rather than showing an internal id.
    assert refusal.value.code == "BENCH_PREVIEW_ROUTE_NAME"


def test_should_select_latest_succeeded_timing_job_when_a_later_run_failed(tmp_path: Path) -> None:
    # Given: an older and a newer succeeded run, then a failed one, plus a passed correctness run.
    state = tmp_path / "repository/build/benchmark"
    record_jobs(
        state,
        [
            ("job-older", _PLAN, "succeeded", SPREAD_ONLY),
            ("job-newer", _PLAN, "succeeded", COMPLETE),
            ("job-failed", _PLAN, "failed", None),
            ("job-correctness", _PLAN + "-correctness", "succeeded", None),
        ],
    )

    # When: the cells are collected from the state root.
    cells = collect_cells(FileStore(state), [_ROUTE], _NETWORKS)

    # Then: the newer success is shown with its run start and the correctness verdict.
    shown = cells[_ROUTE.plan_id, "Network 1"]
    assert require_object(shown.report, "report")["job_id"] == "job-newer"
    assert shown.started_unix_ms == FIRST_RUN_UNIX_MS + RUN_SPACING_MS
    assert shown.correctness == "correctness run passed"
    assert cells[_ROUTE.plan_id, "Network 2"].missing == "no run yet"


def test_should_write_the_page_once_when_the_command_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a repository and state root holding one succeeded network-1 run.
    root = create_preview_repository(tmp_path)
    state = root / "build/benchmark"
    record_jobs(state, [("job-one", _PLAN, "succeeded", COMPLETE)])
    output = tmp_path / "pages/preview.md"
    arguments = ["preview-page", "--repository-root", str(root), "--state-root", str(state)]

    # When: the command writes the page, then is asked to write it again.
    first = main([*arguments, "--output", str(output), "--json"])
    envelope = require_object(json.loads(capsys.readouterr().out), "envelope")
    second = main([*arguments, "--output", str(output), "--json"])
    refusal = json.loads(capsys.readouterr().out)

    # Then: the page holds the row, and the existing page is refused rather than replaced.
    assert first == 0
    assert require_object(envelope["data"], "data")["route_count"] == 1
    page = output.read_text(encoding="utf-8")
    assert (
        "| Rust Burn (eager) | no route | no route | no route | no route "
        "| 2.61 | not chosen | no result | not chosen |"
    ) in page
    assert second == 1
    assert refusal["errors"][0]["code"] == "BENCH_FILE_CREATE"


def test_should_render_plain_words_when_session_cleanup_times_out() -> None:
    # Given: a failed run with the session cleanup timeout error code.
    # When: preview failure wording maps the error code.
    words = failure_words("BENCH_SESSION_CLEANUP_TIMEOUT")
    # Then: plain-English wording explains the cleanup hang rather than echoing the raw code.
    assert "BENCH_SESSION_CLEANUP_TIMEOUT" not in words
    assert "cleanup time limit" in words


@pytest.mark.parametrize(
    ("range_over_median", "expected_caveat"),
    [
        pytest.param("0.1004", "intervals varied 10.04% (limit 10%)", id="just-above-ten-percent"),
        pytest.param("0.10001", "intervals varied 10.01% (limit 10%)", id="tiny-excess-above-ten"),
    ],
)
def test_should_not_round_over_limit_spread_down_to_limit_when_rendering_caveat(
    range_over_median: str, expected_caveat: str
) -> None:
    # Given: a failing precision row whose spread sits just above the 10% limit.
    report: JsonObject = {
        **SPREAD_ONLY,
        "precision": {
            "range_over_median": range_over_median,
            "rule": {
                "maximum_ratio": "0.10",
                "metric": "observed_range_over_median",
                "positive_estimates_required": True,
            },
            "satisfies_precision_rule": False,
            "all_estimates_positive": True,
        },
    }
    # When: the preview page renders the route row.
    row = _row(_page(Cell(report, 1, None, None)))
    # Then: the spread stays visibly above the 10% limit and never prints "10.0% (limit 10%)".
    assert expected_caveat in row
    assert "10.0% (limit 10%)" not in row


@pytest.mark.parametrize(
    "bad_mode",
    [
        pytest.param(42, id="integer-mode"),
        pytest.param(True, id="bool-mode"),
        pytest.param("", id="empty-mode"),
        pytest.param("   ", id="blank-mode"),
        pytest.param(["compiled"], id="list-mode"),
    ],
)
def test_should_refuse_non_string_or_empty_execution_mode_when_formatting_route_name(
    bad_mode: JsonValue,
) -> None:
    # Given: a route display name and a non-string or empty execution_mode value.
    # When: format_route_table_name renders the label.
    with pytest.raises(BenchmarkError, match="execution mode") as failure:
        format_route_table_name("Rust Burn", bad_mode)
    # Then: malformed execution marks are refused rather than silently dropped.
    assert failure.value.code == "BENCH_SCHEMA_TYPE"
