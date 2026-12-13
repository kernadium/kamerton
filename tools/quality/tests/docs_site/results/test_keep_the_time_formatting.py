"""Public preview formatting tests for MEAS-001 labels and later-start partial clauses."""

from __future__ import annotations

import pytest
from kamerton_benchmark.jsonio import JsonObject
from kamerton_benchmark.machine.measurement_fitness import MACHINE_STATE_CHECK_CAUSES
from kamerton_benchmark.publication.public_rows.validation import (
    LABEL_MACHINE_STATE_CHECK_FAILED,
    LABEL_MEMORY_RUN_FAILED,
    LABEL_PARTIAL,
    PARTIAL_ESTIMATE_NOTE,
)
from kamerton_benchmark.time_budget.later_start_stop import (
    LATER_START_CRASHED_REASON,
    LATER_START_HUNG_REASON,
    LATER_START_OOM_REASON,
)
from kamerton_quality.docs_site.results.formatting import (
    format_preview_display,
    format_preview_measurement,
)


def _base_measurements() -> JsonObject:
    return {
        "median": "10000000",
        "minimum": "9900000",
        "maximum": "10100000",
        "unit": "ns/forward",
        "spread_range_over_median": "0.02",
        "repeat_count": 9,
    }


def test_should_format_machine_state_check_causes_in_canonical_order_when_rendering_preview() -> (
    None
):
    # Given: single and multi-cause machine-state failure preview measurements.
    multi: JsonObject = {
        **_base_measurements(),
        "labels": [LABEL_MACHINE_STATE_CHECK_FAILED],
        "machine_state_failures": [
            "fitness_cpu_busy_exceeded",
            "fitness_battery",
            "fitness_in_window_power_profile_changed_or_unassessable",
        ],
    }
    # When: formatting every single list C check and the multi-failure row.
    single_outputs = [
        (
            phrase,
            format_preview_display(
                {
                    **_base_measurements(),
                    "labels": [LABEL_MACHINE_STATE_CHECK_FAILED],
                    "machine_state_failures": [code],
                }
            ),
        )
        for code, phrase in MACHINE_STATE_CHECK_CAUSES.items()
    ]
    multi_output = format_preview_display(multi)
    # Then: each phrase appears verbatim and multi-failure causes are joined by "; ".
    for phrase, rendered in single_outputs:
        assert f"machine state check failed ({phrase}) (unranked)" in rendered
    assert (
        "machine state check failed ("
        "host CPU busy exceeded the limit; "
        "machine was not on mains power; "
        "power profile changed or could not be measured during timing"
        ") (unranked)"
    ) in multi_output


def test_should_format_memory_run_failed_cause_when_rendering_preview() -> None:
    # Given: preview rows whose untimed memory run failed with closed failure codes.
    oom: JsonObject = {
        **_base_measurements(),
        "labels": [LABEL_MEMORY_RUN_FAILED],
        "memory_run_failure": "BENCH_ENGINE_OUT_OF_MEMORY",
    }
    output_cap: JsonObject = {
        **_base_measurements(),
        "labels": [LABEL_MEMORY_RUN_FAILED],
        "memory_run_failure": "BENCH_ENGINE_OUTPUT",
    }
    # When: formatting the preview display strings.
    rendered_oom = format_preview_display(oom)
    rendered_cap = format_preview_display(output_cap)
    # Then: the closed label names the exact memory failure cause and stays unranked.
    assert "memory run failed (engine ran out of memory) (unranked)" in rendered_oom
    assert "memory run failed (engine output exceeded the capture limit) (unranked)" in rendered_cap


@pytest.mark.parametrize(
    ("stop_limit", "expected_clause"),
    [
        pytest.param(
            LATER_START_CRASHED_REASON,
            "(stopped when a later start crashed)",
            id="later-start-crashed",
        ),
        pytest.param(
            LATER_START_HUNG_REASON,
            "(stopped when a later start hung)",
            id="later-start-hung",
        ),
        pytest.param(
            LATER_START_OOM_REASON,
            "(stopped when a later start ran out of memory)",
            id="later-start-oom",
        ),
    ],
)
def test_should_format_later_start_stop_clause_when_partial_point_stopped_in_later_start(
    stop_limit: str, expected_clause: str
) -> None:
    # Given: a partial 3-of-9 measurement stopped by crash, hang, or OOM in a later start.
    measurements: JsonObject = {
        **_base_measurements(),
        "repeat_count": 3,
        "labels": [LABEL_PARTIAL],
        "check_note": {
            "code": PARTIAL_ESTIMATE_NOTE,
            "completed_intervals": 3,
            "planned_intervals": 9,
            "stop_limit": stop_limit,
        },
    }
    # When: formatting the preview measurement headline.
    rendered = format_preview_measurement(measurements)
    # Then: the partial label carries the exact approved stop clause.
    assert f"partial (3 of 9 intervals) {expected_clause}" in rendered
