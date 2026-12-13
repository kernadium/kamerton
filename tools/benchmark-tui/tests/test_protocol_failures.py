"""Adjacent malformed machine-interface documents fail before their values reach widgets."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from kamerton_benchmark_tui.machine_interface.envelope import read_envelope
from kamerton_benchmark_tui.machine_interface.fields import Fields, HarnessProtocolError
from kamerton_benchmark_tui.machine_interface.results import read_report
from recorded_harness import recorded_output


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        pytest.param("extra", "unknown", "unknown fields", id="unknown-field"),
        pytest.param("command", "queue.resume", "envelope answers", id="different-command"),
        pytest.param(
            "errors",
            [{"code": "unexpected", "message": "failure"}],
            "success envelope contains errors",
            id="success-with-errors",
        ),
    ],
)
def test_should_refuse_the_envelope_when_its_closed_shape_is_inconsistent(
    field: str,
    value: object,
    error: str,
) -> None:
    # Given: one field changed in the exact output of a successful queue command.
    output = recorded_output("queue-pause.json")
    document = json.loads(output.standard_output)
    document[field] = value
    mutated = replace(output, standard_output=json.dumps(document).encode())

    # When: the typed boundary reads that envelope.
    # Then: the specific inconsistent shape is rejected before data is returned.
    with pytest.raises(HarnessProtocolError, match=error):
        read_envelope(mutated, "queue.pause")


def test_should_refuse_the_error_when_the_process_claims_a_successful_exit() -> None:
    # Given: a real refusal envelope paired with an inconsistent successful exit.
    output = replace(recorded_output("error-results-empty.json"), exit_status=0)

    # When: the client reads that process result.
    # Then: it refuses the inconsistency, rather than treating it as a valid harness decision.
    with pytest.raises(HarnessProtocolError, match="error envelope with successful exit"):
        read_envelope(output, "report")


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("NaN", id="nan"),
        pytest.param("Infinity", id="infinity"),
        pytest.param("not-a-number", id="text"),
    ],
)
def test_should_refuse_the_report_when_a_duration_is_not_a_finite_decimal(value: str) -> None:
    # Given: a synthetic schema-shaped report with one invalid precision duration.
    document = json.loads(recorded_output("report-assembled.json").standard_output)["data"]
    document["cell_reports"][0]["precision"]["median"] = value

    # When: the report crosses the typed boundary.
    # Then: the exact bad field is named before a chart or formatter can fail.
    with pytest.raises(HarnessProtocolError, match=r"cell_reports\[0\].precision.median"):
        read_report(Fields(document, "report"))
