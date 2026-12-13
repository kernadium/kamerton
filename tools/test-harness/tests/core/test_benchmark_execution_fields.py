"""Focused closed-identity controls for the mode-free execution carrier."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
from benchmark_support import _EXECUTION
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.models import _EXECUTION_FIELDS, validate_execution_identity


def test_should_declare_closed_fields_when_execution_identity_is_validated() -> None:
    # Given: the ordinary adjacent execution fixture with its eleven declared fields.
    expected = {
        "engine_id",
        "backend_id",
        "provider_id",
        "configuration_id",
        "target_id",
        "device_id",
        "master_dtype",
        "compute_dtype",
        "accumulation_dtype",
        "storage_dtype",
        "materialization_permission",
    }
    # When: the model and both existing schema projections validate the same execution.
    validate_execution_identity(_EXECUTION)
    for filename, definition in (
        ("cell-artifact-manifest.schema.json", "execution"),
        ("command-envelope.schema.json", "measurementExecution"),
    ):
        schema = json.loads(
            (Path(__file__).resolve().parents[4] / "benchmarks/schemas" / filename).read_text()
        )
        jsonschema.Draft202012Validator(
            {
                "$defs": schema["$defs"],
                "$ref": "#/$defs/" + definition,
            }
        ).validate(_EXECUTION)
    # Then: the closed execution identity matches the eleven declared fields exactly.
    assert _EXECUTION_FIELDS == expected == set(_EXECUTION)
    assert len(_EXECUTION) == len(expected)


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("unknown_mode_a", id="unknown-mode-a"),
        pytest.param("unknown_mode_b", id="unknown-mode-b"),
        pytest.param("unknown_mode_c", id="unknown-mode-c"),
    ],
)
def test_should_refuse_execution_mode_field_when_an_execution_identity_supplies_it(
    mode: str,
) -> None:
    # Given: a closed execution identity plus an undeclared execution_mode field.
    execution = _EXECUTION | {"execution_mode": mode}
    # When: ordinary shared model admission validates the actual field set.
    with pytest.raises(BenchmarkError) as caught:
        validate_execution_identity(execution)
    # Then: the undeclared field is rejected, never treated as a tuning or replay switch.
    assert "fields" in str(caught.value)
