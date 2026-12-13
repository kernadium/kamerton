"""The harness route selector reads a Python row's listed routes like any other family row."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement.measurement_routes import _route_identity
from kamerton_benchmark.models import BenchmarkCell

_ROOT = Path(__file__).resolve().parents[4]
_IDENTITY_FIELDS = ("backend_id", "provider_id", "device_id", "target_id")


def _installed_triton_row() -> JsonObject:
    """The installed single-route row; this fixture neither executes nor qualifies Triton."""
    layout = load_json(_ROOT / "spec/python-package-layout.json", "installed Python layout")
    rows = [require_object(value, "engine") for value in require_array(layout["engines"], "rows")]
    return next(row for row in rows if row["engine_id"] == "python_triton")


def _with_listed_routes(row: JsonObject) -> JsonObject:
    """The same row in Julia's shape: its own route first, then a second, unstarted device."""
    own: JsonObject = {field: row[field] for field in (*_IDENTITY_FIELDS, "target_identity_scheme")}
    second: JsonObject = {**own, "device_id": "hip_gpu1"}
    return {
        **row,
        "routes": [
            {
                **route,
                "provider_route_id": f"python_triton.{route['backend_id']}.{route['provider_id']}",
                "status": status,
            }
            for route, status in ((own, "implemented"), (second, "not_started"))
        ],
    }


def _cell(row: JsonObject, device_id: str) -> BenchmarkCell:
    execution: JsonObject = {
        "engine_id": "python_triton",
        **{field: row[field] for field in _IDENTITY_FIELDS},
        "device_id": device_id,
        "configuration_id": "layout-control",
    }
    return BenchmarkCell(
        cell_id="python-route-control",
        engine_id="python_triton",
        backend_id=str(row["backend_id"]),
        profile_id="diagnostic",
        phase_id="ordinary",
        operation="train",
        requested_execution=execution,
        estimated_memory_bytes=1,
        timeout_seconds=1,
        iteration_batch_size=1,
    )


@pytest.mark.parametrize(
    "listed",
    [pytest.param(False, id="original-row-route"), pytest.param(True, id="listed-own-route")],
)
def test_should_select_the_same_route_identity_when_python_row_form_changes(
    listed: bool,
) -> None:
    # Given: the installed Triton row, either as stored or with its own route listed first.
    installed = _installed_triton_row()
    row = _with_listed_routes(installed) if listed else installed
    # When: the measurement admission selector resolves the row's own device request.
    route = _route_identity(row, _cell(installed, str(installed["device_id"])))
    # Then: both forms select the same physical route identity.
    assert all(route[field] == installed[field] for field in _IDENTITY_FIELDS)
    assert route.get("status") == ("implemented" if listed else None)


def test_should_refuse_the_listed_route_when_its_status_is_not_started() -> None:
    # Given: the listed form, whose second route is recorded but not started.
    installed = _installed_triton_row()
    row = _with_listed_routes(installed)
    # When: a measurement cell requests exactly that second route.
    with pytest.raises(BenchmarkError) as failure:
        _route_identity(row, _cell(installed, "hip_gpu1"))
    # Then: admission refuses it instead of measuring an unstarted route.
    assert failure.value.code == "BENCH_ROUTE_IDENTITY"
