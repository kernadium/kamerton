"""Python layout routes: a row's own single route and Julia-shaped listed routes."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from kamerton_quality.architecture_edges.architecture_edges import check_architecture_edges
from kamerton_quality.architecture_edges.architecture_edges_fixtures import write_known_good_fixture
from kamerton_quality.architecture_edges.architecture_edges_model import ArchitectureEdgeError
from kamerton_quality.package_layouts.python_routes import (
    ROUTE_IDENTITY_FIELDS,
    python_layout_routes,
)

_ROOT = Path(__file__).resolve().parents[4]
_LAYOUT = "spec/python-package-layout.json"
_GPU_ROUTE_ID = "python_jax.gpu_jax.project_owned_jax"
_SECOND_ROUTE_ID = "python_jax.cpu_fixture.project_owned_jax"
_DELETE = object()


def _two_route_row() -> dict[str, Any]:
    """A synthetic Julia-shaped row whose own fields name the first of its two listed routes."""
    return {
        "backend_id": "gpu_jax",
        "capability_predicate_registrations": [
            {"provider_route_id": _GPU_ROUTE_ID},
            {"provider_route_id": _SECOND_ROUTE_ID},
        ],
        "device_id": "hip_gpu0",
        "engine_id": "python_jax",
        "provider_id": "project_owned_jax",
        "routes": [
            {
                "backend_id": "gpu_jax",
                "device_id": "hip_gpu0",
                "provider_id": "project_owned_jax",
                "provider_route_id": _GPU_ROUTE_ID,
                "status": "implemented",
                "target_id": "gpu",
                "target_identity_scheme": "jax_compute_capability",
                "vector_instruction_mechanism": "vector_alu",
            },
            {
                "backend_id": "cpu_fixture",
                "configuration_ids": ["cpu_fixture_bf16"],
                "device_id": "cpu",
                "provider_id": "project_owned_jax",
                "provider_route_id": _SECOND_ROUTE_ID,
                "status": "not_started",
                "target_id": "cpu",
                "target_identity_scheme": "cpu_fixture_tuple",
            },
        ],
        "target_id": "gpu",
        "target_identity_scheme": "jax_compute_capability",
        "vector_instruction_mechanism": "vector_alu",
    }


def _one_route_row() -> dict[str, Any]:
    """The same row in the original single-route form: no routes list, one predicate route."""
    row = _two_route_row()
    del row["routes"]
    row["capability_predicate_registrations"] = [{"provider_route_id": _GPU_ROUTE_ID}]
    return row


def _edited(row: dict[str, Any], path: tuple[str | int, ...], value: object) -> dict[str, Any]:
    edited = copy.deepcopy(row)
    parent: Any = edited
    for key in path[:-1]:
        parent = parent[key]
    if value is _DELETE:
        del parent[path[-1]]
    else:
        parent[path[-1]] = value
    return edited


def test_should_name_each_row_route_first_when_installed_layout_rows_are_read() -> None:
    # Given: the installed Python package layout, read as stored.
    rows = json.loads((_ROOT / _LAYOUT).read_bytes())["engines"]
    # When: every engine row's recorded routes are read.
    routes = {row["engine_id"]: python_layout_routes(row) for row in rows}
    # Then: each row's own fields name its first route; a row without routes has only that one.
    for row in rows:
        first = routes[row["engine_id"]][0]
        assert all(getattr(first, field) == row[field] for field in ROUTE_IDENTITY_FIELDS)
        assert "routes" in row or len(routes[row["engine_id"]]) == 1


@pytest.mark.parametrize(
    ("row", "expected"),
    (
        pytest.param(_one_route_row(), [(_GPU_ROUTE_ID, None)], id="original-single-route"),
        pytest.param(
            _two_route_row(),
            [(_GPU_ROUTE_ID, "implemented"), (_SECOND_ROUTE_ID, "not_started")],
            id="julia-shaped-routes",
        ),
    ),
)
def test_should_return_every_recorded_route_in_order_when_row_form_is_known(
    row: dict[str, Any], expected: list[tuple[str, str | None]]
) -> None:
    # Given: one well-formed row in either recorded form.
    original = copy.deepcopy(row)
    # When: its routes are read.
    routes = python_layout_routes(row)
    # Then: the routes keep their recorded order and status, and the row is not changed.
    assert [(route.provider_route_id, route.status) for route in routes] == expected
    assert row == original


@pytest.mark.parametrize(
    ("base", "path", "value", "message"),
    (
        pytest.param("two", ("routes",), [], "routes must be a nonempty list", id="empty-routes"),
        pytest.param(
            "two",
            ("routes", 1, "target_identity_scheme"),
            _DELETE,
            "field target_identity_scheme must be a nonempty string",
            id="missing-listed-field",
        ),
        pytest.param(
            "two",
            ("routes", 1, "status"),
            "planned",
            "status planned is not one of ['implemented', 'not_started']",
            id="unknown-status",
        ),
        pytest.param(
            "two",
            ("routes", 1, "provider_route_id"),
            "python_jax.cpu_fixture.other_provider",
            f"provider_route_id must be {_SECOND_ROUTE_ID}",
            id="wrong-provider-route-id",
        ),
        pytest.param(
            "two",
            ("routes", 1),
            _two_route_row()["routes"][0],
            "routes repeat a provider_route_id",
            id="repeated-route",
        ),
        pytest.param(
            "two",
            ("routes", 0, "device_id"),
            "hip_gpu1",
            "own route fields must equal its first listed route",
            id="primary-route-differs",
        ),
        pytest.param(
            "two",
            ("routes", 0, "status"),
            "not_started",
            "first listed route must be implemented",
            id="primary-route-not-started",
        ),
        pytest.param(
            "two",
            ("routes", 1, "activation"),
            "private",
            "has unrecorded fields ['activation']",
            id="unrecorded-route-field",
        ),
        pytest.param(
            "two",
            ("routes", 1, "configuration_ids"),
            ["cpu_fixture_bf16", "cpu_fixture_bf16"],
            "configuration_ids must be unique nonempty strings",
            id="repeated-configuration",
        ),
        pytest.param(
            "two",
            ("capability_predicate_registrations", 1, "provider_route_id"),
            "python_jax.gpu_jax.other_provider",
            "capability predicate names an unrecorded route",
            id="listed-predicate-route-unrecorded",
        ),
        pytest.param(
            "one",
            ("backend_id",),
            _DELETE,
            "field backend_id must be a nonempty string",
            id="single-route-field-missing",
        ),
        pytest.param(
            "one",
            ("capability_predicate_registrations", 0, "provider_route_id"),
            _SECOND_ROUTE_ID,
            "capability predicate names an unrecorded route",
            id="single-predicate-route-unrecorded",
        ),
    ),
)
def test_should_refuse_the_row_when_one_route_rule_is_broken(
    base: str, path: tuple[str | int, ...], value: object, message: str
) -> None:
    # Given: a well-formed row of the selected form with exactly one recorded value changed.
    row = _edited(_two_route_row() if base == "two" else _one_route_row(), path, value)
    # When: its routes are read.
    with pytest.raises(ArchitectureEdgeError) as failure:
        python_layout_routes(row)
    # Then: the refusal names the broken rule rather than admitting a guessed route.
    assert message in str(failure.value)


def _fixture_with_listed_routes(root: Path, primary_status: str) -> None:
    path = root / _LAYOUT
    layout = json.loads(path.read_text(encoding="utf-8"))
    row = layout["engines"][0]
    primary = {field: row[field] for field in ROUTE_IDENTITY_FIELDS}
    second = {**primary, "backend_id": "cpu_fixture", "device_id": "cpu", "target_id": "cpu"}
    row["routes"] = [
        {
            **route,
            "provider_route_id": f"python_triton.{route['backend_id']}.{route['provider_id']}",
            "status": status,
        }
        for route, status in ((primary, primary_status), (second, "not_started"))
    ]
    path.write_text(json.dumps(layout), encoding="utf-8")


def test_should_pass_the_architecture_gate_when_python_row_lists_its_routes(
    tmp_path: Path,
) -> None:
    # Given: the known-good fixture whose Python row lists its own route first and a second route.
    root = write_known_good_fixture(_ROOT, tmp_path)
    _fixture_with_listed_routes(root, "implemented")
    # When: the architecture check reads the designated layouts.
    result = check_architecture_edges(root)
    # Then: the listed routes are admitted and the source audit is unchanged.
    assert result.status == "passed"
    assert result.findings == ()


def test_should_refuse_the_architecture_gate_when_python_primary_route_is_not_started(
    tmp_path: Path,
) -> None:
    # Given: the same fixture whose first listed route contradicts the row's admitted route.
    root = write_known_good_fixture(_ROOT, tmp_path)
    _fixture_with_listed_routes(root, "not_started")
    # When: the architecture check reads the designated layouts.
    with pytest.raises(ArchitectureEdgeError) as failure:
        check_architecture_edges(root)
    # Then: the whole layout is refused before any unit is audited.
    assert "python_triton first listed route must be implemented" in str(failure.value)
