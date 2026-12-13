"""Complete prepared JAX selftest implementation; public installation remains separately gated."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

from kamerton_canonical.diagnostics.elementary_envelope import ElementaryEnvelopeCatalog
from kamerton_canonical.diagnostics.tolerance_resolution import ElementaryRouteBinding
from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.selftest.closure import complete_selftest_rows
from kamerton_python_shared.selftest.route_bindings import project_selftest_route_bindings

from .selftest_admission import admit_selftest_request
from .selftest_common import execute_common_selftests
from .selftest_fixtures import load_build_selftest_fixtures
from .selftest_graph import execute_graph_selftest
from .selftest_optimizer import execute_prepared_optimizer_selftest

_NUMERICAL_ROW_COUNT = 2


def execute_prepared_selftest(
    request: ParsedRequest,
    source_root: Path,
    bindings: tuple[ElementaryRouteBinding, ...],
    catalog: ElementaryEnvelopeCatalog,
) -> tuple[dict[str, Any], ...]:
    """Run all four exact-byte and both numerical rows, without an operative wire response.

    Native allocation/execution failures propagate. Existing judges retain actual
    NoEvidence; it is neither a completed numerical pass nor omitted from the roster.
    Expected artifacts never enter JAX graph/optimizer producing operations.
    """
    admit_selftest_request(request)
    fixtures = load_build_selftest_fixtures(source_root, request.requested_execution)
    routes = project_selftest_route_bindings(fixtures, fixtures.execution.compute_dtype, bindings)
    numerical = [row for row in fixtures.roster if row["comparison"]["kind"] == "numerical"]
    if len(numerical) != _NUMERICAL_ROW_COUNT:
        raise ValueError("private selftest requires both graph and optimizer declarations")
    results = list(execute_common_selftests(fixtures))
    for row in numerical:
        if row["comparison"]["admitted_route"] != asdict(fixtures.execution):
            raise ValueError("private selftest declaration belongs to another execution route")
        if row["fixture_id"].startswith("graph_case1a_forward_backward__"):
            results.append(execute_graph_selftest(fixtures, row, routes.graph, catalog))
        elif row["fixture_id"].startswith("optimizer_apply_kat__"):
            results.append(
                execute_prepared_optimizer_selftest(fixtures, row, routes.optimizer, catalog)
            )
        else:
            raise ValueError("private numerical selftest is outside the closed fixture inventory")
    return complete_selftest_rows(fixtures.roster, tuple(results))
