"""Prepared selftest graph executor; public success remains uninstalled and guarded."""

from pathlib import Path
from typing import Any

from kamerton_canonical.diagnostics.elementary_envelope import ElementaryEnvelopeCatalog
from kamerton_canonical.diagnostics.tolerance_resolution import ElementaryRouteBinding
from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.selftest.graph_comparison import (
    GraphSelftestJudging,
    judge_selftest_graph_capture,
)

from .._ordinary_admission import ORDINARY_BUDGET, route_flushes_subnormals
from .selftest_admission import admit_selftest_request
from .selftest_fixtures import BuildSelftestFixtures, load_build_selftest_fixtures
from .selftest_graph_inputs import prepare_graph_selftest
from .selftest_native_graph import capture_graph_selftest


def execute_graph_selftest(
    fixtures: BuildSelftestFixtures,
    declaration: dict[str, Any],
    bindings: tuple[ElementaryRouteBinding, ...],
    catalog: ElementaryEnvelopeCatalog,
) -> dict[str, Any]:
    """Authenticate declared denominator before ordinary captures; NoEvidence stays explicit."""
    fixtures.require_declaration(declaration, fixtures.execution, "graph_case1a_forward_backward")
    capture = capture_graph_selftest(prepare_graph_selftest(fixtures))
    return judge_selftest_graph_capture(
        fixtures,
        fixtures.execution,
        declaration,
        capture,
        GraphSelftestJudging(
            ORDINARY_BUDGET,
            bindings,
            catalog,
            flushes_subnormals=route_flushes_subnormals(fixtures.execution),
        ),
    )


def execute_prepared_graph_selftest(
    request: ParsedRequest,
    source_root: Path,
    bindings: tuple[ElementaryRouteBinding, ...],
    catalog: ElementaryEnvelopeCatalog,
) -> dict[str, Any]:
    """Closed request → build-owned case1a → actual JAX stores → existing checking-only judge."""
    admit_selftest_request(request)
    fixtures = load_build_selftest_fixtures(source_root, request.requested_execution)
    declarations = tuple(
        row
        for row in fixtures.roster
        if row["fixture_id"].startswith("graph_case1a_forward_backward__")
    )
    if len(declarations) != 1:
        raise ValueError("graph selftest requires its exact one authenticated route row")
    return execute_graph_selftest(fixtures, declarations[0], bindings, catalog)
