"""Prepared common-row execution; no public selftest success or full roster claim."""

from pathlib import Path
from typing import Any

from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.selftest.known_answers import execute_common_known_answers

from .._ordinary_admission import ORDINARY_BUDGET
from .selftest_admission import admit_selftest_request
from .selftest_fixtures import BuildSelftestFixtures, load_build_selftest_fixtures


def execute_common_selftests(fixtures: BuildSelftestFixtures) -> tuple[dict[str, Any], ...]:
    """Use sole shared product mechanisms with the existing native resource limit."""
    return execute_common_known_answers(fixtures, ORDINARY_BUDGET)


def execute_prepared_common_selftests(
    request: ParsedRequest, source_root: Path
) -> tuple[dict[str, Any], ...]:
    """Join closed request admission to the four authenticated common mechanisms.

    This private preparation entry emits only common-row observations. It is not
    a full selftest verdict, public selftest response, installed roster or graph pass.
    The caller cannot select an input/answer artifact through the request.
    """
    admit_selftest_request(request)
    fixtures = load_build_selftest_fixtures(source_root, request.requested_execution)
    return execute_common_selftests(fixtures)
