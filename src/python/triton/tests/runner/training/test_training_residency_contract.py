"""Focused source-property controls; no device or performance qualification."""

import hashlib
import json
from dataclasses import asdict
from typing import Any, cast

import pytest
import rfc8785

from kamerton_triton.runner._registered_routes import REGISTERED_EXECUTION_ROUTES
from kamerton_triton.runner._selftest_roster import (
    SELFTEST_INVENTORY_PATH,
    declared_selftest_roster,
)
from kamerton_triton.runner.capabilities import _training_residency as residency_source
from kamerton_triton.runner.capabilities._training_residency import training_state_residency_rows
from tests.runner.test_unimplemented_operations_contract import _PROTOCOL_DECISION


class WhenTrainingResidencyIsProjected:
    def should_cover_exactly_the_complete_fixture_routes_in_execution_digest_order(self) -> None:
        # Given: the build-authenticated fixture expansion and engine-owned finite route source.
        root = _PROTOCOL_DECISION.parents[2]
        roster = json.loads(declared_selftest_roster((root / SELFTEST_INVENTORY_PATH).read_bytes()))
        declared = {
            rfc8785.dumps(row["comparison"]["admitted_route"])
            for row in roster
            if "admitted_route" in row["comparison"]
        }

        # When: the source property is projected without querying a runtime/device.
        rows = training_state_residency_rows()
        executions = [rfc8785.dumps(cast(Any, row["resolved_execution"])) for row in rows]

        # Then: no extra/omitted/duplicate route or invented status is advertised.
        assert len(rows) == len(declared) == len(REGISTERED_EXECUTION_ROUTES) == 12
        assert set(executions) == declared
        assert set(executions) == {
            rfc8785.dumps(asdict(route)) for route in REGISTERED_EXECUTION_ROUTES
        }
        assert all(set(row) == {"resolved_execution", "status"} for row in rows)
        assert all(row["status"] == "implemented" for row in rows)
        digests = [hashlib.sha256(execution).hexdigest() for execution in executions]
        assert digests == sorted(digests)

    def should_refuse_projection_when_a_complete_execution_route_is_duplicated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the unchanged complete route table projects one row per route successfully.
        expected = training_state_residency_rows()
        assert len(expected) == len(REGISTERED_EXECUTION_ROUTES)
        duplicated = (*REGISTERED_EXECUTION_ROUTES, REGISTERED_EXECUTION_ROUTES[0])

        # When: the engine-owned source contains one duplicated complete execution route.
        with monkeypatch.context() as patch:
            patch.setattr(residency_source, "REGISTERED_EXECUTION_ROUTES", duplicated)
            with pytest.raises(ValueError, match="unique complete execution routes"):
                training_state_residency_rows()

        # Then: the duplicate refuses and the original complete source remains recoverable.
        assert training_state_residency_rows() == expected
