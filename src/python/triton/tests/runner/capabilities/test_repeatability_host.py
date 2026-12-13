"""Actual capability projection with synthetic HOST observations, not device evidence."""

from typing import Any, cast

import pytest

from kamerton_triton.runner.capabilities import _capability_projection
from tests.runner.capabilities.test_capabilities_contract import _projection


class WhenDiscoveryDeclaresRepeatabilityWithoutAssessingIt:
    def should_publish_exact_residency_routes_without_changing_predicate_answers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the existing synthetic observation fixture; no retained asset regeneration.
        monkeypatch.setattr(
            _capability_projection, "build_selftest_roster_sha256", lambda: "c1" * 32
        )
        # When: the actual python_triton publisher projects all source-admitted routes.
        document, _evidence = _projection()
        result = cast(dict[str, Any], document)
        # Then: default target properties share the complete digest-ordered denominator.
        assert len(result["repeatability"]) == 12
        assert result["repeatability"] == [
            {
                "resolved_execution": row["resolved_execution"],
                "declaration": "repeatable",
                "status": "not_assessed",
            }
            for row in result["training_state_residency"]
        ]
        assert not any("repeatability" in row["predicate_id"] for row in result["predicate_rows"])
