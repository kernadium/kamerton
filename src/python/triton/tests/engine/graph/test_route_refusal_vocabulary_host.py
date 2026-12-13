"""Host controls for the real graph admission error mapping, without numerical dispatch."""

from __future__ import annotations

import importlib

import pytest

from kamerton_triton.configuration import AdmittedConfiguration
from kamerton_triton.engine import (
    GraphBackwardError,
    GraphBackwardErrorCode,
    GraphForwardError,
    GraphForwardErrorCode,
)
from kamerton_triton.engine._execution_route import UnsupportedExecutionRouteError
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration


@pytest.mark.parametrize(
    ("module_name", "doorway", "operation"),
    (
        pytest.param("forward", "_admit_forward_configuration", "forward", id="forward"),
        pytest.param("training", "_admit_configuration", "backward", id="backward"),
    ),
)
class WhenGraphRouteRefusalsAreMapped:
    def should_keep_the_code_and_cause_with_exact_route_wording(
        self,
        monkeypatch: pytest.MonkeyPatch,
        module_name: str,
        doorway: str,
        operation: str,
    ) -> None:
        # Given: a real admitted configuration and an unavailable compute-storage route.
        module = importlib.import_module(f"kamerton_triton.engine.{module_name}")
        configuration = admitted_graph_configuration()

        def refuse_route(_configuration: AdmittedConfiguration) -> None:
            raise UnsupportedExecutionRouteError("host-injected unavailable route")

        monkeypatch.setattr(module, "require_execution_route", refuse_route)
        # When: the production configuration doorway maps that route refusal.
        with pytest.raises((GraphForwardError, GraphBackwardError)) as captured:
            getattr(module, doorway)(configuration)

        # Then: the actual code and cause survive with the route refusal wording.
        if operation == "forward":
            assert isinstance(captured.value, GraphForwardError)
            assert captured.value.code is GraphForwardErrorCode.UNSUPPORTED_EXECUTION_ROUTE
        else:
            assert isinstance(captured.value, GraphBackwardError)
            assert captured.value.code is GraphBackwardErrorCode.UNSUPPORTED_EXECUTION_ROUTE
        assert str(captured.value) == (
            f"engine.{operation} requires an implemented compute-storage route"
        )
        assert isinstance(captured.value.__cause__, UnsupportedExecutionRouteError)
