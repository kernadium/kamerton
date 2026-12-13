"""Library use selects the route its configuration names and never falls back to the GPU default."""

from dataclasses import asdict, replace
from typing import Any, cast

import pytest
from kamerton_canonical.configuration import ExecutionConfiguration

from engine.graph_test_support import graph_configuration
from kamerton_jax._internal import execution_device
from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.engine import GraphForwardError, GraphForwardErrorCode, ResidentPredictionOwner
from kamerton_jax.engine._configuration import (
    ConfigurationAuthenticationError,
    reauthenticate_configuration,
)

_CPU_ROUTE = {"backend_id": "cpu_jax", "target_id": "cpu", "device_id": "cpu"}


def _configuration(**route: str) -> ConfigurationRecord:
    """The focused graph configuration with these execution route fields."""
    configuration = graph_configuration()
    execution = asdict(configuration.execution_configuration) | route
    return replace(configuration, execution_configuration=ExecutionConfiguration(**execution))


@pytest.mark.parametrize(
    ("route", "device"),
    (
        pytest.param({}, execution_device.ROCM_DEVICE, id="gpu-route"),
        pytest.param(_CPU_ROUTE, execution_device.CPU_DEVICE, id="cpu-route"),
    ),
)
def test_should_select_the_named_device_when_a_configuration_enters_the_engine(
    route: dict[str, str], device: execution_device.ExecutionDevice
) -> None:
    # Given: a process with no route selected and a configuration naming one route.
    configuration = _configuration(**route)
    # When: an engine operation reauthenticates the configuration.
    reauthenticate_configuration(configuration)
    # Then: the configuration's own route device class is selected, not the GPU default.
    assert execution_device._SELECTION.current is device


def test_should_refuse_a_configuration_when_it_names_no_jax_route() -> None:
    # Given: a configuration whose execution names no route of this engine.
    configuration = _configuration(backend_id="none")
    # When: an engine operation reauthenticates the configuration.
    with pytest.raises(ConfigurationAuthenticationError, match="names no route"):
        reauthenticate_configuration(configuration)
    # Then: nothing was selected, so nothing can run on the GPU default either.
    assert execution_device._SELECTION.current is None


def test_should_refuse_resident_prediction_when_its_cpu_route_meets_a_gpu_process() -> None:
    # Given: a process that already selected the GPU route, and a CPU-route configuration.
    execution_device.select_execution_device(execution_device.ROCM_DEVICE)
    configuration = _configuration(**_CPU_ROUTE)
    # When: library use prepares resident prediction for the CPU-route configuration.
    with pytest.raises(GraphForwardError) as refusal:
        ResidentPredictionOwner(configuration, cast(Any, None))
    # Then: it is refused as a configuration error before any device work; GPU stays selected.
    assert refusal.value.code is GraphForwardErrorCode.INVALID_CONFIGURATION
    assert "already selected another route" in str(refusal.value.__cause__)
    assert execution_device._SELECTION.current is execution_device.ROCM_DEVICE
