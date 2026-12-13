"""One CPU-standing graph with two forward results for the private capture connection tests."""

from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
from engine.graph_test_support import (
    LossIdentity,
    graph_configuration,
    graph_input,
    graph_target,
    initialize_graph_for_test,
)

from kamerton_jax import engine
from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine import ForwardResult, ParameterRegistry
from runner.graph.test_current_ordinary_graph import _standing


def private_capture_fixture(
    monkeypatch: pytest.MonkeyPatch,
    loss: LossIdentity = "mean_squared_error",
    compute: Literal["fp32", "bf16"] = "fp32",
    *,
    configuration_id: Literal["jax_grad"] = "jax_grad",
    output_bias: bool = False,
) -> tuple[ConfigurationRecord, ParameterRegistry, ForwardResult, ForwardResult, TensorView]:
    _standing(monkeypatch)
    configuration = graph_configuration(
        loss_identity=loss, compute_dtype=compute, output_bias=output_bias
    )
    configuration = replace(
        configuration,
        execution_configuration=replace(
            configuration.execution_configuration, configuration_id=configuration_id
        ),
    )
    anchor = jax_backend.admit_host_array(np.empty((1,), dtype=np.float32))
    parameters = initialize_graph_for_test(configuration, anchor)
    inputs = graph_input(anchor)
    return (
        configuration,
        parameters,
        engine.forward(configuration, parameters, inputs, batch_identity="private_capture"),
        engine.forward(configuration, parameters, inputs, batch_identity="private_capture"),
        graph_target(loss, anchor),
    )
