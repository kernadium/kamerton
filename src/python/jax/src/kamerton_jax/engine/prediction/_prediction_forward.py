"""Private forward-only output execution: no retained backward cache or residual pack."""

from collections.abc import Callable
from typing import cast

import jax

from kamerton_jax.configuration import ConfigurationRecord, ModelConfiguration
from kamerton_jax.data_type import ElementDataType, NormalizedLayoutTransform, TensorView
from kamerton_jax.kernels.compilation_port import compile_program
from kamerton_jax.kernels.storage_port import tensor_storage_operations

from .._composed_graph_execution import _require_finite
from .._differentiable_graph import ParameterArrays, complete_graph_forward
from .._graph_numeric_route import GraphNumericRoute
from ..forward import (
    _admit_configuration,
    _require_input,
    _require_registry,
    _require_unchanged_registry,
)
from ..parameters.parameter_registry import ParameterRegistry
from ..program_owner import owned_program

_STORAGE_OPERATIONS = tensor_storage_operations()

type PredictionFunction = Callable[[ParameterArrays, jax.Array], tuple[jax.Array, jax.Array]]


@owned_program
def _compiled_prediction(
    model: ModelConfiguration, compute_dtype: ElementDataType
) -> PredictionFunction:
    """Expose only output/status from the existing graph, not its backward residual arrays."""
    route = GraphNumericRoute(compute_dtype)

    def prediction(
        parameters: ParameterArrays, input_tensor: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        graph = complete_graph_forward(model, route, parameters, input_tensor)
        return graph.output, graph.finite

    return cast(PredictionFunction, compile_program(prediction))


def prediction_forward(
    configuration: ConfigurationRecord, parameters: ParameterRegistry, input_tensor: TensorView
) -> TensorView:
    """Authenticate and publish only the graph output when no activation cache was requested."""
    admitted_configuration = _admit_configuration(configuration)
    admitted = admitted_configuration.configuration
    views = _require_registry(admitted, parameters)
    generation = parameters.parameter_generation_id
    model = admitted.model_configuration
    _require_input(model, admitted_configuration.workload, input_tensor, views[0])
    route = GraphNumericRoute(admitted_configuration.compute_dtype)
    compute_input = route.initial_activation(input_tensor)
    arrays = tuple(_STORAGE_OPERATIONS.logical_array(view) for view in views)
    raw, finite = _compiled_prediction(model, route.compute_dtype)(
        arrays, _STORAGE_OPERATIONS.logical_array(compute_input)
    )
    _require_finite(finite, "prediction forward")
    output = _STORAGE_OPERATIONS.admit_array(raw, NormalizedLayoutTransform.identity(raw.ndim))
    _require_unchanged_registry(admitted, parameters, views, generation)
    _STORAGE_OPERATIONS.reauthenticate_view(input_tensor)
    return output
