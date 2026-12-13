"""Private forward-only loss evaluation over the existing owned graph numeric mechanism."""

from typing import Protocol, cast

import jax

from kamerton_jax.configuration import ConfigurationRecord, WorkloadConfiguration
from kamerton_jax.data_type import ElementDataType, NormalizedLayoutTransform, TensorView
from kamerton_jax.kernels import KernelError, KernelErrorCode
from kamerton_jax.kernels.compilation_port import compile_program
from kamerton_jax.kernels.mean_squared_error import _mean_squared_error
from kamerton_jax.kernels.softmax_cross_entropy import _stable_softmax_cross_entropy
from kamerton_jax.kernels.storage_port import tensor_storage_operations

from .._configuration import require_graph_workload
from .._graph_numeric_route import GraphNumericRoute
from ..program_owner import owned_program

_STORAGE_OPERATIONS = tensor_storage_operations()


class _LossFunction(Protocol):
    def __call__(self, output: jax.Array, target: jax.Array) -> tuple[jax.Array, jax.Array]: ...


@owned_program
def _compiled_loss(workload: WorkloadConfiguration, dtype: ElementDataType) -> _LossFunction:
    route = GraphNumericRoute(dtype)

    def execute(output: jax.Array, target: jax.Array) -> tuple[jax.Array, jax.Array]:
        prediction = route.elementary_activation_operand(output)
        if workload.loss_identity == "mean_squared_error":
            return _mean_squared_error(prediction, route.elementary_parameter_operand(target))
        loss, _probability, finite = _stable_softmax_cross_entropy(prediction, target)
        return loss, finite

    return cast(_LossFunction, compile_program(execute))


def prediction_loss(
    configuration: ConfigurationRecord, output: TensorView, target: TensorView
) -> TensorView:
    """Evaluate loss without running a reverse or adding an unsupported conversion facade route."""
    workload = require_graph_workload(configuration, loss_required=True)
    _STORAGE_OPERATIONS.reauthenticate_view(output)
    _STORAGE_OPERATIONS.reauthenticate_view(target)
    if not _STORAGE_OPERATIONS.same_device(output, target):
        raise ValueError("forward loss target and output must inhabit the same device")
    loss, finite = _compiled_loss(
        workload, ElementDataType(configuration.execution_configuration.compute_dtype)
    )(_STORAGE_OPERATIONS.logical_array(output), _STORAGE_OPERATIONS.logical_array(target))
    loss.block_until_ready()
    if not bool(jax.device_get(finite)):
        raise KernelError(
            KernelErrorCode.NONFINITE, "forward loss contains a nonfinite intermediate"
        )
    return _STORAGE_OPERATIONS.admit_array(loss, NormalizedLayoutTransform.identity(0))
