"""Framework-derived per-operator gradients with project-enforced precision stores."""

from __future__ import annotations

from collections.abc import Callable
from typing import Final, Protocol, cast

import jax

from kamerton_jax.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.kernels import KernelError, KernelErrorCode
from kamerton_jax.kernels.compilation_port import compile_program

from .._backward_result import BackwardResult
from .._composed_graph_execution import (
    _BFLOAT16_COMPILER_OPTIONS,
    _cached_graph_arrays,
)
from .._differentiable_graph import (
    GraphForwardArrays,
    ParameterArrays,
    complete_graph_forward_from_cache,
    graph_loss_from_forward,
)
from .._graph_numeric_route import GraphNumericRoute
from ..forward import ForwardResult
from ..parameters.parameter_registry import ParameterRegistry
from ..program_owner import ProgramOwner, owned_program
from ._differentiation_boundary import (
    array_inputs,
    differentiation_result_finite,
    prepare_differentiation,
    publish_and_claim,
)

type _GradientResult = tuple[tuple[ParameterArrays, jax.Array], tuple[jax.Array, jax.Array]]
type CachedGradientStep = Callable[
    [ParameterArrays, GraphForwardArrays, jax.Array], _GradientResult
]


class _CachedGradientFunction(Protocol):
    def __call__(
        self,
        parameters: ParameterArrays,
        graph: GraphForwardArrays,
        target: jax.Array,
    ) -> _GradientResult: ...

    def lower(
        self,
        parameters: ParameterArrays,
        graph: GraphForwardArrays,
        target: jax.Array,
    ) -> jax.stages.Lowered: ...


JAX_GRAD_ROUTE_DISCLOSURE: Final = (
    "jax_grad_with_custom_vjp_precision_boundaries_and_restored_cache_backward"
)


def require_jax_grad_configuration(configuration: ConfigurationRecord) -> None:
    """Refuse execution configurations outside the owned jax_grad route."""
    if configuration.execution_configuration.configuration_id != "jax_grad":
        raise ValueError("JAX configuration_id must select jax_grad")


def build_cached_jax_gradient_step(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    compute_dtype: ElementDataType = ElementDataType.FP32,
) -> CachedGradientStep:
    """Build the single restored-cache jax.grad step shared by XLA and StableHLO export."""

    route = GraphNumericRoute(compute_dtype, framework_gradient_derivation=True)

    def cached_graph_loss_with_auxiliary(
        parameters: ParameterArrays,
        input_tensor: jax.Array,
        graph: GraphForwardArrays,
        target: jax.Array,
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        restored_graph = complete_graph_forward_from_cache(
            model, route, (parameters, input_tensor), graph
        )
        result = graph_loss_from_forward(workload, route, restored_graph, target)
        return result.loss, (result.loss, result.finite)

    gradient = jax.grad(
        cached_graph_loss_with_auxiliary,
        argnums=(0, 1),
        has_aux=True,
    )

    def execute(
        parameters: ParameterArrays,
        graph: GraphForwardArrays,
        target: jax.Array,
    ) -> _GradientResult:
        (parameter_gradients, input_gradient), auxiliary = gradient(
            parameters,
            graph.input_tensor,
            graph,
            target,
        )
        loss, forward_finite = auxiliary
        finite = differentiation_result_finite(
            forward_finite,
            parameter_gradients,
            input_gradient,
        )
        return (parameter_gradients, input_gradient), (loss, finite)

    return execute


@owned_program
def _compiled_cached_jax_gradient(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    compute_dtype: ElementDataType = ElementDataType.FP32,
) -> _CachedGradientFunction:
    """Derive exact gradients from a retained forward cache without re-running forward."""

    execute = build_cached_jax_gradient_step(model, workload, compute_dtype)
    options = _BFLOAT16_COMPILER_OPTIONS if compute_dtype is ElementDataType.BF16 else None
    return cast(_CachedGradientFunction, compile_program(execute, compiler_options=options))


def backward_with_jax_grad(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
    forward_result: ForwardResult,
    target: TensorView,
    *,
    programs: ProgramOwner | None = None,
) -> BackwardResult:
    """Run the single JAX autodiff route over the retained forward activation cache."""

    request = prepare_differentiation(configuration, parameters, forward_result, target)
    parameter_arrays, _input_array, target_array = array_inputs(request)
    graph = _cached_graph_arrays(request.activation_cache)
    try:
        (parameter_gradients, input_gradient), auxiliary = _compiled_cached_jax_gradient.for_owner(
            programs
        )(
            request.model,
            request.workload,
            request.activation_cache.input_tensor.descriptor.element_dtype,
        )(
            parameter_arrays,
            graph,
            target_array,
        )
        loss, finite = auxiliary
    except KernelError:
        raise
    except Exception as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"framework per-operator gradient derivation failed: {error}",
        ) from error
    return publish_and_claim(
        request,
        loss,
        parameter_gradients,
        input_gradient,
        finite,
    )
