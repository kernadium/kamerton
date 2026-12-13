"""Same-run diagnostic cotangents from framework-derived operator pullbacks."""

from collections.abc import Callable
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp

from kamerton_jax.configuration import ModelConfiguration, WorkloadConfiguration
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.kernels.compilation_port import compile_program

from .._composed_graph_execution import _BFLOAT16_COMPILER_OPTIONS
from .._differentiable_graph import (
    GraphForwardArrays,
    LossForwardArrays,
    ParameterArrays,
    complete_graph_forward_from_cache,
    graph_loss_from_forward,
)
from .._graph_numeric_route import GraphNumericRoute
from ..program_owner import owned_program
from ._diagnostic_capture_arrays import (
    DiagnosticCaptureArrays,
    DiagnosticReverseArrays,
    require_capture_signal_groups,
)
from ._differentiation_boundary import differentiation_result_finite


class CapturedAutodiffArrays(NamedTuple):
    """Actual primal graph and selected reverse values from its generated trace."""

    loss: jax.Array
    parameter_gradients: ParameterArrays
    input_gradient: jax.Array
    finite: jax.Array
    diagnostic_capture: DiagnosticCaptureArrays
    graph: GraphForwardArrays


type _CachedCaptureFunction = Callable[
    [ParameterArrays, GraphForwardArrays, jax.Array], CapturedAutodiffArrays
]


def _zero_perturbations(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    compute_dtype: ElementDataType,
    groups: tuple[str, ...],
) -> DiagnosticReverseArrays:
    """Negative zero preserves even a stored negative-zero activation's primal bits."""
    dtype = jnp.bfloat16 if compute_dtype is ElementDataType.BF16 else jnp.float32
    return DiagnosticReverseArrays(
        tuple(
            -jnp.zeros((workload.batch_size, model.intermediate_width), dtype=dtype)
            for _block in range(model.block_count)
        )
        if "gated_activation_gradients" in groups
        else None,
        tuple(
            -jnp.zeros((workload.batch_size, model.model_width), dtype=dtype)
            for _layer in range(model.block_count + 1)
        )
        if "layer_activation_gradients" in groups
        else None,
        -jnp.zeros((workload.batch_size, model.output_width), dtype=dtype)
        if "output_gradient" in groups
        else None,
    )


def _package_captured_result(
    parameter_gradients: ParameterArrays,
    input_gradient: jax.Array,
    reverse: DiagnosticReverseArrays,
    retained: LossForwardArrays,
) -> CapturedAutodiffArrays:
    finite = differentiation_result_finite(retained.finite, parameter_gradients, input_gradient)
    for signal in jax.tree_util.tree_leaves(reverse):
        finite = finite & jnp.all(jnp.isfinite(signal))
    return CapturedAutodiffArrays(
        retained.loss,
        parameter_gradients,
        input_gradient,
        finite,
        DiagnosticCaptureArrays(reverse, retained.per_sample_losses),
        retained.graph,
    )


@owned_program
def compiled_cached_captured_jax_gradient(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    compute_dtype: ElementDataType,
    groups: tuple[str, ...],
) -> _CachedCaptureFunction:
    """Differentiate from a retained forward cache with selected identity probes."""
    require_capture_signal_groups(groups)
    route = GraphNumericRoute(compute_dtype, framework_gradient_derivation=True)

    def objective(
        parameters: ParameterArrays,
        inputs: jax.Array,
        perturbations: DiagnosticReverseArrays,
        graph: GraphForwardArrays,
        target: jax.Array,
    ) -> tuple[jax.Array, LossForwardArrays]:
        restored_graph = complete_graph_forward_from_cache(
            model,
            route,
            (parameters, inputs),
            graph,
            diagnostic_perturbations=perturbations,
        )
        retained = graph_loss_from_forward(
            workload,
            route,
            restored_graph,
            target,
            retain_per_sample_losses="per_sample_losses" in groups,
        )
        return retained.loss, retained

    gradient = jax.grad(objective, argnums=(0, 1, 2), has_aux=True)

    def execute(
        parameters: ParameterArrays, graph: GraphForwardArrays, target: jax.Array
    ) -> CapturedAutodiffArrays:
        (parameter_gradients, input_gradient, reverse), retained = gradient(
            parameters,
            graph.input_tensor,
            _zero_perturbations(model, workload, compute_dtype, groups),
            graph,
            target,
        )
        return _package_captured_result(parameter_gradients, input_gradient, reverse, retained)

    options = _BFLOAT16_COMPILER_OPTIONS if compute_dtype is ElementDataType.BF16 else None
    return cast(_CachedCaptureFunction, compile_program(execute, compiler_options=options))
