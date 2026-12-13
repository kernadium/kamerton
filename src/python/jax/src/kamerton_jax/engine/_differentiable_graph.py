"""One exact pure-JAX GRAPH-001 definition for forward, direct jax.grad, and cached jax.grad."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax

from kamerton_jax.configuration import ModelConfiguration
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.kernels._finiteness import _all_finite
from kamerton_jax.kernels.matrix import (
    _matrix_product_with_transposed_right,
    _padded_bfloat16_matrix_product,
)
from kamerton_jax.kernels.residual import _residual_add
from kamerton_jax.kernels.rms_norm import _rms_norm
from kamerton_jax.kernels.swiglu import _swiglu_product

from ._configuration import GraphSpecification
from ._graph_loss import (
    BlockForwardArrays,
    GraphForwardArrays,
    LossForwardArrays,
    ParameterArrays,
    PrimalInputs,
    _BlockRestoration,
    graph_loss_from_forward,
)
from ._graph_numeric_route import GraphNumericRoute
from ._graph_parameters import (
    BlockParameterArrays,
    OutputHeadParameterArrays,
    named_graph_parameters,
)
from ._operator_autodiff import framework_operator, projection_operator
from .differentiation._diagnostic_capture_arrays import DiagnosticReverseArrays


def _restored_finite(
    route: GraphNumericRoute,
    inputs: tuple[jax.Array, ...],
    parameters: tuple[jax.Array, ...],
    outputs: tuple[jax.Array, ...],
) -> jax.Array:
    finite = jax.numpy.asarray(True)
    for value in (*inputs, *outputs):
        finite = finite & _all_finite(value)
    for parameter in parameters:
        finite = finite & route.parameter_finite(parameter)
    return finite


def _restored_store(
    route: GraphNumericRoute,
    inputs: tuple[jax.Array, ...],
    parameters: tuple[jax.Array, ...],
    restored_stored: jax.Array | None,
) -> tuple[jax.Array, jax.Array] | None:
    if restored_stored is None:
        return None
    return (
        route.matrix_activation_operand(restored_stored),
        _restored_finite(route, inputs, parameters, (restored_stored,)),
    )


def _projection(
    route: GraphNumericRoute,
    input_tensor: jax.Array,
    physical_weight: jax.Array,
    *,
    restored_stored: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    if route.framework_gradient_derivation:
        return projection_operator(
            route,
            _projection,
            (input_tensor, physical_weight),
            restored_output=_restored_store(
                route, (input_tensor,), (physical_weight,), restored_stored
            ),
        )
    compute_input = route.matrix_activation_operand(input_tensor)
    compute_weight = route.matrix_parameter_operand(physical_weight)
    if route.compute_dtype is ElementDataType.BF16:
        wide_result, result_finite = _padded_bfloat16_matrix_product(
            compute_input, compute_weight, 1, 1
        )
        stored = route.store_activation_array(wide_result)
    else:
        result, result_finite = _matrix_product_with_transposed_right(compute_input, compute_weight)
        stored = route.store_activation_array(result)
    finite = (
        _all_finite(compute_input)
        & route.parameter_finite(compute_weight)
        & result_finite
        & _all_finite(stored)
    )
    return stored, finite


def _normalization(
    route: GraphNumericRoute,
    residual_stream: jax.Array,
    scale: jax.Array,
    epsilon: float,
    *,
    restored: tuple[jax.Array, jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    if route.framework_gradient_derivation:
        restored_output = (
            None
            if restored is None
            else (
                route.matrix_activation_operand(restored[0]),
                restored[1],
                restored[2],
                _restored_finite(route, (residual_stream,), (scale,), restored),
            )
        )
        return framework_operator(
            route,
            partial(_normalization, epsilon=epsilon),
            (residual_stream, scale),
            parameter_indices=(1,),
            restored_output=restored_output,
        )
    normalized, mean_square, inverse_root_mean_square, finite = _rms_norm(
        route.elementary_activation_operand(residual_stream),
        route.elementary_parameter_operand(scale),
        jax.numpy.asarray(epsilon, dtype=jax.numpy.float32),
        parameters_prevalidated=route.prepared_parameters,
    )
    stored = route.store_activation_array(normalized)
    return (
        stored,
        mean_square,
        inverse_root_mean_square,
        finite & _all_finite(stored),
    )


def _binary_graph_operation(
    route: GraphNumericRoute,
    forward: Callable[[GraphNumericRoute, jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
    operator: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
    operands: tuple[jax.Array, jax.Array],
    *,
    restored_stored: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    if route.framework_gradient_derivation:
        return framework_operator(
            route,
            forward,
            operands,
            restored_output=_restored_store(route, operands, (), restored_stored),
        )
    evaluated, finite = operator(
        route.elementary_activation_operand(operands[0]),
        route.elementary_activation_operand(operands[1]),
    )
    stored = route.store_activation_array(evaluated)
    return stored, finite & _all_finite(stored)


def _gated_activation(
    route: GraphNumericRoute,
    up_projection: jax.Array,
    gate_projection: jax.Array,
    *,
    restored_stored: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    return _binary_graph_operation(
        route,
        _gated_activation,
        _swiglu_product,
        (up_projection, gate_projection),
        restored_stored=restored_stored,
    )


def _residual(
    route: GraphNumericRoute,
    residual_stream: jax.Array,
    block_delta: jax.Array,
    *,
    restored_stored: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    return _binary_graph_operation(
        route,
        _residual,
        _residual_add,
        (residual_stream, block_delta),
        restored_stored=restored_stored,
    )


def _block_expansion(
    route: GraphNumericRoute,
    parameters: BlockParameterArrays,
    residual_stream: jax.Array,
    epsilon: float,
    *,
    restored_block: BlockForwardArrays | None = None,
) -> tuple[jax.Array, BlockForwardArrays, jax.Array]:
    norm_restored = (
        None
        if restored_block is None
        else (
            restored_block.normalized,
            restored_block.mean_square,
            restored_block.inverse_root_mean_square,
        )
    )
    normalized, mean_square, inverse, norm_finite = _normalization(
        route, residual_stream, parameters.normalization_scale, epsilon, restored=norm_restored
    )
    up_projection, up_finite = _projection(
        route,
        normalized,
        parameters.up_weight,
        restored_stored=None if restored_block is None else restored_block.up_projection,
    )
    gate_projection, gate_finite = _projection(
        route,
        normalized,
        parameters.gate_weight,
        restored_stored=None if restored_block is None else restored_block.gate_projection,
    )
    gated_activation, gated_finite = _gated_activation(
        route,
        up_projection,
        gate_projection,
        restored_stored=None if restored_block is None else restored_block.gated_activation,
    )
    cache = BlockForwardArrays(
        residual_stream,
        mean_square,
        inverse,
        normalized,
        up_projection,
        gate_projection,
        gated_activation,
    )
    return gated_activation, cache, norm_finite & up_finite & gate_finite & gated_finite


def _block_residual(
    route: GraphNumericRoute,
    down_weight: jax.Array,
    residual_stream: jax.Array,
    gated_activation: jax.Array,
    *,
    restored_next_residual: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    # When restoring a cached forward pass, down_projection's forward result feeds
    # only the residual addition whose pullback is independent of its primal inputs.
    block_delta, down_finite = _projection(
        route, gated_activation, down_weight, restored_stored=restored_next_residual
    )
    next_residual, residual_finite = _residual(
        route, residual_stream, block_delta, restored_stored=restored_next_residual
    )
    return next_residual, down_finite & residual_finite


def _forward_block(
    route: GraphNumericRoute,
    block_inputs: tuple[BlockParameterArrays, jax.Array, float],
    *,
    gated_perturbation: jax.Array | None = None,
    restored: _BlockRestoration | None = None,
) -> tuple[jax.Array, BlockForwardArrays, jax.Array]:
    parameters, residual_stream, epsilon = block_inputs
    gated_activation, cache, expansion_finite = _block_expansion(
        route,
        parameters,
        residual_stream,
        epsilon,
        restored_block=None if restored is None else restored.block,
    )
    if gated_perturbation is not None:
        gated_activation = gated_activation + gated_perturbation
        cache = cache._replace(gated_activation=gated_activation)
    next_residual, residual_finite = _block_residual(
        route,
        parameters.down_weight,
        residual_stream,
        gated_activation,
        restored_next_residual=None if restored is None else restored.next_residual,
    )
    return next_residual, cache, expansion_finite & residual_finite


def _output_prediction(
    model: ModelConfiguration,
    route: GraphNumericRoute,
    parameters: OutputHeadParameterArrays,
    final_normalized: jax.Array,
    *,
    restored_stored: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    if not model.output_bias:
        return _projection(
            route, final_normalized, parameters.weight, restored_stored=restored_stored
        )
    if parameters.bias is None:
        raise ValueError("biased graph head lacks its exact bias parameter")
    if route.framework_gradient_derivation:

        def affine(
            evaluated_route: GraphNumericRoute,
            inputs: jax.Array,
            weight: jax.Array,
            bias: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return _output_prediction(
                model, evaluated_route, OutputHeadParameterArrays(weight, bias), inputs
            )

        return projection_operator(
            route,
            affine,
            (final_normalized, parameters.weight, parameters.bias),
            has_bias=True,
            restored_output=_restored_store(
                route, (final_normalized,), (parameters.weight, parameters.bias), restored_stored
            ),
        )
    compute_input = route.matrix_activation_operand(final_normalized)
    compute_weight = route.matrix_parameter_operand(parameters.weight)
    # NUMERICS-001 affine head: BF16 operands, FP32 dot + bias, one output store.
    # There is deliberately no matrix-result round before adding the bias.
    if route.compute_dtype is ElementDataType.BF16:
        matrix, matrix_finite = _padded_bfloat16_matrix_product(compute_input, compute_weight, 1, 1)
    else:
        matrix, matrix_finite = _matrix_product_with_transposed_right(compute_input, compute_weight)
    bias = route.elementary_parameter_operand(parameters.bias)
    output = route.store_activation_array(matrix + bias)
    return output, (
        _all_finite(compute_input)
        & route.parameter_finite(compute_weight)
        & matrix_finite
        & route.parameter_finite(bias)
        & _all_finite(output)
    )


def _evaluate_residual_blocks(
    model: ModelConfiguration,
    route: GraphNumericRoute,
    inputs: tuple[tuple[BlockParameterArrays, ...], jax.Array],
    *,
    probes: DiagnosticReverseArrays | None,
    restored: GraphForwardArrays | None,
) -> tuple[jax.Array, tuple[BlockForwardArrays, ...], jax.Array]:
    block_parameters, residual_stream = inputs
    blocks: list[BlockForwardArrays] = []
    finite = jax.numpy.asarray(True)
    for block_number in range(model.block_count):
        block_restoration = (
            None
            if restored is None
            else _BlockRestoration(
                restored.blocks[block_number],
                restored.blocks[block_number + 1].residual_stream
                if block_number + 1 < model.block_count
                else restored.final_residual_stream,
            )
        )
        gated_probe = (
            probes.gated_activation_gradients[block_number]
            if probes is not None and probes.gated_activation_gradients is not None
            else None
        )
        residual_stream, cache, block_finite = _forward_block(
            route,
            (block_parameters[block_number], residual_stream, model.rms_epsilon),
            gated_perturbation=gated_probe,
            restored=block_restoration,
        )
        if probes is not None and probes.layer_activation_gradients is not None:
            residual_stream = residual_stream + probes.layer_activation_gradients[block_number]
        blocks.append(cache)
        finite = finite & block_finite
    return residual_stream, tuple(blocks), finite


def _evaluate_graph(
    model: ModelConfiguration,
    route: GraphNumericRoute,
    primal_inputs: PrimalInputs,
    *,
    diagnostic_perturbations: DiagnosticReverseArrays | None = None,
    restored: GraphForwardArrays | None = None,
) -> GraphForwardArrays:
    parameters, input_tensor = primal_inputs
    if restored is not None and not route.framework_gradient_derivation:
        raise ValueError("restored forward caches require framework gradient derivation")
    if restored is not None and len(restored.blocks) != model.block_count:
        raise ValueError("restored graph block count differs from model configuration")
    named_parameters = named_graph_parameters(model, parameters)
    first_residual = (
        None
        if restored is None
        else (
            restored.blocks[0].residual_stream
            if restored.blocks
            else restored.final_residual_stream
        )
    )
    residual_stream, finite = _projection(
        route, input_tensor, named_parameters.input_weight, restored_stored=first_residual
    )
    probes = diagnostic_perturbations
    residual_stream, blocks, blocks_finite = _evaluate_residual_blocks(
        model,
        route,
        (named_parameters.blocks, residual_stream),
        probes=probes,
        restored=restored,
    )
    finite = finite & blocks_finite
    final_restored = (
        None
        if restored is None
        else (
            restored.final_normalized,
            restored.final_mean_square,
            restored.final_inverse_root_mean_square,
        )
    )
    final_normalized, final_mean, final_inverse, final_norm_finite = _normalization(
        route,
        residual_stream,
        named_parameters.final_scale,
        model.rms_epsilon,
        restored=final_restored,
    )
    if probes is not None and probes.layer_activation_gradients is not None:
        final_normalized = final_normalized + probes.layer_activation_gradients[-1]
    output, output_finite = _output_prediction(
        model,
        route,
        named_parameters.output_head,
        final_normalized,
        restored_stored=None if restored is None else restored.output,
    )
    if probes is not None and probes.output_gradient is not None:
        output = output + probes.output_gradient
    finite = finite & final_norm_finite & output_finite
    if restored is not None:
        finite = finite & restored.finite
    return GraphForwardArrays(
        input_tensor,
        output,
        blocks,
        residual_stream,
        final_mean,
        final_inverse,
        final_normalized,
        finite,
    )


def complete_graph_forward(
    model: ModelConfiguration,
    route: GraphNumericRoute,
    parameters: ParameterArrays,
    input_tensor: jax.Array,
    *,
    diagnostic_perturbations: DiagnosticReverseArrays | None = None,
) -> GraphForwardArrays:
    """Evaluate the exact graph once without delegating its model definition."""
    return _evaluate_graph(
        model, route, (parameters, input_tensor), diagnostic_perturbations=diagnostic_perturbations
    )


def complete_graph_forward_from_cache(
    model: ModelConfiguration,
    route: GraphNumericRoute,
    primal_inputs: PrimalInputs,
    restored: GraphForwardArrays,
    *,
    diagnostic_perturbations: DiagnosticReverseArrays | None = None,
) -> GraphForwardArrays:
    """Bind a retained forward cache onto the jax.grad tape without re-running forward."""
    return _evaluate_graph(
        model,
        route,
        primal_inputs,
        diagnostic_perturbations=diagnostic_perturbations,
        restored=restored,
    )


def complete_graph_loss(
    specification: GraphSpecification,
    route: GraphNumericRoute,
    parameters: ParameterArrays,
    input_tensor: jax.Array,
    target: jax.Array,
) -> LossForwardArrays:
    """Evaluate the selected exact loss over one complete graph."""
    graph = complete_graph_forward(specification.model, route, parameters, input_tensor)
    return graph_loss_from_forward(specification.workload, route, graph, target)


__all__ = [
    "BlockForwardArrays",
    "GraphForwardArrays",
    "LossForwardArrays",
    "ParameterArrays",
    "PrimalInputs",
    "complete_graph_forward",
    "complete_graph_forward_from_cache",
    "complete_graph_loss",
    "graph_loss_from_forward",
]
