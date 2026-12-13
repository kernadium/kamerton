"""Pure-array GRAPH-001 containers and exact loss evaluation over retained forward graphs."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax

from kamerton_jax.configuration import WorkloadConfiguration
from kamerton_jax.kernels._finiteness import _all_finite
from kamerton_jax.kernels.mean_squared_error import (
    _mean_squared_error,
    _mean_squared_error_terms,
)
from kamerton_jax.kernels.softmax_cross_entropy import (
    _stable_softmax_cross_entropy,
    _stable_softmax_cross_entropy_with_rows,
)

from ._graph_numeric_route import GraphNumericRoute
from ._operator_autodiff import framework_operator

type ParameterArrays = tuple[jax.Array, ...]
type PrimalInputs = tuple[ParameterArrays, jax.Array]


class BlockForwardArrays(NamedTuple):
    """Retained pure-array values for one residual block."""

    residual_stream: jax.Array
    mean_square: jax.Array
    inverse_root_mean_square: jax.Array
    normalized: jax.Array
    up_projection: jax.Array
    gate_projection: jax.Array
    gated_activation: jax.Array


class GraphForwardArrays(NamedTuple):
    """Complete pure-array GRAPH-001 values retained across forward and cached backward."""

    input_tensor: jax.Array
    output: jax.Array
    blocks: tuple[BlockForwardArrays, ...]
    final_residual_stream: jax.Array
    final_mean_square: jax.Array
    final_inverse_root_mean_square: jax.Array
    final_normalized: jax.Array
    forward_finite: jax.Array | None

    @property
    def finite(self) -> jax.Array:
        """Use the forward aggregate, or check retained output in its compiled consumer."""
        if self.forward_finite is None:
            return _all_finite(self.output)
        return self.forward_finite


class LossForwardArrays(NamedTuple):
    """Selected scalar loss and retained values from one graph evaluation."""

    loss: jax.Array
    graph: GraphForwardArrays
    softmax_probability: jax.Array | None
    finite: jax.Array
    per_sample_losses: jax.Array | None = None


class _BlockRestoration(NamedTuple):
    block: BlockForwardArrays
    next_residual: jax.Array


def graph_loss_from_forward(
    workload: WorkloadConfiguration,
    route: GraphNumericRoute,
    graph: GraphForwardArrays,
    target: jax.Array,
    *,
    retain_per_sample_losses: bool = False,
) -> LossForwardArrays:
    """Evaluate the selected loss over one retained pure-array graph."""
    target_operand = (
        route.elementary_parameter_operand(target)
        if workload.loss_identity == "mean_squared_error"
        else target
    )
    loss_operator = partial(
        _loss_values,
        workload=workload,
        target=target_operand,
        retain_per_sample_losses=retain_per_sample_losses,
    )
    values = (
        framework_operator(route, loss_operator, (graph.output,))
        if route.framework_gradient_derivation
        else loss_operator(route, graph.output)
    )
    loss, probability, finite, rows = values
    return LossForwardArrays(loss, graph, probability, graph.finite & finite, rows)


def _loss_values(
    route: GraphNumericRoute,
    output_tensor: jax.Array,
    *,
    workload: WorkloadConfiguration,
    target: jax.Array,
    retain_per_sample_losses: bool,
) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array | None]:
    """The existing selected loss operator, without graph-record assembly."""
    output = route.elementary_activation_operand(output_tensor)
    if workload.loss_identity == "mean_squared_error":
        row_loss = None
        if retain_per_sample_losses:
            loss, loss_finite, squared_error = _mean_squared_error_terms(output, target)
            row_loss = (
                jax.numpy.sum(squared_error, axis=1, dtype=jax.numpy.float32)
                / jax.numpy.asarray(output.shape[1], dtype=jax.numpy.float32)
            ).astype(jax.numpy.float32)
            loss_finite = loss_finite & _all_finite(row_loss)
        else:
            loss, loss_finite = _mean_squared_error(output, target)
        return loss, None, loss_finite, row_loss
    if retain_per_sample_losses:
        loss, probability, loss_finite, row_loss = _stable_softmax_cross_entropy_with_rows(
            output, target
        )
        return loss, probability, loss_finite, row_loss.astype(jax.numpy.float32)
    loss, probability, loss_finite = _stable_softmax_cross_entropy(output, target)
    return loss, probability, loss_finite, None
