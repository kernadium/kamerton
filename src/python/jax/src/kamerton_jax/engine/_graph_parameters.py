"""Name the existing ARCH parameter tuple; no numerical or parameter-order owner."""

from typing import NamedTuple

import jax

from kamerton_jax.configuration import ModelConfiguration, plan_parameter_shapes


class BlockParameterArrays(NamedTuple):
    normalization_scale: jax.Array
    up_weight: jax.Array
    gate_weight: jax.Array
    down_weight: jax.Array


class OutputHeadParameterArrays(NamedTuple):
    weight: jax.Array
    bias: jax.Array | None


class GraphParameterArrays(NamedTuple):
    input_weight: jax.Array
    blocks: tuple[BlockParameterArrays, ...]
    final_scale: jax.Array
    output_head: OutputHeadParameterArrays


def named_graph_parameters(
    model: ModelConfiguration, arrays: tuple[jax.Array, ...]
) -> GraphParameterArrays:
    """Project exactly the existing authenticated plan order to named static fields."""
    descriptors = plan_parameter_shapes(model)
    by_name = {
        descriptor.name.canonical_name: array
        for descriptor, array in zip(descriptors, arrays, strict=True)
    }
    blocks = tuple(
        BlockParameterArrays(
            normalization_scale=by_name[f"blocks.{ordinal:08d}.normalization_scale"],
            up_weight=by_name[f"blocks.{ordinal:08d}.up_projection.weight"],
            gate_weight=by_name[f"blocks.{ordinal:08d}.gate_projection.weight"],
            down_weight=by_name[f"blocks.{ordinal:08d}.down_projection.weight"],
        )
        for ordinal in range(model.block_count)
    )
    return GraphParameterArrays(
        input_weight=by_name["input_projection.weight"],
        blocks=blocks,
        final_scale=by_name["final_normalization.normalization_scale"],
        output_head=OutputHeadParameterArrays(
            weight=by_name["output_projection.weight"],
            bias=by_name["output_projection.bias"] if model.output_bias else None,
        ),
    )
