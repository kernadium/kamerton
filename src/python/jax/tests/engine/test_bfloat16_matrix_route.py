"""Given/When/Then regression for python_jax's composed bfloat16 matrix route."""

from __future__ import annotations

from dataclasses import replace

import jax
import numpy as np
import pytest
from kamerton_canonical.data_type.bfloat16 import float64_from_bfloat16_bits

from engine.graph_test_support import (
    assert_complete_backward,
    graph_configuration,
    graph_input,
    graph_workload,
    initialize_graph_for_test,
    require_rocm_anchor,
)
from kamerton_jax import kernels
from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
)
from kamerton_jax.engine import backward, forward
from kamerton_jax.engine._differentiable_graph import (
    _gated_activation,
    _output_prediction,
    _projection,
)
from kamerton_jax.engine._graph_numeric_route import GraphNumericRoute
from kamerton_jax.engine._graph_parameters import OutputHeadParameterArrays
from kamerton_jax.engine.cache.activation_cache import _retained_views
from kamerton_jax.kernels.matrix import _matrix_product_with_transposed_right


def _bfloat16_view(
    bits: tuple[int, ...],
    shape: tuple[int, ...],
    anchor: TensorView,
) -> TensorView:
    values = np.fromiter(
        (float64_from_bfloat16_bits(item) for item in bits),
        dtype=np.float32,
        count=len(bits),
    ).reshape(shape)
    source = jax_backend.admit_host_array_on_device(values, anchor)
    return kernels.dtype_conversion(source, ElementDataType.BF16).result


def _first_word(view: TensorView) -> int:
    return int(np.asarray(jax_backend.copy_to_host(view)).view(np.uint16)[0, 0])


@pytest.mark.rocm
class WhenTheComposedBfloat16MatrixRouteAccumulatesOnRocm:
    def should_distinguish_the_store_and_product_precision_when_the_dot_is_small(self) -> None:
        # Given: exact retained operands whose three candidate routes produce distinct bits
        anchor = require_rocm_anchor()
        left = jax_backend.logical_array(
            _bfloat16_view(
                (48664, 48975, 49021, 49092, 16149, 49127, 16152, 48720),
                (2, 4),
                anchor,
            )
        )
        physical_right = jax_backend.logical_array(
            _bfloat16_view(
                (
                    48309,
                    15814,
                    16141,
                    48933,
                    16351,
                    48987,
                    16096,
                    16135,
                    16100,
                    16003,
                    48954,
                    48163,
                    49017,
                    15687,
                    16033,
                    16063,
                    48789,
                    48421,
                    48637,
                    15880,
                ),
                (5, 4),
                anchor,
            )
        )

        # When: the declared store and both comparison routes execute
        route = GraphNumericRoute(ElementDataType.BF16)
        stored, finite = _projection(route, left, physical_right.astype(np.float32))
        widened_operand_result, _ = _matrix_product_with_transposed_right(
            left.astype(np.float32), physical_right.astype(np.float32)
        )
        mixed_result, _ = _matrix_product_with_transposed_right(left, physical_right)
        widened_product_store = route.store_activation_array(widened_operand_result)
        reduced_product_store = route.store_activation_array(mixed_result)
        stored.block_until_ready()
        transform = NormalizedLayoutTransform.identity(stored.ndim)
        stored_view = jax_backend.admit_array(stored, transform)
        widened_store_view = jax_backend.admit_array(widened_product_store, transform)
        reduced_store_view = jax_backend.admit_array(reduced_product_store, transform)

        # Then: the store agrees with widened products and excludes reduced-product arithmetic
        assert bool(np.asarray(finite))
        assert _first_word(stored_view) == 0x3EBC
        assert _first_word(widened_store_view) == 0x3EBC
        assert _first_word(reduced_store_view) == 0x3EBE


@pytest.mark.rocm
class WhenBfloat16GraphCompositionBoundariesExecuteOnRocm:
    def should_reduce_the_retained_projection_store_when_rmsnorm_is_composed(self) -> None:
        # Given: the fixed asymmetric graph whose first projection is a bf16 store
        anchor = require_rocm_anchor()
        configuration = graph_configuration(compute_dtype="bf16")
        registry = initialize_graph_for_test(configuration, anchor)

        # When: projection and RMSNorm execute inside the same compiled graph
        result = forward(
            configuration,
            registry,
            graph_input(anchor),
            batch_identity="bf16_projection_store_rmsnorm",
        )
        first_block = result.activation_cache.blocks[0]
        retained_projection = np.asarray(
            jax_backend.copy_to_host(first_block.residual_stream),
            dtype=np.float32,
        )
        observed_mean_square = np.asarray(
            jax_backend.copy_to_host(first_block.mean_square),
            dtype=np.float32,
        )

        # Then: RMSNorm reads the declared store, rather than a fused fp32 predecessor
        expected_mean_square = np.sum(
            retained_projection * retained_projection,
            axis=1,
            dtype=np.float32,
        ) / np.float32(retained_projection.shape[1])
        np.testing.assert_array_equal(
            observed_mean_square.view(np.uint32),
            expected_mean_square.view(np.uint32),
        )

    def should_round_the_direct_swiglu_gate_gradient_when_reverse_is_composed(self) -> None:
        # Given: a one-code discriminator for storing before the SiLU derivative
        anchor = require_rocm_anchor()
        route = GraphNumericRoute(ElementDataType.BF16, framework_gradient_derivation=True)
        gate_projection = jax_backend.logical_array(_bfloat16_view((0x3E80,), (1, 1), anchor))
        up_projection = jax_backend.logical_array(_bfloat16_view((0x3F01,), (1, 1), anchor))
        result_gradient = jax_backend.logical_array(_bfloat16_view((0x3F0E,), (1, 1), anchor))

        # When: the framework-derived pullback differentiates the direct product before one store
        _output, pullback = jax.vjp(
            lambda up, gate: _gated_activation(route, up, gate)[0],
            up_projection,
            gate_projection,
        )
        _up_gradient, observed = pullback(result_gradient)
        observed_view = jax_backend.admit_array(
            observed,
            NormalizedLayoutTransform.identity(observed.ndim),
        )

        # Then: the declared result differs from the extra-store composition
        assert np.asarray(jax_backend.copy_to_host(observed_view)).view(np.uint16).tolist() == [
            [0x3E33]
        ]
        assert np.asarray(jax_backend.copy_to_host(observed_view)).view(np.uint16).tolist() != [
            [0x3E32]
        ]

    def should_round_only_output_when_biased_affine_head_is_composed(self) -> None:
        # Given: a one-code discriminator between staged and combined affine round-out
        anchor = require_rocm_anchor()
        route = GraphNumericRoute(ElementDataType.BF16)
        input_tensor = jax_backend.logical_array(_bfloat16_view((0x3E07,), (1, 1), anchor))
        weight = jax_backend.logical_array(_bfloat16_view((0x3E4D,), (1, 1), anchor)).astype(
            np.float32
        )
        bias = jax_backend.logical_array(_bfloat16_view((0x3E8F,), (1,), anchor)).astype(np.float32)

        # When: the actual head adds bias before its sole declared output store.
        model = graph_configuration(compute_dtype="bf16", output_bias=True).model_configuration
        output, finite = _output_prediction(
            model, route, OutputHeadParameterArrays(weight, bias), input_tensor
        )
        transform = NormalizedLayoutTransform.identity(output.ndim)
        output_view = jax_backend.admit_array(output, transform)

        # Then: there is no pre-bias round; this discriminator rejects the staged result.
        assert bool(finite)
        assert _first_word(output_view) == 0x3E9D
        assert _first_word(output_view) != 0x3E9C

    def should_preserve_graph_structure_when_dimensions_change(self) -> None:
        # Given: a second non-square graph shape with an output bias and bf16 stores
        anchor = require_rocm_anchor()
        base = graph_configuration(compute_dtype="bf16", output_bias=True)
        configuration = replace(
            base,
            workload_configuration=replace(graph_workload(base), batch_size=3),
            model_configuration=replace(
                base.model_configuration,
                input_width=5,
                model_width=6,
                intermediate_width=7,
                block_count=1,
                output_width=3,
            ),
        )
        registry = initialize_graph_for_test(configuration, anchor)
        input_tensor = jax_backend.admit_host_array_on_device(
            np.asarray(
                (
                    (0.25, -0.5, 0.75, 1.0, -1.25),
                    (1.5, 0.125, -0.875, 0.625, -0.25),
                    (-1.0, 0.375, 1.25, -0.625, 0.5),
                ),
                dtype=np.float32,
            ),
            anchor,
        )
        target = jax_backend.admit_host_array_on_device(
            np.asarray(((0.1, -0.2, 0.3), (0.4, 0.5, -0.6), (-0.7, 0.8, 0.9)), dtype=np.float32),
            anchor,
        )

        # When: the same padded matrix route executes a complete forward and cached reverse
        forward_result = forward(
            configuration,
            registry,
            input_tensor,
            batch_identity="distinct_shape_candidate",
        )
        borrowed = (
            *(entry.tensor_view for entry in registry),
            *_retained_views(forward_result.activation_cache),
            target,
        )
        result = backward(configuration, registry, forward_result, target)

        # Then: both phases retain finite stores, fresh gradient inventory, and ownership
        assert forward_result.output.descriptor.shape_dimensions == (3, 3)
        assert np.isfinite(np.asarray(jax_backend.copy_to_host(forward_result.output))).all()
        assert_complete_backward(
            result,
            registry,
            borrowed,
        )
