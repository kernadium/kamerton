"""Given/When/Then conformance for python_jax's retained bfloat16 graph route."""

from __future__ import annotations

import numpy as np
import pytest

from engine.graph_test_support import (
    LossIdentity,
    assert_complete_backward,
    graph_configuration,
    graph_input,
    graph_target,
    graph_workload,
    initialize_graph_for_test,
    require_rocm_anchor,
)
from kamerton_jax import kernels
from kamerton_jax._internal import compilation, jax_backend
from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.engine import (
    backward,
    backward_with_jax_grad,
    forward,
)
from kamerton_jax.engine._composed_graph_execution import _compiled_graph_forward
from kamerton_jax.engine._graph_numeric_route import GraphNumericRoute
from kamerton_jax.engine.cache.activation_cache import ActivationCache, _retained_views
from kamerton_jax.engine.differentiation.autodiff_configuration import _compiled_cached_jax_gradient


def _stablehlo_result_consuming(
    lines: tuple[str, ...],
    operation: str,
    operand: str,
    required_fragment: str = "",
) -> str:
    marker = f" = stablehlo.{operation} {operand}"
    for line in lines:
        stripped = line.strip()
        if marker in stripped and required_fragment in stripped:
            return stripped.split(" = ", maxsplit=1)[0]
    raise AssertionError(f"StableHLO lacks {operation} consuming {operand}")


def _assert_biased_output_round(forward_lines: tuple[str, ...]) -> None:
    """Inspect the biased-head contract boundary, not a numeric acceptance verdict."""
    output_dot = next(
        line.strip()
        for line in reversed(forward_lines)
        if "stablehlo.dot_general" in line and line.strip().endswith("xf32>")
    )
    output_dot_result = output_dot.split(" = ", maxsplit=1)[0]
    wide_result = _stablehlo_result_consuming(
        forward_lines,
        "slice",
        output_dot_result,
    )
    biased_result = _stablehlo_result_consuming(forward_lines, "add", wide_result)
    semantic_round = _stablehlo_result_consuming(
        forward_lines,
        "reduce_precision",
        biased_result,
        "format = e8m7",
    )
    output_store = _stablehlo_result_consuming(
        forward_lines,
        "convert",
        semantic_round,
    )
    assert output_store != output_dot_result
    assert not any("stablehlo.reduce_precision " + wide_result in line for line in forward_lines)


def _assert_compute_store(view: TensorView) -> None:
    assert view.descriptor.element_dtype is ElementDataType.BF16
    assert jax_backend.device_identity(view) == ("kDLROCM", 0)


def _assert_statistic(view: TensorView) -> None:
    assert view.descriptor.element_dtype is ElementDataType.FP32
    assert jax_backend.device_identity(view) == ("kDLROCM", 0)


def _assert_cache_storage(cache: ActivationCache) -> None:
    _assert_compute_store(cache.input_tensor)
    _assert_compute_store(cache.output)
    produced = [cache.input_tensor]
    for block_number, block in enumerate(cache.blocks):
        if block_number == 0:
            produced.append(block.residual_stream)
        else:
            assert block.residual_stream is cache.blocks[block_number - 1].next_residual_stream
        for activation in (
            block.residual_stream,
            block.normalized,
            block.up_projection,
            block.gate_projection,
            block.gated_activation,
            block.next_residual_stream,
        ):
            _assert_compute_store(activation)
        _assert_statistic(block.mean_square)
        _assert_statistic(block.inverse_root_mean_square)
        produced.extend(
            (
                block.mean_square,
                block.inverse_root_mean_square,
                block.normalized,
                block.up_projection,
                block.gate_projection,
                block.gated_activation,
                block.next_residual_stream,
            )
        )
    final = cache.final_normalization
    assert final.residual_stream is cache.blocks[-1].next_residual_stream
    _assert_compute_store(final.residual_stream)
    _assert_compute_store(final.normalized)
    _assert_statistic(final.mean_square)
    _assert_statistic(final.inverse_root_mean_square)
    produced.extend(
        (final.mean_square, final.inverse_root_mean_square, final.normalized, cache.output)
    )
    identities = [view.descriptor.storage_identity for view in produced]
    assert len(set(identities)) == len(identities)


class WhenTheComposedBfloat16BackwardIsCompiled:
    @pytest.mark.parametrize(
        "phase,cache_mode,require_complete",
        (
            pytest.param("tuning", 1, False, id="tuning"),
            pytest.param("replay", 2, True, id="replay"),
        ),
    )
    def should_bind_the_autotune_phase_policy_when_compiling_cached_jax_grad(
        self,
        monkeypatch: pytest.MonkeyPatch,
        phase: str,
        cache_mode: int,
        require_complete: bool,
    ) -> None:
        # Given: a fresh compiled-backward cache and an observer at the JIT boundary
        model = graph_configuration(compute_dtype="bf16").model_configuration
        observed_options: list[dict[str, object]] = []

        def capture_jit(function: object, /, **options: object) -> object:
            observed_options.append(options)
            return function

        _compiled_cached_jax_gradient.cache_clear()
        try:
            with monkeypatch.context() as context:
                context.setenv(compilation.PHASE_SETTING, phase)
                context.setattr(compilation._LAUNCH, "phase", None)
                context.setattr(
                    "kamerton_jax._internal.compilation.jax.jit",
                    capture_jit,
                )

                # When: the single bfloat16 cached jax.grad backward phase is compiled
                _compiled_cached_jax_gradient(
                    model, graph_workload(graph_configuration()), ElementDataType.BF16
                )
        finally:
            _compiled_cached_jax_gradient.cache_clear()

        # Then: the compilation boundary pins the GEMM rewrite threshold and autotune mode
        assert observed_options == [
            {
                "static_argnames": None,
                "compiler_options": {
                    "xla_gpu_gemm_rewrite_size_threshold": 100,
                    "xla_gpu_experimental_autotune_cache_mode": cache_mode,
                    "xla_gpu_require_complete_aot_autotune_results": require_complete,
                },
            }
        ]


@pytest.mark.rocm
class WhenTheCompleteGraphUsesBfloat16StoresOnRocm:
    @pytest.mark.parametrize(
        ("loss_identity", "output_bias"),
        (
            pytest.param("mean_squared_error", False, id="mse_biasless"),
            pytest.param("mean_squared_error", True, id="mse_biased"),
            pytest.param("softmax_cross_entropy", False, id="softmax_biasless"),
            pytest.param("softmax_cross_entropy", True, id="softmax_biased"),
        ),
    )
    def should_preserve_bfloat16_storage_when_backward_consumes_cache(
        self,
        loss_identity: LossIdentity,
        output_bias: bool,
    ) -> None:
        # Given: a synthetic asymmetric two-block graph, not calibrated accuracy evidence
        anchor = require_rocm_anchor()
        configuration = graph_configuration(
            compute_dtype="bf16",
            loss_identity=loss_identity,
            output_bias=output_bias,
        )
        registry = initialize_graph_for_test(configuration, anchor)
        input_tensor = graph_input(anchor)
        target = graph_target(loss_identity, anchor)
        batch_identity = f"bf16_{loss_identity}_{int(output_bias)}"

        # When: the physical JAX route stores every graph boundary in bfloat16
        forward_result = forward(
            configuration,
            registry,
            input_tensor,
            batch_identity=batch_identity,
        )
        borrowed = (
            *(entry.tensor_view for entry in registry),
            *_retained_views(forward_result.activation_cache),
            target,
        )
        result = backward(configuration, registry, forward_result, target)

        # Then: store types, finite gradients, and one-use authority remain intact
        assert np.isfinite(np.asarray(jax_backend.copy_to_host(forward_result.output))).all()
        _assert_cache_storage(forward_result.activation_cache)
        assert all(
            entry.tensor_view.descriptor.element_dtype is ElementDataType.FP32 for entry in registry
        )
        assert_complete_backward(
            result,
            registry,
            borrowed,
        )
        assert result.loss.descriptor.element_dtype is ElementDataType.FP32
        assert result.input_gradient.descriptor.element_dtype is ElementDataType.BF16
        assert all(
            entry.tensor_view.descriptor.element_dtype is ElementDataType.FP32
            for entry in result.gradient_registry
        )
        with pytest.raises(kernels.KernelError) as replay:
            backward(configuration, registry, forward_result, target)
        assert replay.value.code is kernels.KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_execute_selected_bfloat16_gradient_routes_when_cache_is_authentic(
        self,
    ) -> None:
        # Given: a valid bf16 graph and the single public backward/jax_grad entrypoints
        anchor = require_rocm_anchor()
        configuration = graph_configuration(compute_dtype="bf16")
        registry = initialize_graph_for_test(configuration, anchor)
        target = graph_target("mean_squared_error", anchor)
        # When: each entrypoint consumes its own one-use cache on the selected route
        for operation in (backward_with_jax_grad, backward):
            forward_result = forward(
                configuration, registry, graph_input(anchor), batch_identity="bf16_named_gradient"
            )
            result = operation(configuration, registry, forward_result, target)
            # Then: both truthfully publish their native BF16 input-gradient storage
            assert result.input_gradient.descriptor.element_dtype is ElementDataType.BF16

    def should_lower_bfloat16_dot_operands_when_fp32_accumulation_is_selected(self) -> None:
        # Given: one native-bfloat16 graph and its physical ROCm inputs
        anchor = require_rocm_anchor()
        configuration = graph_configuration(compute_dtype="bf16", output_bias=True)
        registry = initialize_graph_for_test(configuration, anchor)
        parameter_arrays = tuple(jax_backend.logical_array(entry.tensor_view) for entry in registry)
        compute_input = GraphNumericRoute(ElementDataType.BF16).initial_activation(
            graph_input(anchor)
        )
        forward_function = _compiled_graph_forward(
            configuration.model_configuration, ElementDataType.BF16
        )
        forward_arrays = forward_function(
            parameter_arrays,
            jax_backend.logical_array(compute_input),
        )
        target_array = jax_backend.logical_array(graph_target("mean_squared_error", anchor))

        # When: both complete graph phases are lowered on the selected physical device
        forward_ir = str(
            forward_function.lower(
                parameter_arrays,
                jax_backend.logical_array(compute_input),
            ).compiler_ir(dialect="stablehlo")
        )
        backward_ir = str(
            _compiled_cached_jax_gradient(
                configuration.model_configuration,
                graph_workload(configuration),
                ElementDataType.BF16,
            )
            .lower(parameter_arrays, forward_arrays, target_array)
            .compiler_ir(dialect="stablehlo")
        )

        # Then: every forward and backward dot declares bf16 operands and fp32 accumulation
        forward_dots = tuple(
            line.strip() for line in forward_ir.splitlines() if "stablehlo.dot_general" in line
        )
        backward_dots = tuple(
            line.strip() for line in backward_ir.splitlines() if "stablehlo.dot_general" in line
        )
        assert forward_dots
        assert len(backward_dots) == 2 * len(forward_dots)
        for dot_line in (*forward_dots, *backward_dots):
            signature = dot_line.rsplit(" : ", maxsplit=1)[1]
            operand_text, result_type = signature.split(" -> ", maxsplit=1)
            operand_types = operand_text.removeprefix("(").removesuffix(")").split(", ")
            assert len(operand_types) == 2
            assert all(operand_type.endswith("xbf16>") for operand_type in operand_types)
            assert "lhs_precision_type = bf16" in dot_line
            assert "allow_imprecise_accumulation = false" in dot_line
            assert result_type.endswith("xf32>")
        _assert_biased_output_round(tuple(forward_ir.splitlines()))

    def should_preserve_publication_when_a_defined_forward_intermediate_overflows(self) -> None:
        # Given: one bf16 graph whose finite input overflows an fp32 RMS square
        anchor = require_rocm_anchor()
        configuration = graph_configuration(compute_dtype="bf16")
        registry = initialize_graph_for_test(configuration, anchor)
        overflowing_input = jax_backend.admit_host_array_on_device(
            np.full((2, 3), 1.0e20, dtype=np.float32),
            anchor,
        )

        # When: the compiled graph's aggregated device status rejects that intermediate
        with pytest.raises(kernels.KernelError) as captured:
            forward(
                configuration,
                registry,
                overflowing_input,
                batch_identity="bf16_overflow",
            )

        # Then: the typed failure publishes no cache and an ordinary retry remains usable
        assert captured.value.code is kernels.KernelErrorCode.NONFINITE
        retry = forward(
            configuration,
            registry,
            graph_input(anchor),
            batch_identity="bf16_forward_retry",
        )
        _assert_cache_storage(retry.activation_cache)

    def should_preserve_cache_when_the_selected_loss_overflows(self) -> None:
        # Given: one valid bf16 cache and a finite MSE target whose square overflows fp32
        anchor = require_rocm_anchor()
        configuration = graph_configuration(compute_dtype="bf16")
        registry = initialize_graph_for_test(configuration, anchor)
        forward_result = forward(
            configuration,
            registry,
            graph_input(anchor),
            batch_identity="bf16_backward_retry",
        )
        overflowing_target = jax_backend.admit_host_array_on_device(
            np.full((2, 2), 1.0e20, dtype=np.float32),
            anchor,
        )

        # When: the compiled backward's aggregated device status rejects the loss
        with pytest.raises(kernels.KernelError) as captured:
            backward(configuration, registry, forward_result, overflowing_target)

        # Then: the typed failure leaves the one-use cache available to a valid retry
        assert captured.value.code is kernels.KernelErrorCode.NONFINITE
        retry = backward(
            configuration,
            registry,
            forward_result,
            graph_target("mean_squared_error", anchor),
        )
        assert retry.input_gradient.descriptor.element_dtype is ElementDataType.BF16
