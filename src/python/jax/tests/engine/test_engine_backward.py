"""Given/When/Then coverage for atomic complete python_jax JAX graph backward."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import cast

import numpy as np
import pytest
from kamerton_canonical.configuration import ConfigurationRecord

from engine.graph_test_support import (
    LossIdentity,
    assert_complete_backward,
    graph_configuration,
    graph_input,
    graph_target,
    initialize_graph_for_test,
    require_rocm_anchor,
)
from kamerton_jax import kernels
from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import ModelConfiguration, WorkloadConfiguration
from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.engine import (
    BackwardResult,
    ForwardResult,
    GraphBackwardError,
    GraphBackwardErrorCode,
    ParameterRegistry,
    backward,
    forward,
)
from kamerton_jax.engine.cache.activation_cache import _retained_views
from kamerton_jax.engine.differentiation import autodiff_configuration as autodiff_module
from kamerton_jax.engine.program_owner import owned_program


def _forged_configuration() -> ConfigurationRecord:
    return object.__new__(ConfigurationRecord)


def _mismatched_route_configuration() -> ConfigurationRecord:
    base = graph_configuration(compute_dtype="bf16")
    return replace(
        base,
        execution_configuration=replace(
            base.execution_configuration,
            storage_dtype="fp32",
        ),
    )


class WhenGraphBackwardAuthenticatesItsHostBoundary:
    @pytest.mark.parametrize(
        ("build_configuration", "expected_code", "expected_message"),
        (
            pytest.param(
                _forged_configuration,
                GraphBackwardErrorCode.INVALID_CONFIGURATION,
                "engine.backward could not reauthenticate the configuration",
                id="forged_configuration",
            ),
            pytest.param(
                _mismatched_route_configuration,
                GraphBackwardErrorCode.UNSUPPORTED_EXECUTION_ROUTE,
                "engine.backward does not implement the requested graph execution route",
                id="mismatched_execution_route",
            ),
        ),
    )
    def should_refuse_invalid_host_configuration_when_boundary_is_checked(
        self,
        build_configuration: Callable[[], ConfigurationRecord],
        expected_code: GraphBackwardErrorCode,
        expected_message: str,
    ) -> None:
        # Given: a forged or route-mismatched configuration with foreign later arguments
        configuration = build_configuration()
        foreign_registry = cast(ParameterRegistry, object())
        foreign_forward = cast(ForwardResult, object())
        foreign_target = cast(TensorView, object())

        # When: graph backward authenticates the host boundary before inspecting parameters
        with pytest.raises(GraphBackwardError) as captured:
            backward(configuration, foreign_registry, foreign_forward, foreign_target)

        # Then: both error code and exact literal refusal wording are preserved
        assert captured.value.code is expected_code
        assert str(captured.value) == expected_message


@pytest.mark.rocm
class WhenTheCompleteGraphRunsBackwardOnRocm:
    @pytest.mark.parametrize(
        ("loss_identity", "output_bias"),
        (
            pytest.param("mean_squared_error", False, id="mse_biasless"),
            pytest.param("mean_squared_error", True, id="mse_biased"),
            pytest.param("softmax_cross_entropy", False, id="softmax_biasless"),
            pytest.param("softmax_cross_entropy", True, id="softmax_biased"),
        ),
    )
    def should_publish_complete_fresh_registry_when_full_graph_runs(
        self,
        loss_identity: LossIdentity,
        output_bias: bool,
    ) -> None:
        # Given: synthetic inputs covering every loss/bias branch, not numerical qualification
        anchor = require_rocm_anchor()
        configuration = graph_configuration(
            output_bias=output_bias,
            loss_identity=loss_identity,
        )
        registry = initialize_graph_for_test(configuration, anchor)
        input_tensor = graph_input(anchor)
        batch_identity = f"batch_{loss_identity}_{int(output_bias)}"
        forward_result = forward(
            configuration,
            registry,
            input_tensor,
            batch_identity=batch_identity,
        )
        target = graph_target(loss_identity, anchor)
        borrowed = (
            *(entry.tensor_view for entry in registry),
            *_retained_views(forward_result.activation_cache),
            target,
        )

        # When: the public boundary walks every cached operation in exact reverse order
        result = backward(configuration, registry, forward_result, target)

        # Then: gradient inventory, ownership, and one-use claims hold (no accuracy claim)
        assert_complete_backward(
            result,
            registry,
            borrowed,
        )
        with pytest.raises(kernels.KernelError) as replay:
            backward(configuration, registry, forward_result, target)
        assert replay.value.code is kernels.KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_preserve_cache_authority_when_a_late_backward_kernel_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one full graph cache and a backward leaf that fails only once
        anchor = require_rocm_anchor()
        configuration = graph_configuration()
        registry = initialize_graph_for_test(configuration, anchor)
        input_tensor = graph_input(anchor)
        forward_result = forward(
            configuration,
            registry,
            input_tensor,
            batch_identity="batch_retry",
        )
        target = graph_target("mean_squared_error", anchor)
        original = autodiff_module._compiled_cached_jax_gradient
        invocation_count = 0

        def fail_once(
            model: ModelConfiguration,
            workload: WorkloadConfiguration,
            dtype: ElementDataType,
        ) -> Callable[..., object]:
            compiled = original(model, workload, dtype)

            def wrapped(*arguments: object, **keywords: object) -> object:
                nonlocal invocation_count
                invocation_count += 1
                if invocation_count == 1:
                    raise kernels.KernelError(
                        kernels.KernelErrorCode.KERNEL_EXECUTION_FAILED,
                        "injected graph-backward failure",
                    )
                return cast(Callable[..., object], compiled)(*arguments, **keywords)

            return wrapped

        monkeypatch.setattr(
            autodiff_module,
            "_compiled_cached_jax_gradient",
            owned_program(fail_once),
        )

        # When: one transaction fails after multiple leaves and the same cache retries
        with pytest.raises(kernels.KernelError) as failure:
            backward(configuration, registry, forward_result, target)
        retry = backward(configuration, registry, forward_result, target)

        # Then: failed work did not claim authority and success consumes it exactly once
        assert failure.value.code is kernels.KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert retry.gradient_registry.source_parameter_generation_id == (
            registry.parameter_generation_id
        )
        with pytest.raises(kernels.KernelError) as replay:
            backward(configuration, registry, forward_result, target)
        assert replay.value.code is kernels.KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_preserve_cache_authority_when_target_shape_is_invalid(self) -> None:
        # Given: a valid MSE forward cache and wrong-shape target on the same device
        anchor = require_rocm_anchor()
        configuration = graph_configuration()
        registry = initialize_graph_for_test(configuration, anchor)
        input_tensor = graph_input(anchor)
        forward_result = forward(
            configuration,
            registry,
            input_tensor,
            batch_identity="batch_target_retry",
        )
        invalid_target = jax_backend.admit_host_array_on_device(
            np.zeros((2, 1), dtype=np.float32),
            anchor,
        )
        target = graph_target("mean_squared_error", anchor)

        # When: preflight refuses the invalid target and the caller retries correctly
        with pytest.raises(GraphBackwardError) as failure:
            backward(configuration, registry, forward_result, invalid_target)
        retry = backward(configuration, registry, forward_result, target)

        # Then: target refusal is typed and does not consume the valid forward authority
        assert failure.value.code is GraphBackwardErrorCode.INVALID_TARGET
        assert type(retry) is BackwardResult
