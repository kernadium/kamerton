"""Given/When/Then physical-device proofs for atomic complete graph backward."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import cast

import pytest
import torch

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import LossIdentity, NumericDataType
from kamerton_triton.data_type import (
    ElementDataType,
    TensorView,
    TensorViewClass,
)
from kamerton_triton.engine import (
    BackwardResult,
    ParameterRegistry,
    backward,
    forward,
    initialize,
)
from kamerton_triton.engine.cache.activation_cache import (
    _retained_views,
    require_activation_cache,
)
from kamerton_triton.kernels import KernelError, KernelErrorCode, KernelExecutionScope
from kamerton_triton.kernels.activation._activation_cache import (
    require_swiglu_cache,
)
from kamerton_triton.kernels.rms_norm._rms_norm_cache import require_matching_cache
from tests.engine.graph.graph_forward_test_support import (
    admitted_graph_configuration,
    graph_input,
    graph_target,
)
from tests.engine.graph.graph_tolerance_test_support import graph_backward_check
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm


def _assert_complete_result(
    result: BackwardResult,
    registry: ParameterRegistry,
    check_values: Callable[[torch.Tensor, torch.Tensor, Mapping[str, torch.Tensor]], None],
    borrowed: tuple[TensorView, ...],
) -> None:
    gradients = result.gradient_registry
    check_values(
        torch_backend.logical_tensor(result.loss),
        torch_backend.logical_tensor(result.input_gradient),
        {
            parameter.name.canonical_name: torch_backend.logical_tensor(gradient.tensor_view)
            for parameter, gradient in zip(registry, gradients, strict=True)
        },
    )
    assert gradients.source_parameter_generation_id == registry.parameter_generation_id
    assert tuple(entry.name for entry in gradients) == tuple(entry.name for entry in registry)
    for parameter, gradient in zip(registry, gradients, strict=True):
        actual = torch_backend.logical_tensor(gradient.tensor_view)
        assert (
            gradient.tensor_view.descriptor.shape_dimensions
            == parameter.descriptor.shape.dimensions
        )
        assert gradient.tensor_view.descriptor.element_dtype is ElementDataType.FP32
        assert gradient.tensor_view.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert torch.isfinite(actual).all().item()
    published = (
        result.loss,
        result.input_gradient,
        *(entry.tensor_view for entry in gradients),
    )
    published_identities = {view.descriptor.storage_identity for view in published}
    borrowed_identities = {view.descriptor.storage_identity for view in borrowed}
    assert len(published_identities) == len(published)
    assert published_identities.isdisjoint(borrowed_identities)


class WhenTheCompleteGraphRunsBackwardOnGpu:
    @pytest.mark.parametrize(
        "compute_dtype", (NumericDataType.FP32, NumericDataType.BF16), ids=("fp32", "bf16")
    )
    @pytest.mark.parametrize(
        ("loss_identity", "output_bias"),
        (
            pytest.param(LossIdentity.MEAN_SQUARED_ERROR, False, id="mse_biasless"),
            pytest.param(LossIdentity.MEAN_SQUARED_ERROR, True, id="mse_biased"),
            pytest.param(
                LossIdentity.SOFTMAX_CROSS_ENTROPY,
                False,
                id="softmax_biasless",
            ),
            pytest.param(
                LossIdentity.SOFTMAX_CROSS_ENTROPY,
                True,
                id="softmax_biased",
            ),
        ),
    )
    def should_match_independent_torch_and_publish_one_canonical_registry(
        self,
        loss_identity: LossIdentity,
        output_bias: bool,
        compute_dtype: NumericDataType,
    ) -> None:
        # Given: a non-square two-block graph, physical gfx1151 storage, and selected target
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration(
            output_bias=output_bias,
            loss_identity=loss_identity,
            compute_dtype=compute_dtype,
        )
        registry = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        device = torch_backend.logical_tensor(anchor).device
        input_tensor, input_view = graph_input(device)
        target_tensor, target = graph_target(loss_identity, device)
        forward_result = forward(
            configuration,
            registry,
            input_view,
            batch_identity=f"batch_complete_{loss_identity.value}_{int(output_bias)}",
        )
        check_values = graph_backward_check(
            compute_dtype,
            configuration,
            registry,
            (input_tensor, target_tensor),
            forward_result.activation_cache,
        )
        borrowed = (
            *(entry.tensor_view for entry in registry),
            *_retained_views(forward_result.activation_cache),
            target,
        )

        # When: the public boundary computes, validates, and atomically publishes every gradient
        result = backward(configuration, registry, forward_result, target)

        # Then: loss, input gradient, canonical registry, ownership, and one-use authority agree
        # (BF16 values under TOL-001)
        _assert_complete_result(result, registry, check_values, borrowed)
        with pytest.raises(KernelError) as replay:
            backward(configuration, registry, forward_result, target)
        assert replay.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_retry_after_late_failure_without_consuming_original_leaf_authorities(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a complete cache and one injected failure after working RMS/SwiGLU claims
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration()
        registry = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        device = torch_backend.logical_tensor(anchor).device
        _, input_view = graph_input(device)
        forward_result = forward(
            configuration,
            registry,
            input_view,
            batch_identity="batch_backward_retry",
        )
        _, target = graph_target(LossIdentity.MEAN_SQUARED_ERROR, device)
        original = cast(Callable[..., object], kernels.swiglu_backward)
        invocation_count = 0

        def fail_once(*arguments: object, **keywords: object) -> object:
            nonlocal invocation_count
            invocation_count += 1
            result = original(*arguments, **keywords)
            if invocation_count == 1:
                raise KernelError(
                    KernelErrorCode.KERNEL_EXECUTION_FAILED,
                    "injected graph-backward failure",
                )
            return result

        monkeypatch.setattr(kernels, "swiglu_backward", fail_once)

        # When: the first transaction fails and the same forward authority is retried
        with pytest.raises(KernelError) as failure:
            backward(configuration, registry, forward_result, target)
        scope = KernelExecutionScope("batch_backward_retry", registry.parameter_generation_id)
        cache = require_activation_cache(
            forward_result.activation_cache,
            configuration.configuration_sha256,
            scope,
            registry,
        )
        require_matching_cache(cache.final_normalization.normalization, scope)
        for block in cache.blocks:
            require_matching_cache(block.normalization, scope)
            require_swiglu_cache(block.swiglu, scope)
        retry = backward(configuration, registry, forward_result, target)

        # Then: failure preserved every original authority and only successful retry consumes once
        assert failure.value.code is KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert (
            retry.gradient_registry.source_parameter_generation_id
            == registry.parameter_generation_id
        )
        with pytest.raises(KernelError) as replay:
            backward(configuration, registry, forward_result, target)
        assert replay.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE
