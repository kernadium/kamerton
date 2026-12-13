"""Given/When/Then boundary and cache-lifecycle tests for Triton SiLU."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    ElementDataType,
    TensorView,
    TensorViewError,
    TensorViewErrorCode,
)
from kamerton_triton.kernels import (
    KernelErrorCode,
    KernelExecutionScope,
    SiluForwardCache,
    silu_backward,
    silu_forward,
)
from kamerton_triton.kernels.activation import _activation_support as support
from tests.kernels.activation.activation_test_support import (
    FakeActivationModule,
    capture_kernel_error,
    install_fake_route,
    scope,
)
from tests.kernels.kernel_view_test_support import view


def _forward(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[SiluForwardCache, TensorView, KernelExecutionScope]:
    install_fake_route(monkeypatch)
    execution_scope = scope()
    result = silu_forward(view([[1.0, -2.0], [3.0, -4.0]]), execution_scope)
    return result.cache, view([[1.0, 1.0], [1.0, 1.0]]), execution_scope


class WhenSiluInputsViolateTheClosedContract:
    def should_reject_rank_zero_as_the_named_empty_shape_error(self) -> None:
        # Given: a valid rank-zero TensorView, whose element count is one but shape tuple is empty
        gate_projection = view(1.0)

        # When: SiLU validates its nonempty shape_S contract
        error = capture_kernel_error(lambda: silu_forward(gate_projection, scope()))

        # Then: the ARCH-001 empty-shape identity precedes unavailable-device observation
        assert error.code is KernelErrorCode.EMPTY_SHAPE

    def should_reject_unsupported_storage_before_device_dispatch(self) -> None:
        # Given: a nonempty fp16 operand outside this engine's implemented v1 routes
        gate_projection = view([1.0, -1.0], dtype=torch.float16)

        # When: the monomorphic compute route is selected
        error = capture_kernel_error(lambda: silu_forward(gate_projection, scope()))

        # Then: no silent fp32 substitution or CPU path is selected
        assert error.code is KernelErrorCode.UNSUPPORTED_ELEMENT_DTYPE

    def should_refuse_cpu_storage_instead_of_using_framework_numerics(self) -> None:
        # Given: a complete nonempty fp32 input backed only by CPU storage
        gate_projection = view([1.0, -1.0])

        # When: SiLU reaches its execution-surface boundary
        error = capture_kernel_error(lambda: silu_forward(gate_projection, scope()))

        # Then: no CPU or Torch numerical fallback substitutes for Triton
        assert error.code is KernelErrorCode.GPU_DEVICE_UNAVAILABLE

    def should_refuse_framework_autograd_before_device_capability(self) -> None:
        # Given: an otherwise valid input requesting framework-owned differentiation
        gate_projection = view([1.0, -1.0], requires_grad=True)

        # When: the manual-core boundary validates the input
        error = capture_kernel_error(lambda: silu_forward(gate_projection, scope()))

        # Then: autograd refusal remains distinct from the unavailable CPU device
        assert error.code is KernelErrorCode.AUTOGRAD_TENSOR_UNSUPPORTED

    def should_translate_an_absent_runtime_to_a_typed_refusal(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a synthetic executable device but no discoverable Triton package
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

        # When: the lazy project-owned IR boundary resolves
        error = capture_kernel_error(lambda: silu_forward(view([1.0]), scope()))

        # Then: missing runtime cannot select an alternate numerical implementation
        assert error.code is KernelErrorCode.TRITON_RUNTIME_UNAVAILABLE


class WhenSiluForwardPublishesThroughTheTypedBoundary:
    def should_reauthenticate_post_admission_metadata_before_dispatch_or_publication(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an admitted rank-two view whose live Torch tensor is resized afterward
        module = install_fake_route(monkeypatch)
        gate_projection = view([[1.0, 2.0]])
        torch_backend.logical_tensor(gate_projection).resize_(4)
        published: list[object] = []
        original = torch_backend.admit_contiguous_tensor

        def publish(tensor: object) -> TensorView:
            published.append(tensor)
            return original(tensor)

        monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", publish)

        # When: forward validates the direct operand before reading its detached descriptor
        with pytest.raises(TensorViewError) as captured:
            silu_forward(gate_projection, scope())

        # Then: stale shape metadata is a typed layout refusal before any device/public boundary
        assert captured.value.code is TensorViewErrorCode.SHAPE_MISMATCH
        assert module._clear_flag_kernel.grids == []
        assert module._silu_forward_kernel.grids == []
        assert published == []

    def should_publish_one_fresh_compute_mode_output_and_opaque_cache(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an admitted bf16 input and deterministic fake device launch
        module = install_fake_route(monkeypatch)
        gate_projection = view([[1.0, -2.0]], dtype=torch.bfloat16)

        # When: forward completes its private store and strict flag check
        result = silu_forward(gate_projection, scope())

        # Then: output ownership, dtype, cache opacity, and block dispatch are explicit
        assert type(result.cache) is SiluForwardCache
        assert result.silu_gate.descriptor.element_dtype is ElementDataType.BF16
        assert result.silu_gate.descriptor.storage_identity != (
            gate_projection.descriptor.storage_identity
        )
        assert result.cache.gate_projection is gate_projection
        assert module._silu_forward_kernel.grids == [(1,)]

    def should_publish_nothing_when_private_arithmetic_is_nonfinite(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a launch that stores privately and sets the aggregate failure flag
        install_fake_route(
            monkeypatch,
            FakeActivationModule(nonfinite_operation="silu_forward"),
        )
        published: list[object] = []
        original = torch_backend.admit_contiguous_tensor

        def publish(tensor: object) -> TensorView:
            published.append(tensor)
            return original(tensor)

        monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", publish)

        # When: forward reaches the strict publication barrier
        error = capture_kernel_error(lambda: silu_forward(view([1.0]), scope()))

        # Then: no result or cache crosses the public boundary
        assert error.code is KernelErrorCode.NONFINITE
        assert published == []


class WhenSiluBackwardAuthenticatesItsForwardCache:
    def should_reauthenticate_a_rebound_caller_gradient_without_consuming_cache(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: valid retained state and a gradient rebound to another same-shaped allocation
        cache, gradient, execution_scope = _forward(monkeypatch)
        module = install_fake_route(monkeypatch)
        live_gradient = torch_backend.logical_tensor(gradient)
        replacement = torch.full_like(live_gradient, 7.0)
        live_gradient.set_(
            replacement.untyped_storage(),
            0,
            tuple(replacement.shape),
            tuple(replacement.stride()),
        )
        published: list[object] = []
        original = torch_backend.admit_contiguous_tensor

        def publish(tensor: object) -> TensorView:
            published.append(tensor)
            return original(tensor)

        monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", publish)

        # When: backward reauthenticates caller storage before claiming the matching cache
        with pytest.raises(TensorViewError) as captured:
            silu_backward(cache, gradient, execution_scope)

        # Then: no launch/output occurs and a corrected caller gradient can still use the cache
        assert captured.value.code is TensorViewErrorCode.STORAGE_IDENTITY_MISMATCH
        assert module._clear_flag_kernel.grids == []
        assert module._silu_backward_kernel.grids == []
        assert published == []
        completed = silu_backward(
            cache,
            view([[1.0, 1.0], [1.0, 1.0]]),
            execution_scope,
        )
        assert completed.input_gradient is not None

    def should_map_retained_storage_resize_to_stale_before_caller_shape_checks(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: cache storage resized below the TensorView layer and a wrong-shaped caller gradient
        cache, _gradient, execution_scope = _forward(monkeypatch)
        module = install_fake_route(monkeypatch)
        retained_tensor = torch_backend.logical_tensor(cache.gate_projection)
        retained_storage = retained_tensor.untyped_storage()
        retained_storage.resize_(retained_storage.nbytes() * 2)
        published: list[object] = []
        original = torch_backend.admit_contiguous_tensor

        def publish(tensor: object) -> TensorView:
            published.append(tensor)
            return original(tensor)

        monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", publish)

        # When: cache route authentication runs immediately after private authority validation
        error = capture_kernel_error(lambda: silu_backward(cache, view([1.0]), execution_scope))

        # Then: retained-state staleness wins before caller shape checks, dispatch, or publication
        assert error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert module._clear_flag_kernel.grids == []
        assert module._silu_backward_kernel.grids == []
        assert published == []

    @pytest.mark.parametrize(
        "foreign_scope",
        [
            pytest.param(scope("foreign_batch"), id="batch_identity"),
            pytest.param(
                KernelExecutionScope("activation_batch", "4" * 64),
                id="parameter_generation",
            ),
        ],
    )
    def should_reject_foreign_scope_without_consuming_the_cache(
        self,
        monkeypatch: pytest.MonkeyPatch,
        foreign_scope: KernelExecutionScope,
    ) -> None:
        # Given: matching forward state and a valid result gradient
        cache, gradient, matching_scope = _forward(monkeypatch)

        # When: foreign authority tries before the correct invocation
        error = capture_kernel_error(lambda: silu_backward(cache, gradient, foreign_scope))
        completed = silu_backward(cache, gradient, matching_scope)

        # Then: scope mismatch is typed and does not consume the valid attempt
        assert error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert completed.input_gradient.descriptor.shape_dimensions == (2, 2)

    def should_reject_replay_after_one_successful_backward(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one cache already consumed by a complete backward launch
        cache, gradient, execution_scope = _forward(monkeypatch)
        silu_backward(cache, gradient, execution_scope)

        # When: the same authority is replayed
        error = capture_kernel_error(lambda: silu_backward(cache, gradient, execution_scope))

        # Then: forward state is one-use even though the scope token still matches
        assert error.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_reject_mutated_or_forged_retained_state(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one mutated cache and one exact-field forgery of a separate valid cache
        mutated, gradient, execution_scope = _forward(monkeypatch)
        torch_backend.logical_tensor(mutated.gate_projection).add_(1.0)
        mutation_error = capture_kernel_error(
            lambda: silu_backward(mutated, gradient, execution_scope)
        )
        valid, gradient, execution_scope = _forward(monkeypatch)
        forged = object.__new__(SiluForwardCache)
        object.__setattr__(forged, "_binding", valid._binding)
        object.__setattr__(forged, "_gate_projection", valid.gate_projection)

        # When: copied authority attempts to consume the genuine binding
        forgery_error = capture_kernel_error(
            lambda: silu_backward(forged, gradient, execution_scope)
        )

        # Then: mutation epoch and exact cache-object identity both remain binding
        assert mutation_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert forgery_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert silu_backward(valid, gradient, execution_scope).input_gradient is not None

    def should_preserve_cache_after_shape_refusal_but_consume_a_failed_launch(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a valid cache, one wrong shape, and a later synthetic kernel failure
        cache, gradient, execution_scope = _forward(monkeypatch)
        shape_error = capture_kernel_error(
            lambda: silu_backward(cache, view([1.0]), execution_scope)
        )
        monkeypatch.setattr(
            support,
            "load_kernel_module",
            lambda: FakeActivationModule(fail_operation="silu_backward"),
        )

        # When: the validated invocation is claimed and its device launch fails
        launch_error = capture_kernel_error(lambda: silu_backward(cache, gradient, execution_scope))
        replay_error = capture_kernel_error(lambda: silu_backward(cache, gradient, execution_scope))

        # Then: caller validation is retryable, while a claimed execution attempt is not
        assert shape_error.code is KernelErrorCode.SHAPE_MISMATCH
        assert launch_error.code is KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert replay_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_consume_cache_when_backward_fails_its_strict_flag(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: valid retained state and a backward launch reporting nonfinite arithmetic
        cache, gradient, execution_scope = _forward(monkeypatch)
        monkeypatch.setattr(
            support,
            "load_kernel_module",
            lambda: FakeActivationModule(nonfinite_operation="silu_backward"),
        )

        # When: strict refusal occurs after the one-use claim
        strict_error = capture_kernel_error(lambda: silu_backward(cache, gradient, execution_scope))
        replay_error = capture_kernel_error(lambda: silu_backward(cache, gradient, execution_scope))

        # Then: neither a partial output nor repeat execution can be obtained
        assert strict_error.code is KernelErrorCode.NONFINITE
        assert replay_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
