"""Given/When/Then boundary and cache-lifecycle tests for Triton SwiGLU."""

from __future__ import annotations

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.kernels import (
    KernelErrorCode,
    SwiGluForwardCache,
    silu_forward,
    swiglu_backward,
    swiglu_forward,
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
) -> tuple[SwiGluForwardCache, TensorView]:
    install_fake_route(monkeypatch)
    result = swiglu_forward(
        view([[1.0, 2.0], [3.0, 4.0]]),
        view([[0.5, -0.5], [1.5, -1.5]]),
        scope(),
    )
    return result.cache, view([[1.0, 1.0], [1.0, 1.0]])


class WhenSwiGluInputsViolateTheClosedContract:
    @pytest.mark.parametrize(
        "changed_role",
        [
            pytest.param("up_projection", id="up_projection_rank"),
            pytest.param("gate_projection", id="gate_projection_rank"),
        ],
    )
    def should_reject_wrong_rank_before_device_dispatch(self, changed_role: str) -> None:
        # Given: one rank-one role alongside one valid rank-two operand
        up_projection = view([[1.0, 2.0]])
        gate_projection = view([[0.5, -0.5]])
        if changed_role == "up_projection":
            up_projection = view([1.0, 2.0])
        else:
            gate_projection = view([0.5, -0.5])

        # When: SwiGLU validates its fixed matrix roles
        error = capture_kernel_error(
            lambda: swiglu_forward(up_projection, gate_projection, scope())
        )

        # Then: rank mismatch remains distinct from dimension and capability errors
        assert error.code is KernelErrorCode.RANK_MISMATCH

    def should_reject_dimension_and_dtype_mismatches_before_dispatch(self) -> None:
        # Given: first an incompatible shape, then a mixed fp32/bf16 storage route
        up_projection = view([[1.0, 2.0]])
        dimension_error = capture_kernel_error(
            lambda: swiglu_forward(up_projection, view([[1.0]]), scope())
        )
        mixed_gate = view([[1.0, 2.0]], dtype=torch.bfloat16)

        # When: the mixed route is selected
        dtype_error = capture_kernel_error(
            lambda: swiglu_forward(up_projection, mixed_gate, scope())
        )

        # Then: both closed-contract errors precede the unavailable CPU device
        assert dimension_error.code is KernelErrorCode.DIMENSION_MISMATCH
        assert dtype_error.code is KernelErrorCode.DTYPE_MISMATCH

    def should_refuse_cpu_and_autograd_routes_without_fallback(self) -> None:
        # Given: valid CPU operands and a separate autograd-requesting up projection
        gate_projection = view([[0.5, -0.5]])
        cpu_error = capture_kernel_error(
            lambda: swiglu_forward(view([[1.0, 2.0]]), gate_projection, scope())
        )
        autograd_up = view([[1.0, 2.0]], requires_grad=True)

        # When: the framework-owned derivative route is requested
        autograd_error = capture_kernel_error(
            lambda: swiglu_forward(autograd_up, gate_projection, scope())
        )

        # Then: neither case invokes Torch numerics or silently changes backend
        assert cpu_error.code is KernelErrorCode.GPU_DEVICE_UNAVAILABLE
        assert autograd_error.code is KernelErrorCode.AUTOGRAD_TENSOR_UNSUPPORTED


class WhenSwiGluForwardPublishesThroughTheTypedBoundary:
    def should_publish_fresh_bf16_output_and_retain_both_exact_inputs(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: two shape-compatible bf16 operands and a deterministic fake route
        module = install_fake_route(monkeypatch)
        up_projection = view([[1.0, 2.0]], dtype=torch.bfloat16)
        gate_projection = view([[0.5, -0.5]], dtype=torch.bfloat16)

        # When: forward completes its private multiplication store
        result = swiglu_forward(up_projection, gate_projection, scope())

        # Then: the compute-mode output is fresh and its cache binds both exact operands
        assert type(result.cache) is SwiGluForwardCache
        assert result.gated_activation.descriptor.element_dtype is ElementDataType.BF16
        assert result.cache.up_projection is up_projection
        assert result.cache.gate_projection is gate_projection
        assert result.gated_activation.descriptor.storage_identity not in {
            up_projection.descriptor.storage_identity,
            gate_projection.descriptor.storage_identity,
        }
        assert module._swiglu_forward_kernel.grids == [(1,)]

    def should_publish_nothing_when_private_arithmetic_is_nonfinite(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a completed private store whose integer failure flag is set
        install_fake_route(
            monkeypatch,
            FakeActivationModule(nonfinite_operation="swiglu_forward"),
        )
        published: list[object] = []
        original = torch_backend.admit_contiguous_tensor

        def publish(tensor: object) -> TensorView:
            published.append(tensor)
            return original(tensor)

        monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", publish)

        # When: forward reaches the strict publication barrier
        error = capture_kernel_error(lambda: swiglu_forward(view([[1.0]]), view([[1.0]]), scope()))

        # Then: neither the result nor a cache becomes observable
        assert error.code is KernelErrorCode.NONFINITE
        assert published == []


class WhenSwiGluBackwardAuthenticatesItsForwardCache:
    def should_reject_a_silu_cache_even_with_the_same_scope_and_shape(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: valid state from the neighboring operator with identical scope and dimensions
        install_fake_route(monkeypatch)
        wrong_cache = silu_forward(view([[1.0, 2.0]]), scope()).cache
        gradient = view([[1.0, 1.0]])

        # When: SwiGLU backward receives another operator's private invocation authority
        error = capture_kernel_error(
            lambda: swiglu_backward(
                wrong_cache,  # type: ignore[arg-type]  # negative control: foreign cache authority
                gradient,
                scope(),
            )
        )

        # Then: cache authority is operator-bound rather than scope-token-only
        assert error.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_reject_foreign_scope_and_replay_but_allow_the_matching_first_use(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one current cache and a compatible result gradient
        cache, gradient = _forward(monkeypatch)

        # When: a foreign batch tries before the matching scope, then replay follows success
        foreign_error = capture_kernel_error(
            lambda: swiglu_backward(cache, gradient, scope("foreign_batch"))
        )
        completed = swiglu_backward(cache, gradient, scope())
        replay_error = capture_kernel_error(lambda: swiglu_backward(cache, gradient, scope()))

        # Then: failed authentication is retryable, while completed authority is one-use
        assert foreign_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert completed.up_projection_gradient.descriptor.shape_dimensions == (2, 2)
        assert replay_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_reject_mutated_or_forged_retained_state(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one mutated retained gate and an exact-field copy of another valid cache
        mutated, gradient = _forward(monkeypatch)
        torch_backend.logical_tensor(mutated.gate_projection).mul_(2.0)
        mutation_error = capture_kernel_error(lambda: swiglu_backward(mutated, gradient, scope()))
        valid, gradient = _forward(monkeypatch)
        forged = object.__new__(SwiGluForwardCache)
        object.__setattr__(forged, "_binding", valid._binding)
        object.__setattr__(forged, "_up_projection", valid.up_projection)
        object.__setattr__(forged, "_gate_projection", valid.gate_projection)

        # When: the copied object presents the original private binding
        forgery_error = capture_kernel_error(lambda: swiglu_backward(forged, gradient, scope()))

        # Then: mutation generation and exact cache object identity remain authenticated
        assert mutation_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert forgery_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert swiglu_backward(valid, gradient, scope()).gate_gradient is not None

    def should_keep_cache_after_dimension_refusal_but_consume_failed_execution(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one valid cache, an invalid gradient, and a later failing device route
        cache, gradient = _forward(monkeypatch)
        dimension_error = capture_kernel_error(
            lambda: swiglu_backward(cache, view([[1.0]]), scope())
        )
        monkeypatch.setattr(
            support,
            "load_kernel_module",
            lambda: FakeActivationModule(fail_operation="swiglu_backward"),
        )

        # When: valid caller data reaches and claims the execution attempt
        launch_error = capture_kernel_error(lambda: swiglu_backward(cache, gradient, scope()))
        replay_error = capture_kernel_error(lambda: swiglu_backward(cache, gradient, scope()))

        # Then: caller correction is allowed, but execution failure cannot reuse forward state
        assert dimension_error.code is KernelErrorCode.DIMENSION_MISMATCH
        assert launch_error.code is KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert replay_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_withhold_both_outputs_and_consume_cache_after_strict_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a backward launch that stores both private gradients then reports failure
        cache, gradient = _forward(monkeypatch)
        monkeypatch.setattr(
            support,
            "load_kernel_module",
            lambda: FakeActivationModule(nonfinite_operation="swiglu_backward"),
        )
        published: list[object] = []
        original = torch_backend.admit_contiguous_tensor

        def publish(tensor: object) -> TensorView:
            published.append(tensor)
            return original(tensor)

        monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", publish)

        # When: strict validation refuses and the same cache is retried
        strict_error = capture_kernel_error(lambda: swiglu_backward(cache, gradient, scope()))
        replay_error = capture_kernel_error(lambda: swiglu_backward(cache, gradient, scope()))

        # Then: publication is atomic across both outputs and invocation state stays consumed
        assert strict_error.code is KernelErrorCode.NONFINITE
        assert replay_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert published == []

    def should_publish_two_fresh_mutually_nonaliasing_gradients(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one matching cache and deterministic complete fake launch
        cache, gradient = _forward(monkeypatch)

        # When: backward publishes both declared stored-product gradients
        result = swiglu_backward(cache, gradient, scope())

        # Then: sibling outputs and every borrowed input have distinct storage identities
        output_identities = {
            result.up_projection_gradient.descriptor.storage_identity,
            result.gate_gradient.descriptor.storage_identity,
        }
        input_identities = {
            cache.up_projection.descriptor.storage_identity,
            cache.gate_projection.descriptor.storage_identity,
            gradient.descriptor.storage_identity,
        }
        assert len(output_identities) == 2
        assert output_identities.isdisjoint(input_identities)
