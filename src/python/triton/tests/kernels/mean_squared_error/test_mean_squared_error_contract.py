"""Given/When/Then boundary and lifecycle tests for Triton mean-squared error."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    ElementDataType,
    TensorView,
    TensorViewClass,
    TensorViewError,
    TensorViewErrorCode,
)
from kamerton_triton.kernels import (
    KernelErrorCode,
    KernelExecutionScope,
    MeanSquaredErrorForwardCache,
    mean_squared_error_backward,
    mean_squared_error_forward,
)
from kamerton_triton.kernels.mean_squared_error import _mean_squared_error_support as support
from tests.kernels.kernel_view_test_support import view
from tests.kernels.mean_squared_error.mean_squared_error_test_support import (
    FakeMeanSquaredErrorModule,
    capture_kernel_error,
    install_fake_route,
    offset_scalar,
    scope,
)


def _forward(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MeanSquaredErrorForwardCache, TensorView, KernelExecutionScope]:
    install_fake_route(monkeypatch)
    execution_scope = scope()
    result = mean_squared_error_forward(
        view([[1.0, 2.0], [3.0, 4.0]]),
        view([[0.0, 1.0], [2.0, 3.0]]),
        execution_scope,
    )
    return result.cache, view(1.0), execution_scope


def _capture_publications(
    monkeypatch: pytest.MonkeyPatch,
) -> list[object]:
    published: list[object] = []
    original = torch_backend.admit_contiguous_tensor

    def publish(tensor: object) -> TensorView:
        published.append(tensor)
        return original(tensor)

    monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", publish)
    return published


class WhenMeanSquaredErrorInputsViolateTheClosedContract:
    def should_reject_shape_mismatch_and_rank_zero_empty_shape_before_device_dispatch(
        self,
    ) -> None:
        # Given: one dimension mismatch and one same-shaped scalar pair
        prediction = view([[1.0, 2.0]])
        target = view([1.0, 2.0])

        # When: forward validates the frozen nonempty same-shape boundary
        shape_error = capture_kernel_error(
            lambda: mean_squared_error_forward(prediction, target, scope())
        )
        empty_error = capture_kernel_error(
            lambda: mean_squared_error_forward(view(1.0), view(1.0), scope())
        )

        # Then: structural identities precede unavailable-device observation
        assert shape_error.code is KernelErrorCode.SHAPE_MISMATCH
        assert empty_error.code is KernelErrorCode.EMPTY_SHAPE

    @pytest.mark.parametrize(
        ("prediction_dtype", "target_dtype", "expected"),
        [
            pytest.param(
                torch.float16,
                torch.float16,
                KernelErrorCode.UNSUPPORTED_ELEMENT_DTYPE,
                id="unsupported_fp16",
            ),
            pytest.param(
                torch.bfloat16,
                torch.float32,
                KernelErrorCode.DTYPE_MISMATCH,
                id="mixed_compute_storage",
            ),
        ],
    )
    def should_reject_unsupported_or_mixed_compute_storage_before_dispatch(
        self,
        prediction_dtype: torch.dtype,
        target_dtype: torch.dtype,
        expected: KernelErrorCode,
    ) -> None:
        # Given: operands outside one monomorphic fp32-or-bf16 route
        prediction = view([1.0], dtype=prediction_dtype)
        target = view([0.0], dtype=target_dtype)

        # When: compute storage is resolved
        error = capture_kernel_error(
            lambda: mean_squared_error_forward(prediction, target, scope())
        )

        # Then: the route fails without coercion or device dispatch
        assert error.code is expected

    def should_refuse_cpu_and_framework_autograd_routes(self) -> None:
        # Given: ordinary CPU storage and a second tensor requesting Torch autograd
        cpu_prediction = view([1.0])
        autograd_prediction = view([1.0], requires_grad=True)

        # When: each reaches the manual-core execution boundary
        cpu_error = capture_kernel_error(
            lambda: mean_squared_error_forward(cpu_prediction, view([0.0]), scope())
        )
        autograd_error = capture_kernel_error(
            lambda: mean_squared_error_forward(
                autograd_prediction,
                view([0.0]),
                scope(),
            )
        )

        # Then: neither CPU numerics nor framework differentiation substitutes for Triton
        assert cpu_error.code is KernelErrorCode.GPU_DEVICE_UNAVAILABLE
        assert autograd_error.code is KernelErrorCode.AUTOGRAD_TENSOR_UNSUPPORTED

    def should_translate_an_absent_runtime_to_typed_refusal(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: synthetic executable storage but no discoverable Triton runtime
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

        # When: forward resolves its dedicated project-owned device IR
        error = capture_kernel_error(
            lambda: mean_squared_error_forward(view([1.0]), view([0.0]), scope())
        )

        # Then: runtime absence cannot select CPU or framework numerics
        assert error.code is KernelErrorCode.TRITON_RUNTIME_UNAVAILABLE


class WhenMeanSquaredErrorForwardPublishesThroughTheTypedBoundary:
    @pytest.mark.parametrize(
        "mutated_role",
        (
            pytest.param("prediction", id="prediction"),
            pytest.param("target", id="target"),
        ),
    )
    def should_reauthenticate_rebound_metadata_before_dispatch_or_publication(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mutated_role: str,
    ) -> None:
        # Given: admitted operands where one live Torch shape changes after admission
        module = install_fake_route(monkeypatch)
        prediction = view([[1.0, 2.0]])
        target = view([[0.0, 1.0]])
        mutated = prediction if mutated_role == "prediction" else target
        torch_backend.logical_tensor(mutated).resize_(4)
        published = _capture_publications(monkeypatch)

        # When: forward authenticates the direct binding before descriptor reads
        with pytest.raises(TensorViewError) as captured:
            mean_squared_error_forward(prediction, target, scope())

        # Then: stale metadata cannot dispatch a kernel or cross the public boundary
        assert captured.value.code is TensorViewErrorCode.SHAPE_MISMATCH
        assert module._clear_flag_kernel.grids == []
        assert module._mean_squared_error_partial_kernel.grids == []
        assert published == []

    def should_publish_fresh_fp32_scalar_cache_and_fixed_reduction_geometry(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: 1,025 bf16 elements spanning two frozen first-stage blocks
        module = install_fake_route(monkeypatch)
        prediction = view([1.0] * 1025, dtype=torch.bfloat16)
        target = view([0.0] * 1025, dtype=torch.bfloat16)

        # When: both reduction stages finish behind the private strict barrier
        result = mean_squared_error_forward(prediction, target, scope())

        # Then: scalar dtype, ownership, exact cache, and deterministic grids are explicit
        assert result.loss.descriptor.rank == 0
        assert result.loss.descriptor.element_dtype is ElementDataType.FP32
        assert result.loss.descriptor.storage_identity not in {
            prediction.descriptor.storage_identity,
            target.descriptor.storage_identity,
        }
        assert type(result.cache) is MeanSquaredErrorForwardCache
        assert result.cache.prediction is prediction
        assert result.cache.target is target
        assert module._mean_squared_error_partial_kernel.grids == [(2,)]
        assert module._mean_squared_error_finalize_kernel.grids == [(1,)]

    def should_publish_nothing_when_private_reduction_reports_nonfinite(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: the final private stage sets the aggregate strict failure flag
        install_fake_route(
            monkeypatch,
            FakeMeanSquaredErrorModule(nonfinite_operation="forward_finalize"),
        )
        published = _capture_publications(monkeypatch)

        # When: forward reaches its publication barrier
        error = capture_kernel_error(
            lambda: mean_squared_error_forward(view([1.0]), view([0.0]), scope())
        )

        # Then: neither scalar result nor cache is observable
        assert error.code is KernelErrorCode.NONFINITE
        assert published == []


class WhenMeanSquaredErrorBackwardAuthenticatesItsForwardCache:
    @pytest.mark.parametrize(
        "invalid_gradient",
        [
            pytest.param(lambda: view([1.0]), id="rank_one"),
            pytest.param(lambda: view(1.0, dtype=torch.bfloat16), id="bf16_scalar"),
        ],
    )
    def should_preserve_cache_after_caller_gradient_refusal(
        self,
        monkeypatch: pytest.MonkeyPatch,
        invalid_gradient: Callable[[], TensorView],
    ) -> None:
        # Given: a valid forward cache and one invalid caller-controlled upstream gradient
        cache, valid_gradient, execution_scope = _forward(monkeypatch)
        with pytest.raises(
            RuntimeError, match=r"^mean-squared-error cache binding was already sealed$"
        ):
            cache._binding.bind(object())
        assert cache._binding._cache is cache

        # When: invalid validation fails before claim and a corrected caller retries
        error = capture_kernel_error(
            lambda: mean_squared_error_backward(
                cache,
                invalid_gradient(),
                execution_scope,
            )
        )
        completed = mean_squared_error_backward(cache, valid_gradient, execution_scope)

        # Then: rank/dtype refusal is typed and the exact cache remains usable once
        assert error.code in {
            KernelErrorCode.SHAPE_MISMATCH,
            KernelErrorCode.UNSUPPORTED_ELEMENT_DTYPE,
        }
        assert completed.prediction_gradient.descriptor.shape_dimensions == (2, 2)

    def should_reauthenticate_rebound_caller_storage_without_consuming_cache(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: valid retained state and a scalar rebound to another allocation
        cache, gradient, execution_scope = _forward(monkeypatch)
        replacement = torch.tensor(7.0, dtype=torch.float32)
        torch_backend.logical_tensor(gradient).set_(
            replacement.untyped_storage(),
            0,
            (),
            (),
        )
        module = install_fake_route(monkeypatch)

        # When: backward authenticates the caller binding, then a valid scalar retries
        with pytest.raises(TensorViewError) as captured:
            mean_squared_error_backward(cache, gradient, execution_scope)
        completed = mean_squared_error_backward(cache, offset_scalar(1.0), execution_scope)

        # Then: no invalid dispatch occurs and storage-offset scalar addressing is accepted
        assert captured.value.code is TensorViewErrorCode.STORAGE_IDENTITY_MISMATCH
        assert module._mean_squared_error_backward_kernel.grids == [(1,)]
        assert completed.prediction_gradient is not None
        assert completed.loss_gradient_view_class is TensorViewClass.OFFSET_CONTIGUOUS

    @pytest.mark.parametrize(
        "mutated_role",
        (
            pytest.param("prediction", id="prediction"),
            pytest.param("target", id="target"),
        ),
    )
    def should_map_retained_storage_rebinding_to_stale_before_caller_shape_checks(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mutated_role: str,
    ) -> None:
        # Given: retained storage changed beneath TensorView and a malformed caller gradient
        cache, _gradient, execution_scope = _forward(monkeypatch)
        retained_view = cache.prediction if mutated_role == "prediction" else cache.target
        retained = torch_backend.logical_tensor(retained_view).untyped_storage()
        retained.resize_(retained.nbytes() * 2)
        module = install_fake_route(monkeypatch)
        published = _capture_publications(monkeypatch)

        # When: cache-route reauthentication runs immediately after authority validation
        error = capture_kernel_error(
            lambda: mean_squared_error_backward(cache, view([1.0]), execution_scope)
        )

        # Then: retained staleness wins without consuming caller validation or dispatching
        assert error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert module._mean_squared_error_backward_kernel.grids == []
        assert published == []

    @pytest.mark.parametrize(
        "foreign_scope",
        [
            pytest.param(scope("foreign_batch"), id="batch_identity"),
            pytest.param(
                KernelExecutionScope("mean_squared_error_batch", "6" * 64),
                id="parameter_generation",
            ),
        ],
    )
    def should_reject_foreign_scope_and_replay_without_losing_valid_authority(
        self,
        monkeypatch: pytest.MonkeyPatch,
        foreign_scope: KernelExecutionScope,
    ) -> None:
        # Given: an unconsumed exact cache
        cache, gradient, execution_scope = _forward(monkeypatch)

        # When: foreign authority tries, matching authority succeeds, then replay follows
        foreign_error = capture_kernel_error(
            lambda: mean_squared_error_backward(cache, gradient, foreign_scope)
        )
        mean_squared_error_backward(cache, gradient, execution_scope)
        replay_error = capture_kernel_error(
            lambda: mean_squared_error_backward(cache, gradient, execution_scope)
        )

        # Then: failed authentication is retryable but successful consumption is one-use
        assert foreign_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert replay_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_reject_mutation_and_exact_field_forgery(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one mutated cache and a forgery copying a separate valid cache's private fields
        mutated, gradient, execution_scope = _forward(monkeypatch)
        torch_backend.logical_tensor(mutated.target).add_(1.0)
        mutation_error = capture_kernel_error(
            lambda: mean_squared_error_backward(mutated, gradient, execution_scope)
        )
        valid, gradient, execution_scope = _forward(monkeypatch)
        forged = object.__new__(MeanSquaredErrorForwardCache)
        object.__setattr__(forged, "_binding", valid._binding)
        object.__setattr__(forged, "_prediction", valid.prediction)
        object.__setattr__(forged, "_target", valid.target)

        # When: copied authority attempts to consume the genuine binding
        forgery_error = capture_kernel_error(
            lambda: mean_squared_error_backward(forged, gradient, execution_scope)
        )

        # Then: mutation epoch and exact cache-object identity are both bound
        assert mutation_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert forgery_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert mean_squared_error_backward(valid, gradient, execution_scope) is not None

    @pytest.mark.parametrize(
        ("module", "expected"),
        [
            pytest.param(
                FakeMeanSquaredErrorModule(fail_operation="backward"),
                KernelErrorCode.KERNEL_EXECUTION_FAILED,
                id="launch_failure",
            ),
            pytest.param(
                FakeMeanSquaredErrorModule(nonfinite_operation="backward"),
                KernelErrorCode.NONFINITE,
                id="strict_failure",
            ),
        ],
    )
    def should_consume_cache_after_private_execution_begins(
        self,
        monkeypatch: pytest.MonkeyPatch,
        module: FakeMeanSquaredErrorModule,
        expected: KernelErrorCode,
    ) -> None:
        # Given: valid state and a private execution that fails after the lifecycle claim
        cache, gradient, execution_scope = _forward(monkeypatch)
        monkeypatch.setattr(support, "load_kernel_module", lambda: module)
        published = _capture_publications(monkeypatch)

        # When: execution fails and replay tries the same authority
        execution_error = capture_kernel_error(
            lambda: mean_squared_error_backward(cache, gradient, execution_scope)
        )
        replay_error = capture_kernel_error(
            lambda: mean_squared_error_backward(cache, gradient, execution_scope)
        )

        # Then: no failed execution can be repeated from the one-use cache
        assert execution_error.code is expected
        assert replay_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert published == []
