"""Given/When/Then cache and backward tests for Triton softmax loss."""

from __future__ import annotations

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
    SoftmaxCrossEntropyForwardCache,
    softmax_cross_entropy_backward,
    softmax_cross_entropy_forward,
)
from kamerton_triton.kernels.softmax_cross_entropy import _softmax_cross_entropy_support as support
from tests.kernels.kernel_view_test_support import view
from tests.kernels.softmax_cross_entropy.softmax_cross_entropy_test_support import (
    FakeSoftmaxCrossEntropyModule,
    capture_kernel_error,
    install_fake_route,
    offset_scalar,
    scope,
)

_CONTIGUOUS = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR


class WhenSoftmaxCacheRetainsItsGradientDType:
    def should_refuse_dtype_substitution_before_launch_or_consumption(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a valid FP32 forward cache whose retained gradient dtype is replaced
        cache, gradient, execution_scope = _forward(monkeypatch)
        with pytest.raises(
            RuntimeError, match=r"^softmax-cross-entropy cache binding was already sealed$"
        ):
            cache._binding.bind(object())
        assert cache._binding._cache is cache
        assert cache.logits_dtype is ElementDataType.FP32
        object.__setattr__(cache, "_logits_dtype", ElementDataType.BF16)
        module = install_fake_route(monkeypatch)

        # When: backward authenticates the producer-owned dtype independently of statistics
        error = capture_kernel_error(
            lambda: softmax_cross_entropy_backward(cache, gradient, execution_scope)
        )
        object.__setattr__(cache, "_logits_dtype", ElementDataType.FP32)
        retry = softmax_cross_entropy_backward(cache, gradient, execution_scope)

        # Then: the forged route dispatched nothing and the original cache remained retryable
        assert error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert module._softmax_cross_entropy_backward_kernel.grids == [(4,)]
        assert retry.logits_gradient.descriptor.element_dtype is ElementDataType.FP32


def _forward(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[SoftmaxCrossEntropyForwardCache, TensorView, KernelExecutionScope]:
    install_fake_route(monkeypatch)
    execution_scope = scope()
    result = softmax_cross_entropy_forward(
        view([[1.0, 2.0], [3.0, 4.0]]),
        view([0, 1], dtype=torch.uint32),
        execution_scope,
    )
    return result.cache, view(1.0), execution_scope


def _capture_publications(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    published: list[object] = []
    original = torch_backend.admit_contiguous_tensor

    def publish(tensor: object) -> TensorView:
        published.append(tensor)
        return original(tensor)

    monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", publish)
    return published


class WhenSoftmaxCrossEntropyBackwardAuthenticatesItsForwardCache:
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
        # Given: one valid cache and a malformed caller-controlled gradient
        cache, valid_gradient, execution_scope = _forward(monkeypatch)

        # When: malformed validation fails before claim and a corrected call retries
        error = capture_kernel_error(
            lambda: softmax_cross_entropy_backward(
                cache,
                invalid_gradient(),
                execution_scope,
            )
        )
        completed = softmax_cross_entropy_backward(cache, valid_gradient, execution_scope)

        # Then: exact rank/dtype refusal leaves the one-use authority available
        assert error.code in {
            KernelErrorCode.RANK_MISMATCH,
            KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE,
        }
        assert completed.logits_gradient.descriptor.shape_dimensions == (2, 2)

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

        # When: live caller authentication fails and an offset scalar retries
        with pytest.raises(TensorViewError) as captured:
            softmax_cross_entropy_backward(cache, gradient, execution_scope)
        completed = softmax_cross_entropy_backward(
            cache,
            offset_scalar(1.0),
            execution_scope,
        )

        # Then: the invalid call dispatches nothing and does not spend cache authority
        assert captured.value.code is TensorViewErrorCode.STORAGE_IDENTITY_MISMATCH
        assert module._softmax_cross_entropy_backward_kernel.grids == [(4,)]
        assert completed.loss_gradient_view_class is TensorViewClass.OFFSET_CONTIGUOUS

    @pytest.mark.parametrize(
        "mutated_role", ["softmax_probability", "class_index"], ids=["probability", "class_index"]
    )
    def should_map_rebound_retained_storage_to_stale_before_caller_checks(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mutated_role: str,
    ) -> None:
        # Given: cached storage changed under its view and caller gradient has wrong rank
        cache, _gradient, execution_scope = _forward(monkeypatch)
        retained_view = getattr(cache, mutated_role)
        retained = torch_backend.logical_tensor(retained_view).untyped_storage()
        retained.resize_(retained.nbytes() * 2)
        module = install_fake_route(monkeypatch)
        published = _capture_publications(monkeypatch)

        # When: retained binding reauthentication immediately follows cache authentication
        error = capture_kernel_error(
            lambda: softmax_cross_entropy_backward(cache, view([1.0]), execution_scope)
        )

        # Then: stale cache wins without validating or consuming caller state
        assert error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert module._validate_class_index_kernel.grids == []
        assert module._softmax_cross_entropy_backward_kernel.grids == []
        assert published == []

    @pytest.mark.parametrize(
        "foreign_scope",
        [
            pytest.param(scope("foreign_batch"), id="batch_identity"),
            pytest.param(
                KernelExecutionScope("softmax_cross_entropy_batch", "8" * 64),
                id="parameter_generation",
            ),
        ],
    )
    def should_reject_foreign_scope_and_replay_without_losing_valid_authority(
        self,
        monkeypatch: pytest.MonkeyPatch,
        foreign_scope: KernelExecutionScope,
    ) -> None:
        # Given: one unconsumed exact cache
        cache, gradient, execution_scope = _forward(monkeypatch)

        # When: foreign authority tries, exact authority succeeds, then replay follows
        foreign_error = capture_kernel_error(
            lambda: softmax_cross_entropy_backward(cache, gradient, foreign_scope)
        )
        softmax_cross_entropy_backward(cache, gradient, execution_scope)
        replay_error = capture_kernel_error(
            lambda: softmax_cross_entropy_backward(cache, gradient, execution_scope)
        )

        # Then: authentication failures are retryable and successful use is singular
        assert foreign_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert replay_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    @pytest.mark.parametrize(
        "mutated_role", ["softmax_probability", "class_index"], ids=["probability", "class_index"]
    )
    def should_reject_mutation_and_exact_field_forgery(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mutated_role: str,
    ) -> None:
        # Given: one mutated retained output and one copied private-field forgery
        mutated, gradient, execution_scope = _forward(monkeypatch)
        torch_backend.logical_tensor(getattr(mutated, mutated_role)).fill_(0)
        mutation_error = capture_kernel_error(
            lambda: softmax_cross_entropy_backward(mutated, gradient, execution_scope)
        )
        valid, gradient, execution_scope = _forward(monkeypatch)
        forged = object.__new__(SoftmaxCrossEntropyForwardCache)
        object.__setattr__(forged, "_binding", valid._binding)
        object.__setattr__(forged, "_softmax_probability", valid.softmax_probability)
        object.__setattr__(forged, "_class_index", valid.class_index)

        # When: copied authority attempts to consume the genuine binding
        forgery_error = capture_kernel_error(
            lambda: softmax_cross_entropy_backward(forged, gradient, execution_scope)
        )

        # Then: mutation generation and exact cache identity are both authenticated
        assert mutation_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert forgery_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert softmax_cross_entropy_backward(valid, gradient, execution_scope) is not None

    @pytest.mark.parametrize(
        ("module", "expected"),
        [
            pytest.param(
                FakeSoftmaxCrossEntropyModule(invalid_class=True),
                KernelErrorCode.CLASS_INDEX_OUT_OF_RANGE,
                id="target_preflight",
            ),
            pytest.param(
                FakeSoftmaxCrossEntropyModule(fail_operation="backward"),
                KernelErrorCode.KERNEL_EXECUTION_FAILED,
                id="launch_failure",
            ),
            pytest.param(
                FakeSoftmaxCrossEntropyModule(nonfinite_operation="backward"),
                KernelErrorCode.NONFINITE,
                id="strict_failure",
            ),
        ],
    )
    def should_consume_cache_after_private_execution_begins(
        self,
        monkeypatch: pytest.MonkeyPatch,
        module: FakeSoftmaxCrossEntropyModule,
        expected: KernelErrorCode,
    ) -> None:
        # Given: valid state and one failure after the atomic lifecycle claim
        cache, gradient, execution_scope = _forward(monkeypatch)
        monkeypatch.setattr(support, "load_kernel_module", lambda: module)
        published = _capture_publications(monkeypatch)

        # When: private execution fails and replay presents the same authority
        execution_error = capture_kernel_error(
            lambda: softmax_cross_entropy_backward(cache, gradient, execution_scope)
        )
        replay_error = capture_kernel_error(
            lambda: softmax_cross_entropy_backward(cache, gradient, execution_scope)
        )

        # Then: target, launch, and strict failures cannot expose or replay a gradient
        assert execution_error.code is expected
        assert replay_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert published == []

    @pytest.mark.parametrize(
        "loss_gradient", [-2.0, 0.0, 2**-149], ids=["negative", "zero", "subnormal"]
    )
    def should_accept_every_finite_scalar_class_and_publish_one_fresh_gradient(
        self,
        monkeypatch: pytest.MonkeyPatch,
        loss_gradient: float,
    ) -> None:
        # Given: an exact cache and a negative, zero, or subnormal finite fp32 scalar
        cache, _gradient, execution_scope = _forward(monkeypatch)

        # When: backward validates then privately executes the scalar route
        completed = softmax_cross_entropy_backward(
            cache,
            offset_scalar(loss_gradient),
            execution_scope,
        )

        # Then: the result is fresh, compute-mode, canonical contiguous storage
        assert completed.logits_gradient.descriptor.element_dtype is ElementDataType.FP32
        assert completed.logits_gradient.descriptor.storage_identity not in {
            cache.softmax_probability.descriptor.storage_identity,
            cache.class_index.descriptor.storage_identity,
        }
        assert completed.logits_gradient.view_class is _CONTIGUOUS
