"""Given/When/Then boundary and lifecycle tests for Triton softmax loss."""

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
    SoftmaxCrossEntropyForwardCache,
    softmax_cross_entropy_forward,
)
from kamerton_triton.kernels.softmax_cross_entropy import _softmax_cross_entropy_support as support
from tests.kernels.kernel_view_test_support import rank_one_view, rank_two_view, view
from tests.kernels.softmax_cross_entropy.softmax_cross_entropy_test_support import (
    FakeSoftmaxCrossEntropyModule,
    capture_kernel_error,
    install_fake_route,
    scope,
)

_CONTIGUOUS = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
_RANK_ONE_VIEW_CLASSES = (
    _CONTIGUOUS,
    TensorViewClass.OFFSET_CONTIGUOUS,
    TensorViewClass.STRIDED_NONCONTIGUOUS,
)


def _capture_publications(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    published: list[object] = []
    original = torch_backend.admit_contiguous_tensor

    def publish(tensor: object) -> TensorView:
        published.append(tensor)
        return original(tensor)

    monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", publish)
    return published


class WhenSoftmaxCrossEntropyInputsViolateTheClosedContract:
    @pytest.mark.parametrize(
        ("logits", "class_index", "expected"),
        [
            pytest.param(
                lambda: view([1.0, 2.0]),
                lambda: view([0], dtype=torch.uint32),
                KernelErrorCode.RANK_MISMATCH,
                id="logits_rank_one",
            ),
            pytest.param(
                lambda: view([[1.0, 2.0]]),
                lambda: view([[0]], dtype=torch.uint32),
                KernelErrorCode.RANK_MISMATCH,
                id="class_index_rank_two",
            ),
            pytest.param(
                lambda: view([[1.0, 2.0], [3.0, 4.0]]),
                lambda: view([0], dtype=torch.uint32),
                KernelErrorCode.DIMENSION_MISMATCH,
                id="batch_dimension",
            ),
            pytest.param(
                lambda: view([[1.0, 2.0]], dtype=torch.float16),
                lambda: view([0], dtype=torch.uint32),
                KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE,
                id="fp16_logits",
            ),
            pytest.param(
                lambda: view([[1.0, 2.0]]),
                lambda: view([0], dtype=torch.uint64),
                KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE,
                id="wide_class_index",
            ),
        ],
    )
    def should_reject_rank_dimension_and_dtype_before_device_dispatch(
        self,
        logits: Callable[[], TensorView],
        class_index: Callable[[], TensorView],
        expected: KernelErrorCode,
    ) -> None:
        # Given: one pair outside the frozen rank, dimension, or dtype relation
        # When: the direct forward boundary authenticates and classifies it
        error = capture_kernel_error(
            lambda: softmax_cross_entropy_forward(logits(), class_index(), scope())
        )

        # Then: structural refusal wins over unavailable CPU execution
        assert error.code is expected

    def should_refuse_cpu_and_framework_autograd_routes(self) -> None:
        # Given: ordinary CPU tensors and an independent autograd-requesting logits view
        class_index = view([0], dtype=torch.uint32)

        # When: each reaches the manual-core device boundary
        cpu_error = capture_kernel_error(
            lambda: softmax_cross_entropy_forward(view([[1.0]]), class_index, scope())
        )
        autograd_error = capture_kernel_error(
            lambda: softmax_cross_entropy_forward(
                view([[1.0]], requires_grad=True),
                class_index,
                scope(),
            )
        )

        # Then: neither CPU numerics nor framework differentiation is substituted
        assert cpu_error.code is KernelErrorCode.GPU_DEVICE_UNAVAILABLE
        assert autograd_error.code is KernelErrorCode.AUTOGRAD_TENSOR_UNSUPPORTED

    def should_refuse_device_mismatch_before_runtime_resolution(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: admitted operands whose backend device identities do not match
        monkeypatch.setattr(torch_backend, "same_device", lambda _left, _right: False)

        # When: the monomorphic execution route is resolved
        error = capture_kernel_error(
            lambda: softmax_cross_entropy_forward(
                view([[1.0]]),
                view([0], dtype=torch.uint32),
                scope(),
            )
        )

        # Then: device identity is typed before capability or runtime observation
        assert error.code is KernelErrorCode.DEVICE_MISMATCH

    def should_translate_output_extent_overflow_to_the_operator_error(self) -> None:
        # Given: a mathematically rank-two output outside unsigned-64 element extent
        # When: the softmax-specific extent boundary checks the product
        error = capture_kernel_error(lambda: support.require_extent((2**64 - 1, 2)))

        # Then: no allocation or truncated launch size can follow
        assert error.code is KernelErrorCode.EXTENT_OVERFLOW

    def should_translate_an_absent_runtime_to_typed_refusal(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: synthetically executable storage without a discoverable Triton runtime
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

        # When: the operation resolves its project-owned device IR
        error = capture_kernel_error(
            lambda: softmax_cross_entropy_forward(
                view([[1.0]]),
                view([0], dtype=torch.uint32),
                scope(),
            )
        )

        # Then: runtime absence cannot select a second numerical framework
        assert error.code is KernelErrorCode.TRITON_RUNTIME_UNAVAILABLE


class WhenSoftmaxCrossEntropyForwardPublishesThroughTheTypedBoundary:
    @pytest.mark.parametrize(
        "mutated_role", ["logits", "class_index"], ids=["logits", "class_index"]
    )
    def should_reauthenticate_rebound_metadata_before_dispatch_or_publication(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mutated_role: str,
    ) -> None:
        # Given: one admitted operand whose live Torch shape changes afterward
        module = install_fake_route(monkeypatch)
        logits = view([[1.0, 2.0]])
        class_index = view([0], dtype=torch.uint32)
        mutated = logits if mutated_role == "logits" else class_index
        torch_backend.logical_tensor(mutated).resize_(4)
        published = _capture_publications(monkeypatch)

        # When: descriptor-derived addressing first reauthenticates the binding
        with pytest.raises(TensorViewError) as captured:
            softmax_cross_entropy_forward(logits, class_index, scope())

        # Then: stale metadata reaches neither preflight nor public admission
        assert captured.value.code is TensorViewErrorCode.SHAPE_MISMATCH
        assert module._validate_class_index_kernel.grids == []
        assert module._softmax_cross_entropy_forward_row_kernel.grids == []
        assert published == []

    def should_publish_fresh_typed_outputs_cache_and_ordered_geometry(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a valid bf16 route with two rows and three classes
        module = install_fake_route(monkeypatch)
        logits = view([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.bfloat16)
        class_index = view([2, 0], dtype=torch.uint32)

        # When: target preflight, row computation, and scalar finalization succeed
        result = softmax_cross_entropy_forward(logits, class_index, scope())

        # Then: the two outputs are fresh, typed, exact-cache-bound, and privately ordered
        assert result.loss.descriptor.rank == 0
        assert result.loss.descriptor.element_dtype is ElementDataType.FP32
        assert result.softmax_probability.descriptor.shape_dimensions == (2, 3)
        assert result.softmax_probability.descriptor.element_dtype is ElementDataType.FP32
        identities = {
            result.loss.descriptor.storage_identity,
            result.softmax_probability.descriptor.storage_identity,
        }
        assert len(identities) == 2
        assert logits.descriptor.storage_identity not in identities
        assert class_index.descriptor.storage_identity not in identities
        assert type(result.cache) is SoftmaxCrossEntropyForwardCache
        assert result.cache.softmax_probability is result.softmax_probability
        assert result.cache.class_index is class_index
        assert module._validate_class_index_kernel.grids == [(2,)]
        assert module._softmax_cross_entropy_forward_row_kernel.grids == [(2,)]
        assert module._softmax_cross_entropy_loss_finalize_kernel.grids == [(1,)]
        assert module.operations == [
            "clear",
            "class_validation",
            "clear",
            "forward_row",
            "loss_finalize",
        ]

    @pytest.mark.parametrize(
        "logits_view_class",
        tuple(TensorViewClass),
        ids=["contiguous", "permuted", "offset", "strided"],
    )
    def should_observe_every_rank_two_layout_without_materialization(
        self,
        monkeypatch: pytest.MonkeyPatch,
        logits_view_class: TensorViewClass,
    ) -> None:
        # Given: logits represented by one exact LAYOUT-001 rank-two class
        install_fake_route(monkeypatch)
        logits = rank_two_view(
            [1.0, 2.0, 3.0, 4.0],
            (2, 2),
            logits_view_class,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )

        # When: descriptor addressing is passed through the fake launch boundary
        result = softmax_cross_entropy_forward(
            logits,
            view([0, 1], dtype=torch.uint32),
            scope(),
        )

        # Then: no implicit materialization changes the observed input class
        assert result.logits_view_class is logits_view_class
        assert result.materialization_record_count == 0

    @pytest.mark.parametrize(
        "class_index_view_class", _RANK_ONE_VIEW_CLASSES, ids=["contiguous", "offset", "strided"]
    )
    def should_observe_each_representable_target_layout(
        self,
        monkeypatch: pytest.MonkeyPatch,
        class_index_view_class: TensorViewClass,
    ) -> None:
        # Given: uint32 targets represented by a lawful rank-one layout class
        install_fake_route(monkeypatch)
        class_index = rank_one_view(
            [0.0, 1.0],
            class_index_view_class,
            dtype=torch.uint32,
            device=torch.device("cpu"),
        )

        # When: the target is preflighted through descriptor-derived addressing
        result = softmax_cross_entropy_forward(
            view([[1.0, 2.0], [3.0, 4.0]]),
            class_index,
            scope(),
        )

        # Then: each representable target layout remains direct and observable
        assert result.class_index_view_class is class_index_view_class
        assert result.materialization_record_count == 0

    def should_stop_before_numerics_and_publication_for_an_invalid_class(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: target preflight reports a value outside output_width
        module = install_fake_route(
            monkeypatch,
            FakeSoftmaxCrossEntropyModule(invalid_class=True),
        )
        published = _capture_publications(monkeypatch)

        # When: forward checks the private integer status flag
        error = capture_kernel_error(
            lambda: softmax_cross_entropy_forward(
                view([[1.0, 2.0]]),
                view([2], dtype=torch.uint32),
                scope(),
            )
        )

        # Then: no floating kernel, output, or cache crosses the boundary
        assert error.code is KernelErrorCode.CLASS_INDEX_OUT_OF_RANGE
        assert module._softmax_cross_entropy_forward_row_kernel.grids == []
        assert module._softmax_cross_entropy_loss_finalize_kernel.grids == []
        assert published == []

    @pytest.mark.parametrize(
        "nonfinite_operation",
        ["forward_row", "loss_finalize"],
        ids=["forward_row", "loss_finalize"],
    )
    def should_publish_nothing_after_a_private_strict_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
        nonfinite_operation: str,
    ) -> None:
        # Given: one private floating stage reports nonfinite arithmetic
        install_fake_route(
            monkeypatch,
            FakeSoftmaxCrossEntropyModule(nonfinite_operation=nonfinite_operation),
        )
        published = _capture_publications(monkeypatch)

        # When: forward reaches the corresponding strict barrier
        error = capture_kernel_error(
            lambda: softmax_cross_entropy_forward(
                view([[1.0, 2.0]]),
                view([0], dtype=torch.uint32),
                scope(),
            )
        )

        # Then: partial probabilities, row losses, and scalar loss remain private
        assert error.code is KernelErrorCode.NONFINITE
        assert published == []
