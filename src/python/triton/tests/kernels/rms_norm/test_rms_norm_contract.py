"""Given/When/Then boundary and cache-lifecycle tests for Triton RMSNorm."""

from __future__ import annotations

import importlib
from collections.abc import Callable

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, NormalizedLayoutTransform, TensorView
from kamerton_triton.kernels import (
    KernelError,
    KernelErrorCode,
    KernelExecutionScope,
    RmsNormForwardCache,
    RmsNormForwardResult,
    rms_norm_backward,
    rms_norm_forward,
)
from kamerton_triton.kernels.rms_norm import _rms_norm_support as support
from tests.kernels.kernel_launch_test_support import FakeKernel

_GENERATION = "1" * 64


def _scope(batch_identity: str = "batch_0001") -> KernelExecutionScope:
    return KernelExecutionScope(batch_identity, _GENERATION)


def _view(values: object, *, dtype: torch.dtype = torch.float32) -> TensorView:
    tensor = torch.tensor(values, dtype=dtype)
    return torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(tensor.dim()),
    )


def _capture_kernel_error(action: Callable[[], object]) -> KernelError:
    try:
        action()
    except KernelError as error:
        return error
    raise AssertionError("expected RMSNorm execution to fail")


class _FakeRmsNormModule:
    def __init__(self, *, fail_backward: bool = False, nonfinite_forward: bool = False) -> None:
        def clear(flag: torch.Tensor) -> None:
            flag.fill_(0)

        def forward(*arguments: object, **keywords: object) -> None:
            normalized = arguments[3]
            mean_square = arguments[4]
            inverse = arguments[5]
            flag = arguments[6]
            assert isinstance(normalized, torch.Tensor)
            assert isinstance(flag, torch.Tensor)
            normalized.zero_()
            if keywords["retain_statistics"]:
                assert isinstance(mean_square, torch.Tensor)
                assert isinstance(inverse, torch.Tensor)
                mean_square.fill_(1.0)
                inverse.fill_(1.0)
            else:
                assert mean_square is None
                assert inverse is None
            if nonfinite_forward:
                flag.fill_(1)

        def input_gradient(*arguments: object, **_keywords: object) -> None:
            if fail_backward:
                raise RuntimeError("synthetic launch failure")
            output = arguments[4]
            assert isinstance(output, torch.Tensor)
            output.zero_()

        def scale_gradient(*arguments: object, **_keywords: object) -> None:
            output = arguments[3]
            assert isinstance(output, torch.Tensor)
            output.zero_()

        self._clear_flag_kernel = FakeKernel(clear)
        self._rms_norm_forward_kernel = FakeKernel(forward)
        self._rms_norm_input_gradient_kernel = FakeKernel(input_gradient)
        self._rms_norm_scale_gradient_kernel = FakeKernel(scale_gradient)


def _install_fake_route(
    monkeypatch: pytest.MonkeyPatch,
    module: _FakeRmsNormModule | None = None,
) -> _FakeRmsNormModule:
    selected = module or _FakeRmsNormModule()
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(support, "load_kernel_module", lambda: selected)
    return selected


def _forward(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[RmsNormForwardResult, TensorView, KernelExecutionScope]:
    _install_fake_route(monkeypatch)
    scope = _scope()
    gradient = _view([[1.0, 1.0], [1.0, 1.0]])
    result = rms_norm_forward(
        _view([[1.0, 2.0], [3.0, 4.0]]),
        _view([1.0, 1.0]),
        1.0e-6,
        scope,
    )
    return result, gradient, scope


class WhenRmsNormRowsCrossTheFixedTileBoundary:
    @pytest.mark.parametrize(
        "width",
        (
            pytest.param(1023, id="before-first-tile"),
            pytest.param(1024, id="exact-first-tile"),
            pytest.param(1025, id="after-first-tile"),
            pytest.param(2047, id="before-second-tile"),
            pytest.param(2049, id="after-second-tile"),
        ),
    )
    def should_keep_the_capped_chunk_extent_without_refusing_a_larger_row(self, width: int) -> None:
        # Given: row extents on either side of the existing 1024-column chunk cap.
        # When: host launch policy selects the extent consumed by the kernel's row loop.
        block_width = support.block_width_for_row(width)

        # Then: every row uses the same capped chunk; this is not device numerical evidence.
        assert block_width == 1024


class WhenRmsNormInputsViolateTheClosedContract:
    @pytest.mark.parametrize(
        "epsilon",
        [
            pytest.param(0.0, id="zero"),
            pytest.param(-1.0, id="negative"),
            pytest.param(float("inf"), id="infinite"),
            pytest.param(float("nan"), id="nan"),
            pytest.param(2.0**-150, id="rounds_to_fp32_zero"),
            pytest.param(True, id="boolean"),
        ],
    )
    def should_reject_invalid_epsilon_before_device_dispatch(self, epsilon: object) -> None:
        # Given: shape-compatible operands and an epsilon outside the fp32 route
        residual = _view([[1.0]])
        scale = _view([1.0])

        # When: the scalar is bound to the RMSNorm compute route
        error = _capture_kernel_error(
            lambda: rms_norm_forward(
                residual,
                scale,
                epsilon,  # type: ignore[arg-type]  # negative control: reject nonnumeric epsilon
                _scope(),
            )
        )

        # Then: invalid epsilon remains distinct from the unavailable CPU device
        assert error.code is KernelErrorCode.INVALID_EPSILON
        assert str(error) == "RMSNorm epsilon must be finite, positive, and representable in fp32"

    def should_reject_rank_and_dimension_mismatches_before_device_dispatch(self) -> None:
        # Given: one rank-one residual and then one incompatible scale width
        rank_invalid = _view([1.0, 2.0])
        matrix = _view([[1.0, 2.0]])

        # When: both malformed boundaries are evaluated
        rank_error = _capture_kernel_error(
            lambda: rms_norm_forward(rank_invalid, _view([1.0, 1.0]), 1.0e-6, _scope())
        )
        dimension_error = _capture_kernel_error(
            lambda: rms_norm_forward(matrix, _view([1.0]), 1.0e-6, _scope())
        )

        # Then: the exact structural error identities are preserved
        assert rank_error.code is KernelErrorCode.RANK_MISMATCH
        assert dimension_error.code is KernelErrorCode.DIMENSION_MISMATCH

    def should_refuse_cpu_storage_instead_of_using_framework_numerics(self) -> None:
        # Given: complete fp32 operands backed only by CPU storage
        residual = _view([[1.0]])
        scale = _view([1.0])

        # When: forward reaches the executable-device boundary
        error = _capture_kernel_error(lambda: rms_norm_forward(residual, scale, 1.0e-6, _scope()))

        # Then: no CPU numerical fallback substitutes for the Triton operation
        assert error.code is KernelErrorCode.GPU_DEVICE_UNAVAILABLE

    def should_reject_mixed_compute_storage_before_dispatch(self) -> None:
        # Given: a bf16 residual paired with an fp32 scale
        residual = _view([[1.0]], dtype=torch.bfloat16)
        scale = _view([1.0])

        # When: the operator resolves its monomorphic compute route
        monkeypatch_error = _capture_kernel_error(
            lambda: rms_norm_forward(residual, scale, 1.0e-6, _scope())
        )

        # Then: dtype mismatch precedes device capability observation
        assert monkeypatch_error.code is KernelErrorCode.DTYPE_MISMATCH


class WhenRmsNormForwardPublishesThroughTheTypedBoundary:
    def should_publish_three_fresh_outputs_and_an_opaque_matching_cache(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: valid operands and a deterministic fake device launch
        _install_fake_route(monkeypatch)
        residual = _view([[1.0, 2.0], [3.0, 4.0]])
        scale = _view([1.0, 1.0])

        # When: forward completes all private stores and its strict flag check
        result = rms_norm_forward(residual, scale, 1.0e-6, _scope())

        # Then: output shape, dtype, ownership, and cache opacity match the common contract
        assert type(result.cache) is RmsNormForwardCache
        assert result.normalized.descriptor.shape_dimensions == (2, 2)
        assert result.normalized.descriptor.element_dtype is ElementDataType.FP32
        assert result.mean_square.descriptor.element_dtype is ElementDataType.FP32
        assert result.inverse_root_mean_square.descriptor.element_dtype is ElementDataType.FP32
        identities = {
            result.normalized.descriptor.storage_identity,
            result.mean_square.descriptor.storage_identity,
            result.inverse_root_mean_square.descriptor.storage_identity,
        }
        assert len(identities) == 3
        assert residual.descriptor.storage_identity not in identities
        assert scale.descriptor.storage_identity not in identities

    def should_not_publish_any_output_when_the_private_finite_flag_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a launch that completes private stores but reports nonfinite arithmetic
        _install_fake_route(monkeypatch, _FakeRmsNormModule(nonfinite_forward=True))
        published: list[object] = []
        original = torch_backend.admit_contiguous_tensor

        def publish(tensor: object) -> TensorView:
            published.append(tensor)
            return original(tensor)

        monkeypatch.setattr(
            torch_backend,
            "admit_contiguous_tensor",
            publish,
        )

        # When: forward reaches its aggregate strict check
        error = _capture_kernel_error(
            lambda: rms_norm_forward(_view([[1.0]]), _view([1.0]), 1.0e-6, _scope())
        )

        # Then: the ordinary result boundary remains atomic
        assert error.code is KernelErrorCode.NONFINITE
        assert published == []

    def should_translate_an_unloadable_triton_module_to_typed_runtime_refusal(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: device-capable bindings and a discoverable runtime whose native module will not
        # load
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())

        def refuse_import(_name: str) -> object:
            raise OSError("synthetic native loader failure")

        monkeypatch.setattr(importlib, "import_module", refuse_import)

        # When: forward lazily resolves its project-owned Triton IR
        error = _capture_kernel_error(
            lambda: rms_norm_forward(_view([[1.0]]), _view([1.0]), 1.0e-6, _scope())
        )

        # Then: native loader failure cannot escape or select a substitute implementation
        assert error.code is KernelErrorCode.TRITON_RUNTIME_UNAVAILABLE


class WhenRmsNormBackwardAuthenticatesItsForwardCache:
    @pytest.mark.parametrize(
        "foreign_scope",
        [
            pytest.param(_scope("batch_0002"), id="foreign_batch"),
            pytest.param(
                KernelExecutionScope("batch_0001", "2" * 64),
                id="foreign_parameter_generation",
            ),
        ],
    )
    def should_reject_foreign_scope_without_consuming_the_matching_cache(
        self,
        monkeypatch: pytest.MonkeyPatch,
        foreign_scope: KernelExecutionScope,
    ) -> None:
        # Given: one cache bound to batch one and a compatible result gradient
        forward, gradient, scope = _forward(monkeypatch)
        # When: a foreign scope tries first, then the matching scope retries
        error = _capture_kernel_error(
            lambda: rms_norm_backward(forward.cache, gradient, foreign_scope)
        )
        completed = rms_norm_backward(forward.cache, gradient, scope)

        # Then: scope mismatch is typed and failed validation did not consume authority
        assert error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert completed.input_gradient.descriptor.shape_dimensions == (2, 2)

    def should_reject_a_second_backward_consumption(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one matching cache already used by a successful backward
        forward, gradient, scope = _forward(monkeypatch)
        rms_norm_backward(forward.cache, gradient, scope)

        # When: the same invocation authority is replayed
        error = _capture_kernel_error(lambda: rms_norm_backward(forward.cache, gradient, scope))

        # Then: one forward cache cannot authorize two backward evaluations
        assert error.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_reject_retained_storage_mutation_before_launch(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one cache whose borrowed residual storage is mutated after forward
        forward, gradient, scope = _forward(monkeypatch)
        torch_backend.logical_tensor(forward.cache.residual_stream).add_(1.0)

        # When: backward authenticates the retained storage mutation epoch
        error = _capture_kernel_error(lambda: rms_norm_backward(forward.cache, gradient, scope))

        # Then: the altered forward invocation is stale rather than silently reused
        assert error.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_reject_a_forged_cache_object_even_when_it_copies_the_private_binding(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one valid cache and a second object copying every retained field and binding token
        forward, gradient, scope = _forward(monkeypatch)
        forged = object.__new__(RmsNormForwardCache)
        object.__setattr__(forged, "_binding", forward.cache._binding)
        object.__setattr__(forged, "_residual_stream", forward.cache.residual_stream)
        object.__setattr__(forged, "_normalization_scale", forward.cache.normalization_scale)
        object.__setattr__(forged, "_mean_square", forward.cache.mean_square)
        object.__setattr__(
            forged,
            "_inverse_root_mean_square",
            forward.cache.inverse_root_mean_square,
        )

        # When: the copied object attempts to use the original invocation authority
        error = _capture_kernel_error(lambda: rms_norm_backward(forged, gradient, scope))

        # Then: binding-to-object identity rejects token copying without consuming the real cache
        assert error.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert rms_norm_backward(forward.cache, gradient, scope).input_gradient is not None

    def should_preserve_cache_when_result_gradient_validation_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one current cache, a wrong-shaped gradient, and a valid retry
        forward, gradient, scope = _forward(monkeypatch)
        invalid_gradient = _view([[1.0]])

        # When: caller-controlled validation fails before the lifecycle claim
        error = _capture_kernel_error(
            lambda: rms_norm_backward(forward.cache, invalid_gradient, scope)
        )
        completed = rms_norm_backward(forward.cache, gradient, scope)

        # Then: dimension refusal is stable and the valid cache remained available
        assert error.code is KernelErrorCode.DIMENSION_MISMATCH
        assert completed.normalization_scale_gradient.descriptor.shape_dimensions == (2,)

    def should_consume_cache_when_a_valid_launch_attempt_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a valid cache and a device route that fails after lifecycle claim
        _install_fake_route(monkeypatch)
        scope = _scope()
        forward = rms_norm_forward(_view([[1.0]]), _view([1.0]), 1.0e-6, scope)
        monkeypatch.setattr(
            support,
            "load_kernel_module",
            lambda: _FakeRmsNormModule(fail_backward=True),
        )
        gradient = _view([[1.0]])

        # When: execution fails and the caller attempts to replay the same cache
        launch_error = _capture_kernel_error(
            lambda: rms_norm_backward(forward.cache, gradient, scope)
        )
        replay_error = _capture_kernel_error(
            lambda: rms_norm_backward(forward.cache, gradient, scope)
        )

        # Then: the launch failure is typed and its claimed cache cannot be replayed
        assert launch_error.code is KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert replay_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE


class WhenKernelExecutionScopeIsConstructed:
    @pytest.mark.parametrize(
        ("batch_identity", "generation", "expected_message"),
        [
            pytest.param(
                "",
                _GENERATION,
                "batch_identity must be a bounded ASCII identifier",
                id="empty_batch",
            ),
            pytest.param(
                "-batch",
                _GENERATION,
                "batch_identity must be a bounded ASCII identifier",
                id="invalid_batch_prefix",
            ),
            pytest.param(
                "batch space",
                _GENERATION,
                "batch_identity must be a bounded ASCII identifier",
                id="invalid_batch_ascii",
            ),
            pytest.param(
                "batch",
                "A" * 64,
                "parameter_generation_id must be lowercase SHA-256 text",
                id="uppercase_generation",
            ),
            pytest.param(
                "batch",
                "0" * 63,
                "parameter_generation_id must be lowercase SHA-256 text",
                id="short_generation",
            ),
        ],
    )
    def should_reject_noncanonical_cache_identities(
        self,
        batch_identity: str,
        generation: str,
        expected_message: str,
    ) -> None:
        # Given: one malformed batch or parameter-generation identity
        # When: the backend-free strong scope is constructed
        with pytest.raises(ValueError, match=expected_message) as failure:
            KernelExecutionScope(batch_identity, generation)

        # Then: the invalid identity is refused before any cache can be created
        assert failure.value.args
