"""GRAPH-001 loss and backward tests."""

from collections.abc import Iterator
from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray

from kamerton_canonical.configuration import LossIdentity
from kamerton_canonical.data_type import NumericMode, store_float_tensor
from kamerton_canonical.engine import (
    BackwardRequest,
    CachedForwardRequest,
    ForwardNumericRequest,
    backward,
    forward,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.kernels import swiglu_backward
from kamerton_canonical.kernels.graph_losses import loss_gradient, loss_value
from kamerton_canonical.kernels.numeric_trace import NumericTraceRecorder
from kamerton_canonical.kernels.operators import NumericContext
from kamerton_canonical.kernels.swiglu import SwiGLUTraceRoute
from tests.engine.graph_test_support import configuration, parameters, workload

type ForwardBindingCase = Literal["numeric_mode", "capture_mismatch", "capture_type"]

_DIRECT_UP_GRADIENT_CODE = 0x3E88
_DIRECT_GATE_GRADIENT_CODE = 0xBF44
_STAGED_GATE_GRADIENT_CODE = 0xBF43
_CONFIGURATION_SHA256 = "c" * 64
_LOG_TWO_FP32_BITS = 0x3F31_7218


def _training_batch(
    loss_identity: LossIdentity,
) -> tuple[NDArray[np.float32], NDArray[np.float32] | NDArray[np.uint32]]:
    """Two examples, with regression targets or class indices for the selected loss."""
    inputs = np.array([[0.2, -0.4], [0.6, 0.1]], dtype=np.float32)
    if loss_identity == "mean_squared_error":
        return inputs, np.array([[0.1, -0.2], [0.3, 0.4]], dtype=np.float32)
    return inputs, np.array([0, 1], dtype=np.uint32)


def _variants() -> Iterator[tuple[LossIdentity, bool]]:
    for loss_identity in ("mean_squared_error", "softmax_cross_entropy"):
        for output_bias in (False, True):
            yield loss_identity, output_bias


@pytest.mark.parametrize("offset", (0.0, 2.0**64), ids=("zero", "large-common-offset"))
@pytest.mark.parametrize("numeric_mode", ("fp32", "bf16"), ids=("fp32", "bf16"))
def test_should_preserve_positive_cross_entropy_when_equal_logits_share_an_offset(
    offset: float, numeric_mode: NumericMode
) -> None:
    # Given: the two exact demonstrated finite logit pairs and one selected class.
    config = configuration(output_bias=True)
    selected_workload = replace(workload("softmax_cross_entropy"), batch_size=1)
    logits = store_float_tensor(np.full((1, 2), offset, dtype=np.float64), numeric_mode)
    target = np.asarray([0], dtype=np.uint32)
    original = logits.tobytes()
    recorder = NumericTraceRecorder()
    # When: both existing scalar APIs evaluate the same stored logits.
    scalar = loss_value(config, selected_workload, logits, target, numeric_mode)
    backward_scalar, gradient = loss_gradient(
        config, selected_workload, logits, target, NumericContext(numeric_mode, recorder)
    )
    trace = recorder.freeze()
    loss_store = next(row for row in trace.stores if row.site == "loss")
    # Then: the FP32 log(2) KAT survives; probability gradients and the final store stay unchanged.
    assert scalar.view(np.uint32) == backward_scalar.view(np.uint32) == _LOG_TWO_FP32_BITS
    np.testing.assert_array_equal(gradient, np.asarray([[-0.5, 0.5]], dtype=np.float32))
    assert loss_store.numeric_mode == "fp32" and loss_store.stored.tobytes() == scalar.tobytes()
    assert float(loss_store.pre_round) == float(np.log(2.0))
    assert logits.tobytes() == original and target.tolist() == [0]


class WhenAllGraphVariantsExecute:
    @pytest.mark.parametrize(
        ("loss_identity", "output_bias"),
        tuple(_variants()),
        ids=("mse-no-bias", "mse-bias", "cross-entropy-no-bias", "cross-entropy-bias"),
    )
    def should_preserve_the_gradient_registry(
        self, loss_identity: LossIdentity, output_bias: bool
    ) -> None:
        # Given: one of the four frozen loss and output-bias graph variants
        config = configuration(output_bias=output_bias)
        selected_workload = workload(loss_identity)
        supplied = parameters(config)
        input_tensor, target = _training_batch(loss_identity)

        # When: the graph completes forward and backward evaluation
        forward_result = forward(
            config,
            selected_workload,
            supplied,
            input_tensor,
            CachedForwardRequest("test-batch", _CONFIGURATION_SHA256),
        )
        backward_result = backward(
            config,
            selected_workload,
            supplied,
            forward_result,
            BackwardRequest(target, _CONFIGURATION_SHA256),
        )

        # Then: every supplied parameter has a finite binary32 gradient of matching shape
        assert np.isfinite(backward_result.loss)
        assert backward_result.numeric_mode == "fp32"
        assert backward_result.capture_numeric_trace is False
        assert backward_result.numeric_trace is None
        assert backward_result.input_gradient.shape == input_tensor.shape
        assert (
            backward_result.gradient_registry.source_parameter_generation_id
            == forward_result.activation_record.parameter_generation_id
        )
        assert tuple(backward_result.gradient_registry.entries) == tuple(supplied)
        for name, gradient in backward_result.gradient_registry.entries.items():
            assert gradient.shape == supplied[name].shape
            assert gradient.dtype == np.dtype(np.float32)
            assert np.isfinite(gradient).all()
            assert not gradient.flags.writeable
            with pytest.raises(ValueError):
                gradient.setflags(write=True)


class WhenOutputBiasGradientIsComputed:
    def should_equal_the_row_reduction(self) -> None:
        # Given: a biased graph and the hand-derived reduction of its output gradient
        config = configuration(output_bias=True)
        supplied = parameters(config)
        input_tensor = np.array([[0.2, -0.4], [0.6, 0.1]], dtype=np.float32)
        target = np.array([[0.1, -0.2], [0.3, 0.4]], dtype=np.float32)
        result = forward(
            config,
            workload(),
            supplied,
            input_tensor,
            CachedForwardRequest("test-batch", _CONFIGURATION_SHA256),
        )
        error = result.output.astype(np.float64) - target.astype(np.float64)
        output_gradient = np.asarray(2.0 * error / 4.0, dtype=np.float32)
        expected = np.asarray(
            np.sum(output_gradient.astype(np.float64), axis=0, dtype=np.float64),
            dtype=np.float32,
        )

        # When: backward computes the output-bias gradient
        gradients = backward(
            config,
            workload(),
            supplied,
            result,
            BackwardRequest(target, _CONFIGURATION_SHA256),
        )
        observed = gradients.gradient_registry.entries["output_projection.bias"]

        # Then: its binary32 bits equal the hand-derived row reduction
        np.testing.assert_array_equal(observed.view(np.uint32), expected.view(np.uint32))


class WhenBfloat16CompoundSwiGLUIsReversed:
    def should_store_each_direct_branch_gradient_once(self) -> None:
        # Given: exact operands that distinguish direct gate differentiation from an early store
        up_projection = np.asarray([[-3.9375]], dtype=np.float32)
        gate_projection = np.asarray([[-4.0]], dtype=np.float32)
        result_gradient = np.asarray([[-3.6875]], dtype=np.float32)

        # When: the raw-gate compound operation evaluates both reverse branches
        result = swiglu_backward(
            up_projection,
            gate_projection,
            result_gradient,
            NumericContext("bf16", None),
            SwiGLUTraceRoute("edge.swiglu"),
        )

        # Then: each fresh result carries the single-store code from the complete expression
        up_code = int(result.up_projection_gradient.view(np.uint32)[0, 0]) >> 16
        gate_code = int(result.gate_gradient.view(np.uint32)[0, 0]) >> 16
        assert up_code == _DIRECT_UP_GRADIENT_CODE
        assert gate_code == _DIRECT_GATE_GRADIENT_CODE
        assert gate_code != _STAGED_GATE_GRADIENT_CODE
        assert not np.shares_memory(result.up_projection_gradient, result.gate_gradient)
        assert not np.shares_memory(result.gate_gradient, gate_projection)


class WhenCrossEntropyTargetHasSignedIntegerDtype:
    def should_refuse_the_target(self) -> None:
        # Given: a cross-entropy graph and a signed-integer class target
        config = configuration()
        selected_workload = workload("softmax_cross_entropy")
        supplied = parameters(config)
        result = forward(
            config,
            selected_workload,
            supplied,
            np.ones((2, 2), dtype=np.float32),
            CachedForwardRequest("test-batch", _CONFIGURATION_SHA256),
        )
        target = np.array([0, 1], dtype=np.int64)

        # When: backward validates the target dtype
        # Then: it refuses the target with the required unsigned dtype
        with pytest.raises(CanonicalReferenceError, match="dtype uint32"):
            # Deliberately violate the typed target boundary to test runtime refusal.
            backward(
                config,
                selected_workload,
                supplied,
                result,
                BackwardRequest(
                    target,  # type: ignore[arg-type]  # negative control: runtime refusal probe
                    _CONFIGURATION_SHA256,
                ),
            )


class WhenCrossEntropyTargetHasAnOutOfRangeClass:
    def should_refuse_the_target(self) -> None:
        # Given: a cross-entropy graph and an unsigned target outside its output width
        config = configuration()
        selected_workload = workload("softmax_cross_entropy")
        supplied = parameters(config)
        result = forward(
            config,
            selected_workload,
            supplied,
            np.ones((2, 2), dtype=np.float32),
            CachedForwardRequest("test-batch", _CONFIGURATION_SHA256),
        )
        target = np.array([0, 2], dtype=np.uint32)

        # When: backward validates the target range
        # Then: it refuses the target as out of range
        with pytest.raises(CanonicalReferenceError, match="out of range"):
            backward(
                config,
                selected_workload,
                supplied,
                result,
                BackwardRequest(target, _CONFIGURATION_SHA256),
            )


class WhenAForwardResultBindingDriftsWithoutItsSealedRecord:
    @pytest.mark.parametrize(
        ("binding_case", "message"),
        (
            ("numeric_mode", "different numeric modes"),
            ("capture_mismatch", "disagree on trace capture"),
            ("capture_type", "must be boolean"),
        ),
        ids=("numeric-mode", "capture-mismatch", "capture-type"),
    )
    def should_refuse_the_public_binding_without_consuming_the_cache(
        self, binding_case: ForwardBindingCase, message: str
    ) -> None:
        # Given: a valid result with exactly one public binding field replaced
        config = configuration()
        supplied = parameters(config)
        valid = forward(
            config,
            workload(),
            supplied,
            np.ones((2, 2), dtype=np.float32),
            CachedForwardRequest("test-batch", _CONFIGURATION_SHA256),
        )
        if binding_case == "numeric_mode":
            drifted = replace(valid, numeric_mode="bf16")
        elif binding_case == "capture_mismatch":
            drifted = replace(valid, capture_numeric_trace=True)
        else:
            drifted = replace(valid, capture_numeric_trace=1)  # type: ignore[arg-type]  # negative control: runtime refusal probe

        # When: backward compares the result binding with its sealed cache
        # Then: it refuses the drift and leaves the original cache available once
        with pytest.raises(CanonicalReferenceError, match=message):
            backward(
                config,
                workload(),
                supplied,
                drifted,
                BackwardRequest(
                    np.zeros((2, 2), dtype=np.float32),
                    _CONFIGURATION_SHA256,
                ),
            )
        assert np.isfinite(
            backward(
                config,
                workload(),
                supplied,
                valid,
                BackwardRequest(
                    np.zeros((2, 2), dtype=np.float32),
                    _CONFIGURATION_SHA256,
                ),
            ).loss
        )


class WhenForwardAndBackwardAreRepeated:
    @pytest.mark.parametrize(
        ("loss_identity", "output_bias"),
        tuple(_variants()),
        ids=("mse-no-bias", "mse-bias", "cross-entropy-no-bias", "cross-entropy-bias"),
    )
    def should_return_identical_bytes(self, loss_identity: LossIdentity, output_bias: bool) -> None:
        # Given: identical parameters, inputs, and targets for one graph variant
        config = configuration(output_bias=output_bias)
        selected_workload = workload(loss_identity)
        supplied = parameters(config)
        input_tensor, target = _training_batch(loss_identity)

        # When: forward and backward each run twice
        first_forward = forward(
            config,
            selected_workload,
            supplied,
            input_tensor,
            CachedForwardRequest("test-batch", _CONFIGURATION_SHA256),
        )
        second_forward = forward(
            config,
            selected_workload,
            supplied,
            input_tensor,
            CachedForwardRequest("test-batch", _CONFIGURATION_SHA256),
        )
        first_backward = backward(
            config,
            selected_workload,
            supplied,
            first_forward,
            BackwardRequest(target, _CONFIGURATION_SHA256),
        )
        second_backward = backward(
            config,
            selected_workload,
            supplied,
            second_forward,
            BackwardRequest(target, _CONFIGURATION_SHA256),
        )

        # Then: every observable forward and backward result is byte-identical
        assert first_forward.output.tobytes(order="C") == second_forward.output.tobytes(order="C")
        assert first_backward.loss.tobytes() == second_backward.loss.tobytes()
        assert first_backward.input_gradient.tobytes(
            order="C"
        ) == second_backward.input_gradient.tobytes(order="C")
        for name in first_backward.gradient_registry.entries:
            assert first_backward.gradient_registry.entries[name].tobytes(
                order="C"
            ) == second_backward.gradient_registry.entries[name].tobytes(order="C")


class WhenBfloat16BackwardCapturesNumericTrace:
    @pytest.mark.parametrize(
        ("loss_identity", "expected_loss_family"),
        (
            pytest.param("mean_squared_error", "mse_loss", id="mse"),
            pytest.param("softmax_cross_entropy", "cross_entropy_loss", id="cross-entropy"),
        ),
    )
    def should_preserve_mixed_store_modes_and_raw_reduction_families(
        self,
        loss_identity: LossIdentity,
        expected_loss_family: str,
    ) -> None:
        # Given: a biased graph, nonzero data, and a selected bf16 activation-store mode
        config = configuration(output_bias=True)
        selected_workload = workload(loss_identity)
        supplied = parameters(config)
        input_tensor, target = _training_batch(loss_identity)
        forward_result = forward(
            config,
            selected_workload,
            supplied,
            input_tensor,
            CachedForwardRequest(
                "test-batch",
                _CONFIGURATION_SHA256,
                ForwardNumericRequest(
                    numeric_mode="bf16",
                    capture_numeric_trace=True,
                ),
            ),
        )

        # When: backward consumes the mode and capture request bound by forward
        result = backward(
            config,
            selected_workload,
            supplied,
            forward_result,
            BackwardRequest(target, _CONFIGURATION_SHA256),
        )
        assert result.numeric_trace is not None
        store_modes = {item.site: item.numeric_mode for item in result.numeric_trace.stores}
        reduction_families = {item.operation_family for item in result.numeric_trace.reductions}

        # Then: activation gradients remain bf16 while persistent gradients and loss are fp32
        assert result.numeric_mode == "bf16"
        assert result.capture_numeric_trace is True
        assert bool(np.all((result.input_gradient.view(np.uint32) & np.uint32(0xFFFF)) == 0))
        assert store_modes["input_projection.input_gradient"] == "bf16"
        assert store_modes["input_projection.weight_gradient"] == "fp32"
        assert store_modes["final_normalization.scale_gradient"] == "fp32"
        assert store_modes["output_projection.bias_gradient"] == "fp32"
        assert store_modes["loss"] == "fp32"
        assert {
            "backward_input_gemm",
            "backward_weight_gemm",
            "bias_gradient",
            "rms_backward_projection",
            "rms_scale_gradient",
            expected_loss_family,
        } <= reduction_families
