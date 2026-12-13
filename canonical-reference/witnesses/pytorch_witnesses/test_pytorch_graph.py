"""Focused contract tests for the independent PyTorch graph witness."""

from collections.abc import Callable
from typing import Literal, cast

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

import witnesses.pytorch_witnesses.pytorch_graph_operators as graph_operators
from kamerton_canonical.configuration.model import ModelConfiguration
from kamerton_canonical.configuration.workload import WorkloadConfiguration
from tests.bfloat16_rounding_cases import BINARY64_TO_BFLOAT16_CASES
from witnesses.pytorch_witnesses.pytorch_graph import (
    EvaluationDtype,
    NumericMode,
    PyTorchGraphWitnessError,
    WitnessBatch,
    WitnessTensorRecord,
    evaluate_pytorch_graph_witness,
    witness_parameter_specs,
)

type Float32Array = NDArray[np.float32]
type LossIdentity = Literal["mean_squared_error", "softmax_cross_entropy"]

_COMPOUND_GATED_CODE = 0xBE5D
_STAGED_GATED_CODE = 0xBE5C
_COMPOUND_AFFINE_CODE = 0x3E9D
_STAGED_AFFINE_CODE = 0x3E9C
_DIRECT_UP_GRADIENT_CODE = 0x3E88
_DIRECT_GATE_GRADIENT_CODE = 0xBF44
_STAGED_GATE_GRADIENT_CODE = 0xBF43


def _configuration(*, output_bias: bool) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=3,
        intermediate_width=4,
        block_count=2,
        output_width=3,
        output_bias=output_bias,
        rms_epsilon=1.0e-6,
    )


def _workload(loss_identity: LossIdentity) -> WorkloadConfiguration:
    return WorkloadConfiguration(batch_size=2, loss_identity=loss_identity)


def _parameters(configuration: ModelConfiguration) -> dict[str, Float32Array]:
    parameters: dict[str, Float32Array] = {}
    for ordinal, spec in enumerate(witness_parameter_specs(configuration), start=1):
        if spec.name.endswith("normalization_scale"):
            value = np.ones(spec.shape, dtype=np.float32)
        elif spec.name.endswith(".bias"):
            value = np.array([0.25, -0.5, 0.125], dtype=np.float32)
        else:
            values = np.arange(1, np.prod(spec.shape) + 1, dtype=np.float32).reshape(spec.shape)
            value = values * np.float32(0.0025 * ordinal)
        parameters[spec.name] = cast(Float32Array, value)
    return parameters


def _input() -> Float32Array:
    return np.array([[0.2, -0.4], [0.6, 0.1]], dtype=np.float32)


def _mse_target() -> Float32Array:
    return np.array([[0.1, -0.2, 0.3], [-0.1, 0.4, -0.3]], dtype=np.float32)


class WhenTheParameterInventoryIsDerived:
    @pytest.mark.parametrize("output_bias", [False, True], ids=["biasless", "biased"])
    def should_own_the_exact_names_and_shapes(self, output_bias: bool) -> None:
        # Given: a two-block graph with either allowed output-head form
        configuration = _configuration(output_bias=output_bias)
        bias_suffix = (("output_projection.bias", (3,)),) if output_bias else ()
        expected = (
            ("input_projection.weight", (3, 2)),
            ("blocks.00000000.normalization_scale", (3,)),
            ("blocks.00000000.up_projection.weight", (4, 3)),
            ("blocks.00000000.gate_projection.weight", (4, 3)),
            ("blocks.00000000.down_projection.weight", (3, 4)),
            ("blocks.00000001.normalization_scale", (3,)),
            ("blocks.00000001.up_projection.weight", (4, 3)),
            ("blocks.00000001.gate_projection.weight", (4, 3)),
            ("blocks.00000001.down_projection.weight", (3, 4)),
            ("final_normalization.normalization_scale", (3,)),
            ("output_projection.weight", (3, 3)),
            *bias_suffix,
        )

        # When: the witness derives its inventory without canonical shape helpers
        observed = tuple((spec.name, spec.shape) for spec in witness_parameter_specs(configuration))

        # Then: names, order, and dimensions equal the independently enumerated GRAPH-001 roster
        assert observed == expected


class WhenTheGraphWitnessEvaluates:
    @pytest.mark.parametrize(
        ("numeric_mode", "evaluation_dtype"),
        [
            pytest.param("fp32", "float32", id="fp32-store-fp32-evaluation"),
            pytest.param("fp32", "float64", id="fp32-store-fp64-evaluation"),
            pytest.param("bf16", "float32", id="bf16-store-fp32-evaluation"),
            pytest.param("bf16", "float64", id="bf16-store-fp64-evaluation"),
        ],
    )
    def should_return_every_scen_site_and_gradient(
        self, numeric_mode: NumericMode, evaluation_dtype: EvaluationDtype
    ) -> None:
        # Given: a complete MSE graph, independent parameter registry, input, and target
        configuration = _configuration(output_bias=True)
        parameters = _parameters(configuration)
        expected_forward = (
            "blocks.00000000.normalized",
            "blocks.00000000.gate_projection",
            "blocks.00000000.next_residual_stream",
            "blocks.00000001.normalized",
            "blocks.00000001.gate_projection",
            "blocks.00000001.next_residual_stream",
            "final_normalization",
            "prediction",
        )
        expected_parameter_names = tuple(parameters)

        # When: PyTorch evaluates the selected store mode and arithmetic resolution
        result = evaluate_pytorch_graph_witness(
            configuration,
            _workload("mean_squared_error"),
            parameters,
            (_input(), _mse_target()),
            leg=(numeric_mode, evaluation_dtype),
        )

        # Then: all SCEN forward sites and complete ordered backward sites are immutable and finite
        assert tuple(result.forward_stored) == expected_forward
        assert tuple(result.backward_stored) == ("loss", "input_gradient", *parameters)
        assert result.parameter_names == expected_parameter_names
        assert result.leg_identity.endswith(f":{numeric_mode}:{evaluation_dtype}")
        for record in (*result.forward_stored.values(), *result.backward_stored.values()):
            assert not record.to_float32().flags.writeable
            assert bool(np.isfinite(record.to_float32()).all())
        assert result.backward_stored["loss"].shape == ()
        assert result.backward_stored["input_gradient"].shape == (2, 2)

    def should_use_logits_and_cross_entropy_when_the_loss_selects_classes(self) -> None:
        # Given: a biasless cross-entropy graph and exact uint32 class indices
        configuration = _configuration(output_bias=False)
        parameters = _parameters(configuration)

        # When: the independent graph uses PyTorch's fused cross-entropy and autograd
        result = evaluate_pytorch_graph_witness(
            configuration,
            _workload("softmax_cross_entropy"),
            parameters,
            (_input(), np.array([0, 2], dtype=np.uint32)),
            leg=("fp32", "float64"),
        )

        # Then: the SCEN output spelling is logits and every parameter gradient is present
        assert "logits" in result.forward_stored
        assert "prediction" not in result.forward_stored
        assert tuple(result.backward_stored)[2:] == result.parameter_names
        assert float(result.backward_stored["loss"].to_float32()) > 0.0


class WhenStoreBoundariesAreApplied:
    def should_apply_compound_forward_stores_only_after_complete_expressions(self) -> None:
        # Given: exact bf16 values that distinguish compound and staged intermediate stores
        up = torch.tensor([[3.0]], dtype=torch.float64)
        gate = torch.tensor([[-4.0]], dtype=torch.float64)
        input_tensor = torch.tensor([[0.1318359375]], dtype=torch.float64)
        weight = torch.tensor([[0.2001953125]], dtype=torch.float64)
        bias = torch.tensor([0.279296875], dtype=torch.float64)

        # When: the independent witness evaluates both approved compound operations
        gated = graph_operators.swiglu_forward(up, gate, "bf16")
        affine = graph_operators.dense_forward(input_tensor, weight, bias, "bf16")

        # Then: result codes exclude the staged SiLU and pre-bias stores
        gated_code = int(gated.to(torch.bfloat16).view(torch.uint16).item())
        affine_code = int(affine.to(torch.bfloat16).view(torch.uint16).item())
        assert gated_code == _COMPOUND_GATED_CODE
        assert gated_code != _STAGED_GATED_CODE
        assert affine_code == _COMPOUND_AFFINE_CODE
        assert affine_code != _STAGED_AFFINE_CODE

        reverse_up = torch.tensor([[-3.9375]], dtype=torch.float64, requires_grad=True)
        reverse_gate = torch.tensor([[-4.0]], dtype=torch.float64, requires_grad=True)
        stored_up = graph_operators.activation_store(reverse_up, "bf16")
        stored_gate = graph_operators.activation_store(reverse_gate, "bf16")
        reverse_output = graph_operators.swiglu_forward(stored_up, stored_gate, "bf16")
        cast(Callable[[torch.Tensor], None], reverse_output.backward)(
            torch.tensor([[-3.6875]], dtype=torch.float64)
        )
        assert reverse_up.grad is not None
        assert reverse_gate.grad is not None
        up_gradient_code = int(reverse_up.grad.to(torch.bfloat16).view(torch.uint16).item())
        gate_gradient_code = int(reverse_gate.grad.to(torch.bfloat16).view(torch.uint16).item())
        assert up_gradient_code == _DIRECT_UP_GRADIENT_CODE
        assert gate_gradient_code == _DIRECT_GATE_GRADIENT_CODE
        assert gate_gradient_code != _STAGED_GATE_GRADIENT_CODE

    def should_emit_real_bfloat16_payloads_when_the_numeric_mode_is_bfloat16(self) -> None:
        # Given: a graph evaluated in binary64 between declared bfloat16 stores
        configuration = _configuration(output_bias=True)
        parameters = _parameters(configuration)

        # When: the witness records its forward and activation-gradient stores
        result = evaluate_pytorch_graph_witness(
            configuration,
            _workload("mean_squared_error"),
            parameters,
            (_input(), _mse_target()),
            leg=("bf16", "float64"),
        )

        # Then: activation payloads are two bytes each while loss and parameter gradients stay fp32
        for record in result.forward_stored.values():
            assert record.storage_dtype == "bf16"
            assert len(record.payload) == 2 * int(np.prod(record.shape))
        assert result.backward_stored["input_gradient"].storage_dtype == "bf16"
        assert result.backward_stored["loss"].storage_dtype == "fp32"
        assert all(
            result.backward_stored[name].storage_dtype == "fp32" for name in result.parameter_names
        )

    def should_keep_result_records_immutable_when_callers_retain_sources(self) -> None:
        # Given: caller-owned source arrays and a completed graph witness result
        configuration = _configuration(output_bias=True)
        parameters = _parameters(configuration)
        result = evaluate_pytorch_graph_witness(
            configuration,
            _workload("mean_squared_error"),
            parameters,
            (_input(), _mse_target()),
            leg=("fp32", "float32"),
        )
        expected = result.forward_stored["prediction"].payload

        # When: callers overwrite sources and attempt to mutate the exposed mapping
        for value in parameters.values():
            value.fill(np.float32(99.0))
        mutable_view = cast(dict[str, WitnessTensorRecord], result.forward_stored)
        with pytest.raises(TypeError):
            mutable_view["prediction"] = result.forward_stored["prediction"]

        # Then: the retained witness bytes remain detached from both mutation routes
        assert result.forward_stored["prediction"].payload == expected


class WhenBinary64IsRoundedDirectlyToBfloat16:
    @pytest.mark.parametrize(
        ("source_hex", "expected_bits"),
        (
            ("0x0p+0", 0x0000),
            ("-0x0p+0", 0x8000),
            *BINARY64_TO_BFLOAT16_CASES,
            ("0x1.fep-127", 0x0080),
            ("-0x1.ffp+127", 0xFF80),
            ("0x1.fffffffffffffp+1023", 0x7F80),
            ("0x0.0000000000001p-1022", 0x0000),
        ),
        ids=(
            "positive-zero",
            "negative-zero",
            "below-halfway",
            "halfway-even-lower",
            "above-halfway",
            "halfway-odd-lower",
            "negative-halfway-even",
            "negative-halfway-odd",
            "zero-subnormal-halfway",
            "negative-zero-halfway",
            "above-subnormal-halfway",
            "below-subnormal-halfway",
            "normal-carry",
            "finite-overflow-halfway",
            "finite-overflow-exponent",
            "subnormal-normal-carry",
            "negative-overflow",
            "binary64-maximum",
            "binary64-minimum-subnormal",
        ),
    )
    def should_preserve_frozen_midpoints_signs_and_range_edges(
        self, source_hex: str, expected_bits: int
    ) -> None:
        # Given: frozen direct-RNE vectors from test_bf16_codec plus range-boundary controls
        source = torch.tensor([float.fromhex(source_hex)], dtype=torch.float64)
        # When: the independent power-of-two route quantizes the binary64 value once
        rounded = graph_operators.round_value(source, "bf16")
        # Then: casting its already-exact value retains the specified physical bf16 bits
        assert int(rounded.to(torch.bfloat16).view(torch.uint16).item()) == expected_bits

    @pytest.mark.parametrize(
        ("source_hex", "direct_bits", "double_rounded_bits"),
        (
            pytest.param("0x1.0100008000000p+0", 0x3F81, 0x3F80, id="above-even-midpoint"),
            pytest.param("0x1.02ffff8000000p+0", 0x3F81, 0x3F82, id="below-odd-midpoint"),
            pytest.param("0x1.0000800000000p-134", 0x0001, 0x0000, id="subnormal-midpoint"),
            pytest.param("-0x1.a2ffff4000000p-16", 0xB7D1, 0xB7D2, id="case3-bf16-apply04"),
        ),
    )
    def should_exclude_double_rounding_from_forward_and_incoming_gradient_stores(
        self, source_hex: str, direct_bits: int, double_rounded_bits: int
    ) -> None:
        # Given: frozen negative witnesses and the actual apply04 backward divergence
        source = torch.tensor([float.fromhex(source_hex)], dtype=torch.float64)
        operand = torch.ones_like(source, requires_grad=True)
        # When: the value crosses independent forward and incoming-gradient stores
        forward = graph_operators.forward_store(source, "bf16")
        stored = graph_operators.activation_store(operand, "bf16")
        cast(Callable[[torch.Tensor], None], stored.backward)(source)
        # Then: both boundaries round directly while the unchanged F32 leg exposes the lost bit
        assert operand.grad is not None
        assert int(forward.to(torch.bfloat16).view(torch.uint16).item()) == direct_bits
        assert int(operand.grad.to(torch.bfloat16).view(torch.uint16).item()) == direct_bits
        native = graph_operators.round_value(source.to(torch.float32), "bf16")
        assert int(native.to(torch.bfloat16).view(torch.uint16).item()) == double_rounded_bits
        assert direct_bits != double_rounded_bits


class WhenMeanSquaredErrorUsesOnlyTheOutputBias:
    def should_match_the_closed_form_bias_gradient(self) -> None:
        # Given: zero trunk weights, unit norm scales, a nonzero bias, and a zero MSE target
        configuration = _configuration(output_bias=True)
        parameters = _parameters(configuration)
        for name, value in parameters.items():
            if name.endswith(".weight"):
                value.fill(np.float32(0.0))
        parameters["output_projection.bias"] = np.array([0.5, -0.25, 0.125], dtype=np.float32)
        zero_input = np.zeros((2, 2), dtype=np.float32)
        zero_target = np.zeros((2, 3), dtype=np.float32)

        # When: PyTorch differentiates the element-mean squared-error graph
        result = evaluate_pytorch_graph_witness(
            configuration,
            _workload("mean_squared_error"),
            parameters,
            (zero_input, zero_target),
            leg=("fp32", "float64"),
        )

        # Then: prediction and summed bias gradient equal the selected bias exactly
        expected_prediction = np.broadcast_to(parameters["output_projection.bias"], (2, 3))
        np.testing.assert_array_equal(
            result.forward_stored["prediction"].to_float32(), expected_prediction
        )
        np.testing.assert_array_equal(
            result.backward_stored["output_projection.bias"].to_float32(),
            parameters["output_projection.bias"] * np.float32(2.0 / 3.0),
        )


class WhenWitnessInputsAreInvalid:
    def should_refuse_a_null_loss_before_loading_graph_operands(self) -> None:
        # Given: an inference-only workload presented to the loss/backward witness
        configuration = _configuration(output_bias=True)
        workload = WorkloadConfiguration(batch_size=2, loss_identity=None)

        # When: the witness admission boundary observes the null loss identity
        # Then: it refuses before even an invalid parameter inventory can enter graph math
        with pytest.raises(PyTorchGraphWitnessError, match="requires a non-null"):
            evaluate_pytorch_graph_witness(
                configuration,
                workload,
                {},
                (_input(), _mse_target()),
                leg=("fp32", "float64"),
            )

    def should_refuse_an_incomplete_parameter_registry(self) -> None:
        # Given: an otherwise valid graph whose independently required input weight is absent
        configuration = _configuration(output_bias=True)
        parameters = _parameters(configuration)
        del parameters["input_projection.weight"]

        # When: evaluation authenticates the complete parameter inventory
        with pytest.raises(PyTorchGraphWitnessError, match="exact GRAPH-001 inventory"):
            evaluate_pytorch_graph_witness(
                configuration,
                _workload("mean_squared_error"),
                parameters,
                (_input(), _mse_target()),
                leg=("fp32", "float64"),
            )

        # Then: refusal occurs before any replacement parameter can be inferred
        assert "input_projection.weight" not in parameters

    def should_refuse_an_out_of_range_cross_entropy_target(self) -> None:
        # Given: a complete cross-entropy graph and one class index equal to output_width
        configuration = _configuration(output_bias=False)
        parameters = _parameters(configuration)

        # When: target validation runs before PyTorch's fused loss
        with pytest.raises(PyTorchGraphWitnessError, match="target is out of range"):
            evaluate_pytorch_graph_witness(
                configuration,
                _workload("softmax_cross_entropy"),
                parameters,
                (_input(), np.array([0, 3], dtype=np.uint32)),
                leg=("bf16", "float32"),
            )

        # Then: caller-owned parameters remain finite and unchanged by the refusal
        assert all(bool(np.isfinite(value).all()) for value in parameters.values())

    @pytest.mark.parametrize(
        "batch",
        [
            pytest.param(None, id="null-batch"),
            pytest.param([], id="list-batch"),
            pytest.param((), id="empty-pair"),
            pytest.param((None, None, None), id="extra-pair-member"),
        ],
    )
    def should_refuse_a_malformed_batch_pair(self, batch: object) -> None:
        # Given: a valid graph and parameter registry but no exact input/target pair.
        configuration = _configuration(output_bias=True)
        parameters = _parameters(configuration)

        # When: evaluation validates the batch container before loading its input tensor.
        # Then: malformed pair shape uses the witness's normal error type.
        with pytest.raises(
            PyTorchGraphWitnessError, match="batch must pair input_tensor with target"
        ):
            evaluate_pytorch_graph_witness(
                configuration,
                _workload("mean_squared_error"),
                parameters,
                cast(WitnessBatch, batch),
                leg=("fp32", "float64"),
            )
