"""Individual loss and backward-pass operation step recorders with bitwise verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from kamerton_benchmark.jsonio import JsonObject, JsonValue
from kamerton_canonical.data_type import Float64Tensor, FloatTensor, NumericMode

from .forward_operations import sigmoid_values
from .setup import (
    ExplainerSetup,
    TraceIndex,
    operand_ref,
    require_bitwise_equal,
    sequential_sum,
    value_record,
)

_MSE_GRADIENT_FACTOR: Final = 2.0
_BATCH_AXIS: Final = 0
_ROW_AXIS: Final = 1
_TERM_AXIS: Final = 2
_CUBED_EXPONENT: Final = 3


@dataclass(frozen=True)
class MatrixBackwardSpec:
    """Parameters describing one linear-projection backward step."""

    title: str
    route: str
    incoming_site: str
    incoming_pointer: str
    left_site: str
    left_pointer: str
    weight_name: str
    include_bias: bool = False


@dataclass(frozen=True)
class RmsNormBackwardSpec:
    """Parameters describing one RMSNorm backward step."""

    title: str
    site: str
    incoming_site: str
    incoming_pointer: str
    residual_site: str
    residual_pointer: str
    scale_name: str
    inverse: Float64Tensor
    cache_site: str


@dataclass(frozen=True)
class SwiGluBackwardSpec:
    """Parameters describing one SwiGLU backward step."""

    prefix: str
    label: str
    incoming_pointer: str
    forward_base: str
    step_prefix: str


def loss_step(
    setup: ExplainerSetup,
    forward_index: TraceIndex,
    backward_index: TraceIndex,
    mode: NumericMode,
) -> JsonObject:
    """Build the MSE loss and output-gradient step with bitwise verification."""
    prediction = forward_index.stored("output_projection")
    target = backward_index.stored("target")
    error = np.asarray(prediction.astype(np.float64) - target.astype(np.float64), dtype=np.float64)
    squares = np.asarray(error * error, dtype=np.float64)
    mean_division = backward_index.elementary["loss.mse.mean.divide"]
    require_bitwise_equal(
        "loss sum (row-major, left to right)",
        sequential_sum(squares.reshape(-1), axis=_BATCH_AXIS),
        mean_division.arguments[0],
    )
    require_bitwise_equal(
        "loss mean", mean_division.result, backward_index.reductions["loss"].signed_result
    )
    gradient_division = backward_index.elementary["output_gradient.mse.divide"]
    require_bitwise_equal(
        "2 * error",
        np.asarray(_MSE_GRADIENT_FACTOR * error, dtype=np.float64),
        gradient_division.arguments[0],
    )
    if backward_index.mode("loss") != "fp32":
        raise AssertionError("the reference stores the loss in FP32 in every mode")
    denominator = setup.workload.batch_size * setup.model_configuration.output_width
    values: JsonObject = {
        "prediction": value_record(
            prediction,
            mode,
            "reference store output_projection",
            {"ref": forward_index.store_ref("output_projection")},
        ),
        "target": value_record(
            target,
            mode,
            "reference store target (target rounded into the execution mode)",
            {"ref": backward_index.store_ref("target")},
        ),
        "error": value_record(
            error,
            "binary64",
            "derived: prediction - target in binary64, as the reference forms it "
            "(checked: 2 * error equals the reference's gradient numerator)",
        ),
        "squares": value_record(
            squares, "binary64", "derived: error * error in binary64, as the reference forms it"
        ),
        "loss_sum": value_record(
            mean_division.arguments[0],
            "binary64",
            "reference elementary loss.mse.mean.divide argument",
            {"ref": backward_index.elementary_ref("loss.mse.mean.divide", "argument0")},
        ),
        "element_count": {
            "value": denominator,
            "storage": "exact",
            "source": "batch_size * output_width",
        },
        **backward_index.store_values("loss", "loss"),
        "output_gradient_numerator": value_record(
            gradient_division.arguments[0],
            "binary64",
            "reference elementary output_gradient.mse.divide argument (2 * error)",
            {"ref": backward_index.elementary_ref("output_gradient.mse.divide", "argument0")},
        ),
        **backward_index.store_values("output_gradient", "output_gradient"),
    }
    return {
        "title": "Mean squared error",
        "op": "mse_loss",
        "site": "loss",
        "equation": "L = sum((p - t)^2) / (B * O);  dL/dp = 2 (p - t) / (B * O)",
        "reads": [],
        "values": values,
    }


def _matrix_backward_values(
    backward_index: TraceIndex,
    forward_index: TraceIndex,
    mode: NumericMode,
    spec: MatrixBackwardSpec,
    tensors: tuple[FloatTensor, FloatTensor, FloatTensor, Float64Tensor, Float64Tensor],
) -> JsonObject:
    incoming, left, weight, input_terms, weight_terms = tensors
    return {
        "incoming_gradient": value_record(
            incoming,
            mode,
            "reference stored operand (gradient arriving at this output)",
            {"ref": backward_index.store_ref(spec.incoming_site)},
        ),
        "layer_input": value_record(
            left,
            mode,
            "reference stored operand (this layer's forward input, from the cache)",
            {"ref": forward_index.store_ref(spec.left_site)},
        ),
        "weight": value_record(
            weight,
            mode,
            f"reference compute operand of {spec.weight_name}",
            {"ref": operand_ref(spec.weight_name)},
        ),
        "input_gradient_terms": value_record(
            input_terms,
            "binary64",
            "derived: exact products dy[b][j] * W[j][k]; sum checked bitwise",
            {"layout": "[row b][input k][output j]"},
        ),
        **backward_index.store_values(f"{spec.route}.input_gradient", "input_gradient"),
        "weight_gradient_terms": value_record(
            weight_terms,
            "binary64",
            "derived: exact products dy[b][j] * x[b][k]; sum over rows b checked bitwise",
            {"layout": "[output j][input k][row b]"},
        ),
        **backward_index.store_values(f"{spec.route}.weight_gradient", "weight_gradient"),
    }


def matrix_backward_step(
    setup: ExplainerSetup,
    backward_index: TraceIndex,
    forward_index: TraceIndex,
    mode: NumericMode,
    spec: MatrixBackwardSpec,
) -> JsonObject:
    """Build one matrix-projection backward step and verify gradient sums bitwise."""
    incoming = backward_index.stored(spec.incoming_site)
    left = forward_index.stored(spec.left_site)
    weight = setup.operand(setup.initial_parameters[spec.weight_name], mode)
    incoming_f64 = incoming.astype(np.float64)
    input_terms = np.asarray(
        incoming_f64[:, None, :] * np.transpose(weight.astype(np.float64))[None, :, :],
        dtype=np.float64,
    )
    weight_terms = np.asarray(
        np.transpose(incoming_f64)[:, None, :] * np.transpose(left.astype(np.float64))[None, :, :],
        dtype=np.float64,
    )
    require_bitwise_equal(
        f"{spec.route} input-gradient terms",
        sequential_sum(input_terms, axis=_TERM_AXIS),
        backward_index.pre_round(f"{spec.route}.input_gradient"),
    )
    require_bitwise_equal(
        f"{spec.route} weight-gradient terms",
        sequential_sum(weight_terms, axis=_TERM_AXIS),
        backward_index.pre_round(f"{spec.route}.weight_gradient"),
    )
    if backward_index.mode(f"{spec.route}.weight_gradient") != "fp32":
        raise AssertionError("weight gradients are stored in FP32 in every mode")
    values = _matrix_backward_values(
        backward_index,
        forward_index,
        mode,
        spec,
        (incoming, left, weight, input_terms, weight_terms),
    )
    reads: list[JsonValue] = [
        spec.incoming_pointer,
        spec.left_pointer,
        f"/network/parameters/{spec.weight_name}",
    ]
    equation = "dx = dy W;  dW = dy^T x"
    if spec.include_bias:
        require_bitwise_equal(
            f"{spec.route} bias gradient",
            sequential_sum(incoming_f64, axis=_BATCH_AXIS),
            backward_index.pre_round(f"{spec.route}.bias_gradient"),
        )
        values.update(backward_index.store_values(f"{spec.route}.bias_gradient", "bias_gradient"))
        equation += ";  db = sum over rows of dy"
    return {
        "title": spec.title,
        "op": "projection_backward",
        "site": spec.route,
        "equation": equation,
        "reads": reads,
        "values": values,
    }


def _rmsnorm_backward_values(
    backward_index: TraceIndex,
    forward_index: TraceIndex,
    mode: NumericMode,
    spec: RmsNormBackwardSpec,
    tensors: tuple[
        FloatTensor, FloatTensor, FloatTensor, Float64Tensor, Float64Tensor, Float64Tensor
    ],
) -> JsonObject:
    incoming, residual, scale, scaled_gradient, projection_terms, scale_terms = tensors
    division = backward_index.elementary[f"{spec.site}.projection.divide"]
    projection = backward_index.reductions[f"{spec.site}.projection"].signed_result
    return {
        "incoming_gradient": value_record(
            incoming,
            mode,
            "reference stored operand (gradient arriving at the normalized output)",
            {"ref": backward_index.store_ref(spec.incoming_site)},
        ),
        "residual_stream": value_record(
            residual,
            mode,
            "reference cache operand (the RMSNorm input)",
            {"ref": forward_index.store_ref(spec.residual_site)},
        ),
        "scale": value_record(
            scale,
            mode,
            f"reference compute operand of {spec.scale_name}",
            {"ref": operand_ref(spec.scale_name)},
        ),
        "inverse_root_mean_square": value_record(
            spec.inverse,
            "binary64",
            "reference activation cache (binary64 statistic)",
            {
                "ref": {
                    "kind": "cache",
                    "statistic": "inverse_root_mean_square",
                    "site": spec.cache_site,
                }
            },
        ),
        "scaled_gradient": value_record(
            scaled_gradient, "binary64", "derived: dy * s in binary64, the reference's expression"
        ),
        "projection_terms": value_record(
            projection_terms, "binary64", "derived: (dy * s) * h in binary64"
        ),
        "projection_sum": value_record(
            division.arguments[0],
            "binary64",
            f"reference elementary {spec.site}.projection.divide argument",
            {"ref": backward_index.elementary_ref(f"{spec.site}.projection.divide", "argument0")},
        ),
        "projection": value_record(
            projection,
            "binary64",
            f"reference reduction {spec.site}.projection (mean over the row)",
            {"ref": backward_index.reduction_ref(f"{spec.site}.projection")},
        ),
        **backward_index.store_values(f"{spec.site}.input_gradient", "input_gradient"),
        "scale_gradient_terms": value_record(
            scale_terms,
            "binary64",
            "derived: dy * h * r per row in binary64; row sum checked bitwise",
            {"layout": "[row b][position d]"},
        ),
        **backward_index.store_values(f"{spec.site}.scale_gradient", "scale_gradient"),
    }


def rmsnorm_backward_step(
    setup: ExplainerSetup,
    backward_index: TraceIndex,
    forward_index: TraceIndex,
    mode: NumericMode,
    spec: RmsNormBackwardSpec,
) -> JsonObject:
    """Build one RMSNorm backward step and verify projection and gradient terms bitwise."""
    incoming = backward_index.stored(spec.incoming_site)
    residual = forward_index.stored(spec.residual_site)
    scale = setup.operand(setup.initial_parameters[spec.scale_name], mode)
    residual_f64, gradient_f64 = residual.astype(np.float64), incoming.astype(np.float64)
    scaled_gradient = np.asarray(gradient_f64 * scale.astype(np.float64)[None, :], dtype=np.float64)
    projection_terms = np.asarray(scaled_gradient * residual_f64, dtype=np.float64)
    division = backward_index.elementary[f"{spec.site}.projection.divide"]
    require_bitwise_equal(
        f"{spec.site} projection sum",
        sequential_sum(projection_terms, axis=_ROW_AXIS),
        division.arguments[0],
    )
    projection = backward_index.reductions[f"{spec.site}.projection"].signed_result
    require_bitwise_equal(f"{spec.site} projection mean", division.result, projection)
    input_pre_round = np.asarray(
        scaled_gradient * spec.inverse[:, None]
        - residual_f64 * (spec.inverse**_CUBED_EXPONENT)[:, None] * projection[:, None],
        dtype=np.float64,
    )
    require_bitwise_equal(
        f"{spec.site} input-gradient pre-round",
        input_pre_round,
        backward_index.pre_round(f"{spec.site}.input_gradient"),
    )
    scale_terms = np.asarray(gradient_f64 * residual_f64 * spec.inverse[:, None], dtype=np.float64)
    require_bitwise_equal(
        f"{spec.site} scale-gradient pre-round",
        sequential_sum(scale_terms, axis=_BATCH_AXIS),
        backward_index.pre_round(f"{spec.site}.scale_gradient"),
    )
    values = _rmsnorm_backward_values(
        backward_index,
        forward_index,
        mode,
        spec,
        (incoming, residual, scale, scaled_gradient, projection_terms, scale_terms),
    )
    return {
        "title": spec.title,
        "op": "rmsnorm_backward",
        "site": spec.site,
        "equation": "dh = (dy*s) r - h r^3 mean_d(dy*s*h);  "
        "ds = sum over rows of dy*h*r  (r = inverse RMS)",
        "reads": [
            spec.incoming_pointer,
            spec.residual_pointer,
            f"/network/parameters/{spec.scale_name}",
        ],
        "values": values,
    }


def swiglu_backward_step(
    backward_index: TraceIndex,
    forward_index: TraceIndex,
    mode: NumericMode,
    spec: SwiGluBackwardSpec,
) -> JsonObject:
    """Build one SwiGLU backward step and verify up and gate gradient pre-rounds bitwise."""
    prefix = spec.prefix
    gated_gradient = backward_index.stored(f"{prefix}.down_projection.input_gradient")
    up_value = forward_index.stored(f"{prefix}.up_projection")
    gate_value = forward_index.stored(f"{prefix}.gate_projection")
    sigmoid, _, _ = sigmoid_values(backward_index, prefix, gate_value.shape)
    gate_f64, up_f64, gradient_f64 = (
        gate_value.astype(np.float64),
        up_value.astype(np.float64),
        gated_gradient.astype(np.float64),
    )
    silu_gate = np.asarray(gate_f64 * sigmoid, dtype=np.float64)
    silu_derivative = np.asarray(sigmoid + gate_f64 * sigmoid * (1.0 - sigmoid), dtype=np.float64)
    require_bitwise_equal(
        f"{prefix} up-gradient pre-round",
        np.asarray(gradient_f64 * silu_gate, dtype=np.float64),
        backward_index.pre_round(f"{prefix}.up_gradient"),
    )
    require_bitwise_equal(
        f"{prefix} gate-gradient pre-round",
        np.asarray(gradient_f64 * up_f64 * silu_derivative, dtype=np.float64),
        backward_index.pre_round(f"{prefix}.gate_gradient"),
    )
    values: JsonObject = {
        "incoming_gradient": value_record(
            gated_gradient,
            mode,
            "reference stored operand (gradient arriving at the gated activation)",
            {"ref": backward_index.store_ref(f"{prefix}.down_projection.input_gradient")},
        ),
        "up_projection": value_record(
            up_value,
            mode,
            "reference cache operand",
            {"ref": forward_index.store_ref(f"{prefix}.up_projection")},
        ),
        "gate_projection": value_record(
            gate_value,
            mode,
            "reference cache operand",
            {"ref": forward_index.store_ref(f"{prefix}.gate_projection")},
        ),
        "sigmoid_gate": value_record(
            sigmoid,
            "binary64",
            "reference elementary sigmoid, recomputed from the stored gate in the backward pass",
            {"ref": {"trace": backward_index.kind, "kind": "sigmoid", "site": prefix}},
        ),
        "silu_gate": value_record(
            silu_gate, "binary64", "derived: g * sigmoid(g), the reference's binary64 expression"
        ),
        "silu_derivative": value_record(
            silu_derivative,
            "binary64",
            "derived: sigmoid + g * sigmoid * (1 - sigmoid), the reference's binary64 expression",
        ),
        **backward_index.store_values(f"{prefix}.up_gradient", "up_gradient"),
        **backward_index.store_values(f"{prefix}.gate_gradient", "gate_gradient"),
    }
    return {
        "title": f"SwiGLU backward, {spec.label}",
        "op": "swiglu_backward",
        "site": prefix,
        "equation": (
            "du = da * SiLU(g);  dg = da * u * (sigmoid(g) + g sigmoid(g) (1 - sigmoid(g)))"
        ),
        "reads": [
            spec.incoming_pointer,
            f"{spec.forward_base}/steps/{spec.step_prefix}.up_projection/values/up_projection",
            f"{spec.forward_base}/steps/{spec.step_prefix}.gate_projection/values/gate_projection",
        ],
        "values": values,
    }
