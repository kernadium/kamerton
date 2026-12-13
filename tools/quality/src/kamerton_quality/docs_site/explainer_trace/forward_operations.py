"""Individual forward-pass operation step recorders with bitwise canonical verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from kamerton_benchmark.jsonio import JsonObject, JsonValue
from kamerton_canonical.data_type import Float64Tensor, FloatTensor, NumericMode

from .setup import (
    ExplainerSetup,
    TraceIndex,
    operand_ref,
    require_bitwise_equal,
    sequential_sum,
    value_record,
)

_PROJECTION_SUM_AXIS: Final = 2
_ROW_SUM_AXIS: Final = 1


@dataclass(frozen=True)
class ProjectionSpec:
    """Parameters describing one forward projection step."""

    title: str
    site: str
    left: FloatTensor
    left_pointer: str
    weight_name: str
    output_name: str
    bias_name: str | None = None


@dataclass(frozen=True)
class RmsNormSpec:
    """Parameters describing one forward RMSNorm step."""

    title: str
    site: str
    statistic_site: str
    residual_site: str
    residual_pointer: str
    scale_name: str
    cached_inverse: Float64Tensor


@dataclass(frozen=True)
class AddStepSpec:
    """Parameters describing one elementwise residual or gradient addition step."""

    title: str
    site: str
    left_site: str
    left_name: str
    right_site: str
    right_name: str
    output_name: str
    reads: list[str]
    operation: str
    equation: str


def projection_terms(left: FloatTensor, weight: FloatTensor) -> Float64Tensor:
    """Compute exact binary64 dot-product terms left[row][col] * weight[out][col]."""
    return np.asarray(
        left.astype(np.float64)[:, None, :] * weight.astype(np.float64)[None, :, :],
        dtype=np.float64,
    )


def projection_step(
    setup: ExplainerSetup,
    trace_index: TraceIndex,
    mode: NumericMode,
    spec: ProjectionSpec,
) -> JsonObject:
    """Build one forward projection step and check dot products bitwise against pre_round."""
    weight = setup.operand(setup.initial_parameters[spec.weight_name], mode)
    terms = projection_terms(spec.left, weight)
    matmul_sum = sequential_sum(terms, axis=_PROJECTION_SUM_AXIS)
    values: JsonObject = {
        "weight": value_record(
            weight,
            mode,
            f"reference compute operand of {spec.weight_name}",
            {"ref": operand_ref(spec.weight_name)},
        ),
        "terms": value_record(
            terms,
            "binary64",
            "derived: exact binary64 products left[b][k] * weight[j][k]; their sum is "
            "checked bitwise against the reference's pre-round value",
            {"layout": "[row b][output j][input k]"},
        ),
    }
    if spec.bias_name is None:
        require_bitwise_equal(
            f"{spec.site} dot products", matmul_sum, trace_index.pre_round(spec.site)
        )
    else:
        bias = setup.operand(setup.initial_parameters[spec.bias_name], mode)
        values["bias"] = value_record(
            bias,
            mode,
            f"reference compute operand of {spec.bias_name}",
            {"ref": operand_ref(spec.bias_name)},
        )
        values["matmul_sum"] = value_record(
            matmul_sum, "binary64", "derived: sum of the terms before the bias"
        )
        require_bitwise_equal(
            f"{spec.site} dot products plus bias",
            np.asarray(matmul_sum + bias.astype(np.float64)[None, :], dtype=np.float64),
            trace_index.pre_round(spec.site),
        )
    values.update(trace_index.store_values(spec.site, spec.output_name))
    reads: list[JsonValue] = [spec.left_pointer, f"/network/parameters/{spec.weight_name}"]
    if spec.bias_name is not None:
        reads.append(f"/network/parameters/{spec.bias_name}")
    equation = "y[b][j] = sum_k x[b][k] * W[j][k]" + (" + bias[j]" if spec.bias_name else "")
    return {
        "title": spec.title,
        "op": "projection_with_bias" if spec.bias_name else "projection",
        "site": spec.site,
        "equation": equation,
        "reads": reads,
        "values": values,
    }


def _rmsnorm_values(
    trace_index: TraceIndex,
    mode: NumericMode,
    spec: RmsNormSpec,
    operands: tuple[FloatTensor, FloatTensor, Float64Tensor, Float64Tensor, Float64Tensor],
) -> JsonObject:
    residual, scale, squares, mean_square, epsilon = operands
    stat = spec.statistic_site
    division = trace_index.elementary[f"{stat}.mean_square.divide"]
    root = trace_index.elementary[f"{stat}.inverse_root_mean_square.sqrt"]
    reciprocal = trace_index.elementary[f"{stat}.inverse_root_mean_square.reciprocal"]
    return {
        "residual_stream": value_record(
            residual,
            mode,
            "reference stored operand (the residual stream)",
            {"ref": trace_index.store_ref(spec.residual_site)},
        ),
        "scale": value_record(
            scale,
            mode,
            f"reference compute operand of {spec.scale_name} (the learned gain)",
            {"ref": operand_ref(spec.scale_name)},
        ),
        "squares": value_record(
            squares, "binary64", "derived: exact binary64 squares of the stored operand"
        ),
        "square_sum": value_record(
            division.arguments[0],
            "binary64",
            f"reference elementary {stat}.mean_square.divide argument",
            {"ref": trace_index.elementary_ref(f"{stat}.mean_square.divide", "argument0")},
        ),
        "mean_square": value_record(
            mean_square,
            "binary64",
            f"reference reduction {stat}.mean_square",
            {"ref": trace_index.reduction_ref(f"{stat}.mean_square")},
        ),
        "rms_epsilon": value_record(
            epsilon,
            "binary64",
            "model configuration rms_epsilon (binary64 in the reference)",
            {"ref": {"kind": "configuration", "name": "rms_epsilon"}},
        ),
        "root_argument": value_record(
            root.arguments[0],
            "binary64",
            f"reference elementary {stat}.inverse_root_mean_square.sqrt argument",
            {
                "ref": trace_index.elementary_ref(
                    f"{stat}.inverse_root_mean_square.sqrt", "argument0"
                )
            },
        ),
        "root_mean_square": value_record(
            root.result,
            "binary64",
            f"reference elementary {stat}.inverse_root_mean_square.sqrt",
            {"ref": trace_index.elementary_ref(f"{stat}.inverse_root_mean_square.sqrt", "result")},
        ),
        "inverse_root_mean_square": value_record(
            reciprocal.result,
            "binary64",
            f"reference elementary {stat}.inverse_root_mean_square.reciprocal; "
            "kept in binary64 in the activation cache for the backward pass",
            {
                "ref": trace_index.elementary_ref(
                    f"{stat}.inverse_root_mean_square.reciprocal", "result"
                )
            },
        ),
    }


def rmsnorm_step(
    setup: ExplainerSetup,
    trace_index: TraceIndex,
    mode: NumericMode,
    spec: RmsNormSpec,
) -> JsonObject:
    """Build one forward RMSNorm step and check all binary64 statistics bitwise."""
    epsilon = np.asarray(setup.model_configuration.rms_epsilon, dtype=np.float64)
    residual = trace_index.stored(spec.residual_site)
    scale = setup.operand(setup.initial_parameters[spec.scale_name], mode)
    residual_f64 = residual.astype(np.float64)
    squares = np.asarray(residual_f64 * residual_f64, dtype=np.float64)
    division = trace_index.elementary[f"{spec.statistic_site}.mean_square.divide"]
    require_bitwise_equal(
        f"{spec.site} square sum",
        sequential_sum(squares, axis=_ROW_SUM_AXIS),
        division.arguments[0],
    )
    mean_square = trace_index.reductions[f"{spec.statistic_site}.mean_square"].signed_result
    require_bitwise_equal(f"{spec.site} mean square", division.result, mean_square)
    root = trace_index.elementary[f"{spec.statistic_site}.inverse_root_mean_square.sqrt"]
    reciprocal = trace_index.elementary[
        f"{spec.statistic_site}.inverse_root_mean_square.reciprocal"
    ]
    require_bitwise_equal(
        f"{spec.site} root argument",
        np.asarray(mean_square + epsilon, dtype=np.float64),
        root.arguments[0],
    )
    require_bitwise_equal(f"{spec.site} inverse rms", reciprocal.result, spec.cached_inverse)
    normalized_pre_round = np.asarray(
        residual_f64 * reciprocal.result[:, None] * scale.astype(np.float64)[None, :],
        dtype=np.float64,
    )
    require_bitwise_equal(
        f"{spec.site} normalized pre-round", normalized_pre_round, trace_index.pre_round(spec.site)
    )
    values = _rmsnorm_values(
        trace_index, mode, spec, (residual, scale, squares, mean_square, epsilon)
    )
    values.update(trace_index.store_values(spec.site, "normalized"))
    return {
        "title": spec.title,
        "op": "rmsnorm",
        "site": spec.site,
        "equation": "n[b][d] = h[b][d] * (1 / sqrt(mean_d(h[b][d]^2) + eps)) * s[d]",
        "reads": [spec.residual_pointer, f"/network/parameters/{spec.scale_name}"],
        "values": values,
    }


def sigmoid_values(
    trace_index: TraceIndex, prefix: str, shape: tuple[int, ...]
) -> tuple[Float64Tensor, Float64Tensor, list[str]]:
    """Assemble branch-stable binary64 sigmoid and exp values per element."""
    total_count = int(np.prod(shape))
    sigmoid = np.full(total_count, np.nan, dtype=np.float64)
    exponential = np.full(total_count, np.nan, dtype=np.float64)
    branch = [""] * total_count
    for name, result_suffix in (("nonnegative", "reciprocal"), ("negative", "divide")):
        exp_site = f"{prefix}.sigmoid_gate.{name}.exp"
        if exp_site not in trace_index.elementary:
            continue
        exp_trace = trace_index.elementary[exp_site]
        result_trace = trace_index.elementary[f"{prefix}.sigmoid_gate.{name}.{result_suffix}"]
        if exp_trace.logical_flat_indices is None:
            raise AssertionError(f"{prefix}: sigmoid trace missing logical_flat_indices")
        positions = exp_trace.logical_flat_indices.astype(np.int64)
        exponential[positions] = exp_trace.result
        sigmoid[positions] = result_trace.result
        for position in positions:
            branch[int(position)] = name
    if bool(np.isnan(sigmoid).any()) or bool(np.isnan(exponential).any()):
        raise AssertionError(f"{prefix}: sigmoid trace does not cover every element")
    return sigmoid.reshape(shape), exponential.reshape(shape), branch


def swiglu_forward_step(
    trace_index: TraceIndex,
    mode: NumericMode,
    prefix: str,
    block_label: str,
    reads: list[str],
) -> JsonObject:
    """Build one forward SwiGLU step and verify pre-round activation bitwise."""
    up_value = trace_index.stored(f"{prefix}.up_projection")
    gate_value = trace_index.stored(f"{prefix}.gate_projection")
    sigmoid, exponential, branch = sigmoid_values(trace_index, prefix, gate_value.shape)
    silu_gate = np.asarray(gate_value.astype(np.float64) * sigmoid, dtype=np.float64)
    require_bitwise_equal(
        f"{prefix} gated pre-round",
        np.asarray(up_value.astype(np.float64) * silu_gate, dtype=np.float64),
        trace_index.pre_round(f"{prefix}.gated_activation"),
    )
    rows, columns = gate_value.shape
    branch_grid: list[JsonValue] = [
        list(branch[row * columns : (row + 1) * columns]) for row in range(rows)
    ]
    values: JsonObject = {
        "up_projection": value_record(
            up_value,
            mode,
            f"reference store {prefix}.up_projection (operand)",
            {"ref": trace_index.store_ref(f"{prefix}.up_projection")},
        ),
        "gate_projection": value_record(
            gate_value,
            mode,
            f"reference store {prefix}.gate_projection (operand)",
            {"ref": trace_index.store_ref(f"{prefix}.gate_projection")},
        ),
        "exp": value_record(
            exponential,
            "binary64",
            f"reference elementary {prefix}.sigmoid_gate.*.exp: "
            "exp(-g) where g >= 0, exp(g) where g < 0",
            {"ref": {"trace": trace_index.kind, "kind": "sigmoid_exp", "site": prefix}},
        ),
        "sigmoid_branch": {
            "value": branch_grid,
            "storage": "label",
            "source": "reference branch-stable sigmoid: 'nonnegative' = 1/(1+exp(-g)), "
            "'negative' = exp(g)/(1+exp(g))",
        },
        "sigmoid_gate": value_record(
            sigmoid,
            "binary64",
            f"reference elementary {prefix}.sigmoid_gate (not stored)",
            {"ref": {"trace": trace_index.kind, "kind": "sigmoid", "site": prefix}},
        ),
        "silu_gate": value_record(
            silu_gate,
            "binary64",
            "derived: g * sigmoid(g), the same binary64 product the reference forms (not stored)",
        ),
        **trace_index.store_values(f"{prefix}.gated_activation", "gated_activation"),
    }
    return {
        "title": f"SwiGLU, {block_label}",
        "op": "swiglu",
        "site": f"{prefix}.gated_activation",
        "equation": "a = u * g * sigmoid(g)  (one store; SiLU(g) = g * sigmoid(g) is never stored)",
        "reads": list(reads),
        "values": values,
    }


def add_step(trace_index: TraceIndex, mode: NumericMode, spec: AddStepSpec) -> JsonObject:
    """Build one residual or gradient addition step and check sum bitwise."""
    left, right = trace_index.stored(spec.left_site), trace_index.stored(spec.right_site)
    require_bitwise_equal(
        f"{spec.site} add",
        np.asarray(left.astype(np.float64) + right.astype(np.float64), dtype=np.float64),
        trace_index.pre_round(spec.site),
    )
    values: JsonObject = {
        spec.left_name: value_record(
            left, mode, "reference stored operand", {"ref": trace_index.store_ref(spec.left_site)}
        ),
        spec.right_name: value_record(
            right, mode, "reference stored operand", {"ref": trace_index.store_ref(spec.right_site)}
        ),
        **trace_index.store_values(spec.site, spec.output_name),
    }
    return {
        "title": spec.title,
        "op": spec.operation,
        "site": spec.site,
        "equation": spec.equation,
        "reads": list(spec.reads),
        "values": values,
    }
