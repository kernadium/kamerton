"""Spec- and contract-derived numbers for the five training-concept pages.

Every model dimension, conformance scenario parameter, activation-cache count, and worked
illustration value comes from ``spec/decisions/SCEN-001.json``, ``spec/decisions/GRAPH-001.json``,
``spec/decisions/OPT-STATE-001.json``, and ``benchmarks/benchmark-definition.json`` (through the
unified engine catalog), plus exact binary64 mathematics evaluated here at build time.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import cast

from .engine_catalog import EngineCatalog
from .story_facts import story_facts

_SCEN = "spec/decisions/SCEN-001.json"
_GRAPH = "spec/decisions/GRAPH-001.json"
_OPT_STATE = "spec/decisions/OPT-STATE-001.json"
_FP32_FRACTION_BITS = 23
_BF16_FRACTION_BITS = 7
_BF16_DROPPED_BITS = _FP32_FRACTION_BITS - _BF16_FRACTION_BITS
_ENGINE_RMS_SCALARS_PER_ROW = 2
_EXAMPLE_BATCH_SIZE = 64
_CONCEPT_PROBS: tuple[tuple[str, float], ...] = (
    ("p001", 0.01),
    ("p002", 0.02),
    ("p010", 0.10),
    ("p050", 0.50),
    ("p090", 0.90),
    ("p095", 0.95),
    ("p099", 0.99),
)
_TOY_ERRORS: tuple[float, float] = (1.0, -1.0)
_TOY_TRADE_ERRORS: tuple[float, float] = (0.0, -1.2)
_TOY_TARGETS: tuple[float, float] = (2.0, 2.0)
_TOY_PREDICTIONS: tuple[float, float] = (
    _TOY_TARGETS[0] + _TOY_ERRORS[0],
    _TOY_TARGETS[1] + _TOY_ERRORS[1],
)
_SILU_MIN_BRACKET = (-2.0, -0.5)
_SILU_PAIR_RIGHT = -0.5
_SILU_PAIR_LEFT_BRACKET = (-6.0, -1.3)
_SOLVER_STEPS = 80


def concept_input_paths(root: Path) -> tuple[Path, ...]:
    """Protected specs read for the concept pages beyond existing fact inputs."""
    return (root / _SCEN, root / _GRAPH, root / _OPT_STATE)


def _silu(value: float) -> float:
    return value / (1.0 + math.exp(-value))


def _silu_derivative(value: float) -> float:
    sigma = 1.0 / (1.0 + math.exp(-value))
    return sigma + value * sigma * (1.0 - sigma)


def _bisect(function: Callable[[float], float], low: float, high: float) -> float:
    left, right = low, high
    left_value = function(left)
    for _ in range(_SOLVER_STEPS):
        midpoint = 0.5 * (left + right)
        mid_value = function(midpoint)
        if (left_value <= 0.0 <= mid_value) or (mid_value <= 0.0 <= left_value):
            right = midpoint
        else:
            left = midpoint
            left_value = mid_value
    return 0.5 * (left + right)


def _load_scenarios(root: Path) -> dict[str, dict[str, object]]:
    normative = json.loads((root / _SCEN).read_bytes())["normative_value"]
    roster = normative["golden_bearing_roster"]
    found: dict[str, dict[str, object]] = {}
    for entry in roster:
        variants = entry["variants"] if "variants" in entry else [entry["variant"]]
        for variant in variants:
            roster_id = str(variant["roster_id"])
            model = cast(dict[str, object], variant["model_configuration"])
            workload = cast(dict[str, object], variant["workload_configuration"])
            batch_size = int(cast(int, workload["batch_size"]))
            input_width = int(cast(int, model["input_width"]))
            model_width = int(cast(int, model["model_width"]))
            intermediate_width = int(cast(int, model["intermediate_width"]))
            output_width = int(cast(int, model["output_width"]))
            block_count = int(cast(int, model["block_count"]))
            output_bias = bool(model["output_bias"])
            loss_identity = str(workload["loss_identity"])
            output_matrix_elements = output_width * model_width
            param_count = (
                model_width * input_width
                + block_count * (model_width + 3 * model_width * intermediate_width)
                + model_width
                + output_width * model_width
                + (output_width if output_bias else 0)
            )
            found[roster_id] = {
                "roster_id": roster_id,
                "variant_id": str(variant["variant_id"]),
                "batch_size": batch_size,
                "input_width": input_width,
                "model_width": model_width,
                "intermediate_width": intermediate_width,
                "output_width": output_width,
                "block_count": block_count,
                "output_bias": "true" if output_bias else "false",
                "loss_identity": loss_identity,
                "loss_label": (
                    "mean squared error"
                    if loss_identity == "mean_squared_error"
                    else "softmax cross-entropy"
                ),
                "rms_epsilon": str(model["rms_epsilon"]),
                "optimizer_variant": str(variant.get("optimizer_variant", "none")),
                "output_matrix_elements": output_matrix_elements,
                "parameter_count": param_count,
                "dropped_dimensions": intermediate_width - model_width,
                "mse_denominator": batch_size * output_width,
            }
    return found


def _loss_examples() -> dict[str, object]:
    error_sum = sum(_TOY_ERRORS)
    squared = [error * error for error in _TOY_ERRORS]
    mse_loss = sum(squared) / len(_TOY_ERRORS)
    trade_mse = sum(error * error for error in _TOY_TRADE_ERRORS) / len(_TOY_TRADE_ERRORS)
    # For MSE over 2 outputs in a single row (B=1, O=2): dL/dp_o = 2 * e_o / 2 = e_o.
    gradients = [2.0 * error / len(_TOY_ERRORS) for error in _TOY_ERRORS]
    prob_rows: dict[str, dict[str, float]] = {}
    for key, probability in _CONCEPT_PROBS:
        ce_loss = -math.log(probability)
        ce_grad_mag = 1.0 - probability
        # Exact two-class MSE on probabilities [p, 1-p] vs [1, 0]: ((p-1)^2 + (1-p)^2)/2 = (1-p)^2.
        mse_prob_loss = (1.0 - probability) ** 2
        mse_prob_grad_mag = 2.0 * probability * ((1.0 - probability) ** 2)
        ratio = ce_grad_mag / mse_prob_grad_mag if mse_prob_grad_mag > 0.0 else 0.0
        prob_rows[key] = {
            "p": probability,
            "p_pct": probability * 100.0,
            "ce_loss": ce_loss,
            "ce_grad_mag": ce_grad_mag,
            "mse_loss": mse_prob_loss,
            "mse_grad_mag": mse_prob_grad_mag,
            "grad_ratio": ratio,
        }
    return {
        "toy_target_0": _TOY_TARGETS[0],
        "toy_target_1": _TOY_TARGETS[1],
        "toy_pred_0": _TOY_PREDICTIONS[0],
        "toy_pred_1": _TOY_PREDICTIONS[1],
        "toy_err_0": _TOY_ERRORS[0],
        "toy_err_1": _TOY_ERRORS[1],
        "toy_err_sum": error_sum,
        "toy_sq_0": squared[0],
        "toy_sq_1": squared[1],
        "toy_mse": mse_loss,
        "toy_trade_err_0": _TOY_TRADE_ERRORS[0],
        "toy_trade_err_1": _TOY_TRADE_ERRORS[1],
        "toy_trade_mse": trade_mse,
        "toy_grad_0": gradients[0],
        "toy_grad_1": gradients[1],
        "probs": prob_rows,
    }


def _network_cache_facts(catalog: EngineCatalog) -> dict[str, object]:
    networks: dict[str, object] = {}
    for summary in catalog.network_profiles:
        width = summary.model_width
        hidden = summary.intermediate_width
        blocks = summary.block_count
        # Per-block mathematical activation values per example (ignoring 1 per-row scalar):
        # residual_stream (D) + normalized (D) + up (F) + gate (F) + gated (F) = 2D + 3F.
        math_per_block_per_row = 2 * width + 3 * hidden
        # Full block record stored by engines (adds next_residual_stream (D)): 3D + 3F.
        record_per_block_per_row = 3 * width + 3 * hidden
        # Total block activations per row across all L blocks (full block records):
        all_blocks_record_per_row = blocks * record_per_block_per_row
        # Up+gate projection parameter count for one block: 2 * F * D; one projection: F * D.
        one_block_projection_weights = hidden * width
        # Per-block checkpointing (store L block inputs + 1 active block intermediates):
        ckpt_per_block_per_row = blocks * width + record_per_block_per_row
        ckpt_per_block_ratio = all_blocks_record_per_row / ckpt_per_block_per_row
        ckpt_per_block_saved_pct = (
            1.0 - ckpt_per_block_per_row / all_blocks_record_per_row
        ) * 100.0
        # sqrt(L) segment checkpointing (exact when sqrt(L) is integer):
        segment_count = max(1, round(math.sqrt(blocks)))
        segment_len = math.ceil(blocks / segment_count)
        ckpt_sqrt_per_row = segment_count * width + segment_len * record_per_block_per_row
        ckpt_sqrt_saved_pct = (1.0 - ckpt_sqrt_per_row / all_blocks_record_per_row) * 100.0
        networks[summary.network_id] = {
            "width": width,
            "hidden": hidden,
            "blocks": blocks,
            "params": summary.parameter_count,
            "dropped_dimensions": hidden - width,
            "one_projection_weights": one_block_projection_weights,
            "math_per_block_per_row": math_per_block_per_row,
            "record_per_block_per_row": record_per_block_per_row,
            "all_blocks_record_per_row": all_blocks_record_per_row,
            "example_batch_size": _EXAMPLE_BATCH_SIZE,
            "all_blocks_record_batch64": _EXAMPLE_BATCH_SIZE * all_blocks_record_per_row,
            "ckpt_per_block_per_row": ckpt_per_block_per_row,
            "ckpt_per_block_ratio": ckpt_per_block_ratio,
            "ckpt_per_block_saved_pct": ckpt_per_block_saved_pct,
            "segment_count": segment_count,
            "segment_len": segment_len,
            "ckpt_sqrt_per_row": ckpt_sqrt_per_row,
            "ckpt_sqrt_saved_pct": ckpt_sqrt_saved_pct,
        }
    return networks


def _irreversible_facts() -> dict[str, object]:
    silu_min_x = _bisect(_silu_derivative, *_SILU_MIN_BRACKET)
    silu_min_y = _silu(silu_min_x)
    pair_y = _silu(_SILU_PAIR_RIGHT)
    pair_left_x = _bisect(lambda candidate: _silu(candidate) - pair_y, *_SILU_PAIR_LEFT_BRACKET)
    return {
        "silu_min_x": silu_min_x,
        "silu_min_y": silu_min_y,
        "silu_pair_right_x": _SILU_PAIR_RIGHT,
        "silu_pair_left_x": pair_left_x,
        "silu_pair_y": pair_y,
        "fp32_fraction_bits": _FP32_FRACTION_BITS,
        "bf16_fraction_bits": _BF16_FRACTION_BITS,
        "bf16_dropped_bits": _BF16_DROPPED_BITS,
        "bf16_collapsed_patterns": 1 << _BF16_DROPPED_BITS,
    }


def _tiny_cache_facts(story: dict[str, object]) -> dict[str, int]:
    rows = int(cast(int, story["rows"]))
    tensor_values = int(cast(int, story["cache_numbers_per_block"]))
    engine_scalars = _ENGINE_RMS_SCALARS_PER_ROW * rows
    return {
        "engine_rms_scalars_per_row": _ENGINE_RMS_SCALARS_PER_ROW,
        "tiny_engine_scalars": engine_scalars,
        "tiny_engine_total": tensor_values + engine_scalars,
    }


def concept_facts(
    root: Path, catalog: EngineCatalog, story: dict[str, object] | None = None
) -> dict[str, object]:
    """All spec- and math-derived facts for the five training-concept pages."""
    scenarios = _load_scenarios(root)
    normative = json.loads((root / _SCEN).read_bytes())["normative_value"]
    apply_count = int(normative["lifecycle"]["apply_count"])
    graph_normative = json.loads((root / _GRAPH).read_bytes())["normative_value"]
    loss_count = len(graph_normative["loss"]["allowed_identities"])
    active_story = story if story is not None else story_facts(root)
    return {
        "loss_count": loss_count,
        "apply_count": apply_count,
        "scen": scenarios,
        "loss": _loss_examples(),
        "cache": _tiny_cache_facts(active_story),
        "net": _network_cache_facts(catalog),
        "irrev": _irreversible_facts(),
    }
