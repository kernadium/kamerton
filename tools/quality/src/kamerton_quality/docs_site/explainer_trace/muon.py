"""Canonical optional Muon (muon_hybrid32) step runner and metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np
from kamerton_benchmark.jsonio import JsonObject, JsonValue
from kamerton_canonical.configuration import OptimizerConfiguration
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.engine.registry import ParameterSpec
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE, muon_cohort_ordinals
from kamerton_canonical.optimizer.muon import arithmetic as muon_arithmetic
from kamerton_canonical.optimizer.muon import newton_schulz as muon_newton_schulz
from kamerton_canonical.optimizer.muon import update as muon_update
from kamerton_canonical.optimizer.muon.blocks import MUON_MATRIX_ROLES
from kamerton_canonical.optimizer.muon.payload import MuonHybridPayload
from kamerton_canonical.optimizer.update import core as optimizer_core
from kamerton_canonical.optimizer.update.core import OptimizerState, OptimizerStepRequest
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext

from .newton_schulz import (
    build_newton_schulz_record,
    newton_schulz_definition,
    observe_newton_schulz,
)
from .optimizers import (
    AdamWOperands,
    adamw_binary32,
    adamw_detail_entry,
    detail_record,
    profile_settings,
    tensors_record,
)
from .setup import (
    DETAIL_STEP_COUNT,
    STEP_COUNT,
    ExplainerSetup,
    binary32_number,
    require_bitwise_equal,
)

MUON_VARIANT: Final = "muon_hybrid32"
MUON_MOMENTUM: Final = 0.5
MUON_NESTEROV: Final = True
MUON_LABEL: Final = "Muon (canonical optional variant)"
MUON_OPTIONAL_SCOPE: Final = (
    "Optional optimizer variant under OPT-STATE-001, implemented in the canonical reference and "
    "the .NET educational engine (full-precision muon_hybrid32 and blockwise 8-bit "
    "muon_hybrid_blockwise8bit). One seed, one batch and untuned settings; not a speed claim or "
    "optimizer ranking."
)


@dataclass(frozen=True)
class MuonMatrixObservation:
    """Observed step intermediates and Newton-Schulz record for one Muon weight matrix."""

    newton_schulz_record: JsonObject
    detail_entry: JsonObject | None


@dataclass
class _MuonLoopState:
    parameters: Mapping[str, FloatTensor]
    optimizer_state: OptimizerState
    previous_muon: dict[str, FloatTensor]
    previous_adamw: dict[str, tuple[FloatTensor, FloatTensor]]
    adam_products: tuple[np.float32, np.float32]


def _apply_muon_parameter_update(
    parameter_before: FloatTensor,
    orthogonal: FloatTensor,
    muon_config: OptimizerConfiguration,
) -> tuple[float, float, float, FloatTensor, FloatTensor, FloatTensor, FloatTensor]:
    extent = muon_arithmetic.round_binary32(max(parameter_before.shape))
    shape_factor = muon_arithmetic.multiply(
        muon_update._MATCH_RMS_FACTOR, muon_arithmetic.square_root(extent)
    )
    adjusted_rate = muon_arithmetic.multiply(muon_config.learning_rate, shape_factor)
    decay_multiplier = muon_arithmetic.subtract(
        1.0, muon_arithmetic.multiply(muon_config.learning_rate, muon_config.weight_decay)
    )
    decayed = np.empty_like(parameter_before)
    scaled_update = np.empty_like(orthogonal)
    delta = np.empty_like(parameter_before)
    computed_after = np.empty_like(parameter_before)
    for row_index, column_index in np.ndindex(parameter_before.shape):
        decayed_value = muon_arithmetic.multiply(
            float(parameter_before[row_index, column_index]), decay_multiplier
        )
        ortho_value = float(orthogonal[row_index, column_index])
        scaled_update[row_index, column_index] = muon_arithmetic.multiply(ortho_value, shape_factor)
        delta_value = muon_arithmetic.multiply(adjusted_rate, ortho_value)
        decayed[row_index, column_index] = decayed_value
        delta[row_index, column_index] = delta_value
        computed_after[row_index, column_index] = muon_arithmetic.subtract(
            decayed_value, delta_value
        )
    return (
        shape_factor,
        adjusted_rate,
        decay_multiplier,
        decayed,
        scaled_update,
        delta,
        computed_after,
    )


def _observe_muon_matrix_step(
    *,
    name: str,
    step_number: int,
    operands: tuple[FloatTensor, FloatTensor, FloatTensor, FloatTensor, FloatTensor],
    muon_config: OptimizerConfiguration,
) -> MuonMatrixObservation:
    """Observe and bitwise-check one canonical Muon matrix update."""
    parameter_before, gradient, momentum_before, parameter_after, momentum_after = operands
    if muon_config.momentum is None:
        raise ValueError("canonical Muon configuration requires an explicit momentum")
    active = np.ones(parameter_before.shape, dtype=np.bool_)
    next_momentum, nesterov_input = muon_update._momentum_direction(
        gradient, momentum_before, muon_config.momentum, active
    )
    require_bitwise_equal(f"step {step_number} {name} Muon momentum", next_momentum, momentum_after)
    ns_trace = observe_newton_schulz(nesterov_input)
    orthogonal = ns_trace.iterates[-1]
    (
        shape_factor,
        adjusted_rate,
        decay_multiplier,
        decayed,
        scaled_update,
        delta,
        computed_after,
    ) = _apply_muon_parameter_update(parameter_before, orthogonal, muon_config)
    require_bitwise_equal(
        f"step {step_number} {name} Muon parameter", computed_after, parameter_after
    )
    include_detail = step_number <= DETAIL_STEP_COUNT
    ns_record = build_newton_schulz_record(
        nesterov_input, ns_trace, include_geometry=include_detail
    )
    detail_entry = (
        detail_record(
            {
                "parameter_before": parameter_before,
                "gradient": gradient,
                "momentum_before": momentum_before,
                "momentum": next_momentum,
                "nesterov_input": nesterov_input,
                "orthogonalized": orthogonal,
                "scale": np.float32(shape_factor),
                "adjusted_learning_rate": np.float32(adjusted_rate),
                "update": scaled_update,
                "decay_multiplier": np.float32(decay_multiplier),
                "decayed_parameter": decayed,
                "delta": delta,
                "parameter_after": parameter_after,
            }
        )
        if include_detail
        else None
    )
    return MuonMatrixObservation(newton_schulz_record=ns_record, detail_entry=detail_entry)


def _extract_muon_payload(
    payload: object, hidden_names: list[str], remainder_names: list[str]
) -> tuple[dict[str, FloatTensor], dict[str, FloatTensor], dict[str, FloatTensor]]:
    if not isinstance(payload, MuonHybridPayload):
        raise TypeError(f"expected MuonHybridPayload, got {type(payload).__name__}")
    muon_momentum: dict[str, FloatTensor] = {}
    for name in hidden_names:
        stored = payload.muon_momentum[name]
        if not isinstance(stored, np.ndarray):
            raise TypeError(f"{name}: expected fp32 muon_momentum tensor")
        muon_momentum[name] = np.asarray(stored, dtype=np.float32).copy()
    first = {
        name: np.asarray(payload.first_moment[name], dtype=np.float32).copy()
        for name in remainder_names
    }
    second = {
        name: np.asarray(payload.second_moment[name], dtype=np.float32).copy()
        for name in remainder_names
    }
    return muon_momentum, first, second


def _verify_muon_cohort_products(
    setup: ExplainerSetup,
    step_number: int,
    first_products: FloatTensor,
    second_products: FloatTensor,
    expected_adam_products: tuple[np.float32, np.float32],
) -> None:
    muon_ordinals = set(muon_cohort_ordinals(setup.parameter_plan))
    adam_indices = [
        ordinal for ordinal in range(first_products.shape[0]) if ordinal not in muon_ordinals
    ]
    muon_indices = sorted(muon_ordinals)
    if not bool((first_products[muon_indices] == np.float32(1.0)).all()) or not bool(
        (second_products[muon_indices] == np.float32(1.0)).all()
    ):
        raise AssertionError(f"step {step_number}: Muon cohort products must remain 1.0")
    if (
        len(set(first_products[adam_indices].tolist())) != 1
        or len(set(second_products[adam_indices].tolist())) != 1
    ):
        raise AssertionError(f"step {step_number}: active AdamW cohorts must age identically")
    require_bitwise_equal(
        f"step {step_number} remainder beta1",
        expected_adam_products[0],
        first_products[adam_indices[0]],
    )
    require_bitwise_equal(
        f"step {step_number} remainder beta2",
        expected_adam_products[1],
        second_products[adam_indices[0]],
    )


def _verify_remainder_parameter(
    spec: ParameterSpec,
    step_number: int,
    tensors: tuple[FloatTensor, FloatTensor, FloatTensor, FloatTensor, FloatTensor],
    loop: _MuonLoopState,
    adamw_settings: Mapping[str, np.float32],
) -> JsonObject | None:
    parameter_before, gradient, parameter_after, first_after, second_after = tensors
    first_before, second_before = loop.previous_adamw[spec.name]
    operands = AdamWOperands(
        parameter_before,
        gradient,
        first_before,
        second_before,
        loop.adam_products[0],
        loop.adam_products[1],
        spec.role == "output_projection_bias",
    )
    replica = adamw_binary32(operands, adamw_settings)
    require_bitwise_equal(
        f"step {step_number} {spec.name} param", replica["parameter_after"], parameter_after
    )
    require_bitwise_equal(
        f"step {step_number} {spec.name} m1", replica["first_moment"], first_after
    )
    require_bitwise_equal(
        f"step {step_number} {spec.name} m2", replica["second_moment"], second_after
    )
    loop.previous_adamw[spec.name] = (first_after, second_after)
    return adamw_detail_entry(operands, replica) if step_number <= DETAIL_STEP_COUNT else None


def _muon_history_entry(
    gradients: Mapping[str, FloatTensor],
    after: Mapping[str, FloatTensor],
    states: tuple[Mapping[str, FloatTensor], Mapping[str, FloatTensor], Mapping[str, FloatTensor]],
    loop: _MuonLoopState,
) -> JsonObject:
    muon_after, first_after, second_after = states
    return {
        "gradient": tensors_record(gradients),
        "parameters_after": tensors_record(after),
        "muon_momentum": tensors_record(muon_after),
        "first_moment": tensors_record(first_after),
        "second_moment": tensors_record(second_after),
        "first_beta_product": binary32_number(loop.adam_products[0]),
        "second_beta_product": binary32_number(loop.adam_products[1]),
        "update_count": int(loop.optimizer_state.cohort_ages.update_count),
    }


def _execute_muon_step(
    setup: ExplainerSetup,
    step_number: int,
    loop: _MuonLoopState,
    muon_config: OptimizerConfiguration,
    adamw_settings: Mapping[str, np.float32],
) -> tuple[np.float32, JsonObject, JsonObject, JsonObject | None]:
    hidden_names, remainder_names = list(loop.previous_muon), list(loop.previous_adamw)
    hidden_set = set(hidden_names)
    loss, gradients, gradient_registry = setup.loss_and_gradients(loop.parameters)
    before = {
        spec.name: np.asarray(loop.parameters[spec.name], dtype=np.float32).copy()
        for spec in setup.specs
    }
    result = optimizer_core.apply_step(
        parameter_plan=setup.parameter_plan,
        optimizer_configuration=muon_config,
        request=OptimizerStepRequest(
            phase_context=OptimizerOnlyContext(),
            parameter_registry=loop.parameters,
            gradient_registry=gradient_registry,
            optimizer_state=loop.optimizer_state,
            freeze_selection=ALL_COHORTS_ACTIVE,
        ),
        parameter_registry_port=setup.registry_port,
    )
    loop.parameters, loop.optimizer_state = result.parameter_registry, result.optimizer_state
    after = {
        spec.name: np.asarray(loop.parameters[spec.name], dtype=np.float32).copy()
        for spec in setup.specs
    }
    muon_after, first_after, second_after = _extract_muon_payload(
        loop.optimizer_state.payload, hidden_names, remainder_names
    )
    loop.adam_products = (
        np.float32(loop.adam_products[0] * adamw_settings["beta_one"]),
        np.float32(loop.adam_products[1] * adamw_settings["beta_two"]),
    )
    _verify_muon_cohort_products(
        setup,
        step_number,
        np.asarray(loop.optimizer_state.cohort_ages.first_beta_product, dtype=np.float32),
        np.asarray(loop.optimizer_state.cohort_ages.second_beta_product, dtype=np.float32),
        loop.adam_products,
    )
    step_ns: JsonObject = {}
    step_detail: JsonObject = {}
    for spec in setup.specs:
        name = spec.name
        if name in hidden_set:
            observation = _observe_muon_matrix_step(
                name=name,
                step_number=step_number,
                operands=(
                    before[name],
                    gradients[name],
                    loop.previous_muon[name],
                    after[name],
                    muon_after[name],
                ),
                muon_config=muon_config,
            )
            step_ns[name] = observation.newton_schulz_record
            if observation.detail_entry is not None:
                step_detail[name] = observation.detail_entry
            loop.previous_muon[name] = muon_after[name]
            continue
        detail_entry = _verify_remainder_parameter(
            spec,
            step_number,
            (before[name], gradients[name], after[name], first_after[name], second_after[name]),
            loop,
            adamw_settings,
        )
        if detail_entry is not None:
            step_detail[name] = detail_entry
    history_entry = _muon_history_entry(
        gradients, after, (muon_after, first_after, second_after), loop
    )
    return loss, history_entry, step_ns, (step_detail if step_number <= DETAIL_STEP_COUNT else None)


def _muon_definition_metadata(hidden_names: list[str], remainder_names: list[str]) -> JsonObject:
    muon_list: list[JsonValue] = list(hidden_names)
    adamw_list: list[JsonValue] = list(remainder_names)
    return {
        "parameter_split": {
            "muon": muon_list,
            "adamw": adamw_list,
            "rule": (
                "Under OPT-STATE-001, Muon updates the block up, gate and down projection "
                "matrices. The input projection, output projection (head), both RMSNorm gains and "
                "the output bias use AdamW with the profile's settings."
            ),
        },
        "momentum": {
            "beta": binary32_number(MUON_MOMENTUM),
            "nesterov": MUON_NESTEROV,
            "form": (
                "i = R32(R32(1 - beta) * g);  m <- R32(R32(beta * m) + i);  "
                "u = R32(i + R32(beta * m))  (ordered binary32, OPT-STATE-001)"
            ),
            "initial_buffer": "zeros",
        },
        "newton_schulz": newton_schulz_definition(),
        "scale": (
            "shape_factor = 0.2 * sqrt(max(rows, cols))  (Moonlight match-RMS scaling, "
            "0.28284273 for 2 x 2); adjusted_rate = R32(lr * shape_factor)"
        ),
        "weight_decay": "decoupled, applied before the update: R32(w * R32(1 - R32(lr * wd)))",
        "parameter_update": "w <- R32(R32(w * decay) - R32(adjusted_rate * X5))",
    }


def _build_muon_run_record(
    muon_config: OptimizerConfiguration,
    hidden_names: list[str],
    remainder_names: list[str],
    losses: list[np.float32],
    sections: tuple[JsonObject, JsonObject, JsonObject],
) -> JsonObject:
    history, details, newton_schulz_steps = sections
    return {
        "label": MUON_LABEL,
        "provenance": "canonical-reference",
        "variant": MUON_VARIANT,
        "source": (
            "kamerton_canonical.optimizer.update.core.apply_step (muon_hybrid32), one call per "
            "step; gradients from the reference forward (FP32 mode, cached) and backward"
        ),
        "optional_variant_scope": MUON_OPTIONAL_SCOPE,
        "source_variant": {
            "variant": (
                "Canonical OPT-STATE-001 muon_hybrid32 (FP32 Nesterov EMA + 5 FP32 "
                "Newton-Schulz iterations + Moonlight match-RMS scaling + FP32 AdamW remainder)"
            ),
            "contract": "spec/decisions/OPT-STATE-001.json",
            "numerics_contract": "spec/decisions/NUMERICS-001.json",
            "upstream_url": "https://github.com/KellerJordan/Muon",
            "upstream_title": "KellerJordan/Muon and Moonlight match-RMS scaling",
        },
        "definition": _muon_definition_metadata(hidden_names, remainder_names),
        "settings": {
            "learning_rate": binary32_number(muon_config.learning_rate),
            "weight_decay": binary32_number(muon_config.weight_decay),
            "momentum": binary32_number(MUON_MOMENTUM),
            "nesterov": MUON_NESTEROV,
            "newton_schulz_iterations": muon_newton_schulz._ITERATION_COUNT,
            "match_rms_factor": binary32_number(muon_update._MATCH_RMS_FACTOR),
            "adamw_parameters": "the profile's AdamW settings (see /optimizers/adamw/settings)",
            "note": (
                "Canonical muon_hybrid32 with the profile's learning rate, weight decay and AdamW "
                "settings, and momentum 0.5 (matching tools/docs-site/data/reference-examples.json "
                "and optimizers.html)."
            ),
        },
        "arithmetic": (
            "ordered binary32 (kamerton_canonical.optimizer.muon), one rounding per operation, "
            "left-to-right sums, no fused multiply-add"
        ),
        "loss": {
            "value": [binary32_number(value) for value in losses],
            "storage": "fp32",
            "source": "reference stored MSE loss before step 1, then after every step",
            "index": "value[k] = loss after k steps (k = 0 is the starting loss)",
        },
        "history": history,
        "detail": details,
        "newton_schulz": newton_schulz_steps,
    }


def run_canonical_muon(setup: ExplainerSetup) -> JsonObject:
    """Run STEP_COUNT canonical muon_hybrid32 steps through optimizer_core.apply_step."""
    hidden_names = [spec.name for spec in setup.specs if spec.role in MUON_MATRIX_ROLES]
    remainder_names = [spec.name for spec in setup.specs if spec.role not in MUON_MATRIX_ROLES]
    muon_config = setup.optimizer_config(
        weight_decay=setup.optimizer_configuration.weight_decay,
        variant=MUON_VARIANT,
        momentum=MUON_MOMENTUM,
    )
    adamw_settings = profile_settings(setup)
    initial_params: Mapping[str, FloatTensor] = {
        name: tensor.copy() for name, tensor in setup.initial_parameters.items()
    }
    loop = _MuonLoopState(
        parameters=initial_params,
        optimizer_state=optimizer_core.create_state(
            parameter_plan=setup.parameter_plan,
            optimizer_configuration=muon_config,
            parameter_registry=initial_params,
            parameter_registry_port=setup.registry_port,
        ),
        previous_muon={name: np.zeros_like(initial_params[name]) for name in hidden_names},
        previous_adamw={
            name: (np.zeros_like(initial_params[name]), np.zeros_like(initial_params[name]))
            for name in remainder_names
        },
        adam_products=(np.float32(1.0), np.float32(1.0)),
    )
    losses: list[np.float32] = []
    history: JsonObject = {}
    details: JsonObject = {}
    newton_schulz_steps: JsonObject = {}
    for step_number in range(1, STEP_COUNT + 1):
        loss, history_entry, step_ns, step_detail = _execute_muon_step(
            setup, step_number, loop, muon_config, adamw_settings
        )
        losses.append(loss)
        history[str(step_number)] = history_entry
        newton_schulz_steps[str(step_number)] = step_ns
        if step_detail is not None:
            details[str(step_number)] = step_detail
    losses.append(setup.loss_only(loop.parameters))
    return _build_muon_run_record(
        muon_config,
        hidden_names,
        remainder_names,
        losses,
        (history, details, newton_schulz_steps),
    )
