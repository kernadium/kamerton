"""Canonical AdamW and educational comparison optimizers (Adam, SGD with momentum)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np
from kamerton_benchmark.jsonio import JsonObject
from kamerton_canonical.configuration import OptimizerConfiguration
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.state_persistence.storage import AdamW32Payload
from kamerton_canonical.optimizer.update import core as optimizer_core
from kamerton_canonical.optimizer.update.core import OptimizerStepRequest
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext

from .setup import (
    DETAIL_STEP_COUNT,
    STEP_COUNT,
    ExplainerSetup,
    binary32_number,
    nested_numbers,
    require_bitwise_equal,
)

SGD_MOMENTUM: Final = 0.9
_SHARED_COMPARISON_METADATA: Final[JsonObject] = {
    "starting_weights": "/network/parameters (the same starting weights as the AdamW run)",
    "gradients": (
        "reference forward (FP32 mode, cached) and backward at each step's derived weights"
    ),
    "arithmetic": (
        "binary32 (NumPy float32), one rounding per operation, left-to-right sums, "
        "no fused multiply-add"
    ),
    "not_a_result": (
        "A comparison computed for this explainer only. It is not an optimizer of the project's "
        "engines, was not tuned, and says nothing about speed or about which optimizer is better "
        "in general."
    ),
}


@dataclass(frozen=True)
class AdamWOperands:
    """Per-parameter inputs to one explicit binary32 AdamW step."""

    parameter: FloatTensor
    gradient: FloatTensor
    first_moment: FloatTensor
    second_moment: FloatTensor
    first_beta_product: np.float32
    second_beta_product: np.float32
    exempt_from_decay: bool


def profile_settings(
    setup: ExplainerSetup, weight_decay: float | None = None
) -> dict[str, np.float32]:
    """Extract binary32 AdamW hyperparameters from the loaded profile."""
    configuration = setup.optimizer_configuration
    effective_decay = configuration.weight_decay if weight_decay is None else weight_decay
    return {
        "learning_rate": np.float32(configuration.learning_rate),
        "beta_one": np.float32(configuration.beta_one),
        "beta_two": np.float32(configuration.beta_two),
        "optimizer_epsilon": np.float32(configuration.optimizer_epsilon),
        "weight_decay": np.float32(effective_decay),
    }


def settings_record(settings: Mapping[str, np.float32]) -> JsonObject:
    """Serialize binary32 scalar settings to shortest round-tripping JSON floats."""
    return {key: binary32_number(value) for key, value in settings.items()}


def tensors_record(tensors: Mapping[str, FloatTensor]) -> JsonObject:
    """Serialize a mapping of binary32 tensors to JSON nested arrays."""
    return {name: nested_numbers(value, binary32_number) for name, value in tensors.items()}


def detail_record(values: Mapping[str, FloatTensor | np.float32]) -> JsonObject:
    """Serialize scalar and tensor binary32 detail intermediates."""
    return {
        key: (
            binary32_number(value)
            if isinstance(value, np.float32)
            else nested_numbers(value, binary32_number)
        )
        for key, value in values.items()
    }


def adamw_binary32(
    operands: AdamWOperands,
    settings: Mapping[str, np.float32],
) -> dict[str, FloatTensor | np.float32]:
    """Compute canonical AdamW arithmetic operation-for-operation in binary32."""
    beta_one, beta_two = settings["beta_one"], settings["beta_two"]
    learning_rate, epsilon = settings["learning_rate"], settings["optimizer_epsilon"]
    weight_decay = settings["weight_decay"]

    first_bias_correction = np.full(
        operands.parameter.shape, np.float32(1.0) - operands.first_beta_product, dtype=np.float32
    )
    second_bias_correction = np.full(
        operands.parameter.shape, np.float32(1.0) - operands.second_beta_product, dtype=np.float32
    )
    one_minus_beta_one = np.float32(1.0 - float(beta_one))
    first_moment_decay = np.asarray(beta_one * operands.first_moment, dtype=np.float32)
    first_moment_innovation = np.asarray(one_minus_beta_one * operands.gradient, dtype=np.float32)
    first_moment = np.asarray(first_moment_decay + first_moment_innovation, dtype=np.float32)
    gradient_square = np.asarray(operands.gradient * operands.gradient, dtype=np.float32)
    one_minus_beta_two = np.float32(1.0 - float(beta_two))
    second_moment_decay = np.asarray(beta_two * operands.second_moment, dtype=np.float32)
    second_moment_innovation = np.asarray(one_minus_beta_two * gradient_square, dtype=np.float32)
    second_moment = np.asarray(second_moment_decay + second_moment_innovation, dtype=np.float32)
    corrected_first = np.asarray(first_moment / first_bias_correction, dtype=np.float32)
    corrected_second = np.asarray(second_moment / second_bias_correction, dtype=np.float32)
    second_moment_root = np.asarray(np.sqrt(corrected_second), dtype=np.float32)
    denominator = np.asarray(second_moment_root + epsilon, dtype=np.float32)
    adaptive_direction = np.asarray(corrected_first / denominator, dtype=np.float32)
    decay_fraction = np.float32(float(learning_rate) * float(weight_decay))
    decay_multiplier = (
        np.float32(1.0) if operands.exempt_from_decay else np.float32(1.0 - float(decay_fraction))
    )
    decayed_parameter = np.asarray(operands.parameter * decay_multiplier, dtype=np.float32)
    adaptive_delta = np.asarray(learning_rate * adaptive_direction, dtype=np.float32)
    parameter_after = np.asarray(decayed_parameter - adaptive_delta, dtype=np.float32)
    return {
        "first_bias_correction": first_bias_correction,
        "second_bias_correction": second_bias_correction,
        "one_minus_beta_one": one_minus_beta_one,
        "first_moment_decay": first_moment_decay,
        "first_moment_innovation": first_moment_innovation,
        "first_moment": first_moment,
        "gradient_square": gradient_square,
        "one_minus_beta_two": one_minus_beta_two,
        "second_moment_decay": second_moment_decay,
        "second_moment_innovation": second_moment_innovation,
        "second_moment": second_moment,
        "corrected_first": corrected_first,
        "corrected_second": corrected_second,
        "second_moment_root": second_moment_root,
        "denominator": denominator,
        "adaptive_direction": adaptive_direction,
        "decay_fraction": decay_fraction,
        "decay_multiplier": decay_multiplier,
        "decayed_parameter": decayed_parameter,
        "adaptive_delta": adaptive_delta,
        "parameter_after": parameter_after,
    }


def adamw_detail_entry(
    operands: AdamWOperands,
    step_values: Mapping[str, FloatTensor | np.float32],
) -> JsonObject:
    """Format one parameter's AdamW per-step detail record."""
    return detail_record(
        {
            "parameter_before": operands.parameter,
            "gradient": operands.gradient,
            "first_moment_before": operands.first_moment,
            "second_moment_before": operands.second_moment,
            "first_beta_product": operands.first_beta_product,
            "second_beta_product": operands.second_beta_product,
            **step_values,
        }
    )


def _require_adamw32_payload(payload: object) -> AdamW32Payload:
    if not isinstance(payload, AdamW32Payload):
        raise TypeError(f"expected AdamW32Payload, got {type(payload).__name__}")
    return payload


def _verify_and_record_adamw_step(
    setup: ExplainerSetup,
    step_number: int,
    step_inputs: tuple[
        dict[str, FloatTensor],
        dict[str, FloatTensor],
        dict[str, tuple[FloatTensor, FloatTensor]],
        tuple[np.float32, np.float32],
    ],
    step_outputs: tuple[
        dict[str, FloatTensor],
        dict[str, FloatTensor],
        dict[str, FloatTensor],
        Mapping[str, np.float32],
    ],
) -> JsonObject | None:
    before, gradients, previous_moments, beta_products = step_inputs
    after, first_after, second_after, settings = step_outputs
    step_detail: JsonObject = {}
    for spec in setup.specs:
        name = spec.name
        first_before, second_before = previous_moments[name]
        operands = AdamWOperands(
            parameter=before[name],
            gradient=gradients[name],
            first_moment=first_before,
            second_moment=second_before,
            first_beta_product=beta_products[0],
            second_beta_product=beta_products[1],
            exempt_from_decay=spec.role == "output_projection_bias",
        )
        replica = adamw_binary32(operands, settings)
        require_bitwise_equal(
            f"step {step_number} {name} parameter", replica["parameter_after"], after[name]
        )
        require_bitwise_equal(
            f"step {step_number} {name} first moment", replica["first_moment"], first_after[name]
        )
        require_bitwise_equal(
            f"step {step_number} {name} second moment",
            replica["second_moment"],
            second_after[name],
        )
        previous_moments[name] = (first_after[name], second_after[name])
        if step_number <= DETAIL_STEP_COUNT:
            step_detail[name] = adamw_detail_entry(operands, replica)
    return step_detail if step_number <= DETAIL_STEP_COUNT else None


def _adamw_history_entry(
    gradients: Mapping[str, FloatTensor],
    after: Mapping[str, FloatTensor],
    moments: tuple[Mapping[str, FloatTensor], Mapping[str, FloatTensor]],
    cohort_metadata: tuple[FloatTensor, FloatTensor, int] | None,
) -> JsonObject:
    entry: JsonObject = {
        "gradient": tensors_record(gradients),
        "parameters_after": tensors_record(after),
    }
    if cohort_metadata is not None:
        first_after, second_after = moments
        first_products, second_products, update_count = cohort_metadata
        entry.update(
            {
                "first_moment": tensors_record(first_after),
                "second_moment": tensors_record(second_after),
                "first_beta_product": binary32_number(first_products[0]),
                "second_beta_product": binary32_number(second_products[0]),
                "update_count": update_count,
                "cohort_count": int(first_products.shape[0]),
            }
        )
    return entry


def _run_adamw_chain(
    setup: ExplainerSetup,
    optimizer_config: OptimizerConfiguration,
    settings: Mapping[str, np.float32],
    *,
    include_state_history: bool,
) -> tuple[list[np.float32], JsonObject, JsonObject]:
    names = [spec.name for spec in setup.specs]
    parameters: Mapping[str, FloatTensor] = {
        name: tensor.copy() for name, tensor in setup.initial_parameters.items()
    }
    state = optimizer_core.create_state(
        parameter_plan=setup.parameter_plan,
        optimizer_configuration=optimizer_config,
        parameter_registry=parameters,
        parameter_registry_port=setup.registry_port,
    )
    losses: list[np.float32] = []
    history: JsonObject = {}
    details: JsonObject = {}
    previous_moments = {
        name: (np.zeros_like(parameters[name]), np.zeros_like(parameters[name])) for name in names
    }
    beta_products = (np.float32(1.0), np.float32(1.0))

    for step_number in range(1, STEP_COUNT + 1):
        loss, gradients, gradient_registry = setup.loss_and_gradients(parameters)
        losses.append(loss)
        before = {name: np.asarray(parameters[name], dtype=np.float32).copy() for name in names}
        result = optimizer_core.apply_step(
            parameter_plan=setup.parameter_plan,
            optimizer_configuration=optimizer_config,
            request=OptimizerStepRequest(
                phase_context=OptimizerOnlyContext(),
                parameter_registry=parameters,
                gradient_registry=gradient_registry,
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            parameter_registry_port=setup.registry_port,
        )
        parameters, state = result.parameter_registry, result.optimizer_state
        payload = _require_adamw32_payload(state.payload)
        after = {name: np.asarray(parameters[name], dtype=np.float32).copy() for name in names}
        first_after = {
            name: np.asarray(payload.first_moment[name], dtype=np.float32).copy() for name in names
        }
        second_after = {
            name: np.asarray(payload.second_moment[name], dtype=np.float32).copy() for name in names
        }
        first_products = np.asarray(state.cohort_ages.first_beta_product, dtype=np.float32)
        second_products = np.asarray(state.cohort_ages.second_beta_product, dtype=np.float32)
        if len(set(first_products.tolist())) != 1 or len(set(second_products.tolist())) != 1:
            raise AssertionError("with no frozen cohorts every cohort ages identically")
        beta_products = (
            np.float32(beta_products[0] * settings["beta_one"]),
            np.float32(beta_products[1] * settings["beta_two"]),
        )
        require_bitwise_equal(f"step {step_number} beta1", beta_products[0], first_products[0])
        require_bitwise_equal(f"step {step_number} beta2", beta_products[1], second_products[0])
        step_detail = _verify_and_record_adamw_step(
            setup,
            step_number,
            (before, gradients, previous_moments, beta_products),
            (after, first_after, second_after, settings),
        )
        if step_detail is not None:
            details[str(step_number)] = step_detail
        cohort_info = (
            (first_products, second_products, int(state.cohort_ages.update_count))
            if include_state_history
            else None
        )
        history[str(step_number)] = _adamw_history_entry(
            gradients, after, (first_after, second_after), cohort_info
        )
    losses.append(setup.loss_only(parameters))
    return losses, history, details


def _loss_record(losses: list[np.float32], source: str) -> JsonObject:
    return {
        "value": [binary32_number(value) for value in losses],
        "storage": "fp32",
        "source": source,
        "index": "value[k] = loss after k steps (k = 0 is the starting loss)",
    }


def run_canonical_adamw(setup: ExplainerSetup) -> JsonObject:
    """Run STEP_COUNT canonical AdamW32 steps through optimizer_core.apply_step."""
    settings = profile_settings(setup)
    losses, history, details = _run_adamw_chain(
        setup, setup.optimizer_configuration, settings, include_state_history=True
    )
    return {
        "label": "AdamW (ours)",
        "provenance": "canonical-reference",
        "source": (
            "kamerton_canonical.optimizer.update.core.apply_step (adamw32), one call per step; "
            "gradients from the reference forward (FP32 mode, cached) and backward"
        ),
        "detail_source": (
            "explicit binary32 AdamW intermediates matching kamerton_canonical.optimizer.update, "
            "checked bitwise against every canonical apply_step parameter, moment and beta product"
        ),
        "settings": settings_record(settings),
        "exempt_from_weight_decay": ["output_projection.bias"],
        "bias_correction": (
            "per-update-cohort running products: product <- fl32(product * beta) before each "
            "update; correction = fl32(1 - product)"
        ),
        "arithmetic": "binary32, one rounding per operation (reference optimizer/update/update.py)",
        "loss": _loss_record(
            losses, "reference stored MSE loss before step 1, then after every step"
        ),
        "history": history,
        "detail": details,
    }


def run_comparison_adam(setup: ExplainerSetup) -> JsonObject:
    """Run STEP_COUNT educational Adam (weight_decay=0) steps verified against apply_step."""
    settings = profile_settings(setup, weight_decay=0.0)
    adam_config = setup.optimizer_config(weight_decay=0.0)
    losses, history, details = _run_adamw_chain(
        setup, adam_config, settings, include_state_history=False
    )
    return {
        "label": "Adam (comparison)",
        "provenance": "derived-comparison",
        **_SHARED_COMPARISON_METADATA,
        "definition": (
            "Exactly our AdamW arithmetic (reference optimizer/update/update.py, per-cohort "
            "running products for bias correction) with weight decay 0: no decoupled decay on any "
            "parameter."
        ),
        "settings": settings_record(settings),
        "references": [
            {
                "title": "Adam: A Method for Stochastic Optimization (Kingma and Ba)",
                "url": "https://arxiv.org/abs/1412.6980",
                "version": "arXiv:1412.6980v9 (30 Jan 2017)",
                "retrieved": "2026-10-22",
                "kind": "paper",
            }
        ],
        "loss": _loss_record(
            losses, "reference stored MSE loss of these derived weights (reference forward)"
        ),
        "history": history,
        "detail": details,
    }


def _apply_sgd_step(
    setup: ExplainerSetup,
    parameters: Mapping[str, FloatTensor],
    gradients: Mapping[str, FloatTensor],
    buffers: dict[str, FloatTensor],
    record_detail: bool,
) -> tuple[dict[str, FloatTensor], JsonObject]:
    learning_rate = np.float32(setup.optimizer_configuration.learning_rate)
    momentum = np.float32(SGD_MOMENTUM)
    next_parameters: dict[str, FloatTensor] = {}
    step_detail: JsonObject = {}
    for spec in setup.specs:
        name = spec.name
        parameter, gradient = parameters[name], gradients[name]
        previous = buffers.get(name, np.zeros_like(parameter))
        if name in buffers:
            momentum_decay = np.asarray(momentum * buffers[name], dtype=np.float32)
            updated_buffer = np.asarray(momentum_decay + gradient, dtype=np.float32)
        else:
            momentum_decay = np.zeros_like(parameter)
            updated_buffer = gradient.copy()
        delta = np.asarray(learning_rate * updated_buffer, dtype=np.float32)
        new_parameter = np.asarray(parameter - delta, dtype=np.float32)
        buffers[name] = updated_buffer
        next_parameters[name] = new_parameter
        if record_detail:
            step_detail[name] = detail_record(
                {
                    "parameter_before": parameter,
                    "gradient": gradient,
                    "momentum_before": previous,
                    "momentum_decay": momentum_decay,
                    "momentum": updated_buffer,
                    "delta": delta,
                    "parameter_after": new_parameter,
                }
            )
    return next_parameters, step_detail


def run_comparison_sgd(setup: ExplainerSetup) -> JsonObject:
    """Run STEP_COUNT educational SGD-with-momentum steps in explicit binary32."""
    parameters: dict[str, FloatTensor] = {
        name: tensor.copy() for name, tensor in setup.initial_parameters.items()
    }
    buffers: dict[str, FloatTensor] = {}
    losses: list[np.float32] = []
    history: JsonObject = {}
    details: JsonObject = {}
    for step_number in range(1, STEP_COUNT + 1):
        loss, gradients, _ = setup.loss_and_gradients(parameters)
        losses.append(loss)
        parameters, step_detail = _apply_sgd_step(
            setup, parameters, gradients, buffers, step_number <= DETAIL_STEP_COUNT
        )
        history[str(step_number)] = {
            "gradient": tensors_record(gradients),
            "parameters_after": tensors_record(parameters),
        }
        if step_number <= DETAIL_STEP_COUNT:
            details[str(step_number)] = step_detail
    losses.append(setup.loss_only(parameters))
    return {
        "label": "SGD with momentum (comparison)",
        "provenance": "derived-comparison",
        **_SHARED_COMPARISON_METADATA,
        "definition": (
            "PyTorch SGD semantics with momentum mu, no dampening, no Nesterov, no weight decay: "
            "b_1 = g_1, b_t = fl32(mu * b_{t-1}) + g_t (one rounding), w <- w - fl32(lr * b_t)."
        ),
        "settings": {
            "learning_rate": binary32_number(setup.optimizer_configuration.learning_rate),
            "momentum": binary32_number(SGD_MOMENTUM),
            "dampening": 0.0,
            "weight_decay": 0.0,
            "nesterov": False,
            "note": (
                "learning rate = the profile's; momentum 0.9 is the classic heavy-ball value "
                "(PyTorch's default momentum is 0)"
            ),
        },
        "references": [
            {
                "title": "SGD (PyTorch documentation, torch.optim.SGD)",
                "url": "https://docs.pytorch.org/docs/2.14/generated/torch.optim.SGD.html",
                "version": "PyTorch 2.14 documentation",
                "retrieved": "2026-10-22",
                "kind": "upstream-docs",
            }
        ],
        "loss": _loss_record(
            losses, "reference stored MSE loss of these derived weights (reference forward)"
        ),
        "history": history,
        "detail": details,
    }
