"""Explicit, bounded fictional learning and two-weight landscape demonstrations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import cast

import numpy as np
from kamerton_benchmark.jsonio import JsonObject, JsonValue
from kamerton_canonical.configuration import (
    OptimizerConfiguration,
    OptimizerVariant,
    WorkloadConfiguration,
)
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.engine import (
    ForwardEvaluationRequest,
    ForwardNumericRequest,
    GradientRegistry,
    evaluate_forward,
)
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.update.core import OptimizerState, OptimizerStepRequest
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
)

from .reference_examples import (
    ExampleConfiguration,
    _context,
    _initial,
    _model,
    _optimizer,
    evaluate_example,
    graph_run,
)

_WEIGHT = "blocks.00000000.up_projection.weight"
_DEMO_STEPS = 64
_GRID_EDGE = 9


def _dip(
    horizontal: float, vertical: float, depth: float, width: float
) -> tuple[float, float, float]:
    # A user-selected artificial compact dip, explicitly not part of the network equation.
    offset_horizontal, offset_vertical = horizontal - 0.5, vertical + 0.5
    radius = (offset_horizontal**2 + offset_vertical**2) / width**2
    if radius >= 1:
        return 0.0, 0.0, 0.0
    derivative = 4 * depth * (1 - radius) / width**2
    return (
        -depth * (1 - radius) ** 2,
        derivative * offset_horizontal,
        derivative * offset_vertical,
    )


def _observation(parameters: Mapping[str, FloatTensor]) -> tuple[float, GradientRegistry]:
    model = _model()
    workload = WorkloadConfiguration(batch_size=2, loss_identity="mean_squared_error")
    _forward, result = evaluate_example(
        ExampleConfiguration(model, workload, _context(model, workload, "adamw32", 0.01), "fp32"),
        parameters,
        np.array([[0.7, 0.2], [0.9, 0.8]], dtype=np.float32),
        np.array([[0.8, 0.4], [0.9, 0.1]], dtype=np.float32),
    )
    return float(result.loss), result.gradient_registry


def _apply(
    parameters: Mapping[str, FloatTensor],
    state: OptimizerState,
    optimizer: OptimizerConfiguration,
    gradient: FloatTensor,
) -> tuple[Mapping[str, FloatTensor], OptimizerState]:
    selected = {name: np.zeros_like(value) for name, value in parameters.items()}
    selected[_WEIGHT][0] = gradient
    updated = apply_step(
        graph_configuration=_model(),
        optimizer_configuration=optimizer,
        request=OptimizerStepRequest(
            parameter_registry=parameters,
            gradient_registry=GradientRegistry(
                entries=selected, source_parameter_generation_id=state.parameter_generation_id
            ),
            optimizer_state=state,
            freeze_selection=ALL_COHORTS_ACTIVE,
            phase_context=OptimizerOnlyContext(),
        ),
    )
    return updated.parameter_registry, updated.optimizer_state


def _surface(parameters: Mapping[str, FloatTensor], depth: float, width: float) -> list[JsonValue]:
    surface: list[JsonValue] = []
    for vertical in np.linspace(-2, 2, _GRID_EDGE):
        for horizontal in np.linspace(-2, 2, _GRID_EDGE):
            candidate = {name: value.copy() for name, value in parameters.items()}
            candidate[_WEIGHT][0] = [horizontal, vertical]
            loss, _gradient = _observation(candidate)
            artificial, _first, _second = _dip(float(horizontal), float(vertical), depth, width)
            surface.append(
                {
                    "horizontal": float(horizontal),
                    "vertical": float(vertical),
                    "network_loss": loss,
                    "artificial_dip": artificial,
                    "displayed_sum": loss + artificial,
                }
            )
    return surface


def landscape(variant: OptimizerVariant, rate: float, depth: float, width: float) -> JsonObject:
    parameters = _initial(_model())
    optimizer = replace(_optimizer(variant, rate), weight_decay=0.0)
    state = create_state(
        graph_configuration=_model(),
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    surface = _surface(parameters, depth, width)
    path: list[JsonValue] = []
    for ordinal in range(_DEMO_STEPS):
        loss, gradients = _observation(parameters)
        horizontal, vertical = (float(value) for value in parameters[_WEIGHT][0])
        artificial, first, second = _dip(horizontal, vertical, depth, width)
        path.append(
            {
                "step": ordinal,
                "horizontal": horizontal,
                "vertical": vertical,
                "network_loss": loss,
                "artificial_dip": artificial,
                "displayed_sum": loss + artificial,
            }
        )
        gradient = gradients.entries[_WEIGHT][0].copy()
        gradient += np.array([first, second], dtype=np.float32)
        parameters, state = _apply(parameters, state, optimizer, gradient)
    return {
        "scope": "fictional_two_weight_slice_with_user_selected_artificial_dip",
        "qualification": "not_claimed",
        "optimizer": variant,
        "learning_rate": rate,
        "weight_decay": 0.0,
        "depth": depth,
        "width": width,
        "grid_edge": _GRID_EDGE,
        "surface": surface,
        "path": path,
        "fixed_roles": (
            "All other parameters are held; only the first up-projection row has a gradient."
        ),
    }


def _prediction_map(parameters: Mapping[str, FloatTensor]) -> JsonObject:
    points = [
        (float(horizontal), float(vertical))
        for vertical in np.linspace(0, 1, _GRID_EDGE)
        for horizontal in np.linspace(0, 1, _GRID_EDGE)
    ]
    inputs = np.asarray(points, dtype=np.float32)
    workload = WorkloadConfiguration(batch_size=len(points), loss_identity="mean_squared_error")
    result = evaluate_forward(
        _model(),
        workload,
        parameters,
        inputs,
        ForwardEvaluationRequest(
            batch_identity="docs.fictional-unseen-grid",
            configuration_sha256=_context(_model(), workload, "adamw32", 0.01),
            numeric_request=ForwardNumericRequest(numeric_mode="fp32"),
            retain_activation_cache=False,
        ),
    )
    return {
        "points": [list(point) for point in points],
        "prediction": result.output.tolist(),
        "grid_edge": _GRID_EDGE,
    }


def learning_map(variant: OptimizerVariant, rate: float) -> JsonObject:
    run = graph_run("fp32", variant, rate, step_count=_DEMO_STEPS)
    final = {
        name: np.asarray(value, dtype=np.float32)
        for name, value in cast(JsonObject, run["final_parameters"]).items()
    }
    return {
        "scope": "fictional_two_row_fit_not_generalization_or_learning_quality_proof",
        "qualification": "not_claimed",
        "optimizer": variant,
        "learning_rate": rate,
        "steps": _DEMO_STEPS,
        "history": run["history"],
        "before": _prediction_map(_initial(_model())),
        "after": _prediction_map(final),
        "training_inputs": [[0.7, 0.2], [0.9, 0.8]],
        "training_targets": [[0.8, 0.4], [0.9, 0.1]],
        "grid_truth": "not_defined_no_holdout_accuracy_or_passmark",
    }
