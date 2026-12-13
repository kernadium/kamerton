"""Explainer learning chapter ('It learns the rule by itself') from the canonical reference."""

from __future__ import annotations

import platform
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np
from kamerton_benchmark.jsonio import JsonObject, JsonValue
from kamerton_canonical.data_type import CANONICAL_NUMERICS_ID, Float64Tensor, FloatTensor
from kamerton_canonical.engine import (
    BackwardRequest,
    CachedForwardRequest,
    ForwardEvaluationRequest,
    ForwardNumericRequest,
    backward,
    evaluate_forward,
    forward,
)
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.update import core as optimizer_core
from kamerton_canonical.optimizer.update.core import OptimizerStepRequest
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext

from .setup import PARAMETER_SEED, PROFILE_RELATIVE_PATH, ExplainerSetup

LEARNING_SCHEMA: Final = "kamerton.docs-explainer-learning/v1"
EVENING_COUNT: Final = 400
DATA_SEED: Final = 2026
ORDER_SEED: Final = 7
EPOCHS: Final = 80
NOISE_STDDEV: Final = 0.03
ADOPTED_RULE: Final = "gradual"
ALTERNATIVE_RULE: Final = "sharp"
_RATING_MIN: Final = 0.1
_RATING_MAX: Final = 1.0
_TIREDNESS_MIN: Final = 0.0
_TIREDNESS_MAX: Final = 1.0
_ENJOYMENT_BASE: Final = 0.05
_ENJOYMENT_SLOPE: Final = 0.9
_SLEEPINESS_BASE: Final = 0.1
_SLEEPINESS_SLOPE: Final = 0.8
_SHARP_THRESHOLD: Final = 0.75
_SHARP_WIDTH: Final = 0.15
_GRID_RATING_COUNT: Final = 19
_GRID_TIREDNESS_COUNT: Final = 21
_GRID_STEP: Final = 0.05
_DECIMAL_PLACES: Final = 2
_SQRT_TWO_RADICAND: Final = 2.0

RULES_DESCRIPTION: Final[Mapping[str, Mapping[str, str]]] = {
    "sharp": {
        "enjoyment": "0.05 + 0.9 * rating",
        "sleepiness": "0.1 + 0.8 * tiredness * (1 - brilliant)",
        "brilliant": "clip((rating - 0.75) / 0.15, 0, 1)",
    },
    "gradual": {
        "enjoyment": "0.05 + 0.9 * rating",
        "sleepiness": "0.1 + 0.8 * tiredness * (1 - rating)",
    },
}
RULE_COMMON_DESCRIPTION: Final[Mapping[str, str]] = {
    "noise": f"each score plus Normal(0, {NOISE_STDDEV}), clipped to 0..1",
    "inputs": (
        "rating uniform in 0.1..1.0 (a rating out of 10, divided by 10); tiredness uniform in 0..1"
    ),
    "draw_order": (
        "rating (400), tiredness (400), enjoyment noise (400), sleepiness noise (400), "
        "from one default_rng(DATA_SEED)"
    ),
}
GRID_RATINGS: Final[list[float]] = [
    round(_RATING_MIN + _GRID_STEP * index, _DECIMAL_PLACES) for index in range(_GRID_RATING_COUNT)
]
GRID_TIREDNESS: Final[list[float]] = [
    round(_GRID_STEP * index, _DECIMAL_PLACES) for index in range(_GRID_TIREDNESS_COUNT)
]


@dataclass(frozen=True)
class ProbeEvening:
    """One held-out fictional evening used to check generalization."""

    name: str
    rating_out_of_10: str
    features: tuple[float, float]


PROBES: Final[tuple[ProbeEvening, ...]] = (
    ProbeEvening("tired, brilliant film", "9.5", (0.95, 0.9)),
    ProbeEvening("tired, dull film", "3", (0.3, 0.9)),
    ProbeEvening("fresh, brilliant film", "9.5", (0.95, 0.1)),
    ProbeEvening("fresh, dull film", "3", (0.3, 0.1)),
)


@dataclass(frozen=True)
class LearningRunResult:
    """Outputs of one full learning run for a single stated rule."""

    rule_name: str
    inputs: FloatTensor
    targets: FloatTensor
    losses: list[float]
    before_grid: FloatTensor
    after_grid: FloatTensor
    rule_grid: Float64Tensor
    probes: list[JsonValue]
    trained_parameters: dict[str, FloatTensor]
    measured: JsonObject
    steps: int


def _rule_scores(
    rating: Float64Tensor, tiredness: Float64Tensor, rule_name: str
) -> tuple[Float64Tensor, Float64Tensor]:
    enjoyment = np.asarray(_ENJOYMENT_BASE + _ENJOYMENT_SLOPE * rating, dtype=np.float64)
    if rule_name == "gradual":
        sleepiness = np.asarray(
            _SLEEPINESS_BASE + _SLEEPINESS_SLOPE * tiredness * (1.0 - rating), dtype=np.float64
        )
        return enjoyment, sleepiness
    brilliant = np.clip((rating - _SHARP_THRESHOLD) / _SHARP_WIDTH, 0.0, 1.0)
    sleepiness = np.asarray(
        _SLEEPINESS_BASE + _SLEEPINESS_SLOPE * tiredness * (1.0 - brilliant), dtype=np.float64
    )
    return enjoyment, sleepiness


def _predict_batchwise(
    setup: ExplainerSetup,
    parameters: Mapping[str, FloatTensor],
    inputs: FloatTensor,
) -> FloatTensor:
    batch_size = setup.workload.batch_size
    rows: list[FloatTensor] = []
    for offset in range(0, len(inputs), batch_size):
        chunk = np.asarray(inputs[offset : offset + batch_size], dtype=np.float32)
        padding = batch_size - len(chunk)
        if padding:
            chunk = np.concatenate([chunk, chunk[:padding]])
        result = evaluate_forward(
            setup.model_configuration,
            setup.workload,
            parameters,
            chunk,
            ForwardEvaluationRequest(
                "explainer.learning.eval",
                setup.run_identity,
                ForwardNumericRequest("fp32", False),
                False,
            ),
        )
        rows.append(np.asarray(result.output, dtype=np.float32)[: batch_size - padding])
    return np.concatenate(rows)


def _dataset_loss(
    setup: ExplainerSetup,
    parameters: Mapping[str, FloatTensor],
    inputs: FloatTensor,
    targets: FloatTensor,
) -> float:
    predictions = _predict_batchwise(setup, parameters, inputs).astype(np.float64)
    error = predictions - targets.astype(np.float64)
    return float(np.mean(error * error))


def _draw_evenings(rule_name: str) -> tuple[FloatTensor, FloatTensor]:
    generator = np.random.default_rng(DATA_SEED)
    rating = np.asarray(
        generator.uniform(_RATING_MIN, _RATING_MAX, EVENING_COUNT), dtype=np.float64
    )
    tiredness = np.asarray(
        generator.uniform(_TIREDNESS_MIN, _TIREDNESS_MAX, EVENING_COUNT), dtype=np.float64
    )
    enjoyment, sleepiness = _rule_scores(rating, tiredness, rule_name)
    enjoyment = np.clip(enjoyment + generator.normal(0.0, NOISE_STDDEV, EVENING_COUNT), 0.0, 1.0)
    sleepiness = np.clip(sleepiness + generator.normal(0.0, NOISE_STDDEV, EVENING_COUNT), 0.0, 1.0)
    inputs = np.stack([rating, tiredness], axis=1).astype(np.float32)
    targets = np.stack([enjoyment, sleepiness], axis=1).astype(np.float32)
    return inputs, targets


def _train_on_evenings(
    setup: ExplainerSetup,
    inputs: FloatTensor,
    targets: FloatTensor,
) -> tuple[dict[str, FloatTensor], list[float], int]:
    batch_size = setup.workload.batch_size
    parameters: Mapping[str, FloatTensor] = {
        name: tensor.copy() for name, tensor in setup.initial_parameters.items()
    }
    state = optimizer_core.create_state(
        parameter_plan=setup.parameter_plan,
        optimizer_configuration=setup.optimizer_configuration,
        parameter_registry=parameters,
        parameter_registry_port=setup.registry_port,
    )
    losses = [_dataset_loss(setup, parameters, inputs, targets)]
    order_generator = np.random.default_rng(ORDER_SEED)
    step_total = 0
    for _ in range(EPOCHS):
        permutation = order_generator.permutation(EVENING_COUNT)
        for offset in range(0, EVENING_COUNT - batch_size + 1, batch_size):
            batch_indices = permutation[offset : offset + batch_size]
            cached = forward(
                setup.model_configuration,
                setup.workload,
                parameters,
                inputs[batch_indices],
                CachedForwardRequest(
                    f"explainer.learning.{step_total}",
                    setup.run_identity,
                    ForwardNumericRequest("fp32", False),
                ),
            )
            backward_result = backward(
                setup.model_configuration,
                setup.workload,
                parameters,
                cached,
                BackwardRequest(targets[batch_indices], setup.run_identity),
            )
            step_result = optimizer_core.apply_step(
                parameter_plan=setup.parameter_plan,
                optimizer_configuration=setup.optimizer_configuration,
                request=OptimizerStepRequest(
                    phase_context=OptimizerOnlyContext(),
                    parameter_registry=parameters,
                    gradient_registry=backward_result.gradient_registry,
                    optimizer_state=state,
                    freeze_selection=ALL_COHORTS_ACTIVE,
                ),
                parameter_registry_port=setup.registry_port,
            )
            parameters, state = step_result.parameter_registry, step_result.optimizer_state
            step_total += 1
        losses.append(_dataset_loss(setup, parameters, inputs, targets))
    trained = {
        name: np.asarray(parameters[name], dtype=np.float32) for name in setup.initial_parameters
    }
    return trained, losses, step_total


def _measure_trained_grid(
    trained: Mapping[str, FloatTensor],
    after_grid: FloatTensor,
    rule_enjoyment: Float64Tensor,
    rule_sleepiness: Float64Tensor,
) -> JsonObject:
    grid_error: JsonObject = {
        "sleepiness": float(np.mean(np.abs(after_grid[:, 1] - rule_sleepiness))),
        "enjoyment": float(np.mean(np.abs(after_grid[:, 0] - rule_enjoyment))),
    }
    output_weight = trained["output_projection.weight"].astype(np.float64)
    output_bias = trained["output_projection.bias"].astype(np.float64)
    final_gain = trained["final_normalization.normalization_scale"].astype(np.float64)
    shifted = (after_grid.astype(np.float64) - output_bias).transpose()
    direction = np.linalg.solve(output_weight, shifted).transpose() / final_gain
    radius = np.linalg.norm(direction, axis=1)
    return {
        "grid_mean_absolute_error": grid_error,
        "direction_radius": {
            "min": float(radius.min()),
            "max": float(radius.max()),
            "expected": float(np.sqrt(_SQRT_TWO_RADICAND)),
            "meaning": (
                "undoing the output layer and the final gain leaves the final RMSNorm's output "
                "h / sqrt(mean(h^2) + rms_epsilon) of the 2-wide stream h, whose radius is "
                "sqrt(2 mean(h^2) / (mean(h^2) + rms_epsilon)): just below sqrt 2 because "
                "rms_epsilon = 1e-6 > 0 ('expected' is the epsilon-free limit sqrt 2). So the "
                "(enjoyment, sleepiness) predictions lie near one fixed ellipse, exactly on it "
                "only in the limit mean(h^2) >> rms_epsilon; the radius still carries "
                "information, so the map is not exactly one-dimensional and this run proves no "
                "impossibility"
            ),
        },
    }


def _run_learning_rule(setup: ExplainerSetup, rule_name: str) -> LearningRunResult:
    inputs, targets = _draw_evenings(rule_name)
    grid = np.asarray(
        [[rating, tiredness] for tiredness in GRID_TIREDNESS for rating in GRID_RATINGS],
        dtype=np.float32,
    )
    probe_inputs = np.asarray([list(probe.features) for probe in PROBES], dtype=np.float32)
    for probe in PROBES:
        probe_array = np.asarray(probe.features, dtype=np.float32)
        if any(np.array_equal(row, probe_array) for row in inputs):
            raise AssertionError(f"probe {probe.name} is one of the training evenings")
    before_grid = _predict_batchwise(setup, setup.initial_parameters, grid)
    before_probes = _predict_batchwise(setup, setup.initial_parameters, probe_inputs)
    trained, losses, step_total = _train_on_evenings(setup, inputs, targets)
    after_grid = _predict_batchwise(setup, trained, grid)
    after_probes = _predict_batchwise(setup, trained, probe_inputs)
    rule_enjoyment, rule_sleepiness = _rule_scores(
        grid[:, 0].astype(np.float64), grid[:, 1].astype(np.float64), rule_name
    )
    measured = _measure_trained_grid(trained, after_grid, rule_enjoyment, rule_sleepiness)
    probe_entries: list[JsonValue] = []
    for probe_index, probe in enumerate(PROBES):
        probe_enjoyment, probe_sleepiness = _rule_scores(
            np.asarray([probe.features[0]], dtype=np.float64),
            np.asarray([probe.features[1]], dtype=np.float64),
            rule_name,
        )
        probe_entries.append(
            {
                "name": probe.name,
                "rating_out_of_10": probe.rating_out_of_10,
                "input": [probe.features[0], probe.features[1]],
                "before": np.asarray(before_probes[probe_index], dtype=np.float32).tolist(),
                "after": np.asarray(after_probes[probe_index], dtype=np.float32).tolist(),
                "rule": [float(probe_enjoyment[0]), float(probe_sleepiness[0])],
            }
        )
    return LearningRunResult(
        rule_name=rule_name,
        inputs=inputs,
        targets=targets,
        losses=losses,
        before_grid=before_grid,
        after_grid=after_grid,
        rule_grid=np.stack([rule_enjoyment, rule_sleepiness], axis=1),
        probes=probe_entries,
        trained_parameters=trained,
        measured=measured,
        steps=step_total,
    )


def _rule_metadata(rule_name: str) -> JsonObject:
    return {
        "name": rule_name,
        **RULES_DESCRIPTION[rule_name],
        **RULE_COMMON_DESCRIPTION,
    }


def _learning_about_section(
    setup: ExplainerSetup, reference_sources_sha256: str, steps: int
) -> JsonObject:
    return {
        "generated_by": "kamerton_quality.docs_site.explainer_trace.learning",
        "status": (
            "fictional evenings made from a stated rule; a real system needs real data, "
            "many more examples, and checks"
        ),
        "network": (
            "the explainer's network: the profile's configuration and seed (26 numbers), unchanged"
        ),
        "reference": {
            "reference_sources_sha256": reference_sources_sha256,
            "numerics_id": CANONICAL_NUMERICS_ID,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "device": "CPU",
        },
        "profile": {
            "path": PROFILE_RELATIVE_PATH.as_posix(),
            "sha256": setup.profile_sha256,
        },
        "seed": f"{PARAMETER_SEED:#018x}",
        "rule": _rule_metadata(ADOPTED_RULE),
        "evening_count": EVENING_COUNT,
        "data_seed": DATA_SEED,
        "order_seed": ORDER_SEED,
        "training": {
            "optimizer": (
                "the profile's AdamW settings through the reference apply_step, all cohorts active"
            ),
            "batch_size": setup.workload.batch_size,
            "passes": EPOCHS,
            "steps": steps,
            "order": (
                "each pass visits the 400 evenings once, in a fresh shuffled order (order_seed)"
            ),
        },
        "storage": {
            "inputs": "fp32 (each drawn in binary64 and rounded once to binary32)",
            "targets": "fp32",
            "predictions": "fp32, the reference forward's stored outputs (FP32 mode)",
            "loss": (
                "binary64 mean of the squared errors of the fp32 outputs over all 400 evenings"
            ),
            "error": (
                "binary64 mean absolute difference between the trained network and the "
                "noiseless rule on the grid"
            ),
            "radius": "binary64",
        },
    }


def build_learning_section(setup: ExplainerSetup, reference_sources_sha256: str) -> JsonObject:
    """Build the embedded /learning section including the sharp-rule alternative."""
    adopted = _run_learning_rule(setup, ADOPTED_RULE)
    alternative = _run_learning_rule(setup, ALTERNATIVE_RULE)
    loss_values: list[JsonValue] = list(adopted.losses)
    grid_ratings: list[JsonValue] = list(GRID_RATINGS)
    grid_tiredness: list[JsonValue] = list(GRID_TIREDNESS)
    return {
        "schema": LEARNING_SCHEMA,
        "about": _learning_about_section(setup, reference_sources_sha256, adopted.steps),
        "evenings": {
            "input": adopted.inputs.tolist(),
            "target": adopted.targets.tolist(),
            "layout": "[evening][rating, tiredness] and [evening][enjoyment, sleepiness]",
        },
        "loss": {
            "value": loss_values,
            "index": (
                "value[k] = loss over all 400 evenings after k passes (k = 0: before training)"
            ),
        },
        "grid": {
            "rating": grid_ratings,
            "tiredness": grid_tiredness,
            "layout": (
                "point i = (rating[i % 19], tiredness[i // 19]); "
                "prediction[i] = [enjoyment, sleepiness]"
            ),
            "before": adopted.before_grid.tolist(),
            "after": adopted.after_grid.tolist(),
            "rule": adopted.rule_grid.tolist(),
        },
        "probes": adopted.probes,
        "trained_parameters": {
            name: value.tolist() for name, value in adopted.trained_parameters.items()
        },
        "measured": adopted.measured,
        "what_it_learned": (
            "the main pattern: the better the film, the less sleepy a tired viewer ends up "
            "(and the higher the enjoyment)"
        ),
        "what_it_could_not": (
            "in this run, how much tiredness matters for weak films (its two scores stay close "
            "to one curve); this run does not show that the network could never learn it"
        ),
        "alternative": {
            "rule": _rule_metadata(ALTERNATIVE_RULE),
            "loss": [alternative.losses[0], alternative.losses[-1]],
            "steps": alternative.steps,
            "measured": alternative.measured,
            "probes": alternative.probes,
            "grid_after": alternative.after_grid.tolist(),
            "trained_parameters": {
                name: value.tolist() for name, value in alternative.trained_parameters.items()
            },
            "why_not_adopted": (
                "its after map shows the brilliant-film effect only faintly and its error is "
                "about twice the adopted rule's"
            ),
        },
    }
