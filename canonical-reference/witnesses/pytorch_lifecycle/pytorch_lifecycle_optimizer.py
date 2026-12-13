"""First high-precision optimizer witness using only the specified stores.

Profile specified_stores_torch_binary64_moments_before_adaptation_v1:
supplied gradients and masters are fp32; old Q8 decode performs one R32 product;
new logical moments receive one fp32 store BEFORE same-step correction/update;
active cohort products receive one R32 multiplication; master parameters receive
one fp32 commit store; Q8 encoding is only between steps. All other arithmetic
is binary64, including one-minus-beta, correction, sqrt, epsilon addition,
division, decay multiplier, adaptive delta and final subtraction. This H profile
is not legal engine arithmetic, a golden-only per-primitive-R32 replay, a plain
Torch AdamW optimizer, unrestricted-f64 truth, or independently calibrated truth.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from witnesses.pytorch_lifecycle.pytorch_lifecycle_codec import (
    Q8Moment,
    StoredMoment,
    decode_moment,
    reencode_changed_blocks,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_identity import framed_digest
from witnesses.pytorch_lifecycle.pytorch_lifecycle_records import (
    FloatArray,
    StoredArray,
    input_array,
    records_digest,
    stored_array,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_state import (
    LifecycleContext,
    LifecycleState,
    frozen_cohorts,
    parameter_cohorts,
    validate_state,
)
from witnesses.pytorch_witnesses.pytorch_environment import require_pinned_runtime
from witnesses.pytorch_witnesses.pytorch_graph import witness_parameter_specs


@dataclass(frozen=True, slots=True)
class LifecycleApply:
    input_identity: str
    before_identity: str
    frozen: tuple[int, ...]
    state: LifecycleState


def _committed_moment(
    prior: StoredMoment, logical: torch.Tensor, active: torch.Tensor
) -> StoredMoment:
    if isinstance(prior, Q8Moment):
        return reencode_changed_blocks(prior, logical, active)
    return stored_array(prior.name, logical)


def _parameter_update(
    context: LifecycleContext,
    operands: tuple[StoredArray, StoredArray, StoredMoment, StoredMoment],
    products: tuple[torch.Tensor, torch.Tensor],
    frozen: torch.Tensor,
) -> tuple[StoredArray, StoredMoment, StoredMoment]:
    parameter, gradient, first, second = operands
    optimizer = context.optimizer
    owners = parameter_cohorts(context, parameter.name)
    active = ~frozen[owners]
    old_parameter = parameter.tensor()
    old_first, old_second = decode_moment(first), decode_moment(second)
    new_parameter, new_first, new_second = (
        old_parameter.clone(),
        old_first.clone(),
        old_second.clone(),
    )
    if bool(active.any()):
        values = gradient.tensor()[active]
        # These are the mandatory logical fp32 moment stores, not Q8 encodings.
        updated_first = (
            (optimizer.beta_one * old_first[active] + (1.0 - optimizer.beta_one) * values)
            .to(torch.float32)
            .to(torch.float64)
        )
        updated_second = (
            (optimizer.beta_two * old_second[active] + (1.0 - optimizer.beta_two) * values * values)
            .to(torch.float32)
            .to(torch.float64)
        )
        new_first[active], new_second[active] = updated_first, updated_second
        first_correction = 1.0 - products[0][owners[active]]
        second_correction = 1.0 - products[1][owners[active]]
        direction = (updated_first / first_correction) / (
            torch.sqrt(updated_second / second_correction) + optimizer.optimizer_epsilon
        )
        multiplier = (
            1.0
            if parameter.name == "output_projection.bias"
            else 1.0 - optimizer.learning_rate * optimizer.weight_decay
        )
        new_parameter[active] = (
            old_parameter[active] * multiplier - optimizer.learning_rate * direction
        )
    return (
        stored_array(parameter.name, new_parameter),
        _committed_moment(first, new_first, active),
        _committed_moment(second, new_second, active),
    )


def apply_lifecycle_step(
    context: LifecycleContext,
    state: LifecycleState,
    gradients: Mapping[str, FloatArray],
    frozen: tuple[int, ...] = (),
) -> LifecycleApply:
    """Publish a private complete next state only after all input/result checks pass."""
    require_pinned_runtime()
    validate_state(context, state)
    if state.update_count == (1 << 64) - 1:
        raise ValueError("first witness update count refuses overflow")
    specs = witness_parameter_specs(context.model)
    if set(gradients) != {spec.name for spec in specs}:
        raise ValueError("first witness gradient registry is incomplete")
    supplied = tuple(input_array(spec.name, gradients[spec.name]) for spec in specs)
    if any(value.shape != spec.shape for value, spec in zip(supplied, specs, strict=True)):
        raise ValueError("first witness gradient shape differs")
    frozen_mask = frozen_cohorts(context, frozen)
    products: list[torch.Tensor] = []
    for old, beta in (
        (state.first_products, context.optimizer.beta_one),
        (state.second_products, context.optimizer.beta_two),
    ):
        values = old.tensor()
        values[~frozen_mask] = (values[~frozen_mask] * beta).to(torch.float32).to(torch.float64)
        products.append(values)
    updated = tuple(
        _parameter_update(
            context, (parameter, gradient, first, second), (products[0], products[1]), frozen_mask
        )
        for parameter, gradient, first, second in zip(
            state.parameters, supplied, state.first_moments, state.second_moments, strict=True
        )
    )
    candidate = LifecycleState(
        context.identity,
        state.initialization_identity,
        tuple(value[0] for value in updated),
        tuple(value[1] for value in updated),
        tuple(value[2] for value in updated),
        stored_array(state.first_products.name, products[0]),
        stored_array(state.second_products.name, products[1]),
        state.update_count + 1,
    )
    validate_state(context, candidate)
    input_identity = framed_digest(
        "kamerton-first-witness-apply-input-v1",
        (context.identity, state.identity, records_digest(supplied), repr(frozen)),
    )
    return LifecycleApply(input_identity, state.identity, frozen, candidate)
