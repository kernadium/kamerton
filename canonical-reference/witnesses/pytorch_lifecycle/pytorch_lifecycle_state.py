"""Independent complete-cohort ownership and immutable first-witness state."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod

import torch

from kamerton_canonical.configuration import ModelConfiguration, OptimizerConfiguration
from witnesses.pytorch_lifecycle.pytorch_lifecycle_codec import (
    MATRIX_THRESHOLD,
    Q8Moment,
    StoredMoment,
    decode_moment,
    encode_moment,
    moment_records,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_identity import framed_digest
from witnesses.pytorch_lifecycle.pytorch_lifecycle_records import (
    FloatArray,
    StoredArray,
    input_array,
    records_digest,
    stored_array,
)
from witnesses.pytorch_witnesses.pytorch_environment import require_pinned_runtime
from witnesses.pytorch_witnesses.pytorch_graph import witness_parameter_specs

STORED_PROFILE = "specified_stores_torch_binary64_moments_before_adaptation_v1"
H_STORE_BOUNDARIES = (
    "Supplied gradients and master parameters are authenticated FP32 inputs.",
    "Old Q8 moments decode with one exact two-FP32 product followed by one R32 store.",
    "Each active cohort product advances once with R32 before its correction; "
    "frozen products do not move.",
    "New logical moments receive one FP32 store BEFORE same-step "
    "correction/adaptation, not a Q8 encode.",
    "One-minus-beta, corrections, sqrt, epsilon addition, division, decay, "
    "delta and subtraction are binary64.",
    "Master parameters receive one FP32 store at commit; the golden-only "
    "per-primitive R32 profile is not replayed.",
    "Q8 committed-state encoding alone uses absmax/R32 quotient/FP64 "
    "distances/lower-code ties; no same-step redecode.",
    "Freeze/resume and reset retain OPT-AGE-001 ownership/products/count rules "
    "and exact wholly unchanged Q8 blocks.",
    "Initial/reset values are separately authenticated supplied input bytes; "
    "independent PRNG evaluation is not claimed.",
)
_MATRIX_RANK = 2


@dataclass(frozen=True, slots=True)
class LifecycleContext:
    model: ModelConfiguration
    optimizer: OptimizerConfiguration

    @property
    def cohort_count(self) -> int:
        model = self.model
        return (
            2 * model.model_width
            + model.block_count * (model.model_width + model.intermediate_width)
            + model.output_width
        )

    @property
    def identity(self) -> str:
        return framed_digest(
            "kamerton-first-witness-configuration-v1",
            (STORED_PROFILE, repr(self.model), repr(self.optimizer)),
        )

    def eligible(self, name: str, shape: tuple[int, ...]) -> bool:
        return (
            self.optimizer.optimizer_variant == "hybrid_blockwise_adamw8bit"
            and name.endswith(".weight")
            and len(shape) == _MATRIX_RANK
            and prod(shape) >= MATRIX_THRESHOLD
        )


def parameter_cohorts(context: LifecycleContext, name: str) -> torch.Tensor:
    """Derive OPT-AGE-001's row, column and vector ownership without canonical cohort code."""
    model = context.model
    width, intermediate = model.model_width, model.intermediate_width
    owners = {
        "input_projection.weight": torch.arange(width)[:, None].expand(width, model.input_width)
    }
    for block in range(model.block_count):
        prefix = f"blocks.{block:08d}"
        offset = width + block * (width + intermediate)
        owners[f"{prefix}.normalization_scale"] = offset + torch.arange(width)
        rows = (offset + width + torch.arange(intermediate))[:, None].expand(intermediate, width)
        owners[f"{prefix}.up_projection.weight"] = rows
        owners[f"{prefix}.gate_projection.weight"] = rows
        owners[f"{prefix}.down_projection.weight"] = (offset + width + torch.arange(intermediate))[
            None, :
        ].expand(width, intermediate)
    final_offset = width + model.block_count * (width + intermediate)
    owners["final_normalization.normalization_scale"] = final_offset + torch.arange(width)
    output_offset = final_offset + width
    owners["output_projection.weight"] = (output_offset + torch.arange(model.output_width))[
        :, None
    ].expand(model.output_width, width)
    if model.output_bias:
        owners["output_projection.bias"] = output_offset + torch.arange(model.output_width)
    if name not in owners:
        raise ValueError("first witness parameter is outside the configured graph")
    return owners[name]


@dataclass(frozen=True, slots=True)
class LifecycleState:
    configuration_identity: str
    initialization_identity: str
    parameters: tuple[StoredArray, ...]
    first_moments: tuple[StoredMoment, ...]
    second_moments: tuple[StoredMoment, ...]
    first_products: StoredArray
    second_products: StoredArray
    update_count: int

    @property
    def logical_moment_records(self) -> tuple[StoredArray, ...]:
        return tuple(
            stored_array(f"{parameter.name}.{suffix}", decode_moment(moment))
            for parameter, first, second in zip(
                self.parameters, self.first_moments, self.second_moments, strict=True
            )
            for suffix, moment in (("first_moment", first), ("second_moment", second))
        )

    @property
    def records(self) -> tuple[StoredArray, ...]:
        moments = tuple(
            record
            for pair in zip(self.first_moments, self.second_moments, strict=True)
            for moment in pair
            for record in moment_records(moment)
        )
        count = StoredArray(
            "optimizer_state.update_count", "uint64", (), self.update_count.to_bytes(8, "little")
        )
        return (*self.parameters, *moments, self.first_products, self.second_products, count)

    @property
    def identity(self) -> str:
        return framed_digest(
            "kamerton-first-witness-state-v1",
            (
                self.configuration_identity,
                self.initialization_identity,
                records_digest(self.records),
            ),
        )


def _validate_moment(
    context: LifecycleContext, parameter: StoredArray, moment: StoredMoment, *, second: bool
) -> None:
    suffix = "second_moment" if second else "first_moment"
    name = f"{parameter.name}.{suffix}"
    if context.eligible(parameter.name, parameter.shape):
        if not isinstance(moment, Q8Moment) or moment.second is not second:
            raise ValueError("first witness eligible moment requires the right Q8 kind")
        if (
            moment.codes.name != f"{name}.moment_code"
            or moment.scales.name != f"{name}.moment_scale"
        ):
            raise ValueError("first witness Q8 record name differs")
    elif not isinstance(moment, StoredArray) or moment.name != name:
        raise ValueError("first witness ineligible moment requires named fp32 storage")
    logical = decode_moment(moment)
    if tuple(logical.shape) != parameter.shape or not bool(torch.isfinite(logical).all()):
        raise ValueError("first witness moment shape/nonfinite value differs")
    if second and bool((logical < 0).any()):
        raise ValueError("first witness second moment is negative")


def _validate_products(context: LifecycleContext, state: LifecycleState) -> None:
    for name, value in (
        ("optimizer_state.first_beta_product", state.first_products),
        ("optimizer_state.second_beta_product", state.second_products),
    ):
        tensor = value.tensor()
        if value.name != name or value.dtype != "fp32" or value.shape != (context.cohort_count,):
            raise ValueError("first witness cohort product name/dtype/shape differs")
        if bool(((tensor < 0) | (tensor > 1) | torch.signbit(tensor)).any()):
            raise ValueError("first witness cohort product domain differs")


def validate_state(context: LifecycleContext, state: LifecycleState) -> None:
    specs = witness_parameter_specs(context.model)
    if state.configuration_identity != context.identity or type(state.update_count) is not int:
        raise ValueError("first witness state configuration/count identity differs")
    if not 0 <= state.update_count < 1 << 64:
        raise ValueError("first witness update count is outside uint64")
    if tuple(value.name for value in state.parameters) != tuple(spec.name for spec in specs):
        raise ValueError("first witness parameter names/order differ")
    if len(state.first_moments) != len(specs) or len(state.second_moments) != len(specs):
        raise ValueError("first witness state omitted a logical moment")
    for spec, parameter, first, second in zip(
        specs, state.parameters, state.first_moments, state.second_moments, strict=True
    ):
        if parameter.dtype != "fp32" or parameter.shape != spec.shape:
            raise ValueError("first witness parameter storage differs")
        _validate_moment(context, parameter, first, second=False)
        _validate_moment(context, parameter, second, second=True)
    _validate_products(context, state)


def fresh_state(context: LifecycleContext, parameters: Mapping[str, FloatArray]) -> LifecycleState:
    """Use authenticated supplied initialization bytes; no PRNG/init is regenerated here."""
    require_pinned_runtime()
    specs = witness_parameter_specs(context.model)
    if set(parameters) != {spec.name for spec in specs}:
        raise ValueError("first witness supplied initialization inventory differs")
    stored = tuple(input_array(spec.name, parameters[spec.name]) for spec in specs)
    moments: list[list[StoredMoment]] = [[], []]
    for spec in specs:
        for second in (False, True):
            name = f"{spec.name}.{'second_moment' if second else 'first_moment'}"
            zero = torch.zeros(spec.shape, dtype=torch.float64)
            moment = (
                encode_moment(name, zero, second=second)
                if context.eligible(spec.name, spec.shape)
                else stored_array(name, zero)
            )
            moments[int(second)].append(moment)
    state = LifecycleState(
        context.identity,
        records_digest(stored),
        stored,
        tuple(moments[0]),
        tuple(moments[1]),
        stored_array("optimizer_state.first_beta_product", torch.ones(context.cohort_count)),
        stored_array("optimizer_state.second_beta_product", torch.ones(context.cohort_count)),
        0,
    )
    validate_state(context, state)
    return state


def frozen_cohorts(context: LifecycleContext, selected: tuple[int, ...]) -> torch.Tensor:
    if (
        type(selected) is not tuple
        or any(
            type(value) is not int or not 0 <= value < context.cohort_count for value in selected
        )
        or tuple(sorted(set(selected))) != selected
    ):
        raise ValueError("freeze requires complete sorted unique configured cohort ordinals")
    frozen = torch.zeros(context.cohort_count, dtype=torch.bool)
    frozen[list(selected)] = True
    return frozen
