"""Hybrid q8 optimizer settings and deterministic MAX GPU training operands."""

from kamerton_mojo.configuration import (
    OptimizerConfiguration,
)
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
)
from tests.optimizer.step.optimizer_step_support import (
    _configuration,
)


def _hybrid_configuration() raises -> OptimizerConfiguration:
    var adam = _configuration()
    var hybrid_variant = _optimizer_configuration(
        "hybrid_blockwise_adamw8bit"
    ).optimizer_variant()
    try:
        return OptimizerConfiguration(
            hybrid_variant,
            Float64(adam.learning_rate()),
            Float64(adam.beta_one()),
            Float64(adam.beta_two()),
            Float64(adam.optimizer_epsilon()),
            Float64(adam.weight_decay()),
        )
    except _:
        raise Error("unexpected_hybrid_optimizer_configuration_refusal")


def _hybrid_values(element_count: Int, phase: Int) -> List[Float32]:
    var values = List[Float32](capacity=element_count)
    for logical_index in range(element_count):
        var centered = Int32((logical_index + phase) % 17) - Int32(8)
        values.append(Float32(centered) * Float32(0.015625))
    return values^
