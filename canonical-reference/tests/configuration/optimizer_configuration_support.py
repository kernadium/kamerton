"""Exact optimizer fixtures shared by optimizer composition and reset tests."""

from kamerton_canonical.configuration import (
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
)


def optimizer_configuration(
    variant: OptimizerVariant = "adamw32",
) -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant=variant,
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.999,
        optimizer_epsilon=1.0e-8,
        weight_decay=0.1,
        variant_payload=OptimizerVariantPayload(),
    )


def adamw32_optimizer_configuration() -> OptimizerConfiguration:
    return optimizer_configuration()
