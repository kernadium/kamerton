"""Shared construction helpers for optimizer-update tests."""

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
)


def hybrid_graph() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=64,
        model_width=64,
        intermediate_width=64,
        block_count=1,
        output_width=64,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def hybrid_optimizer(variant: OptimizerVariant) -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant=variant,
        learning_rate=0.125,
        beta_one=0.5,
        beta_two=0.25,
        optimizer_epsilon=0.125,
        weight_decay=0.0,
        variant_payload=OptimizerVariantPayload(),
    )
