"""Exact small graph and optimizer fixtures shared by reset transaction tests."""

from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
)


def reset_graph(*, q8: bool = False) -> ModelConfiguration:
    width = 64 if q8 else 2
    return ModelConfiguration(
        input_width=1 if q8 else 2,
        model_width=width,
        intermediate_width=64 if q8 else 3,
        block_count=1,
        output_width=1 if q8 else 2,
        rms_epsilon=1.0e-6,
        output_bias=False,
    )


def reset_optimizer(variant: OptimizerVariant) -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant=variant,
        learning_rate=0.125,
        beta_one=0.5,
        beta_two=0.25,
        optimizer_epsilon=0.125,
        weight_decay=0.0,
        variant_payload=OptimizerVariantPayload(),
    )


def reset_configuration_record(
    graph: ModelConfiguration, optimizer: OptimizerConfiguration, *, configuration_id: str
) -> ConfigurationRecord:
    return ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=graph,
        workload_configuration=None,
        optimizer_configuration=optimizer,
        execution_configuration=ExecutionConfiguration(
            engine_id="none",
            backend_id="none",
            provider_id="none",
            configuration_id=configuration_id,
            target_id="none",
            device_id="none",
            master_dtype="fp32",
            compute_dtype="fp32",
            accumulation_dtype="fp32",
            storage_dtype="fp32",
            materialization_permission="none",
        ),
    )
