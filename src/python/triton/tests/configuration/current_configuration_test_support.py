"""Current canonical configuration DTO fixtures independent of the python_triton codec."""

from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
    WorkloadConfiguration,
    serialize_configuration,
)


def configuration_bytes(*, training: bool) -> bytes:
    """Encode the current exact seven-field model and nullable workload/optimizer records."""

    return serialize_configuration(
        ConfigurationRecord(
            contract_id="kamerton:configuration:1.0",
            model_configuration=ModelConfiguration(
                input_width=64,
                model_width=64,
                intermediate_width=128,
                block_count=1,
                output_width=2,
                output_bias=not training,
                rms_epsilon=2.0**-20,
            ),
            workload_configuration=WorkloadConfiguration(
                batch_size=2, loss_identity="mean_squared_error"
            ),
            optimizer_configuration=(
                OptimizerConfiguration(
                    optimizer_variant="adamw32",
                    learning_rate=0.01,
                    beta_one=0.9,
                    beta_two=0.999,
                    optimizer_epsilon=1.0e-8,
                    weight_decay=0.01,
                    variant_payload=OptimizerVariantPayload(),
                )
                if training
                else None
            ),
            execution_configuration=ExecutionConfiguration(
                engine_id="triton",
                backend_id="torch_rocm",
                provider_id="project_triton",
                configuration_id="scen001_adamw32_mse_biasless_fp32",
                target_id="gfx1151",
                device_id="test_gpu",
                master_dtype="fp32",
                compute_dtype="fp32",
                accumulation_dtype="fp32",
                storage_dtype="fp32",
                materialization_permission="forbid",
            ),
        )
    )
