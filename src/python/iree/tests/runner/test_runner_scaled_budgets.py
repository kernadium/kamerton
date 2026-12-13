"""Bounded model-scaled TensorPack budget contracts for IREE state and activation caches."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import pytest
from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
    WorkloadConfiguration,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackFormatError,
    TensorRecord,
)
from kamerton_python_shared.optimizer.checkpoint.records import OptimizerStateArtifactPayloads

from kamerton_iree.runner.ordinary_admission import (
    activation_cache_budget,
    artifact_budget,
    decode_tensorpack_map,
    encode_records,
    optimizer_state_budget,
)
from kamerton_iree.runner.ordinary_route import GraphAdmissionError
from kamerton_iree.runner.ordinary_state_codec import initial_state_records
from kamerton_iree.tensorpack import MAXIMUM_FILE_BYTE_COUNT


def _config(
    *,
    dims: tuple[int, int, int] = (768, 2048, 2),
    batch_size: int | None = None,
    optimizer_variant: Literal["adamw32", "hybrid_blockwise_adamw8bit"] | None = "adamw32",
    storage_dtype: Literal["bf16", "fp32"] = "bf16",
) -> ConfigurationRecord:
    model_width, intermediate_width, block_count = dims
    optimizer = (
        None
        if optimizer_variant is None
        else OptimizerConfiguration(
            optimizer_variant=optimizer_variant,
            learning_rate=0.01,
            beta_one=0.9,
            beta_two=0.999,
            optimizer_epsilon=1e-8,
            weight_decay=0.1,
            variant_payload=OptimizerVariantPayload(),
        )
    )
    workload = (
        None
        if batch_size is None
        else WorkloadConfiguration(batch_size=batch_size, loss_identity="mean_squared_error")
    )
    return ConfigurationRecord(
        contract_id="kamerton:configuration:1.0",
        model_configuration=ModelConfiguration(
            input_width=32,
            model_width=model_width,
            intermediate_width=intermediate_width,
            block_count=block_count,
            output_width=1,
            output_bias=False,
            rms_epsilon=1e-6,
        ),
        execution_configuration=ExecutionConfiguration(
            engine_id="python_iree",
            backend_id="llvm_cpu",
            provider_id="iree_local_task",
            configuration_id="python_iree_test",
            target_id="cpu",
            device_id="cpu",
            master_dtype="fp32",
            compute_dtype=storage_dtype,
            accumulation_dtype="fp32",
            storage_dtype=storage_dtype,
            materialization_permission="none",
        ),
        optimizer_configuration=optimizer,
        workload_configuration=workload,
    )


def test_should_scale_optimizer_state_budget_above_64_mib_when_model_exceeds_small_limit() -> None:
    # Given: a model whose AdamW32 initial optimizer state exceeds the 64 MiB small fixture limit.
    config = _config(dims=(768, 2048, 2))
    records = initial_state_records(config)
    budget = artifact_budget(config, "initial_optimizer_state_tensorpack")

    # When: encoding, decoding, and framing through the shared carrier under the scaled budget.
    payload = encode_records(records, budget)
    decoded = decode_tensorpack_map(payload, budget)
    framed = OptimizerStateArtifactPayloads(
        descriptor_bytes=b"{}",
        state_tensorpack_bytes=payload,
        neuron_reset_generation_ledger_bytes=b"{}",
        state_resource_budget=budget,
    )
    tight_budget = replace(budget, maximum_file_byte_count=len(payload) - 1)

    # Then: >64 MiB state round-trips cleanly while 1-byte-tighter and default 16 MiB bounds refuse.
    assert len(payload) > MAXIMUM_FILE_BYTE_COUNT
    assert budget == optimizer_state_budget(config)
    assert len(payload) == budget.maximum_file_byte_count
    assert framed.state_tensorpack_bytes == payload
    assert set(decoded) == {item.name for item in records}
    with pytest.raises(TensorPackFormatError):
        decode_tensorpack_map(payload, tight_budget)
    with pytest.raises(ValueError, match="whole-bytes adapter limit"):
        OptimizerStateArtifactPayloads(
            descriptor_bytes=b"{}",
            state_tensorpack_bytes=payload,
            neuron_reset_generation_ledger_bytes=b"{}",
        )
    with pytest.raises(ValueError, match="model-derived resource budget"):
        OptimizerStateArtifactPayloads(
            descriptor_bytes=b"{}",
            state_tensorpack_bytes=payload,
            neuron_reset_generation_ledger_bytes=b"{}",
            state_resource_budget=tight_budget,
        )


def test_should_scale_network2_optimizer_state_budget_when_variant_is_adamw32_or_adamw8() -> None:
    # Given: Network-2 configurations for AdamW32 and hybrid blockwise AdamW8bit.
    adamw32 = _config(dims=(768, 2048, 16), optimizer_variant="adamw32")
    adamw8 = _config(dims=(768, 2048, 16), optimizer_variant="hybrid_blockwise_adamw8bit")

    # When: deriving model-scaled optimizer state budgets.
    budget32 = artifact_budget(adamw32, "optimizer_state_tensorpack")
    budget8 = artifact_budget(adamw8, "next_optimizer_state_tensorpack")

    # Then: both scale above 64 MiB strictly according to their exact tensor inventories.
    assert budget32.maximum_file_byte_count > 576 * 1024 * 1024
    assert budget8.maximum_file_byte_count > 140 * 1024 * 1024
    assert budget8.maximum_file_byte_count < budget32.maximum_file_byte_count


def _bf16_record(name: str, shape: tuple[int, int]) -> TensorRecord:
    return TensorRecord(
        name=name, dtype=TensorDType.BF16, shape=shape, payload=bytes(2 * shape[0] * shape[1])
    )


def _fp32_stat_record(name: str, batch: int) -> TensorRecord:
    return TensorRecord(name=name, dtype=TensorDType.FP32, shape=(batch,), payload=bytes(4 * batch))


def test_should_scale_activation_cache_budget_above_64_mib_when_workload_exceeds_small_limit() -> (
    None
):
    # Given: a workload whose activation cache exceeds 64 MiB under BF16 storage.
    config = _config(dims=(512, 1024, 2), batch_size=4096)
    budget = artifact_budget(config, "activation_cache")
    batch = 4096
    records = [
        _bf16_record("activation_cache.input", (batch, 32)),
        _bf16_record("activation_cache.output_projection", (batch, 1)),
        _bf16_record("activation_cache.residual_stream", (batch, 512)),
        _fp32_stat_record("activation_cache.final_normalization.mean_square", batch),
        _fp32_stat_record("activation_cache.final_normalization.inverse_root_mean_square", batch),
        _bf16_record("activation_cache.final_normalization", (batch, 512)),
    ]
    for block_index in range(2):
        prefix = f"activation_cache.blocks.{block_index:08d}."
        records.extend(
            (
                _fp32_stat_record(prefix + "mean_square", batch),
                _fp32_stat_record(prefix + "inverse_root_mean_square", batch),
                _bf16_record(prefix + "normalized", (batch, 512)),
                _bf16_record(prefix + "up_projection", (batch, 1024)),
                _bf16_record(prefix + "gate_projection", (batch, 1024)),
                _bf16_record(prefix + "gated_activation", (batch, 1024)),
                _bf16_record(prefix + "next_residual_stream", (batch, 512)),
            )
        )

    # When: encoding and decoding the >64 MiB activation cache under its derived budget.
    payload = encode_records(records, budget)
    decoded = decode_tensorpack_map(payload, budget)
    tight_budget = replace(budget, maximum_file_byte_count=len(payload) - 1)

    # Then: exact wire extent matches and 1-byte-tighter budget fails closed.
    assert len(payload) > MAXIMUM_FILE_BYTE_COUNT
    assert budget == activation_cache_budget(config)
    assert len(payload) == budget.maximum_file_byte_count
    assert set(decoded) == {item.name for item in records}
    with pytest.raises(TensorPackFormatError):
        decode_tensorpack_map(payload, tight_budget)


def test_should_refuse_scaled_budgets_when_required_configuration_section_is_absent() -> None:
    # Given: configurations missing optimizer or workload sections.
    no_optimizer = _config(optimizer_variant=None, batch_size=4)
    no_workload = _config(optimizer_variant="adamw32", batch_size=None)

    # When: requesting optimizer_state_tensorpack or activation_cache without required sections.
    with pytest.raises(GraphAdmissionError, match="optimizer configuration") as opt_exc:
        artifact_budget(no_optimizer, "optimizer_state_tensorpack")
    with pytest.raises(GraphAdmissionError, match="explicit workload") as work_exc:
        artifact_budget(no_workload, "activation_cache")

    # Then: both requests fail closed with typed admission errors.
    assert opt_exc.value is not None
    assert work_exc.value is not None
