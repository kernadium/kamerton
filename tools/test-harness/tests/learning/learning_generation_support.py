"""Shared offline helpers for canonical learning-task generation tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import numpy as np
from kamerton_benchmark.jsonio import JsonObject
from kamerton_benchmark.learning.reference_task import encode_initial_state_payloads
from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
)
from kamerton_canonical.configuration.optimizer import (
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
)


def write_tiny_settings(
    root: Path,
    *,
    divisor: int = 3,
    minimum_accuracy: float = 0.75,
) -> Path:
    """Write a fast tiny learning-task settings file for offline CPU tests."""
    settings_path = root / "benchmarks/learning-task-settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps(
            {
                "schema": "kamerton.learning-task-settings/v1",
                "dataset": "fashion_mnist",
                "step_count": 128,
                "heldout_batch_count": 4,
                "minimum_reference_accuracy": minimum_accuracy,
                "parameter_seed": "0x000000000000001f",
                "reference_numeric_mode": "bf16",
                "default_optimizer_variant": "adamw32",
                "supported_optimizer_variants": ["adamw32", "hybrid_blockwise_adamw8bit"],
                "model_configuration": {
                    "input_width": 4,
                    "model_width": 4,
                    "intermediate_width": 8,
                    "block_count": 2,
                    "output_width": 3,
                    "output_bias": True,
                    "rms_epsilon": 1e-6,
                },
                "workload_configuration": {
                    "batch_size": 2,
                    "loss_identity": "softmax_cross_entropy",
                },
                "optimizer_recipe": {
                    "learning_rate": 0.01,
                    "beta_one": 0.9,
                    "beta_two": 0.999,
                    "optimizer_epsilon": 1e-8,
                    "weight_decay": 0.1,
                },
                "threshold_margin": {
                    "reference_weight": 2,
                    "guess_weight": 1,
                    "divisor": divisor,
                },
            }
        ),
        encoding="utf-8",
    )
    return settings_path


def synthetic_splits(_cache: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Return separable deterministic 4-wide training and held-out synthetic splits."""
    if split == "train":
        rows = 256
        labels = np.array([index % 3 for index in range(rows)], dtype=np.uint32)
        images = np.zeros((rows, 4), dtype=np.float32)
        images[np.arange(rows), labels] = 1.0
        images[:, 3] = np.arange(rows, dtype=np.float32) / float(rows)
        return images, labels
    labels = np.array([0, 0, 1, 1, 1, 2, 2, 2], dtype=np.uint32)
    images = np.zeros((labels.shape[0], 4), dtype=np.float32)
    images[np.arange(labels.shape[0]), labels] = 1.0
    return images, labels


def _local_configuration(
    variant: str,
) -> tuple[ModelConfiguration, OptimizerConfiguration, ConfigurationRecord]:
    model = ModelConfiguration(
        input_width=4,
        model_width=4,
        intermediate_width=8,
        block_count=2,
        output_width=3,
        output_bias=True,
        rms_epsilon=1e-6,
    )
    optimizer = OptimizerConfiguration(
        optimizer_variant=cast(OptimizerVariant, variant),
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.999,
        optimizer_epsilon=1e-8,
        weight_decay=0.1,
        variant_payload=OptimizerVariantPayload(),
    )
    execution = ExecutionConfiguration(
        engine_id="dotnet_optimized",
        backend_id="cpu_simd",
        provider_id="project_owned_simd",
        configuration_id="dotnet_optimized_cpu_simd_bf16",
        target_id="cpu",
        device_id="host_cpu",
        master_dtype="fp32",
        compute_dtype="bf16",
        accumulation_dtype="fp32",
        storage_dtype="bf16",
        materialization_permission="forbid",
    )
    return (
        model,
        optimizer,
        ConfigurationRecord(
            contract_id=CONFIGURATION_CONTRACT_ID,
            model_configuration=model,
            workload_configuration=None,
            optimizer_configuration=optimizer,
            execution_configuration=execution,
        ),
    )


def local_execution_initial_state(variant: str) -> tuple[Path, dict[str, bytes], JsonObject]:
    """Build matching canonical initial-state artifacts for compare_initial_state."""
    model, optimizer, local_configuration = _local_configuration(variant)
    assert local_configuration.execution_configuration is not None
    outputs, _registry, _state, configuration_bytes = encode_initial_state_payloads(
        model,
        optimizer,
        local_configuration.execution_configuration,
        0x1F,
    )
    return Path("outputs"), outputs, json.loads(configuration_bytes.decode("utf-8"))
