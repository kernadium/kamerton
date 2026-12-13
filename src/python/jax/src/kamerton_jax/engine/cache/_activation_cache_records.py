"""Immutable unpublished and retained records for the python_jax graph cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import final

from kamerton_jax.configuration import ModelConfiguration, WorkloadConfiguration
from kamerton_jax.data_type import TensorView


@final
@dataclass(frozen=True, slots=True)
class BlockActivationCacheEntry:
    """Ordered retained operator state for one GRAPH-001 residual block."""

    block_number: int
    residual_stream: TensorView
    mean_square: TensorView
    inverse_root_mean_square: TensorView
    normalized: TensorView
    up_projection: TensorView
    gate_projection: TensorView
    gated_activation: TensorView
    next_residual_stream: TensorView


@final
@dataclass(frozen=True, slots=True)
class FinalNormalizationCacheEntry:
    """Retained final RMSNorm state and the output-head input."""

    residual_stream: TensorView
    mean_square: TensorView
    inverse_root_mean_square: TensorView
    normalized: TensorView


type ActivationCacheEntry = BlockActivationCacheEntry | FinalNormalizationCacheEntry


@dataclass(frozen=True, slots=True)
class ActivationCacheCandidate:
    """Complete unpublished state assembled by one graph-forward invocation."""

    configuration_sha256: str
    model: ModelConfiguration
    workload: WorkloadConfiguration
    parameter_generation_id: str
    batch_identity: str
    input_tensor: TensorView
    output: TensorView
    blocks: tuple[BlockActivationCacheEntry, ...]
    final_normalization: FinalNormalizationCacheEntry
