"""Sequential distinct-example training batch streams within configured input budgets.

Training points never tile the 251 forward examples: they draw K * batch_size strictly distinct
sequential rows directly from the registered 2a input and target streams, choosing the largest
batch count K <= 2,045 that fits within the configured input byte and input file limits.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from kamerton_canonical.random_number_generation import construct_stream
from kamerton_canonical.random_number_generation.philox_bulk import generate_centered_unit_f32_bytes
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack

from ..jsonio import BenchmarkError, JsonObject, JsonValue
from ..storage.artifacts import file_record
from ..storage.store import FileStore
from .train_sequence_inputs import MAXIMUM_CYCLIC_TRAIN_PAIRS

_TWO_FILES_PER_PAIR: Final = 2


@dataclass(frozen=True, slots=True)
class TrainingInputLimits:
    """Byte and staged-file budgets for training sequential distinct-example streams."""

    byte_limit: int
    file_limit: int


@dataclass(frozen=True, slots=True)
class TrainingCycleSpec:
    """Registered stream identity, shapes, and budgets for distinct-example training batches."""

    input_stream_id: int
    target_stream_id: int
    parameter_seed: int
    input_width: int
    output_width: int
    batch_size: int
    step_count: int
    limits: TrainingInputLimits


@dataclass(frozen=True, slots=True)
class TrainingCycleResult:
    """Materialized cyclic training step references and exact distinct-example totals."""

    steps: list[JsonValue]
    batch_count: int
    distinct_example_count: int
    input_byte_count: int


def _pair_tensorpack_bytes(batch_size: int, input_width: int, output_width: int) -> int:
    dummy_input = TensorRecord(
        name="input",
        dtype=TensorDType.FP32,
        shape=(batch_size, input_width),
        payload=bytes(batch_size * input_width * 4),
    )
    dummy_target = TensorRecord(
        name="target",
        dtype=TensorDType.FP32,
        shape=(batch_size, output_width),
        payload=bytes(batch_size * output_width * 4),
    )
    return len(encode_tensorpack((dummy_input,))) + len(encode_tensorpack((dummy_target,)))


def materialize_training_cycle_steps(
    spec: TrainingCycleSpec,
    store: FileStore,
    *,
    repository: Path,
    destination: Path,
    directory: Path,
) -> TrainingCycleResult:
    """Write K sequential distinct-example (input, target) tensorpacks within configured limits."""
    if spec.step_count < 1 or spec.limits.file_limit < _TWO_FILES_PER_PAIR:
        raise BenchmarkError(
            "BENCH_ARTIFACT_BUDGET",
            "training workload requires at least one step and two staged input files",
        )
    pair_bytes = _pair_tensorpack_bytes(spec.batch_size, spec.input_width, spec.output_width)
    # K is 1 when a single (input, target) pair alone exceeds train_input_byte_limit.
    byte_batches = max(1, spec.limits.byte_limit // pair_bytes)
    file_batches = spec.limits.file_limit // _TWO_FILES_PER_PAIR
    cycle_length = min(spec.step_count, MAXIMUM_CYCLIC_TRAIN_PAIRS, byte_batches, file_batches)
    total_examples = cycle_length * spec.batch_size
    input_stream = construct_stream(stream_id=spec.input_stream_id, seed=spec.parameter_seed)
    target_stream = construct_stream(stream_id=spec.target_stream_id, seed=spec.parameter_seed)
    input_bytes = generate_centered_unit_f32_bytes(input_stream, total_examples * spec.input_width)
    target_bytes = generate_centered_unit_f32_bytes(
        target_stream, total_examples * spec.output_width
    )
    input_batch_bytes = spec.batch_size * spec.input_width * 4
    target_batch_bytes = spec.batch_size * spec.output_width * 4
    unique_pairs: list[JsonObject] = []
    total_bytes = 0
    for ordinal in range(cycle_length):
        inp_start = ordinal * input_batch_bytes
        tgt_start = ordinal * target_batch_bytes
        inp_bytes = encode_tensorpack(
            (
                TensorRecord(
                    name="input",
                    dtype=TensorDType.FP32,
                    shape=(spec.batch_size, spec.input_width),
                    payload=input_bytes[inp_start : inp_start + input_batch_bytes],
                ),
            )
        )
        tgt_bytes = encode_tensorpack(
            (
                TensorRecord(
                    name="target",
                    dtype=TensorDType.FP32,
                    shape=(spec.batch_size, spec.output_width),
                    payload=target_bytes[tgt_start : tgt_start + target_batch_bytes],
                ),
            )
        )
        total_bytes += len(inp_bytes) + len(tgt_bytes)
        inp_name = f"step_{ordinal:08d}_input.tpk"
        tgt_name = f"step_{ordinal:08d}_target.tpk"
        store.create_once_bytes(directory / inp_name, inp_bytes)
        store.create_once_bytes(directory / tgt_name, tgt_bytes)
        unique_pairs.append(
            {
                "input": file_record(repository, destination / inp_name),
                "target": file_record(repository, destination / tgt_name),
            }
        )
    steps: list[JsonValue] = [
        unique_pairs[index % cycle_length].copy() for index in range(spec.step_count)
    ]
    return TrainingCycleResult(
        steps=steps,
        batch_count=cycle_length,
        distinct_example_count=total_examples,
        input_byte_count=total_bytes,
    )
