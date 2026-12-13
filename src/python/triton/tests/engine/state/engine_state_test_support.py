"""Small authenticated engine-state fixtures assembled through the TensorPack facade."""

from __future__ import annotations

import hashlib

from kamerton_triton.data_type import ElementDataType
from kamerton_triton.engine import EngineStateArtifact, ParameterRegistry
from kamerton_triton.tensorpack import ResourceBudget, TensorRecord, encode
from tests.random_number_generation.parameter_initialization_test_support import parameter_bits

_FIXTURE_RESOURCE_BUDGET = ResourceBudget(1 << 20, 64, 1 << 19)


def parameter_records(parameters: ParameterRegistry) -> tuple[TensorRecord, ...]:
    """Project one tiny test registry into exact fp32 TensorPack records."""

    return tuple(
        TensorRecord(
            entry.name.canonical_name,
            ElementDataType.FP32,
            entry.descriptor.shape.dimensions,
            b"".join(
                value_bits.to_bytes(4, "little")
                for value_bits in parameter_bits(parameters, entry.name.canonical_name)
            ),
        )
        for entry in parameters
    )


def registry_bits(parameters: ParameterRegistry) -> dict[str, tuple[int, ...]]:
    """Read one test registry into its exact canonical-name fp32 bit mapping."""

    return {
        entry.name.canonical_name: parameter_bits(parameters, entry.name.canonical_name)
        for entry in parameters
    }


def checkpoint(
    parameters: ParameterRegistry,
    records: tuple[TensorRecord, ...] | None = None,
) -> tuple[bytes, EngineStateArtifact]:
    """Encode a private test checkpoint and bind all three external identities."""

    payload = encode(
        parameter_records(parameters) if records is None else records,
        _FIXTURE_RESOURCE_BUDGET,
    )
    return payload, EngineStateArtifact(
        len(payload),
        hashlib.sha256(payload).hexdigest(),
        parameters.parameter_generation_id,
        parameters.parameter_generation_id,
    )
