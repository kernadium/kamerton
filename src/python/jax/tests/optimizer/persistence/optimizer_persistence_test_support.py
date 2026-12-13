"""Shared-codec fixtures for python_jax optimizer-state loading tests."""

import hashlib
import struct
from dataclasses import dataclass

from engine.parameters.initialization_authority_test_support import initialization_record_for
from kamerton_canonical.configuration import (
    OptimizerStateCompatibility,
    derive_optimizer_state_compatibility,
    optimizer_state_compatibility_sha256,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    create_neuron_reset_generation_ledger_root,
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    OptimizerStateArtifact,
    PayloadIdentity,
    encode_optimizer_state_artifact,
    optimizer_state_artifact_sha256,
    payload_identity,
)
from kamerton_canonical.optimizer.state_persistence.state_records import optimizer_state_layout
from kamerton_canonical.runner.protocol.initialization_record import encode_initialization_record
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack
from kamerton_python_shared.optimizer.checkpoint.records import OptimizerStateArtifactPayloads

from kamerton_jax.configuration import (
    ConfigurationRecord,
    OptimizerVariant,
    plan_parameter_shapes,
    serialize_configuration,
)
from kamerton_jax.optimizer.state import (
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerState,
    OptimizerStateTensor,
)


def state_tensors(state: OptimizerState) -> tuple[OptimizerStateTensor, ...]:
    """Enumerate the original moment-then-cohort fixture custody order once."""
    result: list[OptimizerStateTensor] = []
    for parameter in state.parameter_states:
        for moment in (parameter.first_moment, parameter.second_moment):
            if type(moment) is BlockwiseQ8MomentState:
                result.extend((moment.moment_code, moment.moment_scale))
            elif type(moment) is Binary32MomentState:
                result.append(moment.values)
    result.extend((state.cohort_ages.first_beta_product, state.cohort_ages.second_beta_product))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class OptimizerArtifactFixture:
    """Retain one exact three-member optimizer artifact and its source metadata."""

    configuration_sha256: str
    optimizer_variant: OptimizerVariant
    parameter_generation_id: str
    payloads: OptimizerStateArtifactPayloads
    descriptor_identity: PayloadIdentity
    records: tuple[TensorRecord, ...]
    ledger: NeuronResetGenerationLedger
    compatibility: OptimizerStateCompatibility


def _record_payload(name: str, dtype: TensorDType, shape: tuple[int, ...], count: int) -> bytes:
    if dtype is TensorDType.UINT64:
        return struct.pack("<Q", count)
    if dtype is TensorDType.UINT8:
        code = 127 if ".first_moment.moment_code" in name else 0
        return bytes((code,)) * _element_count(shape)
    bits = 0x3F80_0000 if name.endswith("_beta_product") else 0
    return struct.pack("<I", bits) * _element_count(shape)


def _element_count(shape: tuple[int, ...]) -> int:
    result = 1
    for dimension in shape:
        result *= dimension
    return result


def _artifact(
    configuration_sha256: str,
    parameter_generation_id: str,
    state_bytes: bytes,
    ledger_bytes: bytes,
    compatibility: OptimizerStateCompatibility,
) -> tuple[OptimizerStateArtifactPayloads, PayloadIdentity]:
    descriptor_bytes = encode_optimizer_state_artifact(
        OptimizerStateArtifact(
            configuration_sha256=configuration_sha256,
            optimizer_state_compatibility=compatibility,
            optimizer_state_compatibility_sha256=optimizer_state_compatibility_sha256(
                compatibility
            ),
            optimizer_variant=compatibility.optimizer_variant,
            parameter_generation_id=parameter_generation_id,
            state_tensorpack=payload_identity(state_bytes),
            neuron_reset_generation_ledger=payload_identity(ledger_bytes),
        )
    )
    return (
        OptimizerStateArtifactPayloads(
            descriptor_bytes=descriptor_bytes,
            state_tensorpack_bytes=state_bytes,
            neuron_reset_generation_ledger_bytes=ledger_bytes,
        ),
        PayloadIdentity(
            byte_count=len(descriptor_bytes),
            sha256=optimizer_state_artifact_sha256(descriptor_bytes),
        ),
    )


def optimizer_artifact(
    configuration: ConfigurationRecord,
    parameter_generation_id: str,
    *,
    update_count: int = 7,
) -> OptimizerArtifactFixture:
    """Build one exact known-answer artifact through canonical family primitives."""

    optimizer = configuration.optimizer_configuration
    assert optimizer is not None
    configuration_bytes = serialize_configuration(configuration)
    configuration_sha256 = hashlib.sha256(configuration_bytes).hexdigest()
    plan = plan_parameter_shapes(configuration.model_configuration)
    layout = optimizer_state_layout(plan, optimizer.optimizer_variant)
    records = tuple(
        sorted(
            (
                TensorRecord(
                    name=name,
                    dtype=dtype,
                    shape=shape,
                    payload=_record_payload(name, dtype, shape, update_count),
                )
                for name, (dtype, shape) in layout.items()
            ),
            key=lambda record: record.name.encode("utf-8"),
        )
    )
    state_bytes = encode_tensorpack(records)
    lineage_payload = encode_initialization_record(initialization_record_for(configuration))
    ledger = create_neuron_reset_generation_ledger_root(hashlib.sha256(lineage_payload).hexdigest())
    ledger_bytes = encode_neuron_reset_generation_ledger(plan, ledger)
    compatibility = derive_optimizer_state_compatibility(configuration)
    payloads, descriptor_identity = _artifact(
        configuration_sha256,
        parameter_generation_id,
        state_bytes,
        ledger_bytes,
        compatibility,
    )
    return OptimizerArtifactFixture(
        configuration_sha256,
        OptimizerVariant(optimizer.optimizer_variant),
        parameter_generation_id,
        payloads,
        descriptor_identity,
        records,
        ledger,
        compatibility,
    )


def replace_records(
    fixture: OptimizerArtifactFixture,
    records: tuple[TensorRecord, ...],
) -> OptimizerArtifactFixture:
    """Rebind a deliberate semantic record mutation to every outer identity."""

    state_bytes = encode_tensorpack(records)
    ledger_bytes = fixture.payloads.neuron_reset_generation_ledger_bytes
    payloads, descriptor_identity = _artifact(
        fixture.configuration_sha256,
        fixture.parameter_generation_id,
        state_bytes,
        ledger_bytes,
        fixture.compatibility,
    )
    return OptimizerArtifactFixture(
        fixture.configuration_sha256,
        fixture.optimizer_variant,
        fixture.parameter_generation_id,
        payloads,
        descriptor_identity,
        records,
        fixture.ledger,
        fixture.compatibility,
    )


__all__ = ["OptimizerArtifactFixture", "optimizer_artifact", "replace_records"]
