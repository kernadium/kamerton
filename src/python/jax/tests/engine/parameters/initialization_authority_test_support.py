"""Explicit ordinary initialization lineage for structural JAX fixtures."""

import hashlib
from dataclasses import replace

from kamerton_canonical.configuration import (
    AuthenticatedInitializationInput,
    decode_initialization_input,
    initialization_input_bytes,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_material import (
    OptimizerResetAuthority,
)
from kamerton_canonical.runner.protocol.initialization_record import (
    InitializationRecord,
    OrdinaryArtifactReference,
    encode_initialization_record,
    initialization_record,
)

from kamerton_jax.configuration import ConfigurationRecord, serialize_configuration


def _reference(name: str) -> OrdinaryArtifactReference:
    return OrdinaryArtifactReference(
        name=name,
        contract_id="kamerton:tensorpack:1.0",
        media_type="application/vnd.kamerton.tensorpack.v1",
        path=f"inputs/{name}.tensorpack",
        byte_count="16",
        sha256="18" * 32,
    )


def initialization_input(parameter_seed: int = 0) -> AuthenticatedInitializationInput:
    """Authenticate the fixture's explicitly selected uint64 seed."""
    payload = initialization_input_bytes(parameter_seed)
    return decode_initialization_input(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def initialization_record_for(
    configuration: ConfigurationRecord, *, parameter_seed: int = 0
) -> InitializationRecord:
    """Bind structural fixture lineage to its current model and explicit seed."""

    return initialization_record(
        configuration=replace(configuration, workload_configuration=None),
        initialization_input=initialization_input(parameter_seed),
        parameter_tensorpack=_reference("initial_parameters"),
        parameter_generation_id="19" * 32,
        initial_state_tensorpack_or_null=(
            None
            if configuration.optimizer_configuration is None
            else _reference("initial_optimizer_state_tensorpack")
        ),
    )


def reset_authority(configuration: ConfigurationRecord) -> OptimizerResetAuthority:
    """Retain configuration bytes and separately authenticated ordinary lineage."""

    configuration_payload = serialize_configuration(configuration)
    lineage_payload = encode_initialization_record(initialization_record_for(configuration))
    return OptimizerResetAuthority(
        configuration_payload=configuration_payload,
        configuration_byte_count=len(configuration_payload),
        configuration_digest=hashlib.sha256(configuration_payload).hexdigest(),
        initialization_record_payload=lineage_payload,
        initialization_record_byte_count=len(lineage_payload),
        initialization_record_digest=hashlib.sha256(lineage_payload).hexdigest(),
    )
