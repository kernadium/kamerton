"""Explicit seed and ordinary initialization-lineage authorities for host fixtures."""

import hashlib
from dataclasses import replace

from kamerton_canonical.configuration import (
    AuthenticatedInitializationInput,
    decode_initialization_input,
    initialization_input_bytes,
)
from kamerton_canonical.configuration import parse_configuration as canonical_parse
from kamerton_canonical.configuration import validate_configuration as canonical_validate
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_material import (
    OptimizerResetAuthority,
)
from kamerton_canonical.runner.protocol.initialization_record import (
    InitializationRecord,
    OrdinaryArtifactReference,
    encode_initialization_record,
    initialization_record,
)

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)


def initialization_input(parameter_seed: int = 0) -> AuthenticatedInitializationInput:
    """Authenticate the fixture's explicitly selected uint64 seed."""

    payload = initialization_input_bytes(parameter_seed)
    return decode_initialization_input(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def initialization_configuration(configuration: AdmittedConfiguration) -> AdmittedConfiguration:
    """Build the model-only initialization request from a workload fixture."""

    record = replace(validate_configuration(configuration), workload_configuration=None)
    payload = serialize_configuration(record)
    return parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _reference(name: str) -> OrdinaryArtifactReference:
    return OrdinaryArtifactReference(
        name=name,
        contract_id="kamerton:tensorpack:1.0",
        media_type="application/vnd.kamerton.tensorpack.v1",
        path=f"inputs/{name}.tensorpack",
        byte_count="16",
        sha256="18" * 32,
    )


def initialization_record_for(configuration: AdmittedConfiguration) -> InitializationRecord:
    """Bind structural fixture lineage to the current model and explicit seed zero."""

    admitted = initialization_configuration(configuration)
    record = canonical_validate(
        canonical_parse(
            admitted.serialize(),
            expected_byte_count=admitted.byte_count,
            expected_sha256=admitted.configuration_sha256,
        )
    )
    return initialization_record(
        configuration=record,
        initialization_input=initialization_input(),
        parameter_tensorpack=_reference("initial_parameters"),
        parameter_generation_id="19" * 32,
        initial_state_tensorpack_or_null=(
            None
            if record.optimizer_configuration is None
            else _reference("initial_optimizer_state_tensorpack")
        ),
    )


def reset_authority(configuration: AdmittedConfiguration) -> OptimizerResetAuthority:
    """Retain current target configuration and separately authenticated lineage bytes."""

    payload = encode_initialization_record(initialization_record_for(configuration))
    return OptimizerResetAuthority(
        configuration_payload=configuration.serialize(),
        configuration_byte_count=configuration.byte_count,
        configuration_digest=configuration.configuration_sha256,
        initialization_record_payload=payload,
        initialization_record_byte_count=len(payload),
        initialization_record_digest=hashlib.sha256(payload).hexdigest(),
    )
