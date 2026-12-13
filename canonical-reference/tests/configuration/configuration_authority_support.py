"""Test-only producer for one canonical configuration payload and its retained identity."""

from kamerton_canonical.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    configuration_sha256,
    decode_initialization_input,
    initialization_input_bytes,
    initialization_input_sha256,
    serialize_configuration,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_material import (
    OptimizerResetAuthority,
)
from kamerton_canonical.runner.protocol.initialization_record import (
    TENSORPACK_CONTRACT_ID,
    TENSORPACK_MEDIA_TYPE,
    OrdinaryArtifactReference,
    encode_initialization_record,
    initialization_record,
    initialization_record_sha256,
)

_PARAMETER_GENERATION = "c" * 64


def _tensorpack_reference(name: str, path: str, digest: str) -> OrdinaryArtifactReference:
    return OrdinaryArtifactReference(
        name=name,
        contract_id=TENSORPACK_CONTRACT_ID,
        media_type=TENSORPACK_MEDIA_TYPE,
        path=path,
        byte_count="1",
        sha256=digest,
    )


def produced_configuration_authority(record: ConfigurationRecord) -> tuple[bytes, int, str]:
    """Serialize once at the fixture boundary and retain its independent count and digest."""

    payload = serialize_configuration(record)
    return payload, len(payload), configuration_sha256(payload)


def authenticated_initialization_input(
    parameter_seed: int = 0x0123_4567_89AB_CDEF,
) -> AuthenticatedInitializationInput:
    """Build the exact authenticated one-field seed input used by local callers."""

    payload = initialization_input_bytes(parameter_seed)
    return decode_initialization_input(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=initialization_input_sha256(payload),
    )


def produced_initialization_record_authority(
    configuration: ConfigurationRecord,
    parameter_seed: int = 0x0123_4567_89AB_CDEF,
) -> tuple[bytes, int, str]:
    """Produce one exact ordinary lineage record for reset-composition tests."""

    record = initialization_record(
        configuration=configuration,
        initialization_input=authenticated_initialization_input(parameter_seed),
        parameter_tensorpack=_tensorpack_reference(
            "initial_parameters", "objects/initial-parameters.tensorpack", "a" * 64
        ),
        parameter_generation_id=_PARAMETER_GENERATION,
        initial_state_tensorpack_or_null=(
            None
            if configuration.optimizer_configuration is None
            else _tensorpack_reference(
                "initial_optimizer_state_tensorpack",
                "objects/initial-state.tensorpack",
                "b" * 64,
            )
        ),
    )
    payload = encode_initialization_record(record)
    return payload, len(payload), initialization_record_sha256(payload)


def produced_optimizer_reset_authority(
    configuration: ConfigurationRecord,
    parameter_seed: int = 0x0123_4567_89AB_CDEF,
) -> OptimizerResetAuthority:
    """Join exact configuration and ordinary-lineage bytes for reset tests."""

    configuration_payload, configuration_count, configuration_digest = (
        produced_configuration_authority(configuration)
    )
    initialization_payload, initialization_count, initialization_digest = (
        produced_initialization_record_authority(configuration, parameter_seed)
    )
    return OptimizerResetAuthority(
        configuration_payload=configuration_payload,
        configuration_byte_count=configuration_count,
        configuration_digest=configuration_digest,
        initialization_record_payload=initialization_payload,
        initialization_record_byte_count=initialization_count,
        initialization_record_digest=initialization_digest,
    )


__all__ = [
    "authenticated_initialization_input",
    "produced_configuration_authority",
    "produced_initialization_record_authority",
    "produced_optimizer_reset_authority",
]
