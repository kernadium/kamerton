"""Authenticate ordinary initialization lineage independently of live run values."""

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import asdict

from kamerton_canonical.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    model_sha256,
)
from kamerton_canonical.runner.protocol.initialization_record import (
    InitializationRecord,
    OrdinaryArtifactReference,
    decode_initialization_record,
    encode_initialization_record,
    initialization_record,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)


def authenticate_initialization_record(
    configuration: ConfigurationRecord, record: InitializationRecord
) -> tuple[InitializationRecord, str]:
    """Snapshot exact lineage bytes and bind the initialized model and state presence."""

    payload = encode_initialization_record(record)
    digest = hashlib.sha256(payload).hexdigest()
    admitted = decode_initialization_record(
        payload, expected_byte_count=len(payload), expected_sha256=digest
    )
    if admitted.model_sha256 != model_sha256(configuration.model_configuration):
        raise ValueError("initialization record model differs from the current model")
    if admitted.initial_state_tensorpack_or_null is None:
        raise ValueError("optimizer reset requires an initialized optimizer state")
    return admitted, digest


def ordinary_initialization_lineage(
    context: tuple[ParsedRequest, ConfigurationRecord, AuthenticatedInitializationInput],
    generation: str,
    payloads: Mapping[str, bytes],
    output_reference: Callable[[ParsedRequest, str, bytes], RequestArtifactReference],
) -> bytes:
    """Project the existing parameter/state references before encoding one initialization record."""

    request, configuration, seed = context
    parameters = OrdinaryArtifactReference(
        **asdict(output_reference(request, "initial_parameters", payloads["initial_parameters"]))
    )
    state = payloads.get("initial_optimizer_state_tensorpack")
    state_reference = (
        None
        if state is None
        else OrdinaryArtifactReference(
            **asdict(output_reference(request, "initial_optimizer_state_tensorpack", state))
        )
    )
    return encode_initialization_record(
        initialization_record(
            configuration=configuration,
            initialization_input=seed,
            parameter_tensorpack=parameters,
            parameter_generation_id=generation,
            initial_state_tensorpack_or_null=state_reference,
        )
    )


__all__ = ["authenticate_initialization_record", "ordinary_initialization_lineage"]
