"""Encode coherent fresh AdamW lineage with the format owner's independent codecs."""

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import rfc8785
from kamerton_canonical.configuration import (
    derive_optimizer_state_compatibility,
    model_sha256,
    optimizer_state_compatibility_sha256,
    parse_configuration,
    plan_parameter_shapes,
    validate_configuration,
)
from kamerton_canonical.configuration.consumed_versions import initialization_record_versions
from kamerton_canonical.engine.registry import parameter_fingerprint
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    create_neuron_reset_generation_ledger_root,
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    OptimizerStateArtifact,
    encode_optimizer_state_artifact,
    payload_identity,
)
from kamerton_canonical.runner.protocol.initialization_record import (
    INITIALIZATION_CONTRACT_ID,
    INITIALIZER_ALGORITHM_ID,
    InitializationRecord,
    OrdinaryArtifactReference,
    encode_initialization_record,
)
from kamerton_canonical.runner.protocol.record_formats import TRAIN_INPUT_FORMATS


def write_initial_lineage(
    directory: Path, document: dict[str, Any], *, generation_override: str | None = None
) -> None:
    roles = {source["name"]: source for source in document["inputs"]}

    def publish(role: str, payload: bytes) -> str:
        contract, media = TRAIN_INPUT_FORMATS[role]
        digest = hashlib.sha256(payload).hexdigest()
        roles[role].update(
            byte_count=str(len(payload)), sha256=digest, contract_id=contract, media_type=media
        )
        (directory / roles[role]["path"]).write_bytes(payload)
        return digest

    raw = rfc8785.dumps(document["configuration"])
    config_digest = hashlib.sha256(raw).hexdigest()
    config = validate_configuration(
        parse_configuration(raw, expected_byte_count=len(raw), expected_sha256=config_digest)
    )
    plan = plan_parameter_shapes(config.model_configuration)
    generation = generation_override or parameter_fingerprint(
        {
            part.name.canonical_name: np.ones(part.shape.dimensions, dtype=np.float32)
            for part in plan
        }
    )
    initialization = InitializationRecord(
        contract_id=INITIALIZATION_CONTRACT_ID,
        model_sha256=model_sha256(config.model_configuration),
        parameter_seed="0x0000000000000001",
        consumed_versions=initialization_record_versions(),
        initializer_algorithm_id=INITIALIZER_ALGORITHM_ID,
        parameter_generation_id=generation,
        parameter_tensorpack=OrdinaryArtifactReference(
            **{**roles["parameters"], "name": "initial_parameters"}
        ),
        initial_state_tensorpack_or_null=OrdinaryArtifactReference(
            **{**roles["optimizer_state_tensorpack"], "name": "initial_optimizer_state_tensorpack"}
        ),
    )
    init_digest = publish("initialization_record", encode_initialization_record(initialization))
    ledger = encode_neuron_reset_generation_ledger(
        plan, create_neuron_reset_generation_ledger_root(init_digest)
    )
    publish("neuron_reset_ledger", ledger)
    compatibility = derive_optimizer_state_compatibility(config)
    descriptor = OptimizerStateArtifact(
        configuration_sha256=config_digest,
        optimizer_state_compatibility=compatibility,
        optimizer_state_compatibility_sha256=optimizer_state_compatibility_sha256(compatibility),
        optimizer_variant="adamw32",
        parameter_generation_id=generation,
        state_tensorpack=payload_identity(
            (directory / roles["optimizer_state_tensorpack"]["path"]).read_bytes()
        ),
        neuron_reset_generation_ledger=payload_identity(ledger),
    )
    publish("optimizer_state", encode_optimizer_state_artifact(descriptor))
