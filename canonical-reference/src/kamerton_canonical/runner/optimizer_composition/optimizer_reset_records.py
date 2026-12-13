"""Pure reset request/material record projections; engines retain nominal admission."""

import hashlib
from typing import Any, Final, cast

from ...optimizer.ports import OptimizerResetMaterialRequest, OptimizerResetSelection


def snapshot_reset_request_fields(value: object) -> dict[str, Any]:
    """Snapshot exact declared fields only after an engine admits its own request type."""

    source = cast(Any, value)
    return {
        "configuration_identity": source.configuration_identity,
        "configuration_digest": source.configuration_digest,
        "current_parameter_generation_id": source.current_parameter_generation_id,
        "parameter_seed_identity": source.parameter_seed_identity,
        "selected_coordinates": tuple(source.selected_coordinates),
        "neuron_reset_generation_ledger_payload": source.neuron_reset_generation_ledger_payload,
        "neuron_reset_generation_ledger_sha256": source.neuron_reset_generation_ledger_sha256,
        "initialization_event_identity_sha256": source.initialization_event_identity_sha256,
        "action_identity_sha256": source.action_identity_sha256,
        "policy_identity_sha256": source.policy_identity_sha256,
        "prng_semantics_id": source.prng_semantics_id,
    }


def reset_material_request(
    value: object, selections: tuple[OptimizerResetSelection, ...]
) -> OptimizerResetMaterialRequest:
    """Reuse the existing fixed protocol mapper, without validating reset numerics."""

    request = cast(Any, value)
    return OptimizerResetMaterialRequest(
        configuration_identity=request.configuration_identity,
        configuration_digest=request.configuration_digest,
        current_parameter_generation_id=request.current_parameter_generation_id,
        parameter_seed_identity=request.parameter_seed_identity,
        initialization_lineage_identity_sha256=request.initialization_event_identity_sha256,
        selections=selections,
        prng_semantics_id=request.prng_semantics_id,
    )


# Contract (the neuron-reset-event reset_slice_sha256 domain retained by PROTOCOL-001
# neuron_reset_event_output): changing it changes every published event slice digest.
_RESET_SLICE_DOMAIN: Final = b"kamerton.neuron-reset-slice/v1\0"

_BINARY32_BYTE_COUNT: Final = 4


def reset_slice_sha256(parameter_name: str, payload: bytes) -> str:
    """Bind one reset slice to its parameter name, fp32 dtype, 1-D shape and exact bytes."""

    extent = len(payload) // _BINARY32_BYTE_COUNT
    digest = hashlib.sha256(_RESET_SLICE_DOMAIN)
    digest.update(parameter_name.encode("utf-8"))
    digest.update(b"\0fp32\0")
    digest.update(str(extent).encode("ascii"))
    digest.update(b"\0")
    digest.update(payload)
    return digest.hexdigest()


__all__ = ["reset_material_request", "reset_slice_sha256", "snapshot_reset_request_fields"]
