"""Runner composition for bounded optimizer artifact staging and loading."""

from collections.abc import Mapping
from dataclasses import replace
from typing import TypedDict, Unpack

from ...data_type import FloatTensor
from ...optimizer.artifact_ports import _suppress_cleanup_failures
from ...optimizer.ports import OptimizerResetMaterialError
from ...optimizer.state_persistence.state_artifact import (
    PayloadIdentity,
    decode_optimizer_state_artifact,
)
from ...optimizer.state_persistence.state_codec import OptimizerStateAndLedger
from ...optimizer.state_persistence.state_streaming import (
    OptimizerStateArtifactSources,
    dump_state_to_stage_set,
    load_state_from_sources,
)
from .optimizer_artifact_stage import runner_optimizer_artifact_stage_set
from .optimizer_composition import _optimizer_state_bindings


class _LoadOptimizerStateFromSourcesArguments(TypedDict):
    configuration_payload: bytes
    configuration_byte_count: int
    configuration_digest: str
    parameter_registry: Mapping[str, FloatTensor]
    sources: OptimizerStateArtifactSources
    descriptor_identity: PayloadIdentity


def _descriptor_identity(value: object) -> PayloadIdentity:
    if type(value) is not PayloadIdentity:
        raise OptimizerResetMaterialError("descriptor_identity must be an exact PayloadIdentity")
    try:
        return replace(value)
    except AttributeError as error:
        raise OptimizerResetMaterialError(
            "descriptor_identity must be a complete PayloadIdentity"
        ) from error


def load_optimizer_state_from_sources(
    **arguments: Unpack[_LoadOptimizerStateFromSourcesArguments],
) -> OptimizerStateAndLedger:
    """Compose live authorities and consume two bounded persisted member sources."""

    if frozenset(arguments) != frozenset(_LoadOptimizerStateFromSourcesArguments.__required_keys__):
        raise OptimizerResetMaterialError(
            "optimizer source-load arguments are incomplete or unknown"
        )
    configuration_payload = arguments["configuration_payload"]
    configuration_byte_count = arguments["configuration_byte_count"]
    configuration_digest = arguments["configuration_digest"]
    parameter_registry = arguments["parameter_registry"]
    sources = arguments["sources"]
    descriptor_identity = arguments["descriptor_identity"]
    if type(sources) is not OptimizerStateArtifactSources:
        raise OptimizerResetMaterialError("sources must be an exact OptimizerStateArtifactSources")
    delegated = False
    try:
        identity = _descriptor_identity(descriptor_identity)
        decode_optimizer_state_artifact(
            sources.descriptor_bytes,
            expected_byte_count=identity.byte_count,
            expected_sha256=identity.sha256,
        )
        state_bindings = _optimizer_state_bindings(
            configuration_payload,
            configuration_byte_count,
            configuration_digest,
            parameter_registry,
        )
        delegated = True
        return load_state_from_sources(
            bindings=state_bindings,
            sources=sources,
            descriptor_byte_count=identity.byte_count,
            descriptor_sha256=identity.sha256,
        )
    except BaseException:
        if not delegated:
            _suppress_cleanup_failures(sources.close)
        raise


def dump_optimizer_state_to_sources(
    *,
    configuration_payload: bytes,
    configuration_byte_count: int,
    configuration_digest: str,
    parameter_registry: Mapping[str, FloatTensor],
    candidate: OptimizerStateAndLedger,
) -> OptimizerStateArtifactSources:
    """Privately stage, verify, and expose exactly three optimizer artifact members."""

    return dump_state_to_stage_set(
        bindings=_optimizer_state_bindings(
            configuration_payload,
            configuration_byte_count,
            configuration_digest,
            parameter_registry,
        ),
        candidate=candidate,
        stage_set=runner_optimizer_artifact_stage_set(),
    )


__all__ = ["dump_optimizer_state_to_sources", "load_optimizer_state_from_sources"]
