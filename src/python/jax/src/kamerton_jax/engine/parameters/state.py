"""Authenticated external identity for one python_jax parameter-state artifact."""

from __future__ import annotations

from dataclasses import dataclass
from typing import final

from kamerton_python_shared.configuration.identity_metadata import (
    require_parameter_artifact_identity,
)
from kamerton_python_shared.parameters.artifact_records import EngineStateLoadFields

from .parameter_registry import ParameterRegistry


@dataclass(frozen=True, slots=True, kw_only=True)
class EngineStateArtifact:
    """Bind canonical TensorPack bytes to the captured parameter generation."""

    byte_count: int
    sha256: str
    parameter_generation_id: str
    parameter_fingerprint: str

    def __post_init__(self) -> None:
        message = (
            "engine-state artifact needs a positive u64 extent and three lowercase SHA-256 "
            "identities"
        )
        require_parameter_artifact_identity(
            self.byte_count,
            (self.sha256, self.parameter_generation_id, self.parameter_fingerprint),
            (message, message, message, message),
        )


@final
class EngineStateLoadResult(EngineStateLoadFields[ParameterRegistry, EngineStateArtifact]):
    """One complete private parameter candidate and its authenticated artifact."""

    __slots__ = ("_artifact", "_parameters")
    _artifact: EngineStateArtifact
    _parameters: ParameterRegistry
    _immutability_message = "EngineStateLoadResult is immutable"
    _parameter_type = ParameterRegistry
    _artifact_type = EngineStateArtifact
    _construction_message = "EngineStateLoadResult values are created only by engine.load_state"
    _boundary_message = "engine-state result requires exact engine-owned values"
    _generation_message = "loaded parameters differ from the authenticated artifact"


__all__ = ["EngineStateArtifact", "EngineStateLoadResult"]
