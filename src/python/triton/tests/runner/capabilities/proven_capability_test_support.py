"""Explicit synthetic scoped-negative fixtures, never evidence about a physical route."""

import json

from kamerton_triton.engine.capability.capabilities import (
    NATIVE_MATRIX_NOT_SUPPORTED,
    DTypeCapability,
    EngineCapabilitySnapshot,
    InstructionMechanismKind,
    InstructionRoute,
    ProviderCapabilityPredicates,
    dtype_predicate_id,
)
from kamerton_triton.engine.capability.capability_identity import (
    CAPABILITY_VECTOR_INSTRUCTION_MECHANISM,
    CapabilityDeviceIdentity,
    CapabilityEvidenceArtifact,
    CapabilityPredicateReference,
    bind_runtime_query,
)
from kamerton_triton.engine.capability.capability_probe import CapabilityProbeObservations
from kamerton_triton.engine.capability.capability_query import (
    _artifact,
    _compose_capability_snapshot,
    _provider_predicates,
)
from kamerton_triton.engine.capability.capability_topology import CapabilityFactSlot
from kamerton_triton.engine.capability.capability_topology_query import compose_capability_topology
from tests.runner.capabilities.capability_test_support import (
    PRODUCER_IDENTITY,
    capability_observations,
)


def proven_capability_snapshot() -> EngineCapabilitySnapshot:
    """Retain existing boolean/fact-slot firing controls without faking production negatives."""
    observations = capability_observations()
    base = _compose_capability_snapshot(observations, PRODUCER_IDENTITY)
    material = json.loads(base.evidence_artifact.canonical_bytes)
    material.pop("assessment_identity")
    material["synthetic_question_scope"] = (
        "fixture-only complete scalar program without library or matrix calls"
    )
    for row in material["dtype_predicates"]:
        row.update(
            library_accelerated=False, native_matrix_core_on_this_device=False, missing_proof={}
        )
    material["instruction_routes"] = [{"claimed": True} for _row in base.dtype_capabilities]
    artifact = _artifact(material, PRODUCER_IDENTITY)
    device = base.device_identity
    return EngineCapabilitySnapshot(
        device,
        _dtype_rows(observations, artifact, device),
        _providers(observations, artifact, device),
        compose_capability_topology(observations, artifact, device),
        _vector_rows(observations, artifact, device),
        artifact,
    )


def _dtype_rows(
    observations: CapabilityProbeObservations,
    artifact: CapabilityEvidenceArtifact,
    device: CapabilityDeviceIdentity,
) -> tuple[DTypeCapability, ...]:
    return tuple(
        DTypeCapability(
            probe.dtype,
            True,
            False,
            False,
            bind_runtime_query(artifact, f"/dtype_predicates/{index}/type_present", device),
            bind_runtime_query(artifact, f"/dtype_predicates/{index}/library_accelerated", device),
            bind_runtime_query(
                artifact, f"/dtype_predicates/{index}/native_matrix_core_on_this_device", device
            ),
        )
        for index, probe in enumerate(observations.dtype_probes)
    )


def _providers(
    observations: CapabilityProbeObservations,
    artifact: CapabilityEvidenceArtifact,
    device: CapabilityDeviceIdentity,
) -> ProviderCapabilityPredicates:
    return _provider_predicates(observations, artifact, device)


def _vector_rows(
    observations: CapabilityProbeObservations,
    artifact: CapabilityEvidenceArtifact,
    device: CapabilityDeviceIdentity,
) -> tuple[InstructionRoute, ...]:
    return tuple(
        InstructionRoute(
            probe.dtype,
            CAPABILITY_VECTOR_INSTRUCTION_MECHANISM,
            InstructionMechanismKind.VECTOR,
            True,
            CapabilityFactSlot.not_applicable(
                NATIVE_MATRIX_NOT_SUPPORTED,
                CapabilityPredicateReference(
                    dtype_predicate_id(probe.dtype, "native_matrix_core_on_this_device"), False
                ),
            ),
            bind_runtime_query(artifact, f"/instruction_routes/{index}/claimed", device),
        )
        for index, probe in enumerate(observations.dtype_probes)
    )
