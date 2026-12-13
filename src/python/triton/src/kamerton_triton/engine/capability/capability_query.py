"""Failure-atomic composition of physical observations into one engine capability snapshot."""

from __future__ import annotations

import hashlib
from typing import Any, Final, cast

import rfc8785

from kamerton_triton.data_type import TensorView

from .capabilities import (
    DTypeCapability,
    EngineCapabilitySnapshot,
    ProviderCapabilityPredicates,
    provider_predicate_id,
)
from .capability_identity import (
    CAPABILITY_BACKEND_ID,
    CAPABILITY_DEVICE_ID,
    CAPABILITY_ENGINE_ID,
    CAPABILITY_PROVIDER_ID,
    PYTHON_TARGET_IDENTITY_SCHEME,
    CapabilityDeviceIdentity,
    CapabilityEvidenceArtifact,
    CapabilitySnapshotError,
    TargetIdentity,
    bind_runtime_query,
    require_sha256,
)
from .capability_probe import (
    CapabilityProbeObservations,
    CapabilityProbeOperations,
    execute_capability_probes,
)
from .capability_topology_query import (
    compose_capability_topology,
    topology_query_documents,
)

_EVIDENCE_SCHEMA: Final = "kamerton.python_triton_capability_evidence/v1"


def query_capabilities(
    device_anchor: TensorView,
    producer_identity_sha256: str,
    *,
    probe_operations: CapabilityProbeOperations,
    resident_forward_sequence: list[dict[str, object]] | None = None,
) -> EngineCapabilitySnapshot:
    """Physically query one device and atomically return its authenticated engine snapshot."""

    producer_identity = require_sha256(producer_identity_sha256, "producer identity")
    observations = execute_capability_probes(device_anchor, probe_operations)
    return _compose_capability_snapshot(
        observations, producer_identity, resident_forward_sequence=resident_forward_sequence
    )


def _compose_capability_snapshot(
    observations: CapabilityProbeObservations,
    producer_identity_sha256: str,
    *,
    resident_forward_sequence: list[dict[str, object]] | None = None,
) -> EngineCapabilitySnapshot:
    """Compose injected physical observations without publishing an intermediate object."""

    if type(observations) is not CapabilityProbeObservations:
        raise CapabilitySnapshotError("capability composition requires exact probe observations")
    producer_identity = require_sha256(producer_identity_sha256, "producer identity")
    device_identity = CapabilityDeviceIdentity(
        CAPABILITY_ENGINE_ID,
        CAPABILITY_BACKEND_ID,
        CAPABILITY_PROVIDER_ID,
        CAPABILITY_DEVICE_ID,
        TargetIdentity(
            PYTHON_TARGET_IDENTITY_SCHEME,
            observations.runtime_device.target_identity_value,
        ),
    )
    _validate_physical_observations(observations)
    evidence_document = _evidence_document(observations, device_identity, producer_identity)
    if resident_forward_sequence is not None:
        evidence_document["resident_forward_sequence"] = resident_forward_sequence
    artifact = _artifact(evidence_document, producer_identity)
    dtype_rows = _dtype_capabilities(observations, artifact, device_identity)
    provider_predicates = _provider_predicates(observations, artifact, device_identity)
    topology = compose_capability_topology(observations, artifact, device_identity)
    return EngineCapabilitySnapshot(
        device_identity,
        dtype_rows,
        provider_predicates,
        topology,
        (),
        artifact,
    )


def _validate_physical_observations(observations: CapabilityProbeObservations) -> None:
    runtime_wave_width = observations.runtime_device.wave_width
    for probe in observations.dtype_probes:
        vector = probe.vector_probe
        gemm = probe.gemm_probe
        if vector.executed and (
            runtime_wave_width is None or vector.wave_width != runtime_wave_width
        ):
            raise CapabilitySnapshotError(
                "executed vector probe wave width differs from the runtime topology query"
            )
        # matrix_instr_nonkdim is a compile option that selects matrix-instruction tile shapes;
        # the route never sets it, so any other value means the probe ran a foreign compile.
        if gemm.executed and gemm.matrix_instruction_non_k_dimension != 0:
            raise CapabilitySnapshotError(
                "GEMM probe compiled with a matrix-instruction tile option the route never sets"
            )


def _evidence_document(
    observations: CapabilityProbeObservations,
    device_identity: CapabilityDeviceIdentity,
    producer_identity_sha256: str,
) -> dict[str, object]:
    dtype_predicates = [
        {
            "dtype": probe.dtype.identifier,
            "library_accelerated": probe.library_accelerated,
            "native_matrix_core_on_this_device": (probe.native_matrix_core_on_this_device),
            "type_present": probe.type_present,
            "missing_proof": {
                kind: proof
                for kind in (
                    "type_present",
                    "library_accelerated",
                    "native_matrix_core_on_this_device",
                )
                if (proof := probe.missing_proof(kind)) is not None
            },
        }
        for probe in observations.dtype_probes
    ]
    kernel_probes = [
        {
            "dtype": probe.dtype.identifier,
            "gemm": probe.gemm_probe.evidence_document(),
            "vector_alu": probe.vector_probe.evidence_document(),
        }
        for probe in observations.dtype_probes
    ]
    provider_values = _provider_values(observations)
    provider_predicates = sorted(
        (
            {
                "predicate_id": provider_predicate_id(kind),
                "predicate_value": value,
            }
            for kind, value in provider_values.items()
        ),
        key=lambda row: cast(str, row["predicate_id"]),
    )
    return {
        "device_key": _device_document(device_identity),
        "dtype_predicates": dtype_predicates,
        # Metadata without complete instruction/tile proof is
        # not a False matrix predicate or a claimed ISA route.
        "instruction_routes": [],
        "kernel_probes": kernel_probes,
        "producer_identity_sha256": producer_identity_sha256,
        "provider_predicates": provider_predicates,
        "schema": _EVIDENCE_SCHEMA,
        "topology_queries": topology_query_documents(observations),
    }


def _artifact(
    evidence_document: dict[str, object],
    producer_identity_sha256: str,
) -> CapabilityEvidenceArtifact:
    try:
        assessment_material = rfc8785.dumps(cast(Any, evidence_document))
        assessment_identity = hashlib.sha256(assessment_material).hexdigest()
        final_document = dict(evidence_document)
        final_document["assessment_identity"] = assessment_identity
        canonical_bytes = rfc8785.dumps(cast(Any, final_document))
    except rfc8785.CanonicalizationError as error:
        raise CapabilitySnapshotError("capability observations are not RFC 8785 values") from error
    return CapabilityEvidenceArtifact(
        canonical_bytes,
        assessment_identity,
        producer_identity_sha256,
    )


def _dtype_capabilities(
    observations: CapabilityProbeObservations,
    artifact: CapabilityEvidenceArtifact,
    device_identity: CapabilityDeviceIdentity,
) -> tuple[DTypeCapability, ...]:
    rows: list[DTypeCapability] = []
    for index, probe in enumerate(observations.dtype_probes):
        prefix = f"/dtype_predicates/{index}"
        rows.append(
            DTypeCapability(
                probe.dtype,
                probe.type_present,
                probe.library_accelerated,
                probe.native_matrix_core_on_this_device,
                bind_runtime_query(artifact, f"{prefix}/type_present", device_identity)
                if type(probe.type_present) is bool
                else None,
                None,
                None,
                probe.missing_proof("type_present"),
                probe.missing_proof("library_accelerated"),
                probe.missing_proof("native_matrix_core_on_this_device"),
            )
        )
    return tuple(rows)


def _provider_predicates(
    observations: CapabilityProbeObservations,
    artifact: CapabilityEvidenceArtifact,
    device_identity: CapabilityDeviceIdentity,
) -> ProviderCapabilityPredicates:
    values = _provider_values(observations)
    pointers = {
        cast(str, row["predicate_id"]): f"/provider_predicates/{index}/predicate_value"
        for index, row in enumerate(
            cast(list[dict[str, object]], artifact.resolve_json_pointer("/provider_predicates"))
        )
    }
    vector_kind = "vector_instruction_route_present"
    shared_kind = "software_managed_shared_memory_route_present"
    target_kind = "target_identity_observed"
    return ProviderCapabilityPredicates(
        values[vector_kind],
        values[shared_kind],
        bind_runtime_query(
            artifact,
            pointers[provider_predicate_id(vector_kind)],
            device_identity,
        ),
        bind_runtime_query(
            artifact,
            pointers[provider_predicate_id(shared_kind)],
            device_identity,
        ),
        values[target_kind],
        bind_runtime_query(
            artifact,
            pointers[provider_predicate_id(target_kind)],
            device_identity,
        ),
    )


def _provider_values(observations: CapabilityProbeObservations) -> dict[str, bool]:
    vector_present = any(probe.vector_probe.executed for probe in observations.dtype_probes)
    shared_memory_present = any(
        probe.vector_probe.executed
        and probe.vector_probe.shared_memory_bytes is not None
        and probe.vector_probe.shared_memory_bytes > 0
        for probe in observations.dtype_probes
    )
    return {
        "vector_instruction_route_present": vector_present,
        "software_managed_shared_memory_route_present": shared_memory_present,
        # Observed from the selected device's runtime query, never from a name or label.
        "target_identity_observed": bool(observations.runtime_device.target_identity_value),
    }


def _device_document(device_identity: CapabilityDeviceIdentity) -> dict[str, object]:
    return {
        "backend_id": device_identity.backend_id,
        "device_id": device_identity.device_id,
        "engine_id": device_identity.engine_id,
        "provider_id": device_identity.provider_id,
        "target_identity": {
            "scheme": device_identity.target_identity.scheme,
            "value": device_identity.target_identity.value,
        },
    }


__all__ = ["query_capabilities"]
