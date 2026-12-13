"""Given/When/Then contract tests for engine-owned capability snapshot composition."""

from __future__ import annotations

import hashlib
import json
from typing import Any, cast

import pytest
import rfc8785

from kamerton_triton.data_type import ElementDataType
from kamerton_triton.engine.capability.capabilities import (
    EngineCapabilitySnapshot,
)
from kamerton_triton.engine.capability.capability_identity import (
    CAPABILITY_BACKEND_ID,
    CAPABILITY_DEVICE_ID,
    CAPABILITY_ENGINE_ID,
    CAPABILITY_PROVIDER_ID,
    CAPABILITY_TARGET_ID,
    PYTHON_TARGET_IDENTITY_SCHEME,
    CapabilityEvidenceArtifact,
    CapabilitySnapshotError,
)
from kamerton_triton.engine.capability.capability_probe import (
    CAPABILITY_DTYPE_DENOMINATOR,
)
from kamerton_triton.engine.capability.capability_query import _compose_capability_snapshot
from kamerton_triton.engine.capability.capability_topology import CapabilityFactState
from tests.runner.capabilities.capability_test_support import (
    PRODUCER_IDENTITY,
    capability_observations,
)


class WhenPhysicalObservationsAreComposed:
    def should_bind_every_fact_to_one_canonical_artifact(self) -> None:
        # Given: both required dtype routes and runtime topology use synthetic observations
        observations = capability_observations()

        # When: the engine privately composes the complete snapshot
        snapshot = _compose_capability_snapshot(observations, PRODUCER_IDENTITY)

        # Then: the denominator, route claims, predicates, and evidence identity are exact
        assert type(snapshot) is EngineCapabilitySnapshot
        assert tuple(row.dtype for row in snapshot.dtype_capabilities) == (
            CAPABILITY_DTYPE_DENOMINATOR
        )
        assert (
            tuple(
                (
                    row.type_present,
                    row.library_accelerated,
                    row.native_matrix_core_on_this_device,
                )
                for row in snapshot.dtype_capabilities
            )
            == ((True, "not_claimed", "not_claimed"),) * 2
        )
        assert snapshot.instruction_routes == ()
        assert all(
            row.library_accelerated_query is None and row.native_matrix_core_query is None
            for row in snapshot.dtype_capabilities
        )
        assert snapshot.provider_predicates.vector_instruction_route_present
        assert snapshot.provider_predicates.software_managed_shared_memory_route_present
        artifact = snapshot.evidence_artifact
        decoded = cast(dict[str, object], json.loads(artifact.canonical_bytes))
        assessment_identity = cast(str, decoded.pop("assessment_identity"))
        assert assessment_identity == hashlib.sha256(rfc8785.dumps(cast(Any, decoded))).hexdigest()
        decoded["assessment_identity"] = assessment_identity
        assert rfc8785.dumps(cast(Any, decoded)) == artifact.canonical_bytes
        assert artifact.producer_identity_sha256 == PRODUCER_IDENTITY
        assert "evidence_path" not in decoded
        assert "producer_argv" not in decoded
        repeated = _compose_capability_snapshot(observations, PRODUCER_IDENTITY)
        assert repeated.evidence_artifact.canonical_bytes == artifact.canonical_bytes

    def should_report_only_complete_runtime_topology_values(self) -> None:
        # Given: the runtime exposes three complete facts and only an aggregate L2 byte total
        observations = capability_observations()

        # When: the engine builds the nine topology slots
        snapshot = _compose_capability_snapshot(observations, PRODUCER_IDENTITY)

        # Then: complete values are reported and every incomplete cache fact is not-exposed
        topology = snapshot.topology
        assert topology.compute_unit_count.value == "20"
        assert topology.wave_width.value == "32"
        assert topology.shared_memory_size.value == "65536"
        cache_slots = (
            topology.cache_hierarchy.l1.capacity,
            topology.cache_hierarchy.l1.line_size,
            topology.cache_hierarchy.l2.capacity,
            topology.cache_hierarchy.l2.line_size,
            topology.cache_hierarchy.llc.capacity,
            topology.cache_hierarchy.llc.line_size,
        )
        assert all(slot.state is CapabilityFactState.NOT_EXPOSED for slot in cache_slots)
        topology_queries = cast(
            list[dict[str, object]],
            snapshot.evidence_artifact.resolve_json_pointer("/topology_queries"),
        )
        assert tuple(query["runtime_property"] for query in topology_queries) == (
            "multi_processor_count",
            "warp_size",
            "L1_cache_size",
            "L1_cache_line_size",
            "L2_cache_size",
            "L2_cache_line_size",
            "LLC_cache_size",
            "LLC_cache_line_size",
            "shared_memory_per_block",
        )
        l2_capacity = topology_queries[4]
        assert l2_capacity["query_result"] == "not_exposed"
        assert l2_capacity["observed_incomplete_total_bytes"] == "2097152"
        assert l2_capacity["missing_protocol_fields"] == [
            "bytes_per_instance",
            "instance_count",
            "sharing_scope_id",
        ]

    def should_omit_only_a_dtype_route_whose_vector_probe_did_not_execute(self) -> None:
        # Given: FP32 has a synthetic failed probe while BF16's probe executes.
        observations = capability_observations(failed_vector_dtype=ElementDataType.FP32)

        # When: the engine composes the denominator and finite claimed-route set
        snapshot = _compose_capability_snapshot(observations, PRODUCER_IDENTITY)

        # Then: failure is named missing proof, not an inferred negative or an ISA claim.
        assert tuple(row.type_present for row in snapshot.dtype_capabilities) == (
            True,
            "not_claimed",
        )
        assert snapshot.instruction_routes == ()
        assert snapshot.dtype_capabilities[1].type_present_missing_proof
        assert snapshot.provider_predicates.vector_instruction_route_present

    def should_keep_shared_memory_false_without_positive_compiled_allocation(self) -> None:
        # Given: vector kernels executed but returned zero software-managed shared bytes
        observations = capability_observations(shared_memory_bytes=0)

        # When: the provider predicates are evaluated independently
        snapshot = _compose_capability_snapshot(observations, PRODUCER_IDENTITY)

        # Then: vector presence stays true while shared-memory presence stays false
        assert snapshot.provider_predicates.vector_instruction_route_present
        assert not snapshot.provider_predicates.software_managed_shared_memory_route_present


class WhenCapabilityCompositionFails:
    def should_publish_nothing_and_leave_the_observations_reusable(self) -> None:
        # Given: executed vector metadata conflicts with the exact runtime wave-width query
        observations = capability_observations(vector_wave_width=64)
        published: EngineCapabilitySnapshot | None = None

        # When: composition refuses before an artifact or snapshot can escape
        with pytest.raises(CapabilitySnapshotError, match="wave width"):
            published = _compose_capability_snapshot(observations, PRODUCER_IDENTITY)

        # Then: no partial snapshot exists and an unmodified valid observation can retry cleanly
        assert published is None
        retry = _compose_capability_snapshot(capability_observations(), PRODUCER_IDENTITY)
        assert type(retry) is EngineCapabilitySnapshot

    def should_refuse_tampered_bytes_before_a_runtime_query_can_authenticate(self) -> None:
        # Given: one valid snapshot artifact whose final canonical byte is changed
        artifact = _compose_capability_snapshot(
            capability_observations(),
            PRODUCER_IDENTITY,
        ).evidence_artifact
        tampered = artifact.canonical_bytes[:-1] + b" "

        # When: exact artifact construction authenticates the changed retained bytes
        with pytest.raises(CapabilitySnapshotError, match="canonical JSON") as captured:
            CapabilityEvidenceArtifact(
                tampered,
                artifact.assessment_identity,
                artifact.producer_identity_sha256,
            )

        # Then: the typed refusal occurs before any runtime-query binding can use the artifact
        assert "canonical JSON" in str(captured.value)

    def should_refuse_canonical_bytes_whose_assessment_material_was_changed(self) -> None:
        # Given: a canonical artifact with one changed probe result but its old assessment identity
        artifact = _compose_capability_snapshot(
            capability_observations(),
            PRODUCER_IDENTITY,
        ).evidence_artifact
        document = cast(dict[str, object], json.loads(artifact.canonical_bytes))
        document["schema"] = "kamerton.changed/v1"
        tampered = rfc8785.dumps(cast(Any, document))

        # When: exact artifact construction recomputes the assessment material identity
        with pytest.raises(CapabilitySnapshotError, match="assessment material") as captured:
            CapabilityEvidenceArtifact(
                tampered,
                artifact.assessment_identity,
                artifact.producer_identity_sha256,
            )

        # Then: canonical syntax cannot substitute for the original authenticated assessment
        assert "assessment material" in str(captured.value)


class WhenReviewCandidateIdentitiesAreInspected:
    def should_centralize_every_unadmitted_identity_without_claiming_a_protocol_stamp(self) -> None:
        # Given: the isolated review candidate remains pending its protected registry stamp
        expected_scheme = "torch_gcn_arch_name"

        # When: every centralized candidate identity is inspected
        identities = (
            CAPABILITY_ENGINE_ID,
            CAPABILITY_BACKEND_ID,
            CAPABILITY_PROVIDER_ID,
            CAPABILITY_TARGET_ID,
            CAPABILITY_DEVICE_ID,
        )

        # Then: the tuple and selected scheme are exact without claiming an operative stamp
        assert identities == (
            "python_triton",
            "gpu_triton",
            "project_owned_triton",
            "gpu",
            "hip_gpu0",
        )
        assert expected_scheme == PYTHON_TARGET_IDENTITY_SCHEME
