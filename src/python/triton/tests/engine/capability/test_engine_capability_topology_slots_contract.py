"""Given/When/Then contracts for capability topology fact slots and cache hierarchy values.

A topology fact slot is reported (value plus runtime query), not exposed (reason plus runtime
query) or not applicable (reason plus one false route predicate). These tests assert that every
mixed or malformed slot, cache capacity, cache level, hierarchy and topology is refused with its
exact message, and that a fully reported hierarchy is admitted unchanged.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any, cast

import pytest
import rfc8785

from kamerton_triton.engine.capability.capability_identity import (
    CapabilityDeviceIdentity,
    CapabilityEvidenceArtifact,
    CapabilityPredicateReference,
    CapabilitySnapshotError,
    RuntimeQueryBinding,
    TargetIdentity,
    bind_runtime_query,
)
from kamerton_triton.engine.capability.capability_topology import (
    CacheCapacity,
    CacheHierarchy,
    CacheLevel,
    CapabilityFactSlot,
    CapabilityFactState,
    CapabilityTopology,
)

_FORGED: Any = ("forged",)


def _query() -> RuntimeQueryBinding:
    body = {"producer_identity_sha256": "c" * 64, "value": "128"}
    assessment = hashlib.sha256(rfc8785.dumps(cast(Any, body))).hexdigest()
    canonical = rfc8785.dumps(cast(Any, {**body, "assessment_identity": assessment}))
    device = CapabilityDeviceIdentity(
        "python_triton",
        "gpu_triton",
        "project_owned_triton",
        "hip_gpu0",
        TargetIdentity("torch_gcn_arch_name", "gfx1151"),
    )
    artifact = CapabilityEvidenceArtifact(canonical, assessment, "c" * 64)
    return bind_runtime_query(artifact, "/value", device)


def _hidden() -> CapabilityFactSlot[CacheCapacity]:
    return CapabilityFactSlot.not_exposed("runtime_query_not_exposed", _query())


def _line(value: str = "128") -> CapabilityFactSlot[str]:
    return CapabilityFactSlot.reported(value, _query())


def _level() -> CacheLevel:
    return CacheLevel(_hidden(), _line())


class WhenATopologyValueIsConstructed:
    @pytest.mark.parametrize(
        ("build", "message"),
        (
            pytest.param(
                lambda: CapabilityFactSlot(cast(Any, "reported"), "1", None, _query(), None),
                "fact state must be an exact CapabilityFactState",
                id="text-state",
            ),
            pytest.param(
                lambda: CapabilityFactSlot(
                    CapabilityFactState.REPORTED, None, None, _query(), None
                ),
                "reported fact slot fields are incomplete or mixed",
                id="reported-without-value",
            ),
            pytest.param(
                lambda: CapabilityFactSlot(
                    CapabilityFactState.REPORTED, "1", "reason", _query(), None
                ),
                "reported fact slot fields are incomplete or mixed",
                id="reported-with-reason",
            ),
            pytest.param(
                lambda: CapabilityFactSlot(
                    CapabilityFactState.NOT_EXPOSED, "1", "reason", _query(), None
                ),
                "not-exposed fact slot fields are incomplete or mixed",
                id="not-exposed-with-value",
            ),
            pytest.param(
                lambda: CapabilityFactSlot.not_exposed("two words", _query()),
                "not-exposed reason code must be a nonempty identity token",
                id="not-exposed-spaced-reason",
            ),
            pytest.param(
                lambda: CapabilityFactSlot.not_applicable(
                    "reason", CapabilityPredicateReference("predicate", True)
                ),
                "not-applicable fact slot needs exactly one false route predicate",
                id="not-applicable-true-predicate",
            ),
            pytest.param(
                lambda: CapabilityFactSlot.not_applicable(
                    "", CapabilityPredicateReference("predicate", False)
                ),
                "not-applicable reason code must be a nonempty identity token",
                id="not-applicable-empty-reason",
            ),
            pytest.param(
                lambda: CacheCapacity("0", "1", "device"),
                "cache bytes_per_instance must be canonical positive-u64 text",
                id="zero-bytes",
            ),
            pytest.param(
                lambda: CacheCapacity("1", "0", "device"),
                "cache instance_count must be canonical positive-u64 text",
                id="zero-instances",
            ),
            pytest.param(
                lambda: CacheCapacity("1", "1", "whole device"),
                "cache sharing scope must be a nonempty identity token",
                id="spaced-scope",
            ),
            pytest.param(
                lambda: CacheLevel(_FORGED, _line()),
                "cache capacity must be an exact fact slot",
                id="forged-capacity",
            ),
            pytest.param(
                lambda: CacheLevel(_hidden(), _FORGED),
                "cache line size must be an exact fact slot",
                id="forged-line-size",
            ),
            pytest.param(
                lambda: CacheLevel(_hidden(), _line("0")),
                "reported cache line size must be canonical positive-u64 text",
                id="zero-line-size",
            ),
            pytest.param(
                lambda: CacheHierarchy(_level(), _level(), _FORGED),
                "cache hierarchy levels must be exact",
                id="forged-last-level",
            ),
            pytest.param(
                lambda: CapabilityTopology(
                    _FORGED, _line(), CacheHierarchy(*[_level()] * 3), _line()
                ),
                "compute unit count must be an exact fact slot",
                id="forged-compute-units",
            ),
            pytest.param(
                lambda: CapabilityTopology(
                    _line(), _line("0"), CacheHierarchy(*[_level()] * 3), _line()
                ),
                "reported wave width must be canonical positive-u64 text",
                id="zero-wave-width",
            ),
            pytest.param(
                lambda: CapabilityTopology(_line(), _line(), _FORGED, _line()),
                "cache hierarchy must be exact",
                id="forged-hierarchy",
            ),
        ),
    )
    def should_refuse_a_mixed_or_malformed_topology_value(
        self, build: Callable[[], object], message: str
    ) -> None:
        # Given: one slot, cache or topology construction with a mixed or malformed member
        construction = build

        # When: the value is constructed
        with pytest.raises(CapabilitySnapshotError) as refused:
            construction()

        # Then: the broken rule is named exactly
        assert str(refused.value) == message

    def should_admit_a_fully_reported_cache_hierarchy(self) -> None:
        # Given: a reported cache capacity and reported line size for every level
        capacity = CapabilityFactSlot.reported(
            CacheCapacity("65536", "2", "compute_unit"), _query()
        )
        level = CacheLevel(capacity, _line())

        # When: the hierarchy and topology are composed
        topology = CapabilityTopology(
            _line("20"), _line("32"), CacheHierarchy(level, level, level), _line()
        )

        # Then: every reported value is preserved exactly
        assert (
            topology.compute_unit_count.value,
            topology.wave_width.value,
            topology.cache_hierarchy.llc.capacity.value,
            topology.cache_hierarchy.l1.line_size.state,
        ) == ("20", "32", CacheCapacity("65536", "2", "compute_unit"), CapabilityFactState.REPORTED)
