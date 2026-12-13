"""Closed engine-owned topology fact slots for capability snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from .capability_identity import (
    CapabilityPredicateReference,
    CapabilitySnapshotError,
    RuntimeQueryBinding,
    require_identity,
)

_MAXIMUM_UNSIGNED_64: Final = (1 << 64) - 1


def require_positive_u64(value: object, role: str) -> str:
    """Admit one canonical protocol positive-u64 JSON string."""

    if (
        type(value) is not str
        or not value.isascii()
        or not value.isdecimal()
        or value.startswith("0")
    ):
        raise CapabilitySnapshotError(f"{role} must be canonical positive-u64 text")
    if int(value) > _MAXIMUM_UNSIGNED_64:
        raise CapabilitySnapshotError(f"{role} exceeds unsigned-64 range")
    return value


class CapabilityFactState(StrEnum):
    """The three PROTOCOL-001 topology fact variants."""

    REPORTED = "reported"
    NOT_EXPOSED = "not_exposed"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True, slots=True)
class CapabilityFactSlot[ValueT]:
    """One reported, not-exposed, or not-applicable immutable fact."""

    state: CapabilityFactState
    value: ValueT | None
    reason_code: str | None
    runtime_query: RuntimeQueryBinding | None
    route_predicate: CapabilityPredicateReference | None

    def __post_init__(self) -> None:
        if type(self.state) is not CapabilityFactState:
            raise CapabilitySnapshotError("fact state must be an exact CapabilityFactState")
        if self.state is CapabilityFactState.REPORTED:
            self._require_reported()
        elif self.state is CapabilityFactState.NOT_EXPOSED:
            self._require_not_exposed()
        else:
            self._require_not_applicable()

    @classmethod
    def reported(
        cls,
        value: ValueT,
        runtime_query: RuntimeQueryBinding,
    ) -> CapabilityFactSlot[ValueT]:
        """Create one reported value with executed runtime-query evidence."""

        return cls(CapabilityFactState.REPORTED, value, None, runtime_query, None)

    @classmethod
    def not_exposed(
        cls,
        reason_code: str,
        runtime_query: RuntimeQueryBinding,
    ) -> CapabilityFactSlot[ValueT]:
        """Create one attempted runtime query whose value was not exposed."""

        return cls(CapabilityFactState.NOT_EXPOSED, None, reason_code, runtime_query, None)

    @classmethod
    def not_applicable(
        cls,
        reason_code: str,
        route_predicate: CapabilityPredicateReference,
    ) -> CapabilityFactSlot[ValueT]:
        """Create one fact excluded by an exact evaluated false route predicate."""

        return cls(CapabilityFactState.NOT_APPLICABLE, None, reason_code, None, route_predicate)

    def _require_reported(self) -> None:
        if (
            self.value is None
            or self.reason_code is not None
            or type(self.runtime_query) is not RuntimeQueryBinding
            or self.route_predicate is not None
        ):
            raise CapabilitySnapshotError("reported fact slot fields are incomplete or mixed")

    def _require_not_exposed(self) -> None:
        if (
            self.value is not None
            or self.reason_code is None
            or type(self.runtime_query) is not RuntimeQueryBinding
            or self.route_predicate is not None
        ):
            raise CapabilitySnapshotError("not-exposed fact slot fields are incomplete or mixed")
        require_identity(self.reason_code, "not-exposed reason code")

    def _require_not_applicable(self) -> None:
        predicate = self.route_predicate
        if (
            self.value is not None
            or self.reason_code is None
            or self.runtime_query is not None
            or type(predicate) is not CapabilityPredicateReference
            or predicate.predicate_value
        ):
            raise CapabilitySnapshotError(
                "not-applicable fact slot needs exactly one false route predicate"
            )
        require_identity(self.reason_code, "not-applicable reason code")


@dataclass(frozen=True, slots=True)
class CacheCapacity:
    """One runtime-exposed cache extent and its sharing scope."""

    bytes_per_instance: str
    instance_count: str
    sharing_scope_id: str

    def __post_init__(self) -> None:
        require_positive_u64(self.bytes_per_instance, "cache bytes_per_instance")
        require_positive_u64(self.instance_count, "cache instance_count")
        require_identity(self.sharing_scope_id, "cache sharing scope")


@dataclass(frozen=True, slots=True)
class CacheLevel:
    """Independent capacity and line-size facts for one cache level."""

    capacity: CapabilityFactSlot[CacheCapacity]
    line_size: CapabilityFactSlot[str]

    def __post_init__(self) -> None:
        if type(self.capacity) is not CapabilityFactSlot:
            raise CapabilitySnapshotError("cache capacity must be an exact fact slot")
        if type(self.line_size) is not CapabilityFactSlot:
            raise CapabilitySnapshotError("cache line size must be an exact fact slot")
        if (
            self.line_size.state is CapabilityFactState.REPORTED
            and self.line_size.value is not None
        ):
            require_positive_u64(self.line_size.value, "reported cache line size")


@dataclass(frozen=True, slots=True)
class CacheHierarchy:
    """The exact L1, L2, and last-level cache denominator."""

    l1: CacheLevel
    l2: CacheLevel
    llc: CacheLevel

    def __post_init__(self) -> None:
        if any(type(level) is not CacheLevel for level in (self.l1, self.l2, self.llc)):
            raise CapabilitySnapshotError("cache hierarchy levels must be exact")


@dataclass(frozen=True, slots=True)
class CapabilityTopology:
    """The exact nine PROTOCOL-001 topology fact slots."""

    compute_unit_count: CapabilityFactSlot[str]
    wave_width: CapabilityFactSlot[str]
    cache_hierarchy: CacheHierarchy
    shared_memory_size: CapabilityFactSlot[str]

    def __post_init__(self) -> None:
        for role, slot in (
            ("compute unit count", self.compute_unit_count),
            ("wave width", self.wave_width),
            ("shared memory size", self.shared_memory_size),
        ):
            if type(slot) is not CapabilityFactSlot:
                raise CapabilitySnapshotError(f"{role} must be an exact fact slot")
            if slot.state is CapabilityFactState.REPORTED and slot.value is not None:
                require_positive_u64(slot.value, f"reported {role}")
        if type(self.cache_hierarchy) is not CacheHierarchy:
            raise CapabilitySnapshotError("cache hierarchy must be exact")


__all__ = [
    "CacheCapacity",
    "CacheHierarchy",
    "CacheLevel",
    "CapabilityFactSlot",
    "CapabilityFactState",
    "CapabilityTopology",
    "require_positive_u64",
]
