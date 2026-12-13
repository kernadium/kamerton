"""Immutable engine-owned capability snapshot independent of runner protocol DTOs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from kamerton_python_shared.capability.answer import CapabilityValue

from kamerton_triton.data_type import ElementDataType

from .capability_identity import (
    CAPABILITY_BACKEND_ID,
    CAPABILITY_ENGINE_ID,
    CAPABILITY_PROVIDER_ID,
    CAPABILITY_VECTOR_INSTRUCTION_MECHANISM,
    CapabilityDeviceIdentity,
    CapabilityEvidenceArtifact,
    CapabilityPredicateReference,
    CapabilitySnapshotError,
    RuntimeQueryBinding,
    require_identity,
)
from .capability_probe import CAPABILITY_DTYPE_DENOMINATOR
from .capability_topology import (
    CacheCapacity,
    CapabilityFactSlot,
    CapabilityFactState,
    CapabilityTopology,
    require_positive_u64,
)

CAPABILITY_PROVIDER_ROUTE_ID: Final = (
    f"{CAPABILITY_ENGINE_ID}.{CAPABILITY_BACKEND_ID}.{CAPABILITY_PROVIDER_ID}"
)
RUNTIME_QUERY_NOT_EXPOSED: Final = "runtime_query_not_exposed"
NATIVE_MATRIX_NOT_SUPPORTED: Final = "native_matrix_core_not_supported_on_this_device"


class InstructionMechanismKind(StrEnum):
    """The two closed PROTOCOL-001 instruction-mechanism classifications."""

    MATRIX = "matrix"
    VECTOR = "vector"


def dtype_predicate_id(dtype: ElementDataType, predicate_kind: str) -> str:
    """Return the route-qualified identity for one denominator dtype predicate."""

    if dtype not in CAPABILITY_DTYPE_DENOMINATOR:
        raise CapabilitySnapshotError("predicate dtype is outside the capability denominator")
    kind = require_identity(predicate_kind, "predicate kind")
    return f"{CAPABILITY_PROVIDER_ROUTE_ID}.{dtype.identifier}.{kind}"


def provider_predicate_id(predicate_kind: str) -> str:
    """Return the route-qualified identity for one provider-wide predicate."""

    return f"{CAPABILITY_PROVIDER_ROUTE_ID}.{require_identity(predicate_kind, 'predicate kind')}"


@dataclass(frozen=True, slots=True)
class DTypeCapability:
    """The three independently probed predicates for one denominator dtype."""

    dtype: ElementDataType
    type_present: CapabilityValue
    library_accelerated: CapabilityValue
    native_matrix_core_on_this_device: CapabilityValue
    type_present_query: RuntimeQueryBinding | None
    library_accelerated_query: RuntimeQueryBinding | None
    native_matrix_core_query: RuntimeQueryBinding | None
    type_present_missing_proof: str | None = None
    library_accelerated_missing_proof: str | None = None
    native_matrix_core_missing_proof: str | None = None

    def __post_init__(self) -> None:
        if self.dtype not in CAPABILITY_DTYPE_DENOMINATOR:
            raise CapabilitySnapshotError("dtype capability is outside the denominator")
        for role, value, query, missing in (
            (
                "type_present",
                self.type_present,
                self.type_present_query,
                self.type_present_missing_proof,
            ),
            (
                "library_accelerated",
                self.library_accelerated,
                self.library_accelerated_query,
                self.library_accelerated_missing_proof,
            ),
            (
                "native_matrix_core_on_this_device",
                self.native_matrix_core_on_this_device,
                self.native_matrix_core_query,
                self.native_matrix_core_missing_proof,
            ),
        ):
            if type(value) is bool:
                if type(query) is not RuntimeQueryBinding or missing is not None:
                    raise CapabilitySnapshotError(
                        f"{role} boolean needs exact evidence, no missing proof"
                    )
            elif value == "not_claimed" and type(value) is str:
                if query is not None or type(missing) is not str or not missing.strip():
                    raise CapabilitySnapshotError(
                        f"{role} not_claimed needs named missing proof, no query"
                    )
            else:
                raise CapabilitySnapshotError(f"{role} capability answer is invalid")


@dataclass(frozen=True, slots=True)
class ProviderCapabilityPredicates:
    """The independently evaluated provider-route predicates.

    ``target_identity_observed`` is PROTOCOL-001's registered target-identity predicate: the
    selected device's runtime target identity was observed from its executed runtime query.
    """

    vector_instruction_route_present: bool
    software_managed_shared_memory_route_present: bool
    vector_instruction_route_query: RuntimeQueryBinding
    software_managed_shared_memory_route_query: RuntimeQueryBinding
    target_identity_observed: bool
    target_identity_observed_query: RuntimeQueryBinding

    def __post_init__(self) -> None:
        for role, value in (
            ("vector route", self.vector_instruction_route_present),
            ("shared-memory route", self.software_managed_shared_memory_route_present),
            ("target identity", self.target_identity_observed),
        ):
            if type(value) is not bool:
                raise CapabilitySnapshotError(f"{role} predicate must be boolean")
        for role, query in (
            ("vector route", self.vector_instruction_route_query),
            ("shared-memory route", self.software_managed_shared_memory_route_query),
            ("target identity", self.target_identity_observed_query),
        ):
            if type(query) is not RuntimeQueryBinding:
                raise CapabilitySnapshotError(f"{role} query must be exact")


@dataclass(frozen=True, slots=True)
class NativeMatrixTileShape:
    """One canonical positive-u64 matrix tile tuple."""

    rows: str
    columns: str
    inner: str

    def __post_init__(self) -> None:
        require_positive_u64(self.rows, "native matrix tile m")
        require_positive_u64(self.columns, "native matrix tile n")
        require_positive_u64(self.inner, "native matrix tile k")


@dataclass(frozen=True, slots=True)
class InstructionRoute:
    """One physically claimed dtype plus instruction-mechanism route."""

    dtype: ElementDataType
    instruction_mechanism: str
    mechanism_kind: InstructionMechanismKind
    claimed: bool
    native_matrix_tile_shapes: CapabilityFactSlot[tuple[NativeMatrixTileShape, ...]]
    runtime_query: RuntimeQueryBinding

    def __post_init__(self) -> None:
        if self.dtype not in CAPABILITY_DTYPE_DENOMINATOR:
            raise CapabilitySnapshotError("instruction route dtype is outside the denominator")
        require_identity(self.instruction_mechanism, "instruction mechanism")
        if type(self.mechanism_kind) is not InstructionMechanismKind:
            raise CapabilitySnapshotError("instruction mechanism kind must be exact")
        if type(self.claimed) is not bool:
            raise CapabilitySnapshotError("instruction route claim must be boolean")
        if type(self.native_matrix_tile_shapes) is not CapabilityFactSlot:
            raise CapabilitySnapshotError("instruction tile shapes must be one fact slot")
        if type(self.runtime_query) is not RuntimeQueryBinding:
            raise CapabilitySnapshotError("instruction route query must be exact")
        if self.claimed and self.mechanism_kind is InstructionMechanismKind.MATRIX:
            if (
                self.native_matrix_tile_shapes.state is not CapabilityFactState.REPORTED
                or not self.native_matrix_tile_shapes.value
            ):
                raise CapabilitySnapshotError("claimed matrix route needs reported tile shapes")
        elif self.native_matrix_tile_shapes.state is CapabilityFactState.REPORTED:
            raise CapabilitySnapshotError("non-matrix instruction route cannot report tile shapes")


@dataclass(frozen=True, slots=True)
class EngineCapabilitySnapshot:
    """One complete authenticated engine snapshot awaiting runner-owned publication."""

    device_identity: CapabilityDeviceIdentity
    dtype_capabilities: tuple[DTypeCapability, ...]
    provider_predicates: ProviderCapabilityPredicates
    topology: CapabilityTopology
    instruction_routes: tuple[InstructionRoute, ...]
    evidence_artifact: CapabilityEvidenceArtifact

    def __post_init__(self) -> None:
        if type(self.device_identity) is not CapabilityDeviceIdentity:
            raise CapabilitySnapshotError("snapshot device identity must be exact")
        if tuple(row.dtype for row in self.dtype_capabilities) != CAPABILITY_DTYPE_DENOMINATOR:
            raise CapabilitySnapshotError("dtype capabilities must preserve the denominator")
        if type(self.provider_predicates) is not ProviderCapabilityPredicates:
            raise CapabilitySnapshotError("provider predicates must be exact")
        if type(self.topology) is not CapabilityTopology:
            raise CapabilitySnapshotError("topology must be exact")
        if type(self.evidence_artifact) is not CapabilityEvidenceArtifact:
            raise CapabilitySnapshotError("capability evidence artifact must be exact")
        self._authenticate_device()
        self._authenticate_dtype_capabilities()
        self._authenticate_provider_predicates()
        self._authenticate_topology()
        self._authenticate_instruction_routes()

    def _authenticate_device(self) -> None:
        expected = {
            "backend_id": self.device_identity.backend_id,
            "device_id": self.device_identity.device_id,
            "engine_id": self.device_identity.engine_id,
            "provider_id": self.device_identity.provider_id,
            "target_identity": {
                "scheme": self.device_identity.target_identity.scheme,
                "value": self.device_identity.target_identity.value,
            },
        }
        observed = self.evidence_artifact.resolve_json_pointer("/device_key")
        if type(observed) is not dict or observed != expected:
            raise CapabilitySnapshotError("artifact device key differs from the snapshot")

    def _authenticate_dtype_capabilities(self) -> None:
        for index, row in enumerate(self.dtype_capabilities):
            for kind, query, missing in (
                ("type_present", row.type_present_query, row.type_present_missing_proof),
                (
                    "library_accelerated",
                    row.library_accelerated_query,
                    row.library_accelerated_missing_proof,
                ),
                (
                    "native_matrix_core_on_this_device",
                    row.native_matrix_core_query,
                    row.native_matrix_core_missing_proof,
                ),
            ):
                value = getattr(row, kind)
                if value == "not_claimed":
                    retained = self.evidence_artifact.resolve_json_pointer(
                        f"/dtype_predicates/{index}"
                    )
                    proofs = retained.get("missing_proof") if isinstance(retained, dict) else None
                    if (
                        not isinstance(retained, dict)
                        or retained.get(kind) != value
                        or not isinstance(proofs, dict)
                        or proofs.get(kind) != missing
                    ):
                        raise CapabilitySnapshotError(
                            "not_claimed answer differs from retained missing proof"
                        )
                else:
                    self._authenticate_query(query, value)

    def _authenticate_provider_predicates(self) -> None:
        predicates = self.provider_predicates
        self._authenticate_query(
            predicates.vector_instruction_route_query,
            predicates.vector_instruction_route_present,
        )
        self._authenticate_query(
            predicates.software_managed_shared_memory_route_query,
            predicates.software_managed_shared_memory_route_present,
        )
        self._authenticate_query(
            predicates.target_identity_observed_query,
            predicates.target_identity_observed,
        )

    def _authenticate_topology(self) -> None:
        self._authenticate_fact_slot(self.topology.compute_unit_count)
        self._authenticate_fact_slot(self.topology.wave_width)
        self._authenticate_fact_slot(self.topology.cache_hierarchy.l1.capacity)
        self._authenticate_fact_slot(self.topology.cache_hierarchy.l1.line_size)
        self._authenticate_fact_slot(self.topology.cache_hierarchy.l2.capacity)
        self._authenticate_fact_slot(self.topology.cache_hierarchy.l2.line_size)
        self._authenticate_fact_slot(self.topology.cache_hierarchy.llc.capacity)
        self._authenticate_fact_slot(self.topology.cache_hierarchy.llc.line_size)
        self._authenticate_fact_slot(self.topology.shared_memory_size)

    def _authenticate_fact_slot[ValueT](self, slot: CapabilityFactSlot[ValueT]) -> None:
        if slot.state is CapabilityFactState.REPORTED:
            self._authenticate_query(slot.runtime_query, _json_fact_value(slot.value))
        elif slot.state is CapabilityFactState.NOT_EXPOSED:
            self._authenticate_query(
                slot.runtime_query,
                CapabilityFactState.NOT_EXPOSED.value,
            )

    def _authenticate_instruction_routes(self) -> None:
        expected_order = sorted(
            self.instruction_routes,
            key=lambda route: (
                CAPABILITY_DTYPE_DENOMINATOR.index(route.dtype),
                route.instruction_mechanism,
            ),
        )
        if list(self.instruction_routes) != expected_order:
            raise CapabilitySnapshotError("instruction routes are not in canonical order")
        keys: set[tuple[ElementDataType, str]] = set()
        for route in self.instruction_routes:
            key = (route.dtype, route.instruction_mechanism)
            if key in keys:
                raise CapabilitySnapshotError("instruction route key is duplicated")
            keys.add(key)
            if (
                route.instruction_mechanism != CAPABILITY_VECTOR_INSTRUCTION_MECHANISM
                or route.mechanism_kind is not InstructionMechanismKind.VECTOR
                or not route.claimed
            ):
                raise CapabilitySnapshotError(
                    "review candidate admits only claimed vector_alu rows"
                )
            expected_predicate = CapabilityPredicateReference(
                dtype_predicate_id(route.dtype, "native_matrix_core_on_this_device"),
                False,
            )
            if (
                next(
                    row for row in self.dtype_capabilities if row.dtype == route.dtype
                ).native_matrix_core_on_this_device
                is not False
            ):
                raise CapabilitySnapshotError(
                    "vector tile negative requires a proven false matrix answer"
                )
            tile_shapes = route.native_matrix_tile_shapes
            if (
                tile_shapes.state is not CapabilityFactState.NOT_APPLICABLE
                or tile_shapes.reason_code != NATIVE_MATRIX_NOT_SUPPORTED
                or tile_shapes.route_predicate != expected_predicate
            ):
                raise CapabilitySnapshotError(
                    "vector tile shapes need the exact false matrix route"
                )
            self._authenticate_query(route.runtime_query, True)

    def _authenticate_query(
        self,
        query: RuntimeQueryBinding | None,
        expected_value: object,
    ) -> None:
        if type(query) is not RuntimeQueryBinding:
            raise CapabilitySnapshotError("snapshot fact lacks runtime-query evidence")
        if query.executed_device_identity != self.device_identity:
            raise CapabilitySnapshotError("snapshot query binds a different executed device")
        query.authenticate_value(self.evidence_artifact, expected_value)


def _json_fact_value(value: object) -> object:
    if type(value) is CacheCapacity:
        capacity = value
        return {
            "bytes_per_instance": capacity.bytes_per_instance,
            "instance_count": capacity.instance_count,
            "sharing_scope_id": capacity.sharing_scope_id,
        }
    return value


__all__ = [
    "CAPABILITY_PROVIDER_ROUTE_ID",
    "NATIVE_MATRIX_NOT_SUPPORTED",
    "RUNTIME_QUERY_NOT_EXPOSED",
    "DTypeCapability",
    "EngineCapabilitySnapshot",
    "InstructionMechanismKind",
    "InstructionRoute",
    "NativeMatrixTileShape",
    "ProviderCapabilityPredicates",
    "dtype_predicate_id",
    "provider_predicate_id",
]
