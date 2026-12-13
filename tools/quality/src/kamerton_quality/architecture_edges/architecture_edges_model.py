"""ARCH-001's shared direct-edge evaluator for classified scanner dependencies.

The protected matrix owns allowed roles; unknown categories fail closed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import cast

from ..architecture_policy.canonical_arithmetic import (
    CanonicalArithmeticBoundary,
    canonical_arithmetic_boundary,
)

RULE_FORBIDDEN = "ARCH_EDGE_FORBIDDEN"
RULE_ENGINE_OPTIM = "ARCH_EDGE_ENGINE_OPTIM"
RULE_STANDARD_LIBRARY = "ARCH_EDGE_STANDARD_LIBRARY"
RULE_ADAPTER_BOUNDARY = "ARCH_EDGE_ADAPTER_BOUNDARY"
RULE_ENGINE_IMPORT = "ARCH_EDGE_ENGINE_IMPORT"
RULE_EXCEPTION_SCOPE = "ARCH_EDGE_EXCEPTION_SCOPE"
RULE_PACKAGE_REFERENCE = "ARCH_EDGE_PACKAGE_REFERENCE"
RULE_UNCLASSIFIED = "ARCH_EDGE_UNCLASSIFIED"
RULE_UNIT_MISSING = "ARCH_EDGE_UNIT_MISSING"
RULE_IDS = frozenset(
    {
        RULE_ADAPTER_BOUNDARY,
        RULE_ENGINE_IMPORT,
        RULE_ENGINE_OPTIM,
        RULE_EXCEPTION_SCOPE,
        RULE_FORBIDDEN,
        RULE_PACKAGE_REFERENCE,
        RULE_STANDARD_LIBRARY,
        RULE_UNCLASSIFIED,
        RULE_UNIT_MISSING,
    }
)

ROLE_BACKEND_ADAPTER = "backend_adapter"
ROLE_COMPOSITION_ROOT = "composition_root"
SHARED_ROLE_PREFIX = "shared:"

KIND_ROLE = "role"
KIND_SHARED = "shared"
KIND_STANDARD_LIBRARY = "standard_library"
KIND_EXTERNAL = "external"
KIND_ENGINE = "engine"
KIND_UNCLASSIFIED = "unclassified"

# ARCH-001 names some allowed targets as interface or value-type categories of an owner. They are
# admitted at the owner's facade; the category restriction itself is not lexically decidable and is
# reported for review. Registry interfaces map to no role: engine and optim never import each other.
_CATEGORY_ROLES: Mapping[str, str | None] = {
    "backend_adapter_interfaces": ROLE_BACKEND_ADAPTER,
    "configuration_shape_and_value_types": "configuration",
    "engine_interfaces": "engine",
    "gradient_registry_interfaces": None,
    "kernels_interfaces": "kernels",
    "parameter_registry_interfaces": None,
    "platform_neutral_artifact_writer_interface": None,
    "read_only_engine_snapshot_interfaces": "engine",
    "read_only_optimizer_snapshot_interfaces": "optimizer",
    "standard_library": None,
    "vendor_runtime_apis": None,
}
# Owner names ARCH-001 may list as a whole, unqualified dependency (for example the runner composing
# the adapter that implements a port it wires).
_OWNER_TOKENS: Mapping[str, str] = {"backend_adapter": ROLE_BACKEND_ADAPTER}
_SIBLINGS = frozenset({"engine", "optimizer"})
_AUDITED_OWNERS = frozenset({ROLE_BACKEND_ADAPTER})
_EXCEPTION_KEYS = frozenset(
    {
        "consumer_engine_ids",
        "consumer_family_ids",
        "dependency",
        "projection_id",
        "registry_pointer",
    }
)
_PROJECTION_WIDE_POINTERS = frozenset({"/normative_value/canonical_reference_binary32_boundary"})
_PROJECTION_WIDE_POINTER_PREFIXES = ("/normative_value/allowed_external_codecs/",)
_FAMILY_SCOPED_POINTER_PREFIXES = ("/normative_value/optimizer_device_ports/consumers/",)
_ENGINE_SCOPED_POINTERS = frozenset({"/normative_value/dotnet_family_projection/runner_support"})


class ArchitectureEdgeError(ValueError):
    """Raised when a governing record cannot be read into an exact edge model."""


@dataclass(frozen=True, slots=True)
class EdgeFinding:
    rule_id: str
    path: str
    line: int
    message: str
    source_role: str = field(default="", compare=False)
    target: DependencyTarget | None = field(default=None, compare=False)

    def render(self) -> str:
        return f"{self.rule_id} {self.path}:{self.line}: {self.message}"


@dataclass(frozen=True, slots=True)
class DependencyTarget:
    kind: str
    name: str
    role: str = ""


@dataclass(frozen=True, slots=True)
class SourceEdge:
    path: str
    line: int
    source_role: str
    target: DependencyTarget


@dataclass(frozen=True, slots=True)
class SharedPackage:
    """A language-family shared package that is not one of the unit's recorded facades."""

    package_id: str
    runner_only_engine_ids: frozenset[str] | None = None
    designated_modules: frozenset[str] | None = None


@dataclass(frozen=True, slots=True)
class NamedException:
    dependency: str
    projection_id: str
    engine_ids: frozenset[str]
    family_ids: frozenset[str]
    registry_pointer: str
    projection_wide: bool = False


@dataclass(frozen=True, slots=True)
class MatrixRow:
    owner: str
    allowed_roles: frozenset[str]
    qualified_roles: frozenset[str]
    must_not: frozenset[str]
    standard_library_only: bool
    exceptions: tuple[NamedException, ...]


@dataclass(frozen=True, slots=True)
class ExternalCodec:
    import_names: frozenset[str]
    dependency: str
    owners: frozenset[str]
    projections: frozenset[str]
    owner_pairs: frozenset[tuple[str, str]]

    def admits_owner(self, projection: str, owner: str) -> bool:
        return (projection, owner) in self.owner_pairs


@dataclass(frozen=True, slots=True)
class DependencyMatrix:
    facades: tuple[str, ...]
    rows: Mapping[str, MatrixRow]
    codecs: tuple[ExternalCodec, ...]
    binary32: CanonicalArithmeticBoundary | None = None


@dataclass(frozen=True, slots=True)
class UnitContext:
    unit_id: str
    projection_id: str
    engine_id: str | None
    family_ids: frozenset[str]
    shared_packages: Mapping[str, SharedPackage]


def _strings(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ArchitectureEdgeError(f"ARCH-001 {label} must be a string array")
    return tuple(cast(list[str], value))


def _nonempty_ids(value: object, label: str) -> frozenset[str]:
    items = _strings(value, label)
    if not items or any(not item for item in items):
        raise ArchitectureEdgeError(f"ARCH-001 {label} must be a nonempty string array")
    return frozenset(items)


def _exception_scope(
    row: Mapping[str, object], pointer: str
) -> tuple[frozenset[str], frozenset[str], bool]:
    has_engines = "consumer_engine_ids" in row
    has_families = "consumer_family_ids" in row
    if pointer in _PROJECTION_WIDE_POINTERS or pointer.startswith(
        _PROJECTION_WIDE_POINTER_PREFIXES
    ):
        if has_engines or has_families:
            raise ArchitectureEdgeError(
                f"ARCH-001 projection-wide exception forbids consumer selectors: {pointer}"
            )
        return frozenset(), frozenset(), True
    if pointer.startswith(_FAMILY_SCOPED_POINTER_PREFIXES):
        if has_engines or not has_families:
            raise ArchitectureEdgeError(
                f"ARCH-001 family-scoped exception requires consumer_family_ids: {pointer}"
            )
        return frozenset(), _nonempty_ids(row["consumer_family_ids"], "consumer family ids"), False
    if pointer in _ENGINE_SCOPED_POINTERS:
        if has_families or not has_engines:
            raise ArchitectureEdgeError(
                f"ARCH-001 engine-scoped exception requires consumer_engine_ids: {pointer}"
            )
        return _nonempty_ids(row["consumer_engine_ids"], "consumer ids"), frozenset(), False
    raise ArchitectureEdgeError(f"ARCH-001 named exception has unknown scope pointer: {pointer}")


def _named_exception(raw: object) -> NamedException:
    if not isinstance(raw, dict):
        raise ArchitectureEdgeError("ARCH-001 named exception must be an object")
    row = cast(Mapping[str, object], raw)
    unknown = set(row) - _EXCEPTION_KEYS
    if unknown:
        raise ArchitectureEdgeError(
            f"ARCH-001 named exception has unknown fields: {sorted(unknown)}"
        )
    dependency = row.get("dependency")
    projection_id = row.get("projection_id")
    pointer = row.get("registry_pointer")
    if not all(isinstance(value, str) and value for value in (dependency, projection_id, pointer)):
        raise ArchitectureEdgeError("ARCH-001 named exception fields are incomplete")
    engine_ids, family_ids, projection_wide = _exception_scope(row, cast(str, pointer))
    return NamedException(
        dependency=cast(str, dependency),
        projection_id=cast(str, projection_id),
        engine_ids=engine_ids,
        family_ids=family_ids,
        registry_pointer=cast(str, pointer),
        projection_wide=projection_wide,
    )


def _row(raw: object, facades: frozenset[str]) -> MatrixRow:
    if not isinstance(raw, dict) or not isinstance(raw.get("owner"), str):
        raise ArchitectureEdgeError("ARCH-001 allowed_dependency_edges row is malformed")
    row = cast(Mapping[str, object], raw)
    owner = cast(str, row["owner"])
    may_depend_on = _strings(row.get("may_depend_on"), f"{owner} may_depend_on")
    allowed: set[str] = set()
    qualified: set[str] = set()
    for dependency in may_depend_on:
        if dependency in facades:
            allowed.add(dependency)
        elif dependency in _OWNER_TOKENS:
            allowed.add(_OWNER_TOKENS[dependency])
        elif dependency in _CATEGORY_ROLES:
            role = _CATEGORY_ROLES[dependency]
            if role is not None:
                qualified.add(role)
        elif owner not in facades and owner not in _AUDITED_OWNERS:
            continue
        else:
            raise ArchitectureEdgeError(f"ARCH-001 {owner} names unknown dependency {dependency}")
    exceptions = tuple(
        _named_exception(item)
        for item in cast(list[object], row.get("named_projection_scoped_exceptions", []))
    )
    return MatrixRow(
        owner=owner,
        allowed_roles=frozenset(allowed | qualified),
        qualified_roles=frozenset(qualified - allowed),
        must_not=frozenset(_strings(row.get("must_not_depend_on", []), f"{owner} must_not")),
        standard_library_only=may_depend_on == ("standard_library",),
        exceptions=exceptions,
    )


def _codec_owner_pairs(row: Mapping[str, object], dependency: str) -> frozenset[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for edge_field in ("dependency_edge", "mojo_dependency_edge"):
        edge = row.get(edge_field)
        if edge is None:
            continue
        if not isinstance(edge, dict):
            raise ArchitectureEdgeError("ARCH-001 codec dependency edge is malformed")
        projection, owner = edge.get("projection_id"), edge.get("from_owner")
        if not isinstance(projection, str) or not isinstance(owner, str):
            raise ArchitectureEdgeError("ARCH-001 codec edge requires exact projection and owner")
        if edge.get("to") != dependency:
            raise ArchitectureEdgeError("ARCH-001 codec edge differs from its package identity")
        pairs.add((projection, owner))
    owners = _strings(row.get("permitted_owners"), "codec owners")
    projections = _strings(row.get("permitted_projections"), "codec projections")
    if {projection for projection, _owner in pairs} != set(projections) or any(
        owner not in owners for _projection, owner in pairs
    ):
        raise ArchitectureEdgeError("ARCH-001 codec edge pairs differ from declared scope")
    return frozenset(pairs)


def _codec(raw: object) -> ExternalCodec:
    if not isinstance(raw, dict):
        raise ArchitectureEdgeError("ARCH-001 allowed_external_codecs row is malformed")
    row = cast(Mapping[str, object], raw)
    identity = row.get("package_identity")
    if not isinstance(identity, dict) or not isinstance(identity.get("name"), str):
        raise ArchitectureEdgeError("ARCH-001 external codec identity is malformed")
    name = cast(str, identity["name"])
    version = identity.get("version")
    dependency = f"external_codec:{name}:{version}"
    return ExternalCodec(
        import_names=frozenset({name, name.replace("-", "_")}),
        dependency=dependency,
        owners=frozenset(_strings(row.get("permitted_owners"), "codec owners")),
        projections=frozenset(_strings(row.get("permitted_projections"), "codec projections")),
        owner_pairs=_codec_owner_pairs(row, dependency),
    )


def load_dependency_matrix(decision: Mapping[str, object]) -> DependencyMatrix:
    """Read the exhaustive allowed-edge matrix and named codecs from ARCH-001."""

    normative = decision.get("normative_value")
    if decision.get("decision_id") != "ARCH-001" or not isinstance(normative, dict):
        raise ArchitectureEdgeError("ARCH-001 decision document is malformed")
    value = cast(Mapping[str, object], normative)
    facades = _strings(value.get("facade_order"), "facade_order")
    raw_rows = value.get("allowed_dependency_edges")
    if not isinstance(raw_rows, list):
        raise ArchitectureEdgeError("ARCH-001 allowed_dependency_edges must be an array")
    rows = {row.owner: row for row in (_row(item, frozenset(facades)) for item in raw_rows)}
    missing = (set(facades) | _AUDITED_OWNERS) - set(rows)
    if missing or len(rows) != len(raw_rows):
        raise ArchitectureEdgeError(f"ARCH-001 matrix rows are incomplete: {sorted(missing)}")
    codecs = tuple(_codec(item) for item in cast(list[object], value["allowed_external_codecs"]))
    binary32 = canonical_arithmetic_boundary(value, error_type=ArchitectureEdgeError)
    return DependencyMatrix(tuple(facades), rows, codecs, binary32)


def _exception_applies(exception: NamedException, unit: UnitContext) -> bool:
    if exception.projection_id != unit.projection_id:
        return False
    if exception.engine_ids:
        return unit.engine_id in exception.engine_ids
    if exception.family_ids:
        return bool(exception.family_ids & unit.family_ids)
    return exception.projection_wide


def _external_finding(
    matrix: DependencyMatrix, unit: UnitContext, edge: SourceEdge
) -> tuple[str, str] | None:
    name = edge.target.name
    codec = next((codec for codec in matrix.codecs if name in codec.import_names), None)
    if codec is not None:
        if codec.admits_owner(unit.projection_id, edge.source_role):
            return None
        return (
            RULE_EXCEPTION_SCOPE,
            f"{codec.dependency} is permitted only for {sorted(codec.owner_pairs)}",
        )
    if matrix.binary32 is not None:
        if matrix.binary32.permits_external(unit, edge):
            return None
        if matrix.binary32.rejects_external(unit, edge):
            return RULE_STANDARD_LIBRARY, "canonical RNG/binary32 permits only pinned mpmath"
    row = matrix.rows.get(edge.source_role)
    if row is not None and row.standard_library_only:
        return RULE_STANDARD_LIBRARY, f"{edge.source_role} may depend only on the standard library"
    return None


def _shared_finding(unit: UnitContext, edge: SourceEdge) -> tuple[str, str] | None:
    package = unit.shared_packages.get(edge.target.role)
    if package is None:
        return RULE_UNCLASSIFIED, "shared package is not recorded for this unit"
    if package.runner_only_engine_ids is not None and (
        edge.source_role != "runner" or unit.engine_id not in package.runner_only_engine_ids
    ):
        return RULE_EXCEPTION_SCOPE, f"{package.package_id} is a runner-only named exception"
    designated = package.designated_modules
    if designated is not None and edge.target.name not in designated:
        return RULE_EXCEPTION_SCOPE, f"{edge.target.name} is outside the shared designation"
    return None


def _role_allowed(matrix: DependencyMatrix, unit: UnitContext, source: str, target: str) -> bool:
    row = matrix.rows[source]
    if target in row.allowed_roles:
        return True
    return any(
        _exception_applies(exception, unit) and _exception_role(exception) == target
        for exception in row.exceptions
    )


def _exception_role(exception: NamedException) -> str | None:
    if exception.dependency.startswith("consumer_owned_optimizer_device_port"):
        return "optimizer"
    return None


def _structural_rule(matrix: DependencyMatrix, source: str, target: str) -> tuple[str, str] | None:
    """Rules that hold whatever the owner row lists: root imports, firewall, siblings, must-nots."""

    if target == ROLE_COMPOSITION_ROOT:
        return RULE_UNCLASSIFIED, "a package-root dependency hides its owning facade"
    if source.startswith(SHARED_ROLE_PREFIX):
        return RULE_ENGINE_IMPORT, f"shared package depends on engine-owned {target}"
    if {source, target} == _SIBLINGS:
        return RULE_ENGINE_OPTIM, f"{source} imports its sibling {target}"
    if target in matrix.rows[source].must_not:
        return RULE_ADAPTER_BOUNDARY, f"{source} must never depend on {target}"
    return None


def _role_finding(
    matrix: DependencyMatrix, unit: UnitContext, edge: SourceEdge
) -> tuple[str, str] | None:
    source, target = edge.source_role, edge.target.role
    if source in {target, ROLE_COMPOSITION_ROOT}:
        return None
    if matrix.binary32 is not None and matrix.binary32.permits_project(unit, edge):
        return None
    # The backend-free judge's packages are not engine facade ports.
    if (
        unit.unit_id == "canonical_reference"
        and unit.engine_id is None
        and (source, target) == ("diagnostics", "tensorpack")
    ):
        return None
    structural = _structural_rule(matrix, source, target)
    if structural is not None or _role_allowed(matrix, unit, source, target):
        return structural
    return RULE_FORBIDDEN, f"{source} -> {target} is not in ARCH-001 allowed_dependency_edges"


def evaluate_edge(
    matrix: DependencyMatrix, unit: UnitContext, edge: SourceEdge
) -> EdgeFinding | None:
    """Return the single rule an edge violates, or None when ARCH-001 admits it."""

    kind = edge.target.kind
    decision: tuple[str, str] | None
    if kind == KIND_UNCLASSIFIED:
        decision = RULE_UNCLASSIFIED, "dependency target cannot be classified from the records"
    elif kind == KIND_ENGINE:
        decision = RULE_ENGINE_IMPORT, "one engine never imports another engine's package"
    elif kind == KIND_STANDARD_LIBRARY:
        decision = None
    elif kind == KIND_EXTERNAL:
        decision = _external_finding(matrix, unit, edge)
    elif kind == KIND_SHARED:
        decision = _shared_finding(unit, edge)
    else:
        decision = _role_finding(matrix, unit, edge)
    if decision is None:
        return None
    rule_id, reason = decision
    return EdgeFinding(
        rule_id,
        edge.path,
        edge.line,
        f"{edge.source_role} -> {edge.target.name}: {reason}",
        edge.source_role,
        edge.target,
    )


__all__ = [
    "KIND_ENGINE",
    "KIND_EXTERNAL",
    "KIND_ROLE",
    "KIND_SHARED",
    "KIND_STANDARD_LIBRARY",
    "KIND_UNCLASSIFIED",
    "ROLE_BACKEND_ADAPTER",
    "ROLE_COMPOSITION_ROOT",
    "RULE_ADAPTER_BOUNDARY",
    "RULE_ENGINE_IMPORT",
    "RULE_ENGINE_OPTIM",
    "RULE_EXCEPTION_SCOPE",
    "RULE_FORBIDDEN",
    "RULE_IDS",
    "RULE_PACKAGE_REFERENCE",
    "RULE_STANDARD_LIBRARY",
    "RULE_UNCLASSIFIED",
    "RULE_UNIT_MISSING",
    "SHARED_ROLE_PREFIX",
    "ArchitectureEdgeError",
    "DependencyMatrix",
    "DependencyTarget",
    "EdgeFinding",
    "ExternalCodec",
    "MatrixRow",
    "NamedException",
    "SharedPackage",
    "SourceEdge",
    "UnitContext",
    "evaluate_edge",
    "load_dependency_matrix",
]
