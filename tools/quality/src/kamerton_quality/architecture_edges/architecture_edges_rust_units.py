"""Audit units of the designated Rust package-layout record (schemas v1 and prospective v2).

The registered engine crate is one unit; every ``owner: shared`` crate is its own unit whose files
all carry that shared role. ``kamerton.rust-package-layout/v1`` names crates and owners but no
facade paths, so the engine crate's top-level modules map through ``RUST_ENGINE_MODULE_ROLES``, an
explicit, unrecorded tooling constant. Cargo path dependencies are checked against the recorded
crates: an unrecorded crate and an engine-to-engine or shared-to-engine edge fail.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import cast

from ..coverage_rust.coverage_rust_roots import shared_test_support
from .architecture_edges_model import (
    ROLE_COMPOSITION_ROOT,
    RULE_ENGINE_IMPORT,
    RULE_EXCEPTION_SCOPE,
    RULE_PACKAGE_REFERENCE,
    SHARED_ROLE_PREFIX,
    ArchitectureEdgeError,
    DependencyTarget,
    EdgeFinding,
    SharedPackage,
    SourceEdge,
    UnitContext,
)
from .architecture_edges_rust import (
    RustCrate,
    RustModuleFile,
    RustUnitSpec,
    rust_file_edges,
    rust_module_files,
    rust_root_aliases,
)
from .architecture_edges_rust_build import shared_build_sources
from .architecture_edges_rust_manifest import _manifest_dependencies, _manifest_line
from .architecture_edges_units import (
    LayoutInput,
    UnitAudit,
    migration_families,
    relative_path,
    unclassified_file,
)

_SCHEMA = "kamerton.rust-package-layout/v1"
_NATIVE_INPUT_CRATE = "kamerton-native-inputs"
_DEVICE_SUPPORT_CRATE = "kamerton-device-support"
_NATIVE_ONLY_SHARED_CRATES = frozenset({_NATIVE_INPUT_CRATE, _DEVICE_SUPPORT_CRATE})
_DEVICE_SUPPORT_ALLOWED_SHARED = frozenset(
    {
        "kamerton-contracts",
        "kamerton-dtypes",
    }
)
_NATIVE_INPUT_OWNERS = frozenset({"engine:rust_burn", "engine:rust_cubecl"})
# Unrecorded: the Rust layout has no facade paths. Top-level modules of the engine crate map by the
# snake_case correspondence the Python layout candidate records; `tensorpack` is the crate-root
# re-export of the shared kamerton-tensorpack crate.
RUST_ENGINE_MODULE_ROLES: Mapping[str, str] = {
    "configuration": "configuration",
    "data_type": "data_type",
    "diagnostics": "diagnostics",
    "engine": "engine",
    "kernels": "kernels",
    "optimizer": "optimizer",
    "random_number_generation": "random_number_generation",
    "runner": "runner",
    "tensorpack": "tensorpack",
}


def _crates(repository_root: Path, document: Mapping[str, object]) -> dict[str, RustCrate]:
    crates: dict[str, RustCrate] = {}
    for row in cast(list[Mapping[str, str]], document["crates"]):
        crate = RustCrate(
            crate_name=row["crate_name"],
            import_name=row["crate_name"].replace("-", "_"),
            owner=row["owner"],
            production_root=repository_root / row["production_root"],
            manifest_path=repository_root / row["manifest_path"],
            facade_role=row.get("facade_id") if "engines" in document else None,
        )
        if crate.import_name in crates:
            raise ArchitectureEdgeError("Rust package layout repeats a crate identity")
        crates[crate.import_name] = crate
    return crates


def _manifest_findings(
    repository_root: Path,
    crate: RustCrate,
    crates: Mapping[str, RustCrate],
    workspace_table: Mapping[str, object],
    layout: LayoutInput,
) -> tuple[frozenset[str], tuple[EdgeFinding, ...]]:
    by_path = {item.manifest_path.parent.resolve().as_posix(): item for item in crates.values()}
    externals: set[str] = set()
    findings: list[EdgeFinding] = []
    relative = relative_path(repository_root, crate.manifest_path)
    for import_name, path in _manifest_dependencies(crate.manifest_path, workspace_table):
        if path is None:
            externals.add(import_name)
            findings.extend(_codec_manifest_findings(layout, crate, import_name, relative))
            if crate.crate_name in _NATIVE_ONLY_SHARED_CRATES and import_name != "rstest":
                reason = (
                    "native-input authentication has an external runtime dependency"
                    if crate.crate_name == _NATIVE_INPUT_CRATE
                    else "device-support crate has an external runtime dependency"
                )
                findings.append(
                    EdgeFinding(
                        RULE_PACKAGE_REFERENCE,
                        relative,
                        1,
                        reason,
                        crate.owner,
                        DependencyTarget("external", import_name),
                    )
                )
            continue
        target = by_path.get(path)
        line = _manifest_line(crate.manifest_path, import_name.replace("_", "-"))
        if target is None:
            findings.append(
                EdgeFinding(
                    RULE_PACKAGE_REFERENCE,
                    relative,
                    line,
                    f"unrecorded crate {path}",
                    crate.owner,
                    DependencyTarget("crate_path", os.path.relpath(path, repository_root)),
                )
            )
        elif (
            (
                target.crate_name in _NATIVE_ONLY_SHARED_CRATES
                and crate.owner not in _NATIVE_INPUT_OWNERS
            )
            or (
                crate.crate_name == _NATIVE_INPUT_CRATE
                and target.crate_name not in {"kamerton-contracts", "kamerton-cryptography"}
            )
            or (
                crate.crate_name == _DEVICE_SUPPORT_CRATE
                and target.crate_name not in _DEVICE_SUPPORT_ALLOWED_SHARED
            )
            or target.owner not in {"shared", crate.owner}
        ):
            message = f"{crate.owner} -> {target.owner} crate {target.crate_name}"
            findings.append(
                EdgeFinding(
                    RULE_ENGINE_IMPORT,
                    relative,
                    line,
                    message,
                    crate.owner,
                    DependencyTarget("crate", target.crate_name, target.owner),
                )
            )
    return frozenset(externals), tuple(findings)


def _codec_manifest_findings(
    layout: LayoutInput, crate: RustCrate, import_name: str, relative: str
) -> Iterator[EdgeFinding]:
    if crate.owner == "shared":
        owners = {crate.facade_role or f"{SHARED_ROLE_PREFIX}{crate.crate_name}"}
    else:
        roles = _recorded_roles(layout, crate.owner.removeprefix("engine:"))
        owners = set((roles or RUST_ENGINE_MODULE_ROLES).values())
    for codec in layout.matrix.codecs:
        if import_name in codec.import_names and (
            not any(codec.admits_owner("rust", owner) for owner in owners)
        ):
            yield EdgeFinding(
                RULE_EXCEPTION_SCOPE,
                relative,
                _manifest_line(crate.manifest_path, import_name.replace("_", "-")),
                f"direct {codec.dependency} declaration is outside codec ownership",
                crate.owner,
                DependencyTarget("external", import_name),
            )


def _file_role(spec: RustUnitSpec, module_path: tuple[str, ...]) -> str | None:
    if spec.fixed_role is not None:
        return spec.fixed_role
    if not module_path:
        return ROLE_COMPOSITION_ROOT
    return spec.module_roles.get(module_path[0])


def _scan_crate(
    repository_root: Path, spec: RustUnitSpec
) -> tuple[int, frozenset[str], tuple[SourceEdge, ...], tuple[EdgeFinding, ...]]:
    edges: list[SourceEdge] = []
    findings: list[EdgeFinding] = []
    roles: set[str] = set()
    files = rust_module_files(
        spec.crate.production_root,
        spec.crate.manifest_path,
        spec.shared_build_sources,
        spec.shared_test_sources,
    )
    for module_file in files:
        if module_file.unclassified_reason is not None:
            reason = module_file.unclassified_reason
            findings.append(unclassified_file(repository_root, module_file.path, reason))
        elif not module_file.test_only:
            role = _file_role(spec, module_file.module_path)
            if role is None:
                reason = "module outside every facade of the crate"
                findings.append(unclassified_file(repository_root, module_file.path, reason))
                continue
            roles.add(role)
            edges.extend(rust_file_edges(spec, module_file, role, repository_root))
    return len(files), frozenset(roles), tuple(edges), tuple(findings)


def _aliased_roles(spec: RustUnitSpec) -> frozenset[str]:
    return frozenset(
        spec.module_roles[alias]
        for alias, crate in spec.root_aliases.items()
        if alias in spec.module_roles
        and crate in spec.workspace
        and any(spec.workspace[crate].production_root.rglob("*.rs"))
    )


def _workspace_table(layout: LayoutInput) -> Mapping[str, object]:
    manifest = layout.repository_root / cast(str, layout.document["workspace_manifest_path"])
    document = tomllib.loads(manifest.read_text(encoding="utf-8"))
    workspace = cast(Mapping[str, object], document.get("workspace", {}))
    return cast(Mapping[str, object], workspace.get("dependencies", {}))


def _crate_unit(
    layout: LayoutInput,
    crate: RustCrate,
    crates: Mapping[str, RustCrate],
    engine_id: str,
    module_roles: Mapping[str, str] | None = None,
) -> UnitAudit:
    is_engine = crate.owner == f"engine:{engine_id}"
    externals, manifest_findings = _manifest_findings(
        layout.repository_root, crate, crates, _workspace_table(layout), layout
    )
    spec = RustUnitSpec(
        crate=crate,
        module_roles=(module_roles or RUST_ENGINE_MODULE_ROLES) if is_engine else {},
        fixed_role=None
        if is_engine
        else (crate.facade_role or f"{SHARED_ROLE_PREFIX}{crate.crate_name}"),
        workspace=crates,
        external_crates=externals,
        root_aliases=rust_root_aliases(crate.production_root) if is_engine else {},
        shared_build_sources=shared_build_sources(crate, crates) if is_engine else frozenset(),
        shared_test_sources=_shared_test_sources(layout, engine_id) if is_engine else frozenset(),
    )
    owner_engine = engine_id if is_engine else None
    context = UnitContext(
        engine_id if is_engine else f"rust_shared:{crate.crate_name}",
        "rust",
        owner_engine,
        migration_families(layout.decision, owner_engine),
        {
            name: SharedPackage(item.crate_name)
            for name, item in crates.items()
            if item.owner == "shared"
        },
    )
    source = (
        (
            f"record {layout.layout_path} (module roles)"
            if module_roles is not None
            else f"tooling constant (no facade paths in {layout.layout_path})"
        )
        if is_engine
        else f"record {layout.layout_path} (shared crate)"
    )
    count, roles, edges, findings = _scan_crate(layout.repository_root, spec)
    return UnitAudit(
        context,
        source,
        layout.layout_path,
        count,
        roles | _aliased_roles(spec),
        edges,
        (*manifest_findings, *findings),
    )


def _shared_test_sources(layout: LayoutInput, engine_id: str) -> frozenset[Path]:
    try:
        rows = shared_test_support(layout.document)
        sources: set[Path] = set()
        for row in rows:
            if engine_id not in row.consumers:
                continue
            root = layout.repository_root / row.root
            actual = tuple(
                sorted(
                    path.relative_to(layout.repository_root).as_posix()
                    for path in root.rglob("*.rs")
                )
            )
            if actual != row.files:
                raise ValueError("Rust shared test support source census differs")
            for relative in row.files:
                path = layout.repository_root / relative
                if not path.is_file() or any(item.is_symlink() for item in (path, *path.parents)):
                    raise ValueError("Rust shared test support source is not regular")
                sources.add(path.resolve())
        return frozenset(sources)
    except (OSError, ValueError) as error:
        raise ArchitectureEdgeError(str(error)) from error


def rust_declared_engines(document: Mapping[str, object]) -> frozenset[str]:
    """Read the recorded engine census; declaration does not imply registration."""

    schema = document.get("schema")
    if schema != _SCHEMA:
        raise ArchitectureEdgeError("Rust package layout schema is not supported")
    if "engine_id" in document and "engines" not in document:
        return frozenset({cast(str, document["engine_id"])})
    rows = document.get("engines")
    if not isinstance(rows, list) or not rows:
        raise ArchitectureEdgeError("Rust multi-engine layout has no engine rows")
    names = [row.get("engine_id") for row in rows if isinstance(row, dict)]
    if (
        len(names) != len(rows)
        or not all(isinstance(name, str) and name for name in names)
        or len(names) != len(set(names))
    ):
        raise ArchitectureEdgeError("Rust multi-engine layout engine identities are invalid")
    return frozenset(cast(list[str], names))


def _recorded_roles(layout: LayoutInput, engine_id: str) -> Mapping[str, str] | None:
    if "engines" not in layout.document:
        return None
    rows = cast(list[Mapping[str, object]], layout.document["engines"])
    engine = next(row for row in rows if row["engine_id"] == engine_id)
    roles = engine.get("module_roles")
    if not isinstance(roles, dict) or not roles:
        raise ArchitectureEdgeError("Rust v2 engine lacks recorded module roles")
    if any(
        not isinstance(name, str) or not isinstance(role, str) or role not in layout.matrix.rows
        for name, role in roles.items()
    ):
        raise ArchitectureEdgeError("Rust v2 module role is outside the ARCH-001 matrix")
    return cast(Mapping[str, str], roles)


def audit_rust_layout(layout: LayoutInput) -> Iterator[UnitAudit]:
    """Audit the registered Rust engine crate and every shared crate of the Rust layout."""

    engines = rust_declared_engines(layout.document)
    crates = _crates(layout.repository_root, layout.document)
    for engine_id in engines & layout.registered:
        if sum(crate.owner == f"engine:{engine_id}" for crate in crates.values()) != 1:
            raise ArchitectureEdgeError("Rust registered engine needs exactly one owning crate")
    for crate in crates.values():
        engine_id = crate.owner.removeprefix("engine:")
        if crate.owner == "shared":
            yield _crate_unit(layout, crate, crates, "")
        elif engine_id in engines and engine_id in layout.registered:
            yield _crate_unit(layout, crate, crates, engine_id, _recorded_roles(layout, engine_id))
    yield from _build_host_units(layout, crates, engines & layout.registered)


def _build_host_units(
    layout: LayoutInput, crates: Mapping[str, RustCrate], engines: frozenset[str]
) -> Iterator[UnitAudit]:
    """Audit every actually consumed shared Cargo host source once under its recorded owner."""

    shared = crates.get("kamerton_runner_support")
    consumers = [
        (consumer, shared_build_sources(consumer, crates))
        for consumer in crates.values()
        if consumer.owner in {f"engine:{engine}" for engine in engines}
    ]
    consumed = {path for _consumer, paths in consumers for path in paths}
    if not consumed:
        return
    if shared is None or shared.owner != "shared":
        raise ArchitectureEdgeError("Rust shared build entry has no recorded shared owner")
    host_root = shared.manifest_path.parent / "build_support"
    if {path.resolve() for path in host_root.rglob("*.rs")} != consumed:
        raise ArchitectureEdgeError("Rust build-host root contains unconsumed source")
    audited: set[Path] = set()
    role = f"{SHARED_ROLE_PREFIX}{shared.crate_name}"
    for consumer, paths in consumers:
        externals, findings = _manifest_findings(
            layout.repository_root, shared, crates, _workspace_table(layout), layout
        )
        externals |= frozenset(
            name
            for name, dependency_path in _manifest_dependencies(
                consumer.manifest_path, _workspace_table(layout)
            )
            if dependency_path is None
        )
        spec = RustUnitSpec(shared, {}, role, crates, externals, {})
        for expected in sorted(paths):
            if expected in audited:
                continue
            audited.add(expected)
            context = UnitContext(
                f"rust_build_host:{shared.crate_name}:{expected.name}",
                "rust",
                None,
                frozenset(),
                {
                    name: SharedPackage(crate.crate_name)
                    for name, crate in crates.items()
                    if crate.owner == "shared"
                },
            )
            edges = tuple(
                rust_file_edges(
                    spec, RustModuleFile(expected, (), False), role, layout.repository_root
                )
            )
            yield UnitAudit(
                context,
                "record Cargo package.build + shared crate owner",
                relative_path(layout.repository_root, expected),
                1,
                frozenset({role}),
                edges,
                findings,
            )


__all__ = ["RUST_ENGINE_MODULE_ROLES", "audit_rust_layout", "rust_declared_engines"]
