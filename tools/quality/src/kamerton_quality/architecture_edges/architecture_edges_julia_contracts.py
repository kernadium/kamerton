"""Closed Julia shared-leaf designations and dependency guards for the existing edge reader."""

import posixpath
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import cast

from ..manual_core.manual_core_optimizer_device_julia_lexical import parse_import_targets
from .architecture_edges_model import (
    KIND_ROLE,
    KIND_SHARED,
    KIND_STANDARD_LIBRARY,
    ROLE_BACKEND_ADAPTER,
    ROLE_COMPOSITION_ROOT,
    RULE_FORBIDDEN,
    ArchitectureEdgeError,
    DependencyTarget,
    EdgeFinding,
    SharedPackage,
)

_STANDARD = frozenset(
    {"Base", "Core", "SHA", "Base64", "Dates", "Libdl", "Pkg", "Serialization", "Sockets", "TOML"}
)
_PACKAGE = "Kamerton"
_SEMANTIC_ROLE = "julia_semantics"
_SEMANTIC_MODULES = frozenset(
    f"src/julia/Kamerton/src/{name}.jl" for name in ("errors", "json", "process_extent")
)
_REGISTRY_ROLE = "julia_registry_contracts"
_REGISTRY_MODULES = frozenset(
    f"src/julia/Kamerton/src/{name}_registry_contracts.jl" for name in ("parameter", "gradient")
)
_REGISTRY_ALGORITHMS = frozenset(
    {"isfinite", "copy", "deepcopy", "hash", "sha256", "reinterpret", "map", "reduce", "sum"}
)
_REGISTRY_CONFIG_ROLE = "julia_registry_config_descriptors"
_REGISTRY_CONFIG_VALUES = frozenset(
    {"ParameterShapeDescriptor", "ParameterShapePlan", "ParameterName", "TensorShape"}
)


def _shared_packages(shared_modules: frozenset[str]) -> Mapping[str, SharedPackage]:
    if not shared_modules:
        return {}
    return {
        _SEMANTIC_ROLE: SharedPackage(
            _PACKAGE, designated_modules=shared_modules & _SEMANTIC_MODULES
        ),
        _REGISTRY_ROLE: SharedPackage(
            _PACKAGE, designated_modules=shared_modules & _REGISTRY_MODULES
        ),
        _REGISTRY_CONFIG_ROLE: SharedPackage(_PACKAGE, designated_modules=_REGISTRY_CONFIG_VALUES),
    }


def _shared_semantic_modules(decision: Mapping[str, object]) -> frozenset[str]:
    normative = cast(Mapping[str, object], decision["normative_value"])
    projection = normative.get("julia_family_projection")
    if projection is None:
        return frozenset()
    expected = {
        "package_id": _PACKAGE,
        "designated_modules": sorted(_SEMANTIC_MODULES),
        "role": "backend-free semantic types, strict protocol JSON and checked descriptor values",
    }
    contracts = {
        "package_id": _PACKAGE,
        "designated_modules": sorted(_REGISTRY_MODULES),
        "role": "interface-only parameter and gradient registry contracts; no algorithms",
    }
    if not isinstance(projection, dict) or projection not in (
        {"shared_packages": [expected]},
        {"shared_packages": [expected, contracts]},
    ):
        raise ArchitectureEdgeError(
            "Julia shared-semantic designation is not the closed three leaves"
        )
    return _SEMANTIC_MODULES | (
        _REGISTRY_MODULES
        if projection == {"shared_packages": [expected, contracts]}
        else frozenset()
    )


def _semantic_leaf_guard(
    category: str, name: str, standard_library: frozenset[str] = _STANDARD
) -> bool:
    # This closed Julia designation is independent of the canonical-only exception.
    if category == "import":
        imported = parse_import_targets(name.partition(" ")[2])
        return imported is None or any(
            item.path.split(".")[0] not in standard_library for item in imported
        )
    root = name.split(".", maxsplit=1)[0]
    return category == "reference" and "." in name and root not in standard_library | {_PACKAGE}


def _registry_algorithm_guard(path: str, category: str, name: str) -> bool:
    if path not in _REGISTRY_MODULES:
        return False
    if category == "body":
        return name != "ParameterGenerationId"
    return category == "iteration" or (
        category == "reference" and name.rsplit(".", maxsplit=1)[-1] in _REGISTRY_ALGORITHMS
    )


def _closed_leaf_findings(
    path: str, category: str, line: int, name: str, shared_modules: frozenset[str]
) -> list[EdgeFinding]:
    if _registry_algorithm_guard(path, category, name):
        return [
            EdgeFinding(RULE_FORBIDDEN, path, line, "Julia registry contract contains an algorithm")
        ]
    permitted_standard = frozenset({"Base", "Core"}) if path in _REGISTRY_MODULES else _STANDARD
    if path in shared_modules and _semantic_leaf_guard(category, name, permitted_standard):
        return [
            EdgeFinding(
                RULE_FORBIDDEN,
                path,
                line,
                "Julia closed semantic leaf imports or references nonstandard machinery",
            )
        ]
    return []


def _registry_target(
    path: str, line: int, target: DependencyTarget
) -> tuple[DependencyTarget, list[EdgeFinding]]:
    if path not in _REGISTRY_MODULES:
        return target, []
    symbol = target.name.removeprefix(_PACKAGE + ".")
    if (
        target.kind == KIND_ROLE
        and target.role == "configuration"
        and symbol in _REGISTRY_CONFIG_VALUES
    ):
        return DependencyTarget(KIND_SHARED, symbol, _REGISTRY_CONFIG_ROLE), []
    permitted = {path, "src/julia/Kamerton/src/errors.jl"}
    if path.endswith("/gradient_registry_contracts.jl"):
        permitted.add("src/julia/Kamerton/src/parameter_registry_contracts.jl")
    forbidden = (target.kind == KIND_SHARED and target.name not in permitted) or (
        target.kind == KIND_STANDARD_LIBRARY and target.name not in {"Base", "Core"}
    )
    return target, (
        [
            EdgeFinding(
                RULE_FORBIDDEN, path, line, "Julia registry contract dependency is not declared"
            )
        ]
        if forbidden
        else []
    )


_JULIA_PACKAGE_PREFIXES = ("src/julia/Kamerton/",)
_FORBIDDEN_JULIA_DIR_ROOTS = frozenset(
    {
        "src/julia",
        "src/julia/Kamerton",
        "src/julia/Kamerton/src",
        "src/julia/Kamerton/ext",
        "src/julia/Kamerton/bin",
    }
)


def _validate_julia_layout_entry(path: str) -> bool:
    """Validate one exact `.jl` path or declared subfolder; returns True for directory entries."""
    parsed = PurePosixPath(path)
    if (
        not path
        or path.endswith("/")
        or parsed.is_absolute()
        or ".." in parsed.parts
        or posixpath.normpath(path) != path
        or not path.startswith(_JULIA_PACKAGE_PREFIXES)
    ):
        raise ArchitectureEdgeError("Julia layout entry is outside package roots: " + path)
    if path.endswith(".jl"):
        return False
    if path in _FORBIDDEN_JULIA_DIR_ROOTS:
        raise ArchitectureEdgeError(
            "Julia folder ownership cannot designate a bare package root: " + path
        )
    return True


def _julia_role_maps(
    document: Mapping[str, object],
) -> tuple[dict[str, str], dict[str, str]]:
    """Split layout declarations into exact `.jl` entries and declared subfolder prefixes."""
    exact_roles: dict[str, str] = {}
    dir_roles: dict[str, str] = {}
    for row in cast(list[Mapping[str, object]], document["facade_paths"]):
        facade_id = cast(str, row["facade_id"])
        for path in cast(list[str], row["paths"]):
            target = dir_roles if _validate_julia_layout_entry(path) else exact_roles
            if path in target:
                raise ArchitectureEdgeError("Julia source has duplicate facade ownership: " + path)
            target[path] = facade_id
    for paths in cast(Mapping[str, list[str]], document["backend_adapter_paths"]).values():
        for path in paths:
            target = dir_roles if _validate_julia_layout_entry(path) else exact_roles
            if path in target:
                raise ArchitectureEdgeError(
                    "Julia backend source has duplicate facade ownership: " + path
                )
            target[path] = ROLE_BACKEND_ADAPTER
    for path in cast(list[str], document["production_support_paths"]):
        exact_roles.setdefault(path, ROLE_COMPOSITION_ROOT)
    for route in cast(list[Mapping[str, object]], document["engines"]):
        executable = cast(Mapping[str, str], route["executable"])
        exact_roles.setdefault(executable["development_entry"], ROLE_COMPOSITION_ROOT)
    return exact_roles, dir_roles


def _resolve_julia_role(
    path: str, exact_roles: Mapping[str, str], dir_roles: Mapping[str, str]
) -> str | None:
    """Resolve one Julia file by exact match first, then longest declared folder prefix."""
    if path in exact_roles:
        return exact_roles[path]
    prefix = max(
        (folder for folder in dir_roles if path.startswith(folder + "/")),
        key=len,
        default=None,
    )
    return None if prefix is None else dir_roles[prefix]
