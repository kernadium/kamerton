"""Structural .NET layout checks; ordinary locators are not approval-byte pins."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

from ..gate_registry import load_engine_ids
from .decision_contract_errors import DecisionContractError
from .decision_contracts import load_canonical_object

CONTROL_ID = "ARC001_DOTNET_PACKAGE_LAYOUT_CONTROL"
MUTATION_ID = "ARC001_DOTNET_PACKAGE_PATH_DENOMINATOR"
LAYOUT_PATH = Path("spec/dotnet-package-layout.json")
_ENGINE_REGISTRY_PATH = Path("spec/engines.json")
_DOTNET_ENGINE_ID = "dotnet_educational"
_DOTNET_OPTIMIZED_ENGINE_ID = "dotnet_optimized"
_FACADES = frozenset(
    {
        "configuration",
        "random_number_generation",
        "data_type",
        "tensorpack",
        "kernels",
        "engine",
        "optimizer",
        "diagnostics",
        "runner",
    }
)
_ENGINE_PROFILES = {
    _DOTNET_ENGINE_ID: ("cpu_scalar", "project_owned_scalar"),
    _DOTNET_OPTIMIZED_ENGINE_ID: ("cpu_simd", "project_owned_simd"),
}


def _runner_support_guarantees(document: Mapping[str, object], expected: set[str]) -> None:
    support = cast(Mapping[str, object], document["runner_support_contract"])
    if set(cast(list[str], support["consumer_engine_ids"])) != expected:
        raise ValueError("runner-support consumer eligibility")
    if support["dependencies"] != ["BCL", "contracts", "diagnostics", "snapshot_artifacts"]:
        raise ValueError("backend-free runner-support independence")
    allowed = [
        "bounded protocol-request input and authentication mechanics",
        "platform-neutral staged artifact transaction and create-once publication",
        "PROTOCOL-001 ordered finite ordinary-request state machine with per-item "
        "identity/report, cancellation disposition, and single-request equivalence",
        "bounded forward-sequence cyclic invocation through engine-owned prediction callbacks",
        "fixed resident-probe data",
        "failed-query error classification",
        "self-test row-loop orchestration through engine-owned capability and execution callbacks; "
        "numerical evidence and engine calls remain engine-owned",
    ]
    forbidden = {"graph", "kernel", "optimizer", "dispatch", "synchronization", "timing"} | {
        "capability decision or verification",
        "device or runtime backend",
        "engine state",
        "evidence construction or verification",
        "executable host",
        "numerical behavior",
        "PRNG permutation",
    }
    if support["allowed_responsibilities"] != allowed or not forbidden <= set(
        cast(list[str], support["forbidden_responsibilities"])
    ):
        raise ValueError("runner-support independence and evidence ownership")
    native = cast(Mapping[str, object], document["native_seam"])
    if native["numerical_native_dependencies"] != []:
        raise ValueError("numerical backend eligibility")


def _engine_guarantees(
    engine: Mapping[str, object],
    owners: Mapping[str, str],
    optimized: bool,
) -> None:
    facades = cast(list[Mapping[str, str]], engine["facade_paths"])
    roles = [row["facade_id"] for row in facades]
    if set(roles) != _FACADES or len(roles) != len(_FACADES):
        raise ValueError("facade denominator")
    if optimized:
        profile = _ENGINE_PROFILES[cast(str, engine["engine_id"])]
        if (engine["backend_id"], engine["provider_id"]) != profile:
            raise ValueError("engine route eligibility")
        executable = cast(Mapping[str, str], engine["executable"])
        owned = (executable["project_id"], cast(str, engine["runner_support_consumer_project_id"]))
        if any(owners[project] != f"engine:{engine['engine_id']}" for project in owned):
            raise ValueError("engine numerical implementation independence")


def _auxiliary_project_guarantees(document: Mapping[str, object], declared_ids: set[str]) -> None:
    raw = document.get("auxiliary_projects")
    if raw is None:
        return
    if not isinstance(raw, list):
        raise ValueError("auxiliary_projects must be an array")
    seen: set[str] = set()
    for row in raw:
        if not isinstance(row, dict):
            raise ValueError("auxiliary_projects entry must be an object")
        project_id = row.get("id")
        if not isinstance(project_id, str) or not project_id:
            raise ValueError("auxiliary project id must be a nonempty string")
        if project_id in declared_ids or project_id in seen:
            raise ValueError("duplicate auxiliary project")
        seen.add(project_id)
        if row.get("kind") not in {"auxiliary", "auxiliary_test"}:
            raise ValueError("auxiliary project kind is unsupported")
        if any(
            not isinstance(row.get(field), str) or not row[field]
            for field in ("path", "namespace", "owner", "coverage_exempt_reason")
        ):
            raise ValueError("auxiliary project metadata is incomplete")


def validate_dotnet_layout_document(document: Mapping[str, object], optimized: bool) -> None:
    """Enforce the engine/facade denominator and independence without pinning layout bytes."""
    expected = {_DOTNET_ENGINE_ID, *((_DOTNET_OPTIMIZED_ENGINE_ID,) if optimized else ())}
    schema = "kamerton.dotnet-package-layout/v1"
    if document.get("schema") != schema or document.get("projection_id") != "csharp_dotnet":
        raise DecisionContractError(MUTATION_ID, "ARCH-001 .NET layout schema/activation")
    try:
        engines = (
            cast(list[Mapping[str, object]], document["engines"])
            if "engines" in document
            else [document]
        )
        identifiers = [row["engine_id"] for row in engines]
        if set(identifiers) != expected or len(identifiers) != len(expected):
            raise ValueError("registered engine denominator")
        projects = cast(list[Mapping[str, str]], document["projects"])
        project_ids = [row["id"] for row in projects]
        if len(project_ids) != len(set(project_ids)):
            raise ValueError("duplicate project")
        _auxiliary_project_guarantees(document, set(project_ids))
        owners = {row["id"]: row["owner"] for row in projects}
        for engine in engines:
            _engine_guarantees(engine, owners, optimized)
        if optimized:
            _runner_support_guarantees(document, expected)
    except (KeyError, TypeError, ValueError) as error:
        raise DecisionContractError(MUTATION_ID, f"ARCH-001 .NET guarantee: {error}") from error


def _declared_paths(document: Mapping[str, object]) -> tuple[str, ...]:
    engines = cast(list[Mapping[str, object]], document["engines"])
    sdk = cast(Mapping[str, object], document["sdk"])
    projects = cast(list[Mapping[str, object]], document["projects"])
    auxiliary = cast(list[Mapping[str, object]], document.get("auxiliary_projects", ()))
    executables = tuple(cast(Mapping[str, object], engine["executable"]) for engine in engines)
    facades = tuple(
        facade
        for engine in engines
        for facade in cast(list[Mapping[str, object]], engine["facade_paths"])
    )
    return (
        cast(str, document["layout_root"]),
        cast(str, document["solution_path"]),
        cast(str, sdk["global_json_path"]),
        *(cast(str, executable["project_path"]) for executable in executables),
        *(cast(str, row["path"]) for row in facades),
        *(cast(str, row["path"]) for row in projects),
        *(cast(str, row["path"]) for row in auxiliary),
    )


def _optimized_registered(repository_root: Path) -> bool:
    engine_ids = load_engine_ids(repository_root / _ENGINE_REGISTRY_PATH)
    if _DOTNET_ENGINE_ID not in engine_ids:
        raise DecisionContractError(MUTATION_ID, _ENGINE_REGISTRY_PATH.as_posix())
    return _DOTNET_OPTIMIZED_ENGINE_ID in engine_ids


def validate_dotnet_package_layout(repository_root: Path) -> Mapping[str, object]:
    """Require the reviewed closed layout record for the current engine source."""

    document, _identity = load_canonical_object(repository_root / LAYOUT_PATH)
    optimized_registered = _optimized_registered(repository_root)
    validate_dotnet_layout_document(document, optimized_registered)
    if document.get("schema") != "kamerton.dotnet-package-layout/v1" or "engines" not in document:
        raise DecisionContractError(MUTATION_ID, LAYOUT_PATH.as_posix())
    declared_paths = _declared_paths(document)
    for relative_path in declared_paths:
        path = Path(relative_path)
        if path.is_absolute() or ".." in path.parts or not (repository_root / path).exists():
            raise DecisionContractError(MUTATION_ID, relative_path)
    return document


__all__ = [
    "CONTROL_ID",
    "LAYOUT_PATH",
    "MUTATION_ID",
    "validate_dotnet_package_layout",
]
