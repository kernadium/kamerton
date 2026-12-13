"""Unified engine catalog loaded fail-closed from repository settings and lineage data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..pages import Engine
from .benchmark_views import (
    BenchmarkPlan,
    NetworkProfileSummary,
    catalog_input_paths,
    load_benchmark_plans,
    load_network_profiles,
    load_tuning_roots,
    require_string_list,
)
from .spec_views import (
    declared_routes,
    load_json_object,
    require_object,
    require_string,
    route_records,
)

__all__ = [
    "BenchmarkPlan",
    "EngineCatalog",
    "EngineProfile",
    "LineageGroup",
    "NetworkProfileSummary",
    "catalog_input_paths",
    "load_engine_catalog",
]

_LINEAGE_PATH = "tools/docs-site/data/engine-lineage.json"
_QUALITY_GATES_PATH = "spec/quality-gates.json"
_ALLOWED_OPTIONAL_OPTIMIZERS = frozenset({"muon_hybrid32", "muon_hybrid_blockwise8bit"})


@dataclass(frozen=True)
class LineageGroup:
    identity: str
    title: str
    guided: str
    expert: str


@dataclass(frozen=True)
class EngineProfile:
    identity: str
    status: str
    family: str
    display_name: str
    build_kind: str
    code_root: str
    component_path: str
    readme_path: str
    lineage_group: str
    derived_from: str | None
    guided_summary: str
    expert_summary: str
    optional_optimizers: tuple[str, ...]
    source_notes: tuple[str, ...]
    routes: tuple[dict[str, str], ...]
    benchmark_plans: tuple[BenchmarkPlan, ...]
    tuning_roots: tuple[str, ...]


@dataclass(frozen=True)
class EngineCatalog:
    family_order: tuple[str, ...]
    lineage_groups: tuple[LineageGroup, ...]
    engines: tuple[EngineProfile, ...]
    network_profiles: tuple[NetworkProfileSummary, ...]


def _load_family_order(root: Path) -> tuple[str, ...]:
    document = load_json_object(root / "benchmarks/route-names.json")
    return require_string_list(document, "family_order", "route-names.json", allow_empty=False)


def _load_quality_components(root: Path) -> dict[str, tuple[str, str]]:
    gates = load_json_object(root / _QUALITY_GATES_PATH)
    raw_components = gates.get("components")
    if not isinstance(raw_components, list) or not raw_components:
        raise ValueError("quality-gates.json has no components")
    result: dict[str, tuple[str, str]] = {}
    for raw_component in raw_components:
        if not isinstance(raw_component, dict):
            raise ValueError("quality-gates.json component is not an object")
        identity = require_string(raw_component, "component_id", "quality-gates component")
        if identity in result:
            raise ValueError("quality-gates.json repeats component_id: " + identity)
        kind = require_string(raw_component, "kind", "quality-gates component")
        path = require_string(raw_component, "path", "quality-gates component")
        result[identity] = (kind, path)
    return result


def _parse_lineage_groups(document: dict[str, object]) -> tuple[LineageGroup, ...]:
    raw_groups = document.get("lineage_groups")
    if not isinstance(raw_groups, list) or not raw_groups:
        raise ValueError("engine-lineage.json has no lineage_groups")
    groups: list[LineageGroup] = []
    for raw_group in raw_groups:
        if not isinstance(raw_group, dict):
            raise ValueError("engine-lineage.json lineage_group is not an object")
        groups.append(
            LineageGroup(
                identity=require_string(raw_group, "id", "lineage_group"),
                title=require_string(raw_group, "title", "lineage_group"),
                guided=require_string(raw_group, "guided", "lineage_group"),
                expert=require_string(raw_group, "expert", "lineage_group"),
            )
        )
    if len({group.identity for group in groups}) != len(groups):
        raise ValueError("engine-lineage.json repeats a lineage_group id")
    return tuple(groups)


def _check_derived_acyclic(parents: dict[str, str | None]) -> None:
    for start in parents:
        visited: set[str] = set()
        ancestor: str | None = start
        while ancestor is not None:
            if ancestor in visited:
                raise ValueError("engine-lineage.json has a derived_from cycle: " + start)
            visited.add(ancestor)
            ancestor = parents[ancestor]


def _load_lineage(
    root: Path, active_ids: set[str]
) -> tuple[tuple[LineageGroup, ...], dict[str, dict[str, object]]]:
    document = load_json_object(root / _LINEAGE_PATH)
    if document.get("schema") != "kamerton.docs-engine-lineage/v1":
        raise ValueError("engine-lineage.json has an unknown schema")
    groups = _parse_lineage_groups(document)
    group_ids = {group.identity for group in groups}
    raw_engines = require_object(document, "engines", "engine-lineage.json")
    if set(raw_engines) != active_ids:
        mismatch = ", ".join(sorted(set(raw_engines) ^ active_ids))
        raise ValueError(
            "engine-lineage.json engine set differs from spec/engines.json: " + mismatch
        )
    validated: dict[str, dict[str, object]] = {}
    parents: dict[str, str | None] = {}
    for engine_id, raw_entry in raw_engines.items():
        if not isinstance(raw_entry, dict):
            raise ValueError("engine-lineage.json entry is not an object: " + engine_id)
        group_id = require_string(raw_entry, "lineage_group", engine_id)
        if group_id not in group_ids:
            raise ValueError(f"engine {engine_id} references unknown lineage_group {group_id}")
        derived_from = raw_entry.get("derived_from")
        if derived_from is not None and (
            not isinstance(derived_from, str)
            or derived_from == engine_id
            or derived_from not in active_ids
        ):
            raise ValueError(f"engine {engine_id} has invalid derived_from: {derived_from!r}")
        parents[engine_id] = derived_from
        validated[engine_id] = raw_entry
    _check_derived_acyclic(parents)
    return groups, validated


def _route_identity_metadata(
    root: Path, family_order: tuple[str, ...]
) -> dict[str, tuple[str, str]]:
    family_set = set(family_order)
    families: dict[str, str] = {}
    names: dict[str, set[str]] = {}
    for row in route_records(root):
        engine_id = row["engine_id"]
        family = row["family"]
        name = row["name"]
        if family not in family_set:
            raise ValueError(f"route-names.json family {family} is absent from family_order")
        if engine_id in families and families[engine_id] != family:
            raise ValueError("conflicting families in route-names.json for " + engine_id)
        families[engine_id] = family
        names.setdefault(engine_id, set()).add(name)
    return {
        engine_id: (
            family,
            next(iter(names[engine_id])) if len(names[engine_id]) == 1 else family,
        )
        for engine_id, family in families.items()
    }


def load_engine_catalog(root: Path, engines: tuple[Engine, ...]) -> EngineCatalog:
    """Assemble the complete validated catalog for every engine registered in spec/engines.json."""
    active_ids = {engine.identity for engine in engines}
    family_order = _load_family_order(root)
    route_meta = _route_identity_metadata(root, family_order)
    routes_by_engine = declared_routes(root, engines)
    components = _load_quality_components(root)
    plans_by_engine = load_benchmark_plans(root, active_ids)
    tuning_by_engine = load_tuning_roots(root, active_ids)
    lineage_groups, lineage_by_engine = _load_lineage(root, active_ids)
    profiles: list[EngineProfile] = []
    for engine in engines:
        identity = engine.identity
        if not engine.readme_path:
            raise ValueError("spec/engines.json is missing documentation.hardware for " + identity)
        if identity not in components:
            raise ValueError("spec/quality-gates.json is missing engine component " + identity)
        if identity not in route_meta:
            raise ValueError("benchmarks/route-names.json is missing engine " + identity)
        lineage = lineage_by_engine[identity]
        optional_optimizers = require_string_list(lineage, "optional_optimizers", identity)
        unknown_opt = set(optional_optimizers) - _ALLOWED_OPTIONAL_OPTIMIZERS
        if unknown_opt:
            raise ValueError(f"unknown optional optimizer for {identity}: {sorted(unknown_opt)}")
        source_notes = require_string_list(lineage, "source_notes", identity, allow_empty=False)
        derived_raw = lineage.get("derived_from")
        derived_from = derived_raw if isinstance(derived_raw, str) else None
        build_kind, component_path = components[identity]
        family, display_name = route_meta[identity]
        code_root = Path(engine.readme_path).parent.as_posix()
        profiles.append(
            EngineProfile(
                identity=identity,
                status=engine.status,
                family=family,
                display_name=display_name,
                build_kind=build_kind,
                code_root=code_root,
                component_path=component_path,
                readme_path=engine.readme_path,
                lineage_group=require_string(lineage, "lineage_group", identity),
                derived_from=derived_from,
                guided_summary=require_string(lineage, "guided_summary", identity),
                expert_summary=require_string(lineage, "expert_summary", identity),
                optional_optimizers=optional_optimizers,
                source_notes=source_notes,
                routes=tuple(routes_by_engine[identity]),
                benchmark_plans=plans_by_engine.get(identity, ()),
                tuning_roots=tuning_by_engine.get(identity, ()),
            )
        )
    family_rank = {family: index for index, family in enumerate(family_order)}
    ordered_profiles = tuple(
        sorted(profiles, key=lambda item: (family_rank[item.family], item.identity))
    )
    return EngineCatalog(
        family_order=family_order,
        lineage_groups=lineage_groups,
        engines=ordered_profiles,
        network_profiles=load_network_profiles(root),
    )
