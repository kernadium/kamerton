"""Diff two frozen Git tips and list every changed engine and consuming benchmark route (Q6).

Fail-closed escalation rules:
- Single-engine path -> that engine plus cross-engine / cross-family consumers (for example
  changes under ``src/python/jax/`` also select ``python_iree`` because IREE invokes
  ``kamerton_jax.runner.stablehlo_export``).
- Family-shared path (shared crates/projects/modules, Rust workspace member ``Cargo.toml``
  manifests, exact family layout JSON files, family-scoped tool rules) -> every engine in that
  family plus cross-family and cross-engine consumers (for example Rust workspace manifests also
  select ``mojo``).
- Global or unknown path (``spec/decisions/``, ``canonical-reference/``, global lockfiles,
  unreadable/malformed/unrecognized benchmark plans, cross-cutting harness/quality code, or any
  unclassified path) -> fail closed to ALL engines and ALL registered benchmark routes (including
  comparison anchors).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from kamerton_smoke.input_ownership import _MOJO_FORMATTER_INPUTS, docs_site_consumers
from kamerton_smoke.shared_code_map import cross_family_source_consumers, shared_code_rule

from .affected_routes_catalog import (
    AffectedRoutesError,
    AffectedRoutesReport,
    BenchmarkRoute,
    FileImpact,
    RouteCatalog,
    git_text,
    load_json_at_commit,
    load_route_catalog,
    path_exists_at_commit,
    resolve_commit,
)

_SINGLE_ENGINE_PREFIXES: tuple[tuple[str, str], ...] = (
    ("src/cpp/hip/", "cpp_hip"),
    ("src/cpp/kokkos/", "cpp_kokkos"),
    ("src/dotnet/Kamerton.Educational/", "dotnet_educational"),
    ("src/dotnet/Kamerton.Educational.Runner/", "dotnet_educational"),
    ("src/dotnet/Kamerton.Educational.Tests/", "dotnet_educational"),
    ("src/dotnet/Kamerton.Optimized/", "dotnet_optimized"),
    ("src/dotnet/Kamerton.Optimized.Runner/", "dotnet_optimized"),
    ("src/dotnet/Kamerton.Optimized.Tests/", "dotnet_optimized"),
    ("src/julia/", "julia"),
    ("src/mojo/", "mojo"),
    ("src/python/triton/", "python_triton"),
    ("src/python/jax/", "python_jax"),
    ("src/python/iree/", "python_iree"),
    ("src/python/pytorch/", "python_pytorch"),
    ("src/rust/educational/", "rust_educational"),
    ("src/rust/optimized/", "rust_optimized"),
    ("src/rust/burn/", "rust_burn"),
    ("src/rust/cubecl/", "rust_cubecl"),
)
EXACT_REQUIREMENTS_FILES: Mapping[str, tuple[str, ...]] = {
    "requirements/python_iree-runtime.lock.txt": ("python_iree",),
    "requirements/python_jax-rocm-runtime.lock.txt": ("python_jax",),
    "requirements/python_triton-rocm-runtime.lock.txt": ("python_triton", "python_pytorch"),
    "tools/quality/triton-rocm-wheel/python_triton-rocm-wheel-build.md": (
        "python_triton",
        "python_pytorch",
    ),
    "tools/quality/triton-rocm-wheel/python_triton-rocm-wheel-sources.urls": (
        "python_triton",
        "python_pytorch",
    ),
    "requirements/python_triton-test-support.lock.txt": ("python_triton",),
}
_UTC_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_CROSS_ENGINE_CONSUMERS: Mapping[str, tuple[tuple[str, str], ...]] = {
    "python_jax": (("python_iree", "python_iree invokes kamerton_jax.runner.stablehlo_export"),),
}
_FAMILY_DIRECTORIES: tuple[tuple[str, str], ...] = (
    ("src/cpp/", "cpp"),
    ("src/dotnet/", "dotnet"),
    ("src/julia/", "julia"),
    ("src/mojo/", "mojo"),
    ("src/python/", "python"),
    ("src/rust/", "rust"),
)
_FAMILY_EXACT_FILES: Mapping[str, str] = {
    "spec/cpp-package-layout.json": "cpp",
    "spec/dotnet-package-layout.json": "dotnet",
    "spec/julia-package-layout.json": "julia",
    "spec/mojo-package-layout.json": "mojo",
    "spec/python-package-layout.json": "python",
    "spec/rust-package-layout.json": "rust",
}


def _expand_cross_consumers(
    path: str, initial_engines: set[str], catalog: RouteCatalog
) -> tuple[set[str], list[str]]:
    affected = set(initial_engines)
    reasons: list[str] = []
    valid = set(catalog.all_engines)
    if (
        path in _MOJO_FORMATTER_INPUTS or path.startswith("src/rust/ryu-js-ffi/")
    ) and "mojo" in valid:
        affected.add("mojo")
        reasons.append("cross_family_consumer: mojo links Rust ryu-js-ffi formatter workspace")
    for consumer in sorted(cross_family_source_consumers(path) & valid):
        if consumer not in affected:
            affected.add(consumer)
            reasons.append(f"cross_family_reader: {consumer} reads {path}")
    queue = sorted(affected)
    while queue:
        source_engine = queue.pop(0)
        for consumer_engine, reason in _CROSS_ENGINE_CONSUMERS.get(source_engine, ()):
            if consumer_engine in valid and consumer_engine not in affected:
                affected.add(consumer_engine)
                reasons.append(f"cross_engine_consumer: {reason}")
                queue.append(consumer_engine)
    return affected, reasons


def _extract_plan_engine(document: Mapping[str, object]) -> str | None:
    requested = document.get("requested_execution")
    if isinstance(requested, dict):
        engine_id = requested.get("engine_id")
        return engine_id if isinstance(engine_id, str) and engine_id else None
    top_engine = document.get("engine_id")
    return top_engine if isinstance(top_engine, str) and top_engine else None


def _resolve_plan_engines(
    repository_root: Path,
    base_commit: str,
    head_commit: str,
    path: str,
    valid_engines: frozenset[str],
) -> tuple[tuple[str, ...] | None, str | None]:
    """Inspect existing plan JSON on both sides; any unreadable or unknown side fails closed."""

    engines: set[str] = set()
    for label, commit in (("head", head_commit), ("base", base_commit)):
        if not path_exists_at_commit(repository_root, commit, path):
            continue
        try:
            document = load_json_at_commit(repository_root, commit, path)
        except AffectedRoutesError as error:
            return None, f"unreadable benchmark plan at {label}: {error}"
        engine_id = _extract_plan_engine(document)
        if engine_id is None or engine_id not in valid_engines:
            return None, f"unrecognized or missing engine_id {engine_id!r} in plan at {label}"
        engines.add(engine_id)
    if not engines:
        return None, "benchmark plan absent on both compared commits"
    return tuple(sorted(engines)), None


def _is_isolated_non_engine(path: str) -> bool:
    if path == "tools/benchmark-tui" or path.startswith("tools/benchmark-tui/"):
        return True
    return docs_site_consumers(path) == frozenset({"docs_site"})


def _is_rust_workspace_manifest(path: str) -> bool:
    return path == "src/rust/Cargo.toml" or (
        path.startswith("src/rust/") and path.endswith("/Cargo.toml")
    )


def _match_plan_impact(
    path: str,
    catalog: RouteCatalog,
    plan_engines: Mapping[str, tuple[tuple[str, ...] | None, str | None]] | None,
) -> FileImpact | None:
    if (
        not (path.startswith("benchmarks/plans/") and path.endswith(".json"))
        or plan_engines is None
        or path not in plan_engines
    ):
        return None
    resolved, error_reason = plan_engines[path]
    if resolved is None:
        return FileImpact(
            path,
            "global_or_unknown",
            (),
            catalog.all_engines,
            (f"{error_reason}: fail-closed escalation to all engines and routes",),
        )
    affected, extra = _expand_cross_consumers(path, set(resolved), catalog)
    label = ", ".join(resolved)
    return FileImpact(
        path,
        "engine",
        resolved,
        tuple(sorted(affected)),
        (f"plan targets {label}", *extra),
    )


def _match_scoped_impact(
    path: str,
    catalog: RouteCatalog,
    plan_engines: Mapping[str, tuple[tuple[str, ...] | None, str | None]] | None,
) -> FileImpact | None:
    plan_impact = _match_plan_impact(path, catalog, plan_engines)
    if plan_impact is not None:
        return plan_impact
    if _is_rust_workspace_manifest(path):
        return None
    valid = set(catalog.all_engines)
    req_engines = EXACT_REQUIREMENTS_FILES.get(path)
    if req_engines is not None:
        valid_req = tuple(sorted(engine for engine in req_engines if engine in valid))
        if len(valid_req) != len(set(req_engines)):
            return None
        affected, extra = _expand_cross_consumers(path, set(valid_req), catalog)
        label = ", ".join(valid_req)
        return FileImpact(
            path,
            "engine",
            valid_req,
            tuple(sorted(affected)),
            (f"registered requirements file for {label}", *extra),
        )
    for prefix, engine_id in _SINGLE_ENGINE_PREFIXES:
        if path.startswith(prefix) and engine_id in valid:
            affected, extra = _expand_cross_consumers(path, {engine_id}, catalog)
            return FileImpact(
                path,
                "engine",
                (engine_id,),
                tuple(sorted(affected)),
                (f"owned by {engine_id}", *extra),
            )
    return None


def _match_family_impact(path: str, catalog: RouteCatalog) -> FileImpact | None:
    family = _FAMILY_EXACT_FILES.get(path)
    if family is None:
        family = next(
            (candidate for prefix, candidate in _FAMILY_DIRECTORIES if path.startswith(prefix)),
            None,
        )
    if family is not None:
        members = set(catalog.family_engines.get(family, ()))
        if members:
            affected, extra = _expand_cross_consumers(path, members, catalog)
            note = (
                "Rust workspace manifest escalates to all rust engines"
                if _is_rust_workspace_manifest(path)
                else f"family-shared file escalates to all {family} engines"
            )
            return FileImpact(path, f"family:{family}", (), tuple(sorted(affected)), (note, *extra))
    rule = shared_code_rule(path)
    if rule is not None:
        members = set(catalog.family_engines.get(rule.family, ()))
        if members:
            affected, extra = _expand_cross_consumers(path, members, catalog)
            return FileImpact(
                path,
                f"family:{rule.family}",
                (),
                tuple(sorted(affected)),
                (
                    f"family-wide rule {rule.category} escalates to all {rule.family} engines",
                    *extra,
                ),
            )
    return None


def classify_changed_path(
    path: str,
    catalog: RouteCatalog,
    *,
    plan_engine_resolver: Mapping[str, tuple[tuple[str, ...] | None, str | None]] | None = None,
) -> FileImpact:
    """Classify one changed repository-relative path with fail-closed escalation."""

    if _is_isolated_non_engine(path):
        return FileImpact(path, "non_engine_isolated", (), (), ("isolated docs or TUI subtree",))
    scoped = _match_scoped_impact(path, catalog, plan_engine_resolver)
    if scoped is not None:
        return scoped
    family = _match_family_impact(path, catalog)
    if family is not None:
        return family
    return FileImpact(
        path,
        "global_or_unknown",
        (),
        catalog.all_engines,
        ("global or unclassified dependency: fail-closed escalation to all engines and routes",),
    )


def _validate_utc_timestamp(value: str) -> str:
    if _UTC_TIMESTAMP_RE.fullmatch(value) is None:
        raise AffectedRoutesError(
            f"invalid UTC ISO-8601 timestamp (expected YYYY-MM-DDTHH:MM:SSZ): {value!r}"
        )
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%S%z")
    except ValueError as error:
        raise AffectedRoutesError(f"invalid calendar UTC timestamp: {value!r}") from error
    return value


def compute_affected_routes(
    repository_root: Path,
    base_ref: str,
    head_ref: str,
    *,
    recorded_at: str | None = None,
) -> AffectedRoutesReport:
    """Diff two frozen Git tips and compute all changed engines and consuming benchmark routes."""

    root = repository_root.resolve(strict=True)
    date = (
        _validate_utc_timestamp(recorded_at)
        if recorded_at is not None
        else datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    base_commit = resolve_commit(root, base_ref)
    head_commit = resolve_commit(root, head_ref)
    catalog = load_route_catalog(root, head_commit)
    raw_diff = git_text(root, "diff", "--name-only", "--no-renames", "-z", base_commit, head_commit)
    changed_files = tuple(sorted(name for name in raw_diff.split("\0") if name))
    valid_engines = frozenset(catalog.all_engines)
    plan_engines: dict[str, tuple[tuple[str, ...] | None, str | None]] = {
        path: _resolve_plan_engines(root, base_commit, head_commit, path, valid_engines)
        for path in changed_files
        if path.startswith("benchmarks/plans/") and path.endswith(".json")
    }
    impacts = tuple(
        classify_changed_path(path, catalog, plan_engine_resolver=plan_engines)
        for path in changed_files
    )
    triggers = tuple(impact.path for impact in impacts if impact.scope == "global_or_unknown")
    escalated = bool(triggers)
    direct = tuple(sorted({eng for impact in impacts for eng in impact.direct_engines}))
    affected = (
        catalog.all_engines
        if escalated
        else tuple(sorted({eng for impact in impacts for eng in impact.affected_engines}))
    )
    affected_set = set(affected)
    routes = tuple(route for route in catalog.routes if route.engine_id in affected_set)
    return AffectedRoutesReport(
        date=date,
        base_commit=base_commit,
        head_commit=head_commit,
        changed_files=changed_files,
        changed_engines=direct,
        affected_engines=affected,
        affected_routes=routes,
        escalated_to_all=escalated,
        escalation_triggers=triggers,
        file_impacts=impacts,
    )


def _render_text(report: AffectedRoutesReport) -> str:
    lines = [
        f"date: {report.date}",
        f"base_commit: {report.base_commit}",
        f"head_commit: {report.head_commit}",
        f"changed_files: {len(report.changed_files)}",
        f"escalated_to_all: {str(report.escalated_to_all).lower()}",
        f"changed_engines ({len(report.changed_engines)}): "
        + (", ".join(report.changed_engines) or "none"),
        f"affected_engines ({len(report.affected_engines)}): "
        + (", ".join(report.affected_engines) or "none"),
        f"affected_routes ({len(report.affected_routes)}):",
        *(f"  - {route.route_key()} ({route.name})" for route in report.affected_routes),
    ]
    if report.file_impacts:
        lines.append(f"file_reasons ({len(report.file_impacts)}):")
        lines.extend(
            f"  - {impact.path} [{impact.scope}]: {'; '.join(impact.reasons)}"
            for impact in report.file_impacts
        )
    if report.escalation_triggers:
        lines.append(f"escalation_triggers ({len(report.escalation_triggers)}):")
        lines.extend(f"  - {trigger}" for trigger in report.escalation_triggers)
    return "\n".join(lines)


def _run_cli(arguments: argparse.Namespace) -> int:
    root = cast(Path, arguments.repository_root).resolve()
    report = compute_affected_routes(
        root,
        cast(str, arguments.base),
        cast(str, arguments.head),
        recorded_at=cast(str | None, arguments.date),
    )
    if cast(bool, arguments.json):
        print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    else:
        print(_render_text(report))
    return 0


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repository-root", type=Path, default=Path())
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--date", default=None)
    parser.add_argument("--json", action="store_true")


def register_commands(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    parser = commands.add_parser("affected-routes")
    _add_arguments(parser)
    parser.set_defaults(handler=_run_cli)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="affected-routes", description=__doc__)
    _add_arguments(parser)
    arguments = parser.parse_args(argv)
    try:
        return _run_cli(arguments)
    except AffectedRoutesError as error:
        print(f"affected-routes failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EXACT_REQUIREMENTS_FILES",
    "AffectedRoutesError",
    "AffectedRoutesReport",
    "BenchmarkRoute",
    "FileImpact",
    "RouteCatalog",
    "classify_changed_path",
    "compute_affected_routes",
    "load_route_catalog",
    "main",
    "register_commands",
]
