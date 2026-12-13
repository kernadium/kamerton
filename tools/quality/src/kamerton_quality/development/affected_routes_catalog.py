"""Frozen Git inspection and benchmark route catalog models for Q6 affected-routes."""

from __future__ import annotations

import importlib
import json
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from kamerton_build import shared_tools
from kamerton_smoke.envelope import (
    ENGINE_DOCUMENTATION_FIELDS,
    SmokeError,
    parse_json_object,
)

from ..gate_registry import RegistryError

if TYPE_CHECKING:
    from kamerton_benchmark.preview.comparison_anchors import ComparisonAnchor

_ENGINES_PATH = "spec/engines.json"
_ROUTES_PATH = "benchmarks/route-names.json"
_ANCHORS_PATH = "benchmarks/comparison-anchors.json"
_KNOWN_FAMILIES = frozenset({"cpp", "dotnet", "julia", "mojo", "python", "rust"})
_FAMILY_ALIASES: Mapping[str, str] = {
    ".NET": "dotnet",
    "C++": "cpp",
    "Julia": "julia",
    "Mojo": "mojo",
    "Python": "python",
    "Rust": "rust",
}


class AffectedRoutesError(ValueError):
    """Raised when Git tips or authoritative route metadata cannot be resolved."""


@dataclass(frozen=True, slots=True)
class BenchmarkRoute:
    engine_id: str
    backend_id: str
    family: str
    name: str
    device: str
    execution_mode: str | None = None
    is_anchor: bool = False

    def route_key(self) -> str:
        mode = f"/{self.execution_mode}" if self.execution_mode else ""
        return f"{self.engine_id}:{self.backend_id}:{self.device}{mode}"

    def as_dict(self) -> dict[str, object]:
        return {
            "backend_id": self.backend_id,
            "device": self.device,
            "engine_id": self.engine_id,
            "execution_mode": self.execution_mode,
            "family": self.family,
            "is_anchor": self.is_anchor,
            "name": self.name,
            "route_key": self.route_key(),
        }


@dataclass(frozen=True, slots=True)
class RouteCatalog:
    engines: tuple[str, ...]
    anchor_engines: tuple[str, ...]
    family_engines: Mapping[str, tuple[str, ...]]
    routes: tuple[BenchmarkRoute, ...]

    @property
    def all_engines(self) -> tuple[str, ...]:
        return tuple(sorted({*self.engines, *self.anchor_engines}))


@dataclass(frozen=True, slots=True)
class FileImpact:
    path: str
    scope: str
    direct_engines: tuple[str, ...]
    affected_engines: tuple[str, ...]
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "affected_engines": list(self.affected_engines),
            "direct_engines": list(self.direct_engines),
            "path": self.path,
            "reasons": list(self.reasons),
            "scope": self.scope,
        }


@dataclass(frozen=True, slots=True)
class AffectedRoutesReport:
    date: str
    base_commit: str
    head_commit: str
    changed_files: tuple[str, ...]
    changed_engines: tuple[str, ...]
    affected_engines: tuple[str, ...]
    affected_routes: tuple[BenchmarkRoute, ...]
    escalated_to_all: bool
    escalation_triggers: tuple[str, ...]
    file_impacts: tuple[FileImpact, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "affected_engines": list(self.affected_engines),
            "affected_routes": [route.as_dict() for route in self.affected_routes],
            "base_commit": self.base_commit,
            "changed_engines": list(self.changed_engines),
            "changed_files": list(self.changed_files),
            "date": self.date,
            "escalated_to_all": self.escalated_to_all,
            "escalation_triggers": list(self.escalation_triggers),
            "file_impacts": [impact.as_dict() for impact in self.file_impacts],
            "head_commit": self.head_commit,
        }


def _git_bytes(repository_root: Path, *arguments: str) -> bytes:
    try:
        completed = subprocess.run(
            [shared_tools.git_executable(repository_root), "-C", str(repository_root), *arguments],
            capture_output=True,
            check=False,
        )
    except (OSError, RegistryError) as error:
        raise AffectedRoutesError(f"git {' '.join(arguments)} failed: {error}") from error
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise AffectedRoutesError(f"git {' '.join(arguments)} failed: {detail or 'unknown error'}")
    return completed.stdout


def git_text(repository_root: Path, *arguments: str) -> str:
    raw = _git_bytes(repository_root, *arguments)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise AffectedRoutesError(f"non-UTF-8 git output for {' '.join(arguments)}") from error


def resolve_commit(repository_root: Path, ref: str) -> str:
    if not ref or ref.strip() != ref:
        raise AffectedRoutesError(f"invalid Git ref: {ref!r}")
    return git_text(repository_root, "rev-parse", "--verify", f"{ref}^{{commit}}").strip()


def path_exists_at_commit(repository_root: Path, commit: str, relative: str) -> bool:
    return bool(git_text(repository_root, "ls-tree", "-z", commit, "--", relative))


def load_json_at_commit(repository_root: Path, commit: str, relative: str) -> Mapping[str, object]:
    text = git_text(repository_root, "show", f"{commit}:{relative}")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as error:
        raise AffectedRoutesError(f"invalid JSON at {commit}:{relative}: {error}") from error
    if not isinstance(parsed, dict):
        raise AffectedRoutesError(f"expected JSON object at {commit}:{relative}")
    return cast(Mapping[str, object], parsed)


def _engine_family(engine_id: str) -> str:
    prefix = engine_id.split("_", 1)[0]
    if prefix in _KNOWN_FAMILIES:
        return prefix
    raise AffectedRoutesError(f"cannot determine family for engine {engine_id!r}")


def _routes_from_anchors(
    anchors: tuple[ComparisonAnchor, ...],
) -> tuple[tuple[str, ...], list[BenchmarkRoute]]:
    anchor_engines = tuple(sorted(anchor.engine_id for anchor in anchors))
    routes: list[BenchmarkRoute] = []
    for anchor in anchors:
        device_modes = sorted(
            {
                ("GPU" if cfg.target_id == "rocm" else "CPU", cfg.execution_mode)
                for cfg in anchor.configurations
            }
        )
        routes.extend(
            BenchmarkRoute(
                engine_id=anchor.engine_id,
                backend_id=anchor.backend_id,
                family=_engine_family(anchor.engine_id),
                name=f"{anchor.name} (comparison anchor)",
                device=device,
                execution_mode=mode,
                is_anchor=True,
            )
            for device, mode in device_modes
        )
    return anchor_engines, routes


def _validate_catalog_consistency(
    engines: tuple[str, ...],
    anchor_engines: tuple[str, ...],
    registered_routes: list[BenchmarkRoute],
) -> None:
    engine_set = set(engines)
    anchor_set = set(anchor_engines)
    overlap = sorted(engine_set & anchor_set)
    if overlap:
        raise AffectedRoutesError(f"engines and comparison anchors overlap: {overlap}")
    route_engines = {route.engine_id for route in registered_routes}
    unregistered = sorted(route_engines - engine_set)
    if unregistered:
        raise AffectedRoutesError(
            f"benchmarks/route-names.json references engine(s) absent from spec/engines.json: "
            f"{unregistered}"
        )
    missing_routes = sorted(engine_set - route_engines)
    if missing_routes:
        raise AffectedRoutesError(
            f"spec/engines.json declares engine(s) missing from benchmarks/route-names.json: "
            f"{missing_routes}"
        )


def _parse_frozen_engines(payload: bytes) -> tuple[str, ...]:
    document = parse_json_object(payload, "engine registry")
    if set(document) != {"engines"} or not isinstance(document["engines"], list):
        raise AffectedRoutesError("engine registry fields differ or engines must be an array")
    identifiers: list[str] = []
    for row in document["engines"]:
        if not isinstance(row, dict) or set(row) != {"engine_id", "status", "documentation"}:
            raise AffectedRoutesError("engine registry row fields differ")
        if row["status"] not in ("preview", "accepted"):
            raise AffectedRoutesError("engine registry status must be preview or accepted")
        docs = row["documentation"]
        if not isinstance(docs, dict) or set(docs) != set(ENGINE_DOCUMENTATION_FIELDS):
            raise AffectedRoutesError("engine documentation fields differ")
        engine_id = row["engine_id"]
        if not isinstance(engine_id, str) or not engine_id or "\0" in engine_id:
            raise AffectedRoutesError("engine_id must be a nonempty NUL-free string")
        identifiers.append(engine_id)
    if (
        not identifiers
        or len(identifiers) != len(set(identifiers))
        or identifiers != sorted(identifiers)
    ):
        raise AffectedRoutesError(
            "engine registry identifiers must be nonempty, unique, and sorted"
        )
    return tuple(identifiers)


def _materialize_frozen_catalog_blobs(
    repository_root: Path, commit: str, destination: Path
) -> bytes:
    engines_payload = _git_bytes(repository_root, "show", f"{commit}:{_ENGINES_PATH}")
    for relative in (_ROUTES_PATH, _ANCHORS_PATH):
        payload = _git_bytes(repository_root, "show", f"{commit}:{relative}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    return engines_payload


def _load_frozen_routes_and_anchors(
    snapshot: Path,
) -> tuple[tuple[dict[str, str], ...], tuple[ComparisonAnchor, ...]]:
    jsonio = importlib.import_module("kamerton_benchmark.jsonio")
    anchors_module = importlib.import_module("kamerton_benchmark.preview.comparison_anchors")
    routes_module = importlib.import_module("kamerton_benchmark.preview.preview_routes")
    benchmark_error = cast(type[Exception], jsonio.BenchmarkError)
    load_routes = cast(
        Callable[[Path], tuple[tuple[dict[str, str], ...], list[str]]],
        routes_module.load_route_name_records,
    )
    load_anchors = cast(
        "Callable[[Path], tuple[ComparisonAnchor, ...]]",
        anchors_module.load_comparison_anchors,
    )
    try:
        route_records, _families = load_routes(snapshot)
        anchors = load_anchors(snapshot)
    except benchmark_error as error:
        code = getattr(error, "code", "BENCH_ERROR")
        raise AffectedRoutesError(f"{code}: {error}") from error
    return route_records, anchors


def load_route_catalog(repository_root: Path, commit: str) -> RouteCatalog:
    """Validate frozen commit blobs with the standard engine, route, and anchor readers."""

    with tempfile.TemporaryDirectory(prefix="kamerton-affected-routes-") as temporary:
        snapshot = Path(temporary)
        engines_payload = _materialize_frozen_catalog_blobs(repository_root, commit, snapshot)
        try:
            engines = _parse_frozen_engines(engines_payload)
            route_records, anchors = _load_frozen_routes_and_anchors(snapshot)
        except AffectedRoutesError as error:
            raise AffectedRoutesError(
                f"invalid frozen route catalog at {commit}: {error}"
            ) from error
        except (SmokeError, ValueError, OSError) as error:
            raise AffectedRoutesError(
                f"invalid frozen route catalog at {commit}: {error}"
            ) from error
    registered_routes = [
        BenchmarkRoute(
            engine_id=record["engine_id"],
            backend_id=record["backend_id"],
            family=_FAMILY_ALIASES.get(record["family"], record["family"].lower()),
            name=record["name"],
            device=record["device"],
            execution_mode=record.get("execution_mode"),
        )
        for record in route_records
    ]
    anchor_engines, anchor_routes = _routes_from_anchors(anchors)
    _validate_catalog_consistency(engines, anchor_engines, registered_routes)
    routes = [*registered_routes, *anchor_routes]
    by_family: dict[str, list[str]] = {}
    for engine_id in sorted({*engines, *anchor_engines}):
        by_family.setdefault(_engine_family(engine_id), []).append(engine_id)
    return RouteCatalog(
        engines=engines,
        anchor_engines=anchor_engines,
        family_engines={family: tuple(items) for family, items in by_family.items()},
        routes=tuple(sorted(routes, key=lambda item: item.route_key())),
    )


__all__ = [
    "AffectedRoutesError",
    "AffectedRoutesReport",
    "BenchmarkRoute",
    "FileImpact",
    "RouteCatalog",
    "git_text",
    "load_json_at_commit",
    "load_route_catalog",
    "path_exists_at_commit",
    "resolve_commit",
]
