"""Read native command references and inspect selected checkout closures using stdlib."""

from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, NoReturn, cast

from . import strict_json
from .validation.rust_test_isolation import validate_rust_release_test_isolation
from .version_predicates import validate_family_tool_versions, validate_route_tool_scopes

SCHEMA = "kamerton.build-command/v1"
MANDATORY_SHARED_COMPONENT_KINDS: Mapping[str, str] = MappingProxyType(
    {
        "benchmark_tui": "interpreted",
        "canonical_reference": "interpreted",
        "docs_site": "interpreted",
        "hardware_limits_native": "compiled",
        "quality_tools": "interpreted",
        "smoke_harness": "interpreted",
    }
)
MANDATORY_SHARED_COMPONENT_IDS: frozenset[str] = frozenset(MANDATORY_SHARED_COMPONENT_KINDS)


class BuildError(ValueError):
    """A user-visible failure with a stable command exit code."""

    def __init__(self, message: str, code: int = 3, data: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data or {}


@contextmanager
def _data_source(path: Path) -> Iterator[None]:
    try:
        yield
    except (KeyError, TypeError, IndexError) as error:
        raise BuildError(
            f"Invalid registry data in {path} ({type(error).__name__}): {error}; "
            "repair this file to match its schema.",
            2,
        ) from error


def read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise BuildError(f"Registry must be a regular file: {path}", 2)
    try:
        document = strict_json.load_unique_json(path)
    except strict_json.DuplicateJsonKeyError as error:
        raise BuildError(f"Duplicate registry field: {error}", 2) from error
    except strict_json.NonFiniteJsonError as error:
        raise BuildError(f"Non-finite registry value: {error}", 2) from error
    except strict_json.StrictJsonError as error:
        raise BuildError(
            f"Invalid registry JSON: {path}; repair its UTF-8 JSON syntax: {error}", 2
        ) from error
    if not isinstance(document, dict):
        raise BuildError(f"Registry must be an object: {path}", 2)
    return cast(dict[str, Any], document)


def contained(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise BuildError(f"Unsafe registered path: {relative}", 2)
    result = root / path
    if not result.resolve().is_relative_to(root.resolve()):
        raise BuildError(f"Registered path escapes checkout: {relative}", 2)
    return result


def _validate_component(root: Path, row: dict[str, Any], families: dict[str, Any]) -> None:
    contained(root, row["path"])
    for commands in row["gates"].values():
        for argv in commands:
            if (
                not isinstance(argv, list)
                or not argv
                or not all(isinstance(arg, str) and arg for arg in argv)
            ):
                raise BuildError("Registered commands must be nonempty literal argv.", 2)
    _validate_shared_gpu_free_mark(row)
    if "development" not in row:
        return
    development = row["development"]
    if set(development) - OPTIONAL_DEVELOPMENT_FIELDS != {"family", "route", "runtime_lock"}:
        raise BuildError("Engine development fields differ.", 2)
    if development["route"] not in {"cpu", "gpu", "mixed"}:
        raise BuildError("Unknown registered gate route scope.", 2)
    _validate_command_routes(row, development)
    _validate_standalone_cpu_gates(row, development)
    _validate_gpu_free_mark(row, development)
    _validate_gpu_time_limit(row, development)
    if development["runtime_lock"] is not None:
        contained(root, development["runtime_lock"])
    if development["family"] not in families:
        raise BuildError(f"Unknown adapter family: {development['family']}", 2)


# Optional fields of a row's development entry.
OPTIONAL_DEVELOPMENT_FIELDS = frozenset(
    {"command_routes", "proven_gpu_free", "gpu_time_limit_seconds", "standalone_cpu_gates"}
)


def _validate_shared_gpu_free_mark(row: dict[str, Any]) -> None:
    """Only a shared row without development may carry top-level proven_gpu_free (plain true)."""
    if "proven_gpu_free" not in row:
        return
    if "development" in row:
        raise BuildError(
            f"{row['component_id']}: engine rows place proven_gpu_free inside development.", 2
        )
    if row["proven_gpu_free"] is not True:
        raise BuildError(f"{row['component_id']}: proven_gpu_free is true or absent.", 2)


def _validate_gpu_free_mark(row: dict[str, Any], development: dict[str, Any]) -> None:
    """Only a CPU row can be marked proven GPU-free; the mark is a plain true, never a guess.

    A row without the mark takes the GPU authority around every command, which is always safe.
    """
    if "proven_gpu_free" not in development:
        return
    if development["proven_gpu_free"] is not True:
        raise BuildError(f"{row['component_id']}: proven_gpu_free is true or absent.", 2)
    if development["route"] != "cpu":
        raise BuildError(f"{row['component_id']}: only a cpu row can be proven GPU-free.", 2)


def _validate_gpu_time_limit(row: dict[str, Any], development: dict[str, Any]) -> None:
    """A row may carry its own limit, in seconds, for a command that holds the GPU authority."""
    limit = development.get("gpu_time_limit_seconds")
    if "gpu_time_limit_seconds" not in development:
        return
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not 0 < limit < math.inf:
        raise BuildError(
            f"{row['component_id']}: gpu_time_limit_seconds is a positive finite number.", 2
        )


# Availability to CPU/GPU routes is distinct from device use: shared preparation can be GPU-free.
COMMAND_ROUTES = frozenset({"cpu", "gpu", "both", "both_gpu_free"})


def _validate_command_routes(row: dict[str, Any], development: dict[str, Any]) -> None:
    """A mixed row may split its gates: each registered command runs on the CPU route, the GPU
    route, or both.

    The split names a route for every command of every gate, in registry order, so the CPU part and
    the GPU part together are exactly the registered commands. A command a GPU run depends on, such
    as its build, is declared "both", so --route gpu never runs against a stale or missing build. A
    CPU-only preparation needed by either route uses "both_gpu_free"; an unmarked "both" command
    keeps its conservative device authority. A row that declares no split stays unfilterable.
    """
    if "command_routes" not in development:
        return
    routes = development["command_routes"]
    identifier = row["component_id"]
    if development["route"] != "mixed":
        raise BuildError(f"{identifier}: only a mixed row declares command routes.", 2)
    if not isinstance(routes, dict) or set(routes) != set(row["gates"]):
        raise BuildError(f"{identifier}: command routes must name every registered gate.", 2)
    for gate, commands in row["gates"].items():
        declared = routes[gate]
        if (
            not isinstance(declared, list)
            or len(declared) != len(commands)
            or not all(route in COMMAND_ROUTES for route in declared)
        ):
            raise BuildError(
                f"{identifier}: command routes for {gate} must give cpu, gpu, both or "
                "both_gpu_free per command.",
                2,
            )
    if not {"cpu", "gpu"} <= {route for declared in routes.values() for route in declared}:
        raise BuildError(f"{identifier}: a split mixed row has both cpu and gpu commands.", 2)


def _validate_standalone_cpu_gates(row: dict[str, Any], development: dict[str, Any]) -> None:
    """Validate optional standalone CPU-only recipes declared outside ordinary gates."""
    if "standalone_cpu_gates" not in development:
        return
    standalone = development["standalone_cpu_gates"]
    identifier = row["component_id"]
    if development["route"] != "mixed":
        raise BuildError(f"{identifier}: only a mixed row declares standalone CPU gates.", 2)
    if (
        not isinstance(standalone, dict)
        or not standalone
        or not set(standalone) <= set(row["gates"])
    ):
        raise BuildError(
            f"{identifier}: standalone_cpu_gates must be a nonempty subset of registered gates.", 2
        )
    if "command_routes" not in development and set(standalone) != set(row["gates"]):
        raise BuildError(
            f"{identifier}: standalone_cpu_gates without command_routes must name every "
            "registered gate.",
            2,
        )
    for gate, commands in standalone.items():
        if not isinstance(commands, list) or not commands:
            raise BuildError(
                f"{identifier}: standalone_cpu_gates.{gate} must be a nonempty command list.", 2
            )
        for argv in commands:
            if (
                not isinstance(argv, list)
                or not argv
                or not all(isinstance(arg, str) and arg for arg in argv)
            ):
                raise BuildError(
                    f"{identifier}: standalone_cpu_gates.{gate} commands must be nonempty argv.", 2
                )


def _family_error(root: Path, family: object, field: str) -> NoReturn:
    raise BuildError(
        f"Invalid frontdoor family {family!r} field {field} in {root / 'spec/quality-gates.json'}; "
        "repair this file to match its schema.",
        2,
    )


def _validate_tool_versions(root: Path, family: str, metadata: dict[str, Any]) -> None:
    validate_family_tool_versions(metadata, lambda field: _family_error(root, family, field))


def _validate_family(root: Path, family: object, metadata: object) -> None:
    if not isinstance(family, str) or not family or not isinstance(metadata, dict):
        _family_error(root, family, "family record")
    for field in ("pin", "pin_format", "telemetry"):
        if not isinstance(metadata.get(field), str) or not metadata[field]:
            _family_error(root, family, field)
    if metadata["pin_format"] not in {"text", "dotnet", "rust", "julia", "cmake", "mojo"}:
        _family_error(root, family, "pin_format")
    contained(root, metadata["pin"])
    for field in ("shared_dependencies", "probe", "tools"):
        value = metadata.get(field)
        if (
            not isinstance(value, list)
            or (field == "probe" and not value)
            or not all(isinstance(item, str) and item for item in value)
        ):
            _family_error(root, family, field)
    for dependency in metadata["shared_dependencies"]:
        contained(root, dependency)
    _validate_tool_versions(root, family, metadata)


def _validate_families(root: Path, families: object) -> None:
    if not isinstance(families, dict) or not families:
        _family_error(root, "<families>", "families")
    for family, metadata in families.items():
        _validate_family(root, family, metadata)


def _declared_anchor_folders(root: Path) -> dict[str, str] | None:
    """Read declared Python comparison-anchor folders from stdlib JSON when the layout exists."""
    layout_path = root / "spec/python-package-layout.json"
    if not layout_path.exists() and not layout_path.is_symlink():
        return None
    layout = read_json(layout_path)
    raw_anchors = layout.get("comparison_anchors", [])
    if not isinstance(raw_anchors, list):
        raise BuildError("Python comparison_anchors declaration must be a list.", 2)
    anchors: dict[str, str] = {}
    for entry in raw_anchors:
        if not isinstance(entry, dict):
            raise BuildError("Python comparison anchor entry must be an object.", 2)
        anchor_id = entry.get("anchor_id")
        package = entry.get("package")
        production_root = package.get("production_root") if isinstance(package, dict) else None
        if (
            not isinstance(anchor_id, str)
            or not anchor_id
            or anchor_id in anchors
            or not isinstance(production_root, str)
        ):
            raise BuildError("Python comparison anchor identity is invalid or duplicated.", 2)
        parts = PurePosixPath(production_root).parts
        if not parts[2:] or parts[:2] != ("src", "python"):
            raise BuildError("Python comparison anchor root must stay under src/python.", 2)
        anchors[anchor_id] = PurePosixPath("src", "python", parts[2]).as_posix()
    return anchors


def _validate_declared_anchors(
    root: Path,
    by_id: dict[str, dict[str, Any]],
    engines: set[str],
    shared_set: set[Any],
) -> None:
    anchors = _declared_anchor_folders(root)
    if anchors is None:
        return
    anchor_ids = frozenset(anchors)
    if anchor_ids & engines:
        raise BuildError("Comparison anchor collides with registered engine ID.", 2)
    if anchor_ids & MANDATORY_SHARED_COMPONENT_IDS:
        raise BuildError("Comparison anchor collides with mandatory shared component ID.", 2)
    if shared_set != MANDATORY_SHARED_COMPONENT_IDS | anchor_ids:
        raise BuildError(
            "Shared component census differs from mandatory shared tools and anchors.", 2
        )
    for anchor_id, expected_path in anchors.items():
        row = by_id[anchor_id]
        if row.get("kind") != "interpreted" or row.get("path") != expected_path:
            raise BuildError(
                f"Comparison anchor {anchor_id!r} must be interpreted at {expected_path!r}.", 2
            )


def _validate_shared_and_anchor_census(
    root: Path,
    components: tuple[dict[str, Any], ...],
    engines: set[str],
    shared: list[Any],
) -> None:
    identifiers = {row["component_id"] for row in components}
    shared_set = set(shared)
    if not shared_set <= identifiers:
        raise BuildError("Unknown shared component reference.", 2)
    if len(shared) != len(shared_set) or shared_set != identifiers - engines:
        raise BuildError("Shared component census is incomplete/duplicated; repair registry.", 2)
    if MANDATORY_SHARED_COMPONENT_IDS - shared_set:
        raise BuildError(
            "Shared component census is missing mandatory shared components; repair registry.", 2
        )
    by_id = {row["component_id"]: row for row in components}
    _validate_declared_anchors(root, by_id, engines, shared_set)
    for component_id, expected_kind in MANDATORY_SHARED_COMPONENT_KINDS.items():
        if by_id[component_id].get("kind") != expected_kind:
            raise BuildError(
                f"Mandatory shared component {component_id!r} must use kind {expected_kind!r}.",
                2,
            )


@dataclass(frozen=True)
class Registry:
    root: Path
    components: tuple[dict[str, Any], ...]
    configuration: dict[str, Any]

    @classmethod
    def load(cls, root: Path) -> Registry:
        with _data_source(root / "spec/quality-gates.json"):
            return cls._load(root)

    @classmethod
    def _load(cls, root: Path) -> Registry:
        document = read_json(root / "spec/quality-gates.json")
        configuration = document["frontdoor"]
        if set(configuration) != {"schema", "shared_components", "families"}:
            raise BuildError("Build registry fields differ; use the matching schema.", 2)
        if configuration["schema"] != "kamerton.build-registry/v1":
            raise BuildError("Unsupported build registry schema; use matching checkout tools.", 2)
        _validate_families(root, configuration["families"])
        components = tuple(document["components"])
        engine_path = root / "spec/engines.json"
        with _data_source(engine_path):
            engines = {row["engine_id"] for row in read_json(engine_path)["engines"]}
        selected = {row["component_id"] for row in components if "development" in row}
        if selected != engines:
            raise BuildError("Build registry and engine census differ; regenerate after repair.", 2)
        if len({row["component_id"] for row in components}) != len(components):
            raise BuildError("Duplicate component ID.", 2)
        for row in components:
            _validate_component(root, row, configuration["families"])
        validate_route_tool_scopes(
            configuration["families"],
            components,
            lambda family, field: _family_error(root, family, field),
        )
        validate_rust_release_test_isolation(components, error_type=lambda msg: BuildError(msg, 2))
        shared = configuration["shared_components"]
        _validate_shared_and_anchor_census(root, components, engines, shared)
        return cls(root, components, configuration)

    def select(self, family: str | None, engine: str | None) -> tuple[dict[str, Any], ...]:
        rows = tuple(row for row in self.components if "development" in row)
        if family is not None:
            if family not in self.configuration["families"]:
                raise BuildError(f"Unknown family {family}; use list.", 2)
            rows = tuple(row for row in rows if row["development"]["family"] == family)
        if engine is not None:
            rows = tuple(row for row in rows if row["component_id"] == engine)
            if not rows:
                raise BuildError(
                    f"Unknown engine or family/engine mismatch: {engine}; use list.", 2
                )
        return rows

    def shared_rows(self) -> tuple[dict[str, Any], ...]:
        shared = set(self.configuration["shared_components"])
        return tuple(row for row in self.components if row["component_id"] in shared)

    def rows_with_shared(self, rows: tuple[dict[str, Any], ...]) -> tuple[dict[str, Any], ...]:
        present = {row["component_id"] for row in rows}
        return rows + tuple(row for row in self.shared_rows() if row["component_id"] not in present)

    def require_checkout(self, rows: tuple[dict[str, Any], ...]) -> None:
        absent = [row["path"] for row in rows if not contained(self.root, row["path"]).is_dir()]
        if absent:
            raise BuildError(f"not_checked_out: {', '.join(absent)}; expand sparse checkout.", 6)

    def version(self, family: str) -> str:
        metadata = self.configuration["families"][family]
        path = contained(self.root, metadata["pin"])
        text = path.read_text()
        kind = metadata["pin_format"]
        if kind == "text":
            return text.strip()
        if kind == "dotnet":
            with _data_source(path):
                return str(read_json(path)["sdk"]["version"])
        if kind in {"rust", "julia"}:
            with _data_source(path):
                data = tomllib.loads(text)
                return str(
                    data["toolchain"]["channel"]
                    if kind == "rust"
                    else data["compat"]["julia"].lstrip("=")
                )
        pattern = {
            "cmake": r"cmake_minimum_required\(VERSION ([\d.]+)",
            "mojo": r"EXPECTED_MOJO_VERSION := Mojo (.+)",
        }[kind]
        found = re.search(pattern, text)
        if found is None:
            raise BuildError(f"Cannot read native toolchain requirement: {path}", 2)
        return found[1]

    def closure(self, family: str) -> tuple[str, ...]:
        rows = self.select(family, None)
        owners = {"engine:" + row["component_id"] for row in rows}
        paths = {
            "spec",
            "requirements",
            "tools/quality",
            "tools/test-harness",
            "canonical-reference",
            "tests/conformance",
            *(row["path"] for row in rows),
        }
        dependencies = self.configuration["families"][family]["shared_dependencies"]
        files: set[Path] = set()
        suffixes = {
            ".py",
            ".rs",
            ".cs",
            ".jl",
            ".cpp",
            ".hpp",
            ".c",
            ".h",
            ".toml",
            ".json",
            ".lock",
            ".mk",
            ".txt",
            ".props",
            ".targets",
            ".slnx",
        }

        def include(relative: str) -> None:
            path = contained(self.root, relative).relative_to(self.root)
            if path.suffix in suffixes or path.name == "Makefile":
                files.add(path)
            else:
                paths.add(path.as_posix())

        for dependency in dependencies:
            include(dependency)
        ownership_path = self.root / "spec/source-ownership.json"
        with _data_source(ownership_path):
            for row in read_json(ownership_path)["entries"]:
                if row["owner"] in owners and not row["path"].startswith("docs/evidence"):
                    include(row["path"])
        # Cone mode includes parent files of selected directories automatically.
        for path in files:
            if not any(Path(selected).is_relative_to(path.parent) for selected in paths):
                paths.add(path.parent.as_posix())
        return tuple(
            sorted(
                path
                for path in paths
                if path != "."
                and not any(
                    Path(path).is_relative_to(Path(parent)) for parent in paths if parent != path
                )
            )
        )

    def inventory(self, rows: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
        return [
            {
                "engine": row["component_id"],
                "family": row["development"]["family"],
                "route_scope": row["development"]["route"],
                "command_routes": row["development"].get("command_routes"),
                "proven_gpu_free": row["development"].get("proven_gpu_free", False),
                "path": row["path"],
                "checkout": "present"
                if contained(self.root, row["path"]).is_dir()
                else "not_checked_out",
                "gates": row["gates"],
            }
            for row in rows
        ]
