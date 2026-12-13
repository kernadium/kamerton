"""Closed .NET ordinary-protocol adapters; no numerical or measurement policy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
)


@dataclass(frozen=True, slots=True)
class DotnetAdapter:
    engine_id: str
    backend_id: str
    provider_id: str
    assembly_name: str
    assembly_field: str

    @property
    def executable_name(self) -> str:
        return "kamerton-engine-" + self.engine_id

    @property
    def provider_route(self) -> str:
        return ".".join((self.engine_id, self.backend_id, self.provider_id))


_ADAPTERS = (
    DotnetAdapter(
        "dotnet_educational",
        "cpu_scalar",
        "project_owned_scalar",
        "Kamerton.Educational.dll",
        "educational_assembly_sha256",
    ),
    DotnetAdapter(
        "dotnet_optimized",
        "cpu_simd",
        "project_owned_simd",
        "Kamerton.Optimized.dll",
        "optimized_assembly_sha256",
    ),
)


def is_dotnet_engine(engine_id: str) -> bool:
    return any(adapter.engine_id == engine_id for adapter in _ADAPTERS)


def dotnet_adapter(engine_id: str) -> DotnetAdapter:
    """Select only an existing registered .NET engine, never an inferred backend."""
    for adapter in _ADAPTERS:
        if adapter.engine_id == engine_id:
            return adapter
    raise BenchmarkError("BENCH_ENGINE_LAYOUT", "ordinary adapter is not a registered .NET engine")


def resolve_executable(
    repository_root: Path,
    layout: JsonObject,
    engine_id: str,
    backend_id: str,
    execution: JsonObject | None = None,
) -> tuple[Path, Path, str]:
    """Use the current v2 family locator's exact row and declared project; no fallback search."""
    adapter = dotnet_adapter(engine_id)
    if layout.get("schema") != "kamerton.dotnet-package-layout/v1":
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "current .NET family layout schema differs")
    rows = [
        require_object(row, "layout engine")
        for row in require_array(layout.get("engines"), "layout engines")
    ]
    selected = [row for row in rows if row.get("engine_id") == engine_id]
    if (
        len(selected) != 1
        or selected[0].get("backend_id") != backend_id
        or backend_id != adapter.backend_id
    ):
        raise BenchmarkError(
            "BENCH_ENGINE_LAYOUT", "exact .NET engine/backend row is absent or ambiguous"
        )
    row = selected[0]
    if row.get("provider_id") != adapter.provider_id:
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "declared .NET provider differs")
    if execution is not None and any(
        row.get(field) != execution.get(field)
        for field in ("backend_id", "provider_id", "configuration_id")
    ):
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "declared .NET execution differs")
    executable = require_object(row["executable"], "layout executable")
    require_exact_fields(
        executable, frozenset({"name", "project_id", "project_path"}), "layout executable"
    )
    if executable.get("name") != adapter.executable_name:
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "canonical .NET executable name differs")
    project_relative = require_string(executable.get("project_path"), "project path")
    project = repository_root / project_relative
    if project.is_symlink() or not project.is_file():
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "registered engine project is unavailable")
    try:
        project.resolve(strict=True).relative_to(repository_root.resolve(strict=True))
    except (OSError, ValueError) as error:
        raise BenchmarkError(
            "BENCH_ENGINE_LAYOUT", "registered project escapes repository"
        ) from error
    sdk = require_object(layout["sdk"], "layout sdk")
    framework = require_string(sdk.get("target_framework"), "target framework")
    output = repository_root / "build/dotnet/bin" / project.parent.name / "Release" / framework
    return (
        output / adapter.executable_name,
        output,
        require_string(sdk.get("version"), "SDK version"),
    )
