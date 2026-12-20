"""Read-only native toolchain diagnostics; never install or change telemetry."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adapters import cpp, load
from .prerequisites import host_prerequisites
from .registry import BuildError, Registry
from .version_predicates import (
    EffectiveToolVersions,
    effective_tool_versions,
    family_predicate,
    match_probe_output,
)

# Variables a component's rows need before configure can find their packages, with what to set.
# The Kokkos rows find Kokkos through the standard CMake package variable, never a fixed prefix.
_REQUIRED_ENVIRONMENT = {
    "cpp_kokkos": {"Kokkos_ROOT": "the Kokkos install prefix that CMake finds Kokkos under"},
}
# Family tools that only some components' registered gates run. A tool listed here is required only
# when one of these components is selected; a family pulled in as another family's shared
# dependency (Mojo links a Rust crate) needs none of them. The browser runs the WebAssembly tests
# of these two components (src/rust/wasm/driver/check-browser.mjs).
_COMPONENT_TOOLS = {
    "rust_educational": frozenset({"chromium-browser"}),
    "rust_optimized": frozenset({"chromium-browser"}),
}
NOT_RELEASE_ELIGIBILITY = "not_release_evidence"


def _unneeded_tools(selected: tuple[dict[str, Any], ...]) -> frozenset[str]:
    """Component-scoped tools that no selected row needs."""
    scoped = frozenset().union(*_COMPONENT_TOOLS.values())
    needed = frozenset().union(
        *(_COMPONENT_TOOLS.get(row["component_id"], frozenset()) for row in selected)
    )
    return scoped - needed


def _probe(argv: list[str], root: str) -> tuple[bool, str]:
    if shutil.which(argv[0]) is None:
        return False, f"Missing {argv[0]}; install the pinned native toolchain."
    try:
        result = subprocess.run(
            argv,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            env={**os.environ, "RUSTUP_AUTO_INSTALL": "0", "PIP_NO_INDEX": "1"},
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, str(error)
    text = result.stdout.strip() or result.stderr.strip()
    return result.returncode == 0, text


def _required_families(registry: Registry, rows: tuple[dict[str, Any], ...]) -> list[str]:
    """Include toolchains whose pins live in a requested family's shared dependencies."""
    requested = {row["development"]["family"] for row in rows} | {"python"}
    dependencies = {
        path
        for family in requested
        for path in registry.configuration["families"][family]["shared_dependencies"]
    }
    return sorted(
        requested
        | {
            name
            for name, metadata in registry.configuration["families"].items()
            if any(Path(metadata["pin"]).is_relative_to(Path(path)) for path in dependencies)
        }
    )


def _resolve_supporting_tool(
    registry: Registry, family: str, tool: str, *, required: str | None = None
) -> tuple[str | None, bool, str]:
    if tool == "chromium-browser":
        resolved, observed = host_prerequisites.resolve_browser_executable(
            os.environ,
            which=shutil.which,
            probe=lambda command: _probe(command, str(registry.root)),
            required=required,
        )
        return resolved, resolved is not None, observed
    executable = cpp.tool_path(tool, os.environ) if family == "cpp" else tool
    available, observed = _probe([executable, "--version"], str(registry.root))
    return (executable if shutil.which(executable) is not None else None), available, observed


def _tool_versions(
    registry: Registry,
    family: str,
    effective: EffectiveToolVersions,
    unneeded: frozenset[str],
    resolved_tools: dict[str, tuple[str | None, bool, str]],
) -> dict[str, dict[str, Any]]:
    """Probe each explicitly constrained supporting tool without changing the environment."""
    versions: dict[str, dict[str, Any]] = {}
    for tool, required in effective.requirements.items():
        if tool in unneeded:
            continue
        if tool in resolved_tools:
            resolved_path, available, observed = resolved_tools[tool]
            executable = resolved_path or (
                cpp.tool_path(tool, os.environ) if family == "cpp" else tool
            )
        else:
            executable = cpp.tool_path(tool, os.environ) if family == "cpp" else tool
            available, observed = _probe([executable, "--version"], str(registry.root))
        matching, observed_version = (
            match_probe_output(required, observed) if available else (False, None)
        )
        entry: dict[str, Any] = {
            "executable": executable,
            "required": required,
            "observed": observed,
            "observed_version": observed_version,
            "available": available,
            "matching": matching,
        }
        if tool in effective.reasons:
            entry["reason"] = effective.reasons[tool]
        versions[tool] = entry
    return versions


def _collect_mismatches(
    family: str,
    command: list[str],
    requirement: str,
    primary_state: tuple[bool, bool, str, str | None],
    tool_versions: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    available, primary_matching, observed, observed_version = primary_state
    mismatches: list[dict[str, Any]] = []
    if available and not primary_matching:
        mismatches.append(
            {
                "family": family,
                "tool": family,
                "executable": command[0],
                "required": requirement,
                "observed": observed,
                "observed_version": observed_version,
            }
        )
    for tool, info in tool_versions.items():
        if info["available"] and not info["matching"]:
            record: dict[str, Any] = {
                "family": family,
                "tool": tool,
                "executable": info["executable"],
                "required": info["required"],
                "observed": info["observed"],
                "observed_version": info["observed_version"],
            }
            if "reason" in info:
                record["reason"] = info["reason"]
            mismatches.append(record)
    return mismatches


def _record_observed(
    observed_versions: dict[str, str],
    family: str,
    primary_state: tuple[bool, bool, str, str | None],
    tool_versions: dict[str, dict[str, Any]],
) -> None:
    primary_available, _matching, primary_raw, primary_label = primary_state
    if primary_available:
        observed_versions[family] = primary_label or primary_raw
    for tool, info in tool_versions.items():
        if info["available"]:
            observed_versions[f"{family}:{tool}"] = info["observed_version"] or info["observed"]


def _family_status(
    *,
    has_missing: bool,
    has_mismatches: bool,
    allow_version_mismatch: bool,
) -> str:
    if has_missing:
        return "missing_or_mismatched"
    if not has_mismatches:
        return "ready"
    return "mismatched_allowed" if allow_version_mismatch else "missing_or_mismatched"


@dataclass(frozen=True, slots=True)
class _FamilyRowData:
    family: str
    version: str
    requirement: str
    metadata: dict[str, Any]
    command: list[str]
    observed: str
    observed_version: str | None
    missing_tools: list[str]
    required_environment: dict[str, str]
    missing_environment: list[str]
    tool_versions: dict[str, dict[str, Any]]
    prerequisite_details: dict[str, Any]
    missing_prerequisites: list[str]
    mismatches: list[dict[str, Any]]
    status: str


def _family_row(data: _FamilyRowData) -> dict[str, Any]:
    telemetry_details = load(data.family).telemetry(os.environ)
    env_fix = "".join(
        f"Set {name} to {data.required_environment[name]}. " for name in data.missing_environment
    )
    return {
        "family": data.family,
        "required": data.version,
        "requirement": data.requirement,
        "pin_source": data.metadata["pin"],
        "probe": data.command,
        "observed": data.observed,
        "observed_version": data.observed_version,
        "missing_tools": data.missing_tools,
        "missing_environment": data.missing_environment,
        "missing_prerequisites": data.missing_prerequisites,
        **data.prerequisite_details,
        "tool_versions": data.tool_versions,
        "version_mismatches": data.mismatches,
        "status": data.status,
        "telemetry": data.metadata["telemetry"],
        "telemetry_setting": telemetry_details["setting"],
        "telemetry_details": telemetry_details,
        "fix": env_fix
        + "Install the required native toolchain, then run setup for this selection.",
    }


def _probe_family_tools(
    registry: Registry,
    family: str,
    metadata: dict[str, Any],
    selected: tuple[dict[str, Any], ...],
    *,
    route: str | None = None,
) -> tuple[list[str], dict[str, str], list[str], dict[str, dict[str, Any]]]:
    unneeded = _unneeded_tools(selected)
    effective = effective_tool_versions(metadata, route)
    resolved_tools = {
        tool: _resolve_supporting_tool(
            registry, family, tool, required=effective.requirements.get(tool)
        )
        for tool in metadata["tools"]
        if tool not in unneeded
    }
    missing = [
        cpp.tool_path(tool, os.environ) if family == "cpp" else tool
        for tool, (located, _ok, _obs) in resolved_tools.items()
        if located is None
    ]
    required_environment = {
        name: purpose
        for row in selected
        for name, purpose in _REQUIRED_ENVIRONMENT.get(row["component_id"], {}).items()
    }
    missing_environment = sorted(name for name in required_environment if not os.environ.get(name))
    tool_versions = _tool_versions(registry, family, effective, unneeded, resolved_tools)
    return missing, required_environment, missing_environment, tool_versions


def _inspect_family(
    registry: Registry,
    family: str,
    selected: tuple[dict[str, Any], ...],
    *,
    allow_version_mismatch: bool,
    route: str | None = None,
) -> tuple[dict[str, Any], dict[str, str], list[dict[str, Any]]]:
    metadata = registry.configuration["families"][family]
    if any(not (registry.root / row["path"]).is_dir() for row in selected):
        return (
            {
                "family": family,
                "status": "not_checked_out",
                "fix": "Expand sparse checkout before setup/build/test.",
            },
            {},
            [],
        )
    version = registry.version(family)
    requirement = family_predicate(metadata["pin_format"], family, version)
    major_minor = ".".join(version.split(".")[:2])
    command = [
        part.replace("{version}", version).replace("{major_minor}", major_minor)
        for part in metadata["probe"]
    ]
    available, observed = _probe(command, str(registry.root))
    primary_matching, observed_version = (
        match_probe_output(requirement, observed) if available else (False, None)
    )
    missing, required_environment, missing_environment, tool_versions = _probe_family_tools(
        registry, family, metadata, selected, route=route
    )
    probe_host = host_prerequisites.PrerequisiteProbe(
        environment=os.environ,
        which=shutil.which,
        probe=lambda argv: _probe(argv, str(registry.root)),
    )
    prerequisite_details, missing_prerequisites, prerequisite_mismatches = (
        host_prerequisites.inspect_family_prerequisites(
            registry, family, selected, route=route, host=probe_host
        )
    )
    primary_state = (available, primary_matching, observed, observed_version)
    mismatches = [
        *_collect_mismatches(family, command, requirement, primary_state, tool_versions),
        *prerequisite_mismatches,
    ]
    missing_probe = (not available) or any(not info["available"] for info in tool_versions.values())
    status = _family_status(
        has_missing=bool(missing or missing_environment or missing_probe or missing_prerequisites),
        has_mismatches=bool(mismatches),
        allow_version_mismatch=allow_version_mismatch,
    )
    observed_versions: dict[str, str] = {}
    _record_observed(observed_versions, family, primary_state, tool_versions)
    row = _family_row(
        _FamilyRowData(
            family=family,
            version=version,
            requirement=requirement,
            metadata=metadata,
            command=command,
            observed=observed,
            observed_version=observed_version,
            missing_tools=missing,
            required_environment=required_environment,
            missing_environment=missing_environment,
            tool_versions=tool_versions,
            prerequisite_details=prerequisite_details,
            missing_prerequisites=missing_prerequisites,
            mismatches=mismatches,
            status=status,
        )
    )
    return row, observed_versions, mismatches


def _mismatch_warnings(mismatches: list[dict[str, Any]]) -> list[str]:
    warnings: list[str] = []
    for item in mismatches:
        observed_text = item["observed_version"] or item["observed"]
        warnings.append(
            f"WARNING: continuing with mismatched tool version for {item['family']}/{item['tool']} "
            f"(required {item['required']}, observed {observed_text!r}); results are NOT release "
            "evidence and recording exact versions does not restore release eligibility."
        )
    return warnings


def inspect(
    registry: Registry,
    rows: tuple[dict[str, Any], ...],
    *,
    allow_version_mismatch: bool = False,
    route: str | None = None,
) -> dict[str, Any]:
    tools: list[dict[str, Any]] = []
    observed_versions: dict[str, str] = {}
    mismatches: list[dict[str, Any]] = []
    for family in _required_families(registry, rows):
        selected = tuple(row for row in rows if row["development"]["family"] == family)
        row, family_observed, family_mismatches = _inspect_family(
            registry,
            family,
            selected,
            allow_version_mismatch=allow_version_mismatch,
            route=route,
        )
        tools.append(row)
        observed_versions.update(family_observed)
        mismatches.extend(family_mismatches)
    warnings = _mismatch_warnings(mismatches) if allow_version_mismatch else []
    return {
        "toolchains": tools,
        "observed_tool_versions": dict(sorted(observed_versions.items())),
        "tool_version_mismatch_allowed": allow_version_mismatch,
        "tool_version_mismatches": mismatches,
        "warnings": warnings,
        "release_evidence": False,
        "release_eligibility": NOT_RELEASE_ELIGIBILITY,
        "project_packages_checked": False,
        "downloads": False,
        "telemetry_changed": False,
    }


def matched_tool_record(report: dict[str, Any]) -> dict[str, Any]:
    """Exact observed tool versions recorded on a normal matched run (no override semantics)."""
    return {
        "observed_tool_versions": report["observed_tool_versions"],
        "tool_version_mismatch_allowed": False,
    }


def non_release_tool_record(report: dict[str, Any]) -> dict[str, Any]:
    """Non-release provenance record attached to results when the continue switch is used."""
    return {
        "observed_tool_versions": report["observed_tool_versions"],
        "tool_version_mismatch_allowed": True,
        "tool_version_mismatches": report["tool_version_mismatches"],
        "warnings": report["warnings"],
        "release_evidence": False,
        "release_eligibility": NOT_RELEASE_ELIGIBILITY,
    }


def _format_failure_row(row: dict[str, Any]) -> str:
    parts = [
        f"{row['family']}: {row['status']}; {row['fix']}",
        f"Observed: {row.get('observed', 'not checked')}",
    ]
    tool_versions = row.get("tool_versions", {})
    unavailable_details: list[str] = []
    missing_names: list[str] = []
    for tool in row.get("missing_tools", []):
        info = tool_versions.get(tool, {})
        observed_detail = str(info.get("observed", "")).strip()
        if tool == "chromium-browser" and observed_detail:
            unavailable_details.append(f"{tool}: {observed_detail}")
        else:
            missing_names.append(tool)
    for tool, info in tool_versions.items():
        if not info.get("available", True) and tool not in row.get("missing_tools", []):
            observed_detail = str(info.get("observed", "")).strip() or "probe failed"
            unavailable_details.append(f"{tool}: {observed_detail}")
    if missing_names:
        parts.append(f"Missing: {', '.join(missing_names)}")
    if unavailable_details:
        parts.append(f"Unavailable tools: {'; '.join(unavailable_details)}")
    if row.get("missing_environment"):
        parts.append(f"Missing environment: {', '.join(row['missing_environment'])}")
    if row.get("missing_prerequisites"):
        parts.append(f"Missing prerequisites: {'; '.join(row['missing_prerequisites'])}")
    if row.get("version_mismatches"):
        mismatched = ", ".join(
            f"{item['tool']} (required {item['required']}, "
            f"observed {item.get('observed_version') or item.get('observed')})"
            for item in row["version_mismatches"]
        )
        parts.append(f"Mismatched: {mismatched}")
    return " ".join(parts)


def format_failure_message(failed: list[dict[str, Any]]) -> str:
    return "\n".join(_format_failure_row(row) for row in failed)


def refuse_release_mismatch_override(*, full: bool, allow_mismatch: bool) -> None:
    if full and allow_mismatch:
        raise BuildError(
            "--full release verification cannot be combined with --allow-tool-version-mismatch; "
            "release evidence requires matching tool versions.",
            2,
        )


def run_doctor(
    registry: Registry,
    rows: tuple[dict[str, Any], ...],
    *,
    allow_mismatch: bool = False,
    route: str | None = None,
) -> dict[str, Any]:
    data = inspect(registry, rows, allow_version_mismatch=allow_mismatch, route=route)
    admitted = {"ready", "mismatched_allowed"} if allow_mismatch else {"ready"}
    failed = [row for row in data["toolchains"] if row["status"] not in admitted]
    if failed:
        raise BuildError(
            format_failure_message(failed),
            6 if any(row["status"] == "not_checked_out" for row in failed) else 3,
            data,
        )
    for warning in data["warnings"]:
        print(warning, file=sys.stderr, flush=True)
    return data


def admit_with_override(
    registry: Registry,
    rows: tuple[dict[str, Any], ...],
    *,
    route: str | None = None,
) -> dict[str, Any]:
    registry.require_checkout(rows)
    report = inspect(registry, rows, allow_version_mismatch=True, route=route)
    unavailable = [
        row["family"]
        for row in report["toolchains"]
        if row["status"] not in {"ready", "mismatched_allowed"}
    ]
    if unavailable:
        raise BuildError(
            f"Missing toolchain or environment: {', '.join(unavailable)}; run doctor.",
            3,
            report,
        )
    for warning in report["warnings"]:
        print(warning, file=sys.stderr, flush=True)
    return non_release_tool_record(report)
