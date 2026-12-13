"""Read-only native toolchain diagnostics; never install or change telemetry."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .adapters import cpp, load
from .registry import BuildError, Registry
from .version_predicates import family_predicate, match_probe_output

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
    text = (result.stdout + result.stderr).strip()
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


def _tool_versions(
    registry: Registry, family: str, metadata: dict[str, Any], unneeded: frozenset[str]
) -> dict[str, dict[str, Any]]:
    """Probe each explicitly constrained supporting tool without changing the environment."""
    reasons = metadata.get("tool_version_reasons", {})
    versions: dict[str, dict[str, Any]] = {}
    for tool, required in metadata.get("tool_versions", {}).items():
        if tool in unneeded:
            continue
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
        if tool in reasons:
            entry["reason"] = reasons[tool]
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


def _inspect_family(
    registry: Registry,
    family: str,
    selected: tuple[dict[str, Any], ...],
    *,
    allow_version_mismatch: bool,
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
    command = [
        part.replace("{version}", version).replace(
            "{major_minor}", ".".join(version.split(".")[:2])
        )
        for part in metadata["probe"]
    ]
    available, observed = _probe(command, str(registry.root))
    primary_matching, observed_version = (
        match_probe_output(requirement, observed) if available else (False, None)
    )
    unneeded = _unneeded_tools(selected)
    tools_by_name = {
        tool: cpp.tool_path(tool, os.environ) if family == "cpp" else tool
        for tool in metadata["tools"]
        if tool not in unneeded
    }
    missing = [tool for tool in tools_by_name.values() if shutil.which(tool) is None]
    required_environment = {
        name: purpose
        for row in selected
        for name, purpose in _REQUIRED_ENVIRONMENT.get(row["component_id"], {}).items()
    }
    missing_environment = sorted(name for name in required_environment if not os.environ.get(name))
    tool_versions = _tool_versions(registry, family, metadata, unneeded)
    primary_state = (available, primary_matching, observed, observed_version)
    mismatches = _collect_mismatches(family, command, requirement, primary_state, tool_versions)
    missing_probe = (not available) or any(not info["available"] for info in tool_versions.values())
    status = _family_status(
        has_missing=bool(missing or missing_environment or missing_probe),
        has_mismatches=bool(mismatches),
        allow_version_mismatch=allow_version_mismatch,
    )
    observed_versions: dict[str, str] = {}
    _record_observed(observed_versions, family, primary_state, tool_versions)
    telemetry_details = load(family).telemetry(os.environ)
    row = {
        "family": family,
        "required": version,
        "requirement": requirement,
        "pin_source": metadata["pin"],
        "probe": command,
        "observed": observed,
        "observed_version": observed_version,
        "missing_tools": missing,
        "missing_environment": missing_environment,
        "tool_versions": tool_versions,
        "version_mismatches": mismatches,
        "status": status,
        "telemetry": metadata["telemetry"],
        "telemetry_setting": telemetry_details["setting"],
        "telemetry_details": telemetry_details,
        "fix": "".join(
            f"Set {name} to {required_environment[name]}. " for name in missing_environment
        )
        + "Install the required native toolchain, then run setup for this selection.",
    }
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
) -> dict[str, Any]:
    tools: list[dict[str, Any]] = []
    observed_versions: dict[str, str] = {}
    mismatches: list[dict[str, Any]] = []
    for family in _required_families(registry, rows):
        selected = tuple(row for row in rows if row["development"]["family"] == family)
        row, family_observed, family_mismatches = _inspect_family(
            registry, family, selected, allow_version_mismatch=allow_version_mismatch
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


def format_failure_message(failed: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"{row['family']}: {row['status']}; {row['fix']} "
        f"Observed: {row.get('observed', 'not checked')} "
        f"Missing: {', '.join(row.get('missing_tools', []))}"
        + (
            f" Missing environment: {', '.join(row['missing_environment'])}"
            if row.get("missing_environment")
            else ""
        )
        for row in failed
    )


def refuse_release_mismatch_override(*, full: bool, allow_mismatch: bool) -> None:
    if full and allow_mismatch:
        raise BuildError(
            "--full release verification cannot be combined with --allow-tool-version-mismatch; "
            "release evidence requires matching tool versions.",
            2,
        )


def run_doctor(
    registry: Registry, rows: tuple[dict[str, Any], ...], *, allow_mismatch: bool = False
) -> dict[str, Any]:
    data = inspect(registry, rows, allow_version_mismatch=allow_mismatch)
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


def admit_with_override(registry: Registry, rows: tuple[dict[str, Any], ...]) -> dict[str, Any]:
    registry.require_checkout(rows)
    report = inspect(registry, rows, allow_version_mismatch=True)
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
