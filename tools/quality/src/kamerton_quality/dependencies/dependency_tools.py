"""The reviewed .NET tool packages of the dependency list; setup restores the manifest's ones.

Identity, size and SHA-256 are read by the same code that setup uses
(kamerton_build.adapters.dotnet_tools), so the list and the restore cannot disagree.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

from kamerton_build.adapters.dotnet_tools import ToolPackage, manifest_packages, reviewed_packages
from kamerton_build.registry import BuildError

from .dependency_evidence import DependencyInventoryError

_OBLIGATION_FIELDS = frozenset({"notice", "patent", "source_offer", "trademark"})
_REVIEW_STATUS = "reviewed_exact_artifact_not_redistributed"


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _verify_review(record: Mapping[str, object], package: ToolPackage) -> None:
    label = f"{package.name} {package.version}"
    if record["redistributed"] is not False or record["review_status"] != _REVIEW_STATUS:
        raise DependencyInventoryError(f"DEP006 review/redistribution differs: {label}")
    obligations = record["obligations"]
    if (
        not isinstance(obligations, dict)
        or set(obligations) != _OBLIGATION_FIELDS
        or not all(_nonempty(item) for item in obligations.values())
    ):
        raise DependencyInventoryError(f"DEP006 obligation is incomplete: {label}")
    source_url = record["source_url"]
    if not (_nonempty(record["scope"]) and _nonempty(record["spdx"])) or not (
        isinstance(source_url, str) and source_url.startswith("https://")
    ):
        raise DependencyInventoryError(f"DEP006 tool package identity differs: {label}")


def verify_tool_inventory(repository_root: Path, value: object) -> tuple[ToolPackage, ...]:
    """Every record's identity and review; every tool the manifest pins has its record."""
    try:
        packages = reviewed_packages(value)
        manifest_packages(repository_root, packages)
    except BuildError as error:
        raise DependencyInventoryError(f"DEP012 {error}") from error
    for record, package in zip(cast(list[Mapping[str, object]], value), packages, strict=True):
        _verify_review(record, package)
    return packages


def render_tool_lines(repository_root: Path, value: object) -> list[str]:
    """The dependency document's section for the reviewed .NET tool packages."""
    packages = verify_tool_inventory(repository_root, value)
    records = cast(list[Mapping[str, object]], value)
    return [
        "",
        "## .NET tool packages",
        "",
        "Setup restores the versions that `.config/dotnet-tools.json` names from these exact",
        "packages, read from a local folder; NuGet gets no other package source.",
        "",
        "| Package | Version | SPDX | Package SHA-256 |",
        "|---|---|---|---|",
        *(
            f"| {package.name} | {package.version} | {record['spdx']} | `{package.sha256}` |"
            for record, package in zip(records, packages, strict=True)
        ),
    ]
