"""Exact lock-to-obligation reconciliation for the quality bootstrap."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from urllib.parse import unquote, urlsplit

from kamerton_build.strict_json import StrictJsonError, load_unique_json

from .dependency_evidence import (
    DependencyInventoryError,
    verify_installed_distribution_denominator,
    verify_installed_package_evidence,
    verify_retained_evidence,
)
from .dependency_runtimes import verify_runtime_inventory
from .dependency_tools import render_tool_lines, verify_tool_inventory

__all__ = ("DependencyInventoryError",)

_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_RETRIEVED_UTC = re.compile(r"20[0-9]{2}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z\Z")
_REQUIREMENT = re.compile(
    r"^([a-z0-9-]+)==([^\s]+) \\\n    --hash=sha256:([0-9a-f]{64})$",
    flags=re.MULTILINE,
)
# The pinned identity of one action; a trailing comment (such as "# v5.0.1") is not part of it.
_ACTION = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)", re.MULTILINE)
WORKFLOW_FOLDER = ".github/workflows"
_DIRECT_PACKAGES = frozenset(
    {
        "coverage",
        "jsonschema",
        "mypy",
        "numpy",
        "pip",
        "pytest",
        "pytest-xdist",
        "rfc8785",
        "ruff",
        "textual",
        "torch",
    }
)
# Every action the workflows use, exactly pinned and reviewed; the shell tripwire checks the
# same list.
CI_ACTIONS = (
    ("actions/checkout", "3d3c42e5aac5ba805825da76410c181273ba90b1"),
    ("actions/setup-python", "6d4fd22b20465ccc0f7354476588e8df7c9ca0e0"),
    ("actions/setup-dotnet", "0f4a354dd5547a28c70b7853dbd95d5b67886e73"),
    ("julia-actions/setup-julia", "da908477b5db94c10ffce8cfea9f2b3b9d5db687"),
    ("actions/upload-artifact", "cf430e030ddbb5b0abf93d22962f4752f3646cd9"),
    ("actions/deploy-pages", "368f82528645a54fb793d4d04e342629a3f51346"),
)


def workflow_files(repository_root: Path) -> tuple[Path, ...]:
    """Every workflow file (.yml or .yaml) in the repository's workflow folder."""
    folder = repository_root / WORKFLOW_FOLDER
    return tuple(sorted(path for path in folder.glob("*") if path.suffix in {".yml", ".yaml"}))


def workflow_pins(repository_root: Path) -> frozenset[str]:
    """The action identities that the workflow files use, across all of them."""
    return frozenset(
        pin
        for workflow in workflow_files(repository_root)
        for pin in _ACTION.findall(workflow.read_text(encoding="utf-8"))
    )


_REGISTRY_REVISION = 1


@dataclass(frozen=True, slots=True)
class LockedArtifact:
    """One exact Python wheel in the quality environment."""

    name: str
    version: str
    sha256: str
    wheel: str | None = None
    url: str | None = None

    @property
    def identity(self) -> tuple[str, str, str]:
        """Return the fields shared by pip and PEP lock representations."""

        return (self.name, self.version, self.sha256)


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise DependencyInventoryError(f"DEP001 {label} must be an object")
    return cast(Mapping[str, object], value)


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise DependencyInventoryError(f"DEP001 {label} must be a nonempty string")
    return value


def _string_array(value: object, label: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise DependencyInventoryError(f"DEP001 {label} must be a string array")
    result = tuple(cast(list[str], value))
    if not allow_empty and not result:
        raise DependencyInventoryError(f"DEP001 {label} must be nonempty")
    if len(result) != len(set(result)):
        raise DependencyInventoryError(f"DEP001 {label} must be unique")
    return result


def parse_requirements_lock(path: Path) -> tuple[LockedArtifact, ...]:
    """Parse the exact hash-locked pip projection without executing pip."""

    serialized = path.read_text(encoding="utf-8")
    matches = _REQUIREMENT.findall(serialized)
    residue = _REQUIREMENT.sub("", serialized)
    residue = "\n".join(
        line for line in residue.splitlines() if line.strip() and not line.startswith("#")
    )
    if residue:
        raise DependencyInventoryError("DEP002 requirements lock has an unparsed entry")
    artifacts = tuple(LockedArtifact(*match) for match in matches)
    _validate_artifact_order(artifacts, "requirements lock")
    return artifacts


def parse_pylock(path: Path) -> tuple[LockedArtifact, ...]:
    """Parse the exact PEP-style artifact inventory."""

    with path.open("rb") as lock_file:
        document = _object(tomllib.load(lock_file), str(path))
    if set(document) != {"lock-version", "packages", "platform", "requires-python"}:
        raise DependencyInventoryError("DEP003 pylock top-level fields differ")
    expected_header = ("1.0", "==3.14.*", "linux_x86_64")
    observed_header = (
        document["lock-version"],
        document["requires-python"],
        document["platform"],
    )
    if observed_header != expected_header:
        raise DependencyInventoryError("DEP003 pylock version/runtime/platform differs")
    raw_packages = document["packages"]
    if not isinstance(raw_packages, list):
        raise DependencyInventoryError("DEP003 pylock packages must be an array")
    artifacts = tuple(_parse_pylock_package(raw, index) for index, raw in enumerate(raw_packages))
    _validate_artifact_order(artifacts, "pylock")
    return artifacts


def _parse_pylock_package(value: object, index: int) -> LockedArtifact:
    package = _object(value, f"packages[{index}]")
    if set(package) != {"name", "sha256", "url", "version", "wheel"}:
        raise DependencyInventoryError("DEP003 pylock package fields differ")
    sha256 = _string(package["sha256"], "sha256")
    wheel = _string(package["wheel"], "wheel")
    url = _string(package["url"], "url")
    if _SHA256.fullmatch(sha256) is None or not url.startswith("https://"):
        raise DependencyInventoryError("DEP003 pylock artifact identity is invalid")
    url_wheel = unquote(urlsplit(url).path).rsplit("/", maxsplit=1)[-1]
    if url_wheel != wheel:
        raise DependencyInventoryError("DEP003 pylock URL does not bind its wheel")
    return LockedArtifact(
        _string(package["name"], "name"),
        _string(package["version"], "version"),
        sha256,
        wheel,
        url,
    )


def _validate_artifact_order(artifacts: tuple[LockedArtifact, ...], label: str) -> None:
    names = tuple(artifact.name for artifact in artifacts)
    if not artifacts or names != tuple(sorted(names)) or len(names) != len(set(names)):
        raise DependencyInventoryError(f"DEP004 {label} must be nonempty, sorted, and unique")


def verify_dependency_inventory(repository_root: Path) -> tuple[LockedArtifact, ...]:
    """Verify both locks, all evidence/obligations, runtimes, .NET tools, CI pins, and policy."""

    requirements = parse_requirements_lock(repository_root / "requirements" / "quality.lock.txt")
    pep_lock = parse_pylock(repository_root / "pylock.toml")
    if tuple(item.identity for item in requirements) != tuple(item.identity for item in pep_lock):
        raise DependencyInventoryError("DEP005 requirements and pylock inventories differ")
    registry = _load_obligation_registry(repository_root / "spec" / "dependency-obligations.json")
    verify_installed_distribution_denominator(
        repository_root, tuple((artifact.name, artifact.version) for artifact in pep_lock)
    )
    _verify_packages(repository_root, pep_lock, registry)
    verify_runtime_inventory(repository_root, registry["runtimes"])
    verify_tool_inventory(repository_root, registry["dotnet_tools"])
    _verify_actions(repository_root, registry)
    return pep_lock


def _load_obligation_registry(path: Path) -> Mapping[str, object]:
    try:
        parsed = load_unique_json(path)
    except StrictJsonError as error:
        raise DependencyInventoryError("DEP001 dependency registry is not strict JSON") from error
    document = _object(parsed, str(path))
    expected = {
        "ci_actions",
        "dotnet_tools",
        "packages",
        "redistribution_model",
        "revision",
        "runtimes",
        "summary",
    }
    if set(document) != expected or document["revision"] != _REGISTRY_REVISION:
        raise DependencyInventoryError("DEP001 dependency-obligation fields differ")
    if document["redistribution_model"] != "source_only_dependencies_not_redistributed":
        raise DependencyInventoryError("DEP006 unsupported redistribution model")
    return document


def _verify_packages(
    repository_root: Path,
    artifacts: tuple[LockedArtifact, ...],
    registry: Mapping[str, object],
) -> None:
    raw_packages = registry["packages"]
    if not isinstance(raw_packages, list) or len(raw_packages) != len(artifacts):
        raise DependencyInventoryError("DEP007 obligation package denominator differs from locks")
    observed = tuple(
        _verify_package(repository_root, artifact, _object(raw, f"packages[{index}]"))
        for index, (artifact, raw) in enumerate(zip(artifacts, raw_packages, strict=True))
    )
    if observed != tuple(item.identity for item in artifacts):
        raise DependencyInventoryError("DEP007 obligation package denominator differs from locks")
    expected_summary = {
        "ci_action_count": len(CI_ACTIONS),
        "direct_package_count": len(_DIRECT_PACKAGES),
        "package_count": len(artifacts),
        "redistributed_package_count": 0,
        "runtime_count": 3,
        "transitive_package_count": len(artifacts) - len(_DIRECT_PACKAGES),
    }
    if registry["summary"] != expected_summary:
        raise DependencyInventoryError("DEP007 obligation summary denominator differs")


def _verify_package(
    repository_root: Path,
    artifact: LockedArtifact,
    package: Mapping[str, object],
) -> tuple[str, str, str]:
    required = {
        "artifact",
        "direct",
        "license_evidence",
        "name",
        "obligations",
        "package_url",
        "redistributed",
        "relationship",
        "required_by",
        "review_status",
        "scope",
        "sha256",
        "source_url",
        "spdx",
        "version",
    }
    if set(package) != required:
        raise DependencyInventoryError("DEP001 package obligation fields differ")
    name = _string(package["name"], "name")
    direct = name in _DIRECT_PACKAGES
    identity = (name, _string(package["version"], "version"), _string(package["sha256"], "sha256"))
    expected_artifact = (artifact.wheel, artifact.url, direct, "direct" if direct else "transitive")
    observed_artifact = (
        package["artifact"],
        package["package_url"],
        package["direct"],
        package["relationship"],
    )
    if identity != artifact.identity or observed_artifact != expected_artifact:
        raise DependencyInventoryError(f"DEP007 locked artifact binding differs: {name}")
    if package["redistributed"] is not False or package["review_status"] != (
        "reviewed_exact_artifact_not_redistributed"
    ):
        raise DependencyInventoryError(f"DEP006 review/redistribution differs: {name}")
    _string_array(package["required_by"], "required_by", allow_empty=True)
    _verify_obligations(package["obligations"], name)
    _verify_package_evidence(repository_root, artifact, package["license_evidence"])
    for field in ("scope", "source_url", "spdx"):
        _string(package[field], field)
    return identity


def _verify_obligations(value: object, label: str) -> None:
    obligations = _object(value, f"{label}.obligations")
    if set(obligations) != {"notice", "patent", "source_offer", "trademark"}:
        raise DependencyInventoryError(f"DEP006 obligation fields differ: {label}")
    if any(not isinstance(item, str) or not item for item in obligations.values()):
        raise DependencyInventoryError(f"DEP006 obligation is incomplete: {label}")


def _verify_evidence_record(
    value: object, label: str, *, retrieved: bool, retained_root: Path | None = None
) -> Mapping[str, object]:
    """One evidence record; with ``retained_root``, its retained text file is hashed too."""
    evidence = _object(value, label)
    expected = {"byte_count", "locator", "sha256"} | ({"retrieved_utc"} if retrieved else set())
    if retained_root is not None:
        expected.add("retained_path")
    if set(evidence) != expected:
        raise DependencyInventoryError(f"DEP006 evidence fields differ: {label}")
    byte_count = evidence["byte_count"]
    digest = evidence["sha256"]
    if not isinstance(byte_count, int) or byte_count <= 0:
        raise DependencyInventoryError(f"DEP006 evidence byte count differs: {label}")
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        raise DependencyInventoryError(f"DEP006 evidence digest differs: {label}")
    _string(evidence["locator"], f"{label}.locator")
    if retrieved and _RETRIEVED_UTC.fullmatch(_string(evidence["retrieved_utc"], label)) is None:
        raise DependencyInventoryError(f"DEP006 evidence retrieval time differs: {label}")
    if retained_root is not None:
        verify_retained_evidence(retained_root, evidence, label)
    return evidence


def _verify_package_evidence(
    repository_root: Path, artifact: LockedArtifact, value: object
) -> None:
    evidence = _object(value, f"{artifact.name}.license_evidence")
    if set(evidence) != {"license_files", "metadata"}:
        raise DependencyInventoryError(f"DEP006 evidence fields differ: {artifact.name}")
    metadata = _verify_evidence_record(
        evidence["metadata"], f"{artifact.name}.metadata", retrieved=True
    )
    license_files = evidence["license_files"]
    if not isinstance(license_files, list) or not license_files:
        raise DependencyInventoryError(f"DEP006 license-file evidence is missing: {artifact.name}")
    license_records: list[Mapping[str, object]] = []
    for index, item in enumerate(license_files):
        record = _verify_evidence_record(
            item, f"{artifact.name}.license_files[{index}]", retrieved=False
        )
        license_records.append(record)
    if artifact.url is None:
        raise DependencyInventoryError(f"DEP010 locked artifact URL is missing: {artifact.name}")
    verify_installed_package_evidence(
        repository_root,
        (artifact.name, artifact.version, artifact.url),
        metadata,
        tuple(license_records),
    )


def _verify_actions(repository_root: Path, registry: Mapping[str, object]) -> None:
    pins = workflow_pins(repository_root)
    actions = registry["ci_actions"]
    if not isinstance(actions, list) or len(actions) != len(CI_ACTIONS):
        raise DependencyInventoryError("DEP008 CI action denominator differs")
    expected = tuple(
        _action_identity(repository_root, raw, index) for index, raw in enumerate(actions)
    )
    if expected != CI_ACTIONS or pins != {f"{name}@{sha}" for name, sha in expected}:
        raise DependencyInventoryError(
            "DEP008 CI action identities differ. Every used action needs its exact reviewed "
            "revision and license evidence; repeating that identity across jobs is allowed. "
            "Restore the approved pins or review the new dependency, not a floating tag or "
            "an omitted obligation. Third-party identity and license checks are non-waivable."
        )


def _action_identity(repository_root: Path, value: object, index: int) -> tuple[str, str]:
    action = _object(value, f"ci_actions[{index}]")
    required = {
        "direct",
        "license_evidence",
        "name",
        "obligations",
        "redistributed",
        "review_status",
        "scope",
        "sha",
        "source_url",
        "spdx",
    }
    if set(action) != required:
        raise DependencyInventoryError("DEP006 CI action obligation fields differ")
    name = _string(action["name"], "name")
    sha = _string(action["sha"], "sha")
    if (name, sha) != CI_ACTIONS[index]:
        raise DependencyInventoryError("DEP008 CI action pin denominator differs")
    if (
        action["direct"] is not True
        or action["redistributed"] is not False
        or action["review_status"] != "reviewed_pinned_action_not_redistributed"
        or action["scope"] != "ci"
        or action["source_url"] != f"https://github.com/{name}"
        or action["spdx"] != "MIT"
    ):
        raise DependencyInventoryError(f"DEP006 CI action identity differs: {name}")
    _verify_obligations(action["obligations"], name)
    license_evidence = _verify_evidence_record(
        action["license_evidence"], f"{name}.license", retrieved=True, retained_root=repository_root
    )
    expected_locator = f"https://raw.githubusercontent.com/{name}/{sha}/LICENSE"
    if license_evidence["locator"] != expected_locator:
        raise DependencyInventoryError(f"DEP006 CI action license locator differs: {name}")
    return name, sha


def render_dependency_markdown(repository_root: Path) -> str:
    """Render the dependency-obligation registry after full reconciliation."""

    artifacts = verify_dependency_inventory(repository_root)
    registry = _load_obligation_registry(repository_root / "spec" / "dependency-obligations.json")
    packages = cast(list[object], registry["packages"])
    summary = _object(registry["summary"], "dependency summary")
    lines = [
        "# Bootstrap dependency obligations (generated)",
        "",
        "The selected Python wheels, tools, runtimes, and CI actions are installation or CI "
        "prerequisites, not redistributed artifacts. Vendored third-party source included "
        "in the repository is listed separately in [THIRD-PARTY-LICENSES]"
        "(../../THIRD-PARTY-LICENSES) and [NOTICE](../../NOTICE).",
        "The table binds exact versions and upstream license evidence.",
        "Repository licensing is documented in [LICENSE](../../LICENSE) "
        "and [NOTICE](../../NOTICE).",
        "",
        "| Package | Version | Relation | SPDX | Evidence SHA-256 |",
        "|---|---|---|---|---|",
    ]
    for artifact, raw in zip(artifacts, packages, strict=True):
        package = _object(raw, artifact.name)
        evidence = _object(package["license_evidence"], artifact.name)
        metadata = _object(evidence["metadata"], artifact.name)
        lines.append(
            f"| {artifact.name} | {artifact.version} | {package['relationship']} | "
            f"{package['spdx']} | `{metadata['sha256']}` |"
        )
    lines.extend(render_tool_lines(repository_root, registry["dotnet_tools"]))
    lines.extend(
        (
            "",
            f"Summary: {len(_DIRECT_PACKAGES)} direct + "
            f"{len(artifacts) - len(_DIRECT_PACKAGES)} transitive packages; "
            f"{len(cast(list[object], registry['dotnet_tools']))} .NET tool packages; "
            f"{summary['runtime_count']} runtimes; "
            f"{summary['ci_action_count']} full-SHA CI actions;",
            "0 redistributed package artifacts. Changing a lock or evidence row requires",
            "regeneration and checker review.",
            "",
        )
    )
    return "\n".join(lines)


def check_dependency_document(repository_root: Path) -> None:
    """Require the committed dependency document to byte-match its registry."""

    expected = render_dependency_markdown(repository_root).encode()
    path = repository_root / "tools/quality/dependency-obligations.md"
    if path.read_bytes() != expected:
        raise DependencyInventoryError("DEP009 generated dependency document differs")
