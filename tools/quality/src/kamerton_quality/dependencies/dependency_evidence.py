"""Offline verification for exact installed dependency evidence bytes."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

_SITE_PACKAGES = Path(".venv/lib/python3.14/site-packages")
# Retained licence texts are files named by their SHA-256, never bytes inside the JSON record.
LICENCE_FOLDER = "spec/licences"


def licence_path(sha256: str) -> str:
    """The repository path of the retained licence text with this SHA-256."""

    return f"{LICENCE_FOLDER}/{sha256}.txt"


_DISTRIBUTION_NORMALIZER = re.compile(r"[-_.]+")


class DependencyInventoryError(ValueError):
    """Raised when locks, CI pins, or obligation records do not reconcile."""


@dataclass(frozen=True, slots=True)
class _EvidenceContext:
    site_packages: Path
    distribution: Path
    artifact_url: str
    package_name: str


def verify_installed_distribution_denominator(
    repository_root: Path, identities: tuple[tuple[str, str], ...]
) -> None:
    """Require the installed dist-info census to equal the locked package census."""

    site_packages = repository_root / _SITE_PACKAGES
    if not site_packages.is_dir() or site_packages.is_symlink():
        raise DependencyInventoryError("DEP010 installed evidence root is unavailable")
    expected = tuple(sorted(_distribution_name(name, version) for name, version in identities))
    candidates = tuple(
        sorted(
            (
                path
                for path in site_packages.iterdir()
                if path.name.casefold().endswith(".dist-info")
            ),
            key=lambda path: path.name.casefold(),
        )
    )
    if any(path.is_symlink() or not path.is_dir() for path in candidates):
        raise DependencyInventoryError("DEP010 installed distribution must be a regular directory")
    observed = tuple(path.name.casefold() for path in candidates)
    if observed != expected:
        raise DependencyInventoryError("DEP010 installed distribution denominator differs")


def read_retained_evidence(repository_root: Path, record: Mapping[str, object]) -> bytes | None:
    """The bytes of one retained evidence file, read without network access, or None when the
    record does not name a regular file at the path its own digest gives."""

    relative, digest = record.get("retained_path"), record.get("sha256")
    if not isinstance(relative, str) or not isinstance(digest, str):
        return None
    if relative != licence_path(digest):
        return None
    path = repository_root / relative
    if path.is_symlink() or not path.is_file():
        return None
    return path.read_bytes()


def verify_retained_evidence(
    repository_root: Path, record: Mapping[str, object], label: str
) -> None:
    """Hash one retained evidence file against its record's byte count and digest."""

    retained = read_retained_evidence(repository_root, record)
    if retained is None:
        raise DependencyInventoryError(f"DEP010 retained evidence is missing: {label}")
    if len(retained) != record.get("byte_count") or hashlib.sha256(retained).hexdigest() != (
        record.get("sha256")
    ):
        raise DependencyInventoryError(f"DEP010 retained evidence bytes differ: {label}")


def verify_installed_package_evidence(
    repository_root: Path,
    artifact: tuple[str, str, str],
    metadata: Mapping[str, object],
    license_files: tuple[Mapping[str, object], ...],
) -> None:
    """Hash the installed METADATA and every declared license evidence leaf."""

    package_name, package_version, artifact_url = artifact
    site_packages = repository_root / _SITE_PACKAGES
    distribution = site_packages / _distribution_name(package_name, package_version)
    context = _EvidenceContext(
        site_packages=site_packages,
        distribution=distribution,
        artifact_url=artifact_url,
        package_name=package_name,
    )
    _verify_record(context, metadata, "METADATA")
    for record in license_files:
        _verify_record(context, record, None)


def _distribution_name(name: str, version: str) -> str:
    normalized_name = _DISTRIBUTION_NORMALIZER.sub("_", name)
    normalized_version = version.replace("-", "_")
    return f"{normalized_name}-{normalized_version}.dist-info".casefold()


def _verify_record(
    context: _EvidenceContext,
    record: Mapping[str, object],
    expected_leaf: str | None,
) -> None:
    locator = record["locator"]
    prefix = f"{context.artifact_url}!/"
    if not isinstance(locator, str) or not locator.startswith(prefix):
        raise DependencyInventoryError(
            f"DEP010 evidence locator does not bind the locked wheel: {context.package_name}"
        )
    relative_text = locator.removeprefix(prefix)
    relative = PurePosixPath(relative_text)
    if not _safe_relative_evidence(relative, relative_text, context.distribution, expected_leaf):
        raise DependencyInventoryError(f"DEP010 evidence locator differs: {context.package_name}")
    path = context.site_packages.joinpath(*relative.parts)
    _verify_regular_path(context.site_packages, path, context.package_name)
    serialized = path.read_bytes()
    if (
        len(serialized) != record["byte_count"]
        or hashlib.sha256(serialized).hexdigest() != record["sha256"]
    ):
        raise DependencyInventoryError(
            f"DEP010 installed evidence bytes differ: {context.package_name}"
        )


def _safe_relative_evidence(
    relative: PurePosixPath,
    relative_text: str,
    distribution: Path,
    expected_leaf: str | None,
) -> bool:
    return (
        not relative.is_absolute()
        and relative.as_posix() == relative_text
        and all(part not in {"", ".", ".."} for part in relative.parts)
        and bool(relative.parts)
        and relative.parts[0].casefold() == distribution.name.casefold()
        and (expected_leaf is None or relative.parts[1:] == (expected_leaf,))
    )


def _verify_regular_path(site_packages: Path, path: Path, package_name: str) -> None:
    relative = path.relative_to(site_packages)
    current = site_packages
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise DependencyInventoryError(f"DEP010 evidence symlink is forbidden: {package_name}")
    if not path.is_file():
        raise DependencyInventoryError(f"DEP010 installed evidence is missing: {package_name}")


__all__ = [
    "LICENCE_FOLDER",
    "DependencyInventoryError",
    "licence_path",
    "read_retained_evidence",
    "verify_installed_distribution_denominator",
    "verify_installed_package_evidence",
    "verify_retained_evidence",
]
