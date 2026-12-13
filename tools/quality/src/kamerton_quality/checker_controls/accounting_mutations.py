"""Negative controls for dependency integrity and complete source ownership."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

from ..dependencies.dependency_evidence import verify_installed_package_evidence
from ..dependencies.dependency_inventory import (
    LockedArtifact,
    check_dependency_document,
    verify_dependency_inventory,
)
from ..gate_registry import load_engine_ids
from ..source_ownership.source_ownership import (
    SourceOwnershipEntry,
    load_source_ownership,
    owner_for_path,
)

MutationResult = str | tuple[SourceOwnershipEntry, ...] | tuple[LockedArtifact, ...] | None


def mutation_operation(root: Path, mutation_id: str) -> Callable[[], MutationResult]:
    """Return the exact isolated negative operation for one registered ID."""

    if mutation_id.startswith("OWN"):
        return lambda: _ownership_mutation(root, mutation_id)
    if mutation_id.startswith("DEP"):
        return lambda: _dependency_mutation(root, mutation_id)
    raise ValueError(f"unknown accounting mutation: {mutation_id}")


def _rewrite_json(path: Path, mutation: Callable[[dict[str, object]], None]) -> None:
    document = cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))
    mutation(document)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _pop_array(document: dict[str, object], field: str) -> None:
    cast(list[object], document[field]).pop()


def _ownership_mutation(root: Path, mutation_id: str) -> MutationResult:
    path = root / "spec/source-ownership.json"
    engine_ids = load_engine_ids(root / "spec/engines.json")
    if mutation_id == "OWN104_MISSING_ROOT":
        _rewrite_json(path, lambda document: _pop_array(document, "entries"))
        return load_source_ownership(path, engine_ids)
    if mutation_id == "OWN105_UNCLASSIFIED_SOURCE":
        return owner_for_path("src/future.py", load_source_ownership(path, engine_ids))
    raise ValueError(f"unknown source ownership mutation: {mutation_id}")


def _replace_required(text: str, old: str, new: str, label: str) -> str:
    updated = text.replace(old, new)
    if updated == text:
        raise ValueError(f"{label}: expected text not found: {old!r}")
    return updated


def _first_package(root: Path) -> dict[str, object]:
    document = cast(
        dict[str, object],
        json.loads((root / "spec/dependency-obligations.json").read_text(encoding="utf-8")),
    )
    return cast(list[dict[str, object]], document["packages"])[0]


def _valid_metadata_dist_dir(member: str) -> str | None:
    dist_dir, separator, filename = member.partition("/")
    if not separator or filename != "METADATA" or "\\" in member:
        return None
    if not dist_dir.endswith(".dist-info") or dist_dir == ".dist-info" or ".." in dist_dir:
        return None
    return dist_dir


def _metadata_member(package: dict[str, object], label: str) -> tuple[str, str]:
    evidence = cast(dict[str, object], package["license_evidence"])
    metadata = cast(dict[str, object], evidence["metadata"])
    locator = cast(str, metadata["locator"])
    wheel_url, separator, member = locator.partition("!/")
    dist_dir = _valid_metadata_dist_dir(member) if separator else None
    if dist_dir is None:
        raise ValueError(f"{label}: malformed metadata locator: {locator!r}")
    return wheel_url, dist_dir


def _contained_metadata_path(root: Path, dist_dir: str, label: str) -> Path:
    raw_site_packages = root / ".venv/lib/python3.14/site-packages"
    if raw_site_packages.is_symlink() or not raw_site_packages.is_dir():
        raise ValueError(f"{label}: missing copied site-packages directory")
    site_packages = raw_site_packages.resolve(strict=True)
    dist_path = site_packages / dist_dir
    if dist_path.is_symlink() or not dist_path.is_dir():
        raise ValueError(f"{label}: metadata distribution escapes site-packages: {dist_dir!r}")
    resolved_dist = dist_path.resolve(strict=True)
    if resolved_dist.parent != site_packages:
        raise ValueError(f"{label}: metadata distribution escapes site-packages: {dist_dir!r}")
    metadata = resolved_dist / "METADATA"
    if metadata.is_symlink() or not metadata.is_file():
        raise ValueError(f"{label}: metadata file escapes distribution: {dist_dir!r}")
    if metadata.resolve(strict=True).parent != resolved_dist:
        raise ValueError(f"{label}: metadata file escapes distribution: {dist_dir!r}")
    return metadata


def _dependency_mutation(root: Path, mutation_id: str) -> MutationResult:
    if mutation_id.startswith("DEP010"):
        return _dependency_evidence_mutation(root, mutation_id)
    if mutation_id == "DEP003_PYLOCK_HEADER":
        path = root / "pylock.toml"
        updated = _replace_required(
            path.read_text(encoding="utf-8"),
            'lock-version = "1.0"',
            'lock-version = "2.0"',
            mutation_id,
        )
        path.write_text(updated, encoding="utf-8")
        return verify_dependency_inventory(root)
    if mutation_id == "DEP007_ARTIFACT_DRIFT":
        artifact = cast(str, _first_package(root)["artifact"])
        path = root / "pylock.toml"
        updated = _replace_required(
            path.read_text(encoding="utf-8"),
            artifact,
            f"changed-{artifact}",
            mutation_id,
        )
        path.write_text(updated, encoding="utf-8")
        return verify_dependency_inventory(root)
    if mutation_id == "DEP008_FLOATING_ACTION":
        path = root / ".github/workflows/quality.yml"
        updated = _replace_required(
            path.read_text(encoding="utf-8"),
            "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",
            "actions/checkout@main",
            mutation_id,
        )
        path.write_text(updated, encoding="utf-8")
        return verify_dependency_inventory(root)
    if mutation_id == "DEP009_DOCUMENT_DRIFT":
        _dependency_document_mutation(root)
        return None
    raise ValueError(f"unknown dependency mutation: {mutation_id}")


def _dependency_document_mutation(root: Path) -> None:
    path = root / "tools/quality/dependency-obligations.md"
    path.write_text(path.read_text() + "drift\n")
    check_dependency_document(root)


def _dependency_evidence_mutation(root: Path, mutation_id: str) -> MutationResult:
    if mutation_id == "DEP010_EVIDENCE_BYTES":
        _, dist_dir = _metadata_member(_first_package(root), mutation_id)
        metadata = _contained_metadata_path(root, dist_dir, mutation_id)
        metadata.write_bytes(metadata.read_bytes() + b"drift\n")
    elif mutation_id == "DEP010_EVIDENCE_MISSING":
        _, dist_dir = _metadata_member(_first_package(root), mutation_id)
        metadata = _contained_metadata_path(root, dist_dir, mutation_id)
        metadata.unlink()
    elif mutation_id == "DEP010_EXTRA_DISTRIBUTION":
        (root / ".venv/lib/python3.14/site-packages/unbound-1.0.dist-info").mkdir()
    elif mutation_id == "DEP010_EVIDENCE_ESCAPE":
        _run_locator_escape(root)
        return None
    elif mutation_id == "DEP010_RETAINED_EVIDENCE":
        document = json.loads((root / "spec/dependency-obligations.json").read_text())
        evidence = document["ci_actions"][0]["license_evidence"]
        retained = root / cast(str, evidence["retained_path"])
        retained.write_bytes(retained.read_bytes() + b"A")
    elif mutation_id == "DEP010_EVIDENCE_DRIFT":

        def metadata_drift(document: dict[str, object]) -> None:
            packages = cast(list[dict[str, object]], document["packages"])
            evidence = cast(dict[str, object], packages[0]["license_evidence"])
            metadata = cast(dict[str, object], evidence["metadata"])
            metadata["sha256"] = "0" * 64

        _rewrite_json(
            root / "spec/dependency-obligations.json",
            metadata_drift,
        )
    return verify_dependency_inventory(root)


def _run_locator_escape(root: Path) -> None:
    package = _first_package(root)
    evidence = cast(dict[str, object], package["license_evidence"])
    metadata = cast(dict[str, object], evidence["metadata"])
    wheel_url, dist_dir = _metadata_member(package, "DEP010_EVIDENCE_ESCAPE")
    metadata["locator"] = f"{wheel_url}!/{dist_dir}/../METADATA"
    verify_installed_package_evidence(
        root,
        (
            cast(str, package["name"]),
            cast(str, package["version"]),
            cast(str, package["package_url"]),
        ),
        metadata,
        tuple(
            cast(dict[str, object], record)
            for record in cast(list[object], evidence["license_files"])
        ),
    )
