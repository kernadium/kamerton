"""Scoped Cargo output ownership, freshness and prepared-artifact reuse checks."""

from __future__ import annotations

import hashlib
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from kamerton_build.adapters.rust_source_build import CompilerBinding
from kamerton_build.adapters.rust_source_inputs import artifact_dep_info
from kamerton_smoke.source_inputs import SourceInputError

OutputIdentity = tuple[int, int, int, int, int, str]


def output_identity(path: Path) -> OutputIdentity:
    """Bind exact regular output bytes and local file identity, not a nearby filename."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise SourceInputError("prepared compiler output is not a regular file")
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, digest


def require_cleanup(target: Path, previous: Sequence[Path]) -> None:
    """No stale profile or selected output may survive the same-round cleanup."""
    if any(path.exists() or path.is_symlink() for path in previous):
        raise SourceInputError("stale prepared instrumented output survived cleanup")
    for suffix in ("*.profraw", "*.profdata"):
        if next(target.rglob(suffix), None) is not None:
            raise SourceInputError("stale instrumented profile survived cleanup")


def selected_outputs(target: Path, metadata: Mapping[str, Any]) -> tuple[Path, ...]:
    """Own build scripts by their workspace package, never a shared custom-build name."""
    packages = [row for row in metadata["packages"] if row["id"] in metadata["workspace_members"]]
    prefixes = {
        spelling
        for row in packages
        for name in (
            row["name"],
            *(target["name"] for target in row["targets"] if target["kind"] != ["custom-build"]),
        )
        for spelling in (name, name.replace("-", "_"), "lib" + name.replace("-", "_"))
    }
    return tuple(
        path
        for path in target.rglob("*")
        if path.is_file() or path.is_symlink()
        if any(
            part == prefix or part.startswith((prefix + "-", prefix + "."))
            for part in path.relative_to(target).parts
            for prefix in prefixes
        )
    )


def contains_binding(path: Path, expected: bytes) -> bool:
    """Search large native outputs without loading an entire engine into Python memory."""
    overlap = b""
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            data = overlap + chunk
            if expected in data:
                return True
            overlap = data[-len(expected) :]
    return False


def prepared_outputs(
    bindings: Sequence[CompilerBinding], messages: list[dict[str, Any]]
) -> dict[Path, OutputIdentity]:
    """Authenticate the compiled artifacts, dep-info and non-null engine binding bytes."""
    paths = {binding.embedded for binding in bindings}
    for row in messages:
        if row["reason"] == "compiler-artifact":
            paths.update(Path(name) for name in row["filenames"])
            paths.update(artifact_dep_info(row))
    for binding in bindings:
        binaries = [
            Path(row["executable"])
            for row in messages
            if row["reason"] == "compiler-artifact"
            and row["package_id"] == binding.package
            and row["target"]["kind"] == ["bin"]
            and row["profile"]["test"] is False
            and row.get("executable") is not None
        ]
        if not binaries or any(
            not contains_binding(binary, binding.encoded) for binary in binaries
        ):
            raise SourceInputError("engine binary omitted its verified non-null source binding")
    return {path: output_identity(path) for path in paths}


def debug_profile_files(target: Path) -> frozenset[Path]:
    """Count every regular profile file, including outputs from a different unit hash."""
    profile = target / "debug"
    if profile.is_symlink() or not profile.is_dir():
        raise SourceInputError("instrumented debug profile is not a regular directory")
    return frozenset(path for path in profile.rglob("*") if stat.S_ISREG(path.lstat().st_mode))


def verify_collection_outputs(
    target: Path, prepared: Mapping[Path, OutputIdentity], profile_files: frozenset[Path]
) -> None:
    """Prove both the prepared identities and the complete compiled file roster survived."""
    if debug_profile_files(target) != profile_files:
        raise SourceInputError("collection added or removed an instrumented debug profile file")
    if any(output_identity(path) != identity for path, identity in prepared.items()):
        raise SourceInputError("collection rebuilt or modified a prepared compiler output")
