"""Static source, tool-cache and project-layout inputs for .NET coverage builds."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import rfc8785
from kamerton_build.strict_json import StrictJsonError, loads_unique_json

from . import coverage_dotnet

BUILD_ROOT = "build/coverage/dotnet"
BUILD_RECEIPT_PATH = f"{BUILD_ROOT}/dotnet-build-receipt.json"
OFFLINE_FEED_ROOT = f"{BUILD_ROOT}/offline-feed"
BUILD_EVIDENCE_NAMES = (
    "dotnet-build-receipt.json",
    "dotnet-build.stderr",
    "dotnet-build.stdout",
    "dotnet-restore.stderr",
    "dotnet-restore.stdout",
)
RUNTIME_REQUIREMENTS = {
    "dotnet_version": "11.0.100",
    "netcore_sdk_version": "11.0.100",
}
RUNTIME_ATTESTATION_FIXTURE = {
    "architecture": "x86_64",
    **RUNTIME_REQUIREMENTS,
    "operating_system": "linux",
}
_RESTORE_SUFFIXES = coverage_dotnet.DOTNET_RESTORE_SUFFIXES
_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)


class DotnetBuildError(ValueError):
    rule_id = "COV001_DOTNET_BUILD_SKIPPED"

    def __init__(self, message: str) -> None:
        super().__init__(f"{self.rule_id}: {message}")


class DotnetBuildNondeterministicError(DotnetBuildError):
    rule_id = "COV001_DOTNET_BUILD_NONDETERMINISTIC"


class DotnetPostBindMutationError(DotnetBuildError):
    rule_id = "COV001_DOTNET_POST_BIND_MUTATION"


class DotnetRestoreDriftError(DotnetBuildError):
    rule_id = "COV001_DOTNET_RESTORE_DRIFT"


class DotnetStaleRawError(DotnetBuildError):
    rule_id = "COV001_DOTNET_STALE_RAW"


class DotnetToolCacheMissingError(DotnetBuildError):
    rule_id = "COV001_DOTNET_TOOL_CACHE_MISSING"


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise DotnetBuildError(f"{label} is not an object")
    return cast(Mapping[str, object], value)


def _canonical(document: object) -> bytes:
    return rfc8785.dumps(cast(Any, document))


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _identity(repository_root: Path, path: Path) -> Mapping[str, object]:
    if path.is_symlink() or not path.is_file():
        raise DotnetBuildError(f"required regular file is absent: {path}")
    content = path.read_bytes()
    return {
        "byte_count": len(content),
        "path": path.relative_to(repository_root).as_posix(),
        "sha256": _sha256(content),
    }


def project_names() -> tuple[str, ...]:
    roots = (
        *coverage_dotnet.DOTNET_PRODUCTION_ROOTS,
        *coverage_dotnet.DOTNET_TEST_PROJECT_ROOTS,
    )
    return tuple(Path(root).name for root in roots)


def _layout(repository_root: Path) -> tuple[Path, tuple[Path, ...]]:
    layout_path = repository_root / "spec/dotnet-package-layout.json"
    try:
        layout = _object(
            loads_unique_json(layout_path.read_text(encoding="utf-8")), ".NET package layout"
        )
        projects = cast(list[object], layout.get("projects"))
        paths = tuple(
            repository_root / cast(str, _object(item, ".NET project").get("path"))
            for item in projects
        )
    except (OSError, UnicodeError, StrictJsonError, TypeError) as error:
        raise DotnetBuildError("the .NET package layout is invalid") from error
    names = tuple(path.stem for path in paths)
    if names != project_names() or layout.get("solution_path") != "src/dotnet/Kamerton.slnx":
        raise DotnetBuildError("the .NET project denominator differs")
    return layout_path, paths


def _staging_record(execution: Mapping[str, object]) -> tuple[str, int, str]:
    staging = _object(execution.get("artifact_staging"), "Coverlet staging")
    identity = _object(staging.get("identity"), "Coverlet staging identity")
    destination = staging.get("destination")
    byte_count, digest = identity.get("byte_count"), identity.get("sha256")
    valid = (
        isinstance(destination, str)
        and destination == f"{OFFLINE_FEED_ROOT}/{identity.get('artifact')}"
        and isinstance(byte_count, int)
        and not isinstance(byte_count, bool)
        and byte_count > 0
        and isinstance(digest, str)
        and _SHA256.fullmatch(digest) is not None
    )
    if not valid:
        raise DotnetToolCacheMissingError("the stamped Coverlet staging record differs")
    return cast(str, destination), cast(int, byte_count), cast(str, digest)


def _require_exact(path: Path, byte_count: int, digest: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise DotnetToolCacheMissingError("the stamped Coverlet nupkg is absent")
    content = path.read_bytes()
    if len(content) != byte_count or _sha256(content) != digest:
        raise DotnetToolCacheMissingError("the stamped Coverlet nupkg identity differs")
    return content


def stage_coverlet(
    repository_root: Path, execution: Mapping[str, object], global_packages_root: Path
) -> None:
    destination, byte_count, digest = _staging_record(execution)
    target = repository_root / destination
    source = (
        global_packages_root
        / "coverlet.msbuild"
        / coverage_dotnet.COVERLET_MSBUILD_VERSION
        / target.name
    )
    content = _require_exact(source, byte_count, digest)
    if target.exists() or target.is_symlink():
        _require_exact(target, byte_count, digest)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=f".{target.name}-", delete=False
        ) as stream:
            stream.write(content)
            temporary = Path(stream.name)
        try:
            os.link(temporary, target)
        except FileExistsError:
            _require_exact(target, byte_count, digest)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def staged_coverlet_path(repository_root: Path) -> Path:
    """Return the one decision-governed repository staging destination."""

    artifact = f"coverlet.msbuild.{coverage_dotnet.COVERLET_MSBUILD_VERSION}.nupkg"
    return repository_root / OFFLINE_FEED_ROOT / artifact


def validate_staged_coverlet_residue(
    repository_root: Path, execution: Mapping[str, object]
) -> None:
    """Require exact bytes when the optional retained-fallback staging file is present."""

    target = staged_coverlet_path(repository_root)
    if not target.exists() and not target.is_symlink():
        return
    destination, byte_count, digest = _staging_record(execution)
    if target != repository_root / destination:
        raise DotnetToolCacheMissingError("the stamped Coverlet staging destination differs")
    _require_exact(target, byte_count, digest)


def _census_identity(
    files: Sequence[coverage_dotnet.DotnetSourceFile],
) -> tuple[Mapping[str, object], ...]:
    return tuple(
        {"byte_count": item.byte_count, "path": item.path, "sha256": item.sha256}
        for item in sorted(files, key=lambda source: source.path)
    )


def static_input_fields(
    repository_root: Path,
    census: coverage_dotnet.DotnetCoverageCensus,
    execution: Mapping[str, object],
    *,
    require_staged: bool = True,
) -> Mapping[str, object]:
    _layout_path, projects = _layout(repository_root)
    controls = coverage_dotnet.msbuild_control_paths(repository_root)
    observed = tuple(path.relative_to(repository_root).as_posix() for path in controls)
    if observed != (
        ".editorconfig",
        "Directory.Build.props",
        "Directory.Packages.props",
        "src/dotnet/SnapshotProducer.targets",
        "src/dotnet/TestCoverage.targets",
    ):
        raise DotnetBuildError("the repo-local MSBuild control denominator differs")
    locks = tuple(path.parent / "packages.lock.json" for path in projects)
    static_paths = (
        *controls,
        repository_root / "global.json",
        repository_root / "src/dotnet/Kamerton.slnx",
        *projects,
        *locks,
    )
    destination, count, digest = _staging_record(execution)
    staged = (
        _identity(repository_root, repository_root / destination)
        if require_staged
        else {"byte_count": count, "path": destination, "sha256": digest}
    )
    entries = tuple(
        _identity(repository_root, path)
        for path in sorted(set(static_paths), key=lambda item: item.as_posix())
    )
    source = _census_identity(census.production)
    tests = _census_identity(census.tests)
    manifest = repository_root / coverage_dotnet.DOTNET_NONREPORTABLE_PATH
    return {
        "dotnet_coverage_nonreportable_manifest": _identity(repository_root, manifest),
        "dotnet_prebuild_files": entries,
        "dotnet_source_census": source,
        "dotnet_source_census_sha256": _sha256(_canonical(source)),
        "dotnet_staged_coverlet": staged,
        "dotnet_test_census": tests,
        "dotnet_test_census_sha256": _sha256(_canonical(tests)),
    }
