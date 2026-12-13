"""Fail-closed ARCH-001 external-codec lockfile and retained Mojo FFI shim identity check (Q10).

Verifies every ``allowed_external_codecs`` record in ``spec/decisions/ARCH-001.json`` against:
- Both Rust workspace lockfiles (``src/rust/Cargo.lock`` and ``src/rust/wasm/Cargo.lock``) for
  exact package version, ``cargo_lock_checksum``, and ``registry_source``.
- The workspace dependency pin in ``src/rust/Cargo.toml``.
- Internal consistency with ``allowed_dependency_edges`` named projection-scoped exceptions.
- Retained ``mojo_ffi_shim`` identity fields (without enforcing removed ``byte_count``/``sha256``):
  - ``source_identity.manifest.path`` and ``source_identity.rust_source.path`` exist as regular
    non-symlink files inside the repository.
  - The shim ``Cargo.toml`` matches ``package_identity.name``, ``package_identity.publish``, and
    (when present in ``ARCH-001.json``) ``package_identity.version``.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast

from .architecture_edges_model import (
    RULE_EXCEPTION_SCOPE,
    ArchitectureEdgeError,
    DependencyTarget,
    EdgeFinding,
)

CARGO_LOCK_PATHS = (Path("src/rust/Cargo.lock"), Path("src/rust/wasm/Cargo.lock"))
WORKSPACE_MANIFEST_PATH = Path("src/rust/Cargo.toml")
_DECISION_PATH = "spec/decisions/ARCH-001.json"
_REQUIRED_SOURCE_KEYS = ("manifest", "rust_source")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class CodecPackagePin:
    name: str
    version: str
    checksum: str
    registry_source: str
    default_features: bool
    permitted_projections: frozenset[str]


@dataclass(frozen=True, slots=True)
class ShimRetainedIdentity:
    name: str
    publish: bool
    version: str | None
    source_paths: tuple[tuple[str, str], ...]


def _require_nonempty_str(table: Mapping[str, object], key: str, label: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ArchitectureEdgeError(f"ARCH-001 {label}.{key} must be a nonempty string")
    return value


def _require_bool(table: Mapping[str, object], key: str, label: str) -> bool:
    value = table.get(key)
    if type(value) is not bool:
        raise ArchitectureEdgeError(f"ARCH-001 {label}.{key} must be a boolean")
    return value


def _require_normalized_relative_path(path: str, label: str) -> str:
    posix = PurePosixPath(path)
    if (
        path == "."
        or "\\" in path
        or posix.is_absolute()
        or ".." in posix.parts
        or posix.as_posix() != path
    ):
        raise ArchitectureEdgeError(f"ARCH-001 {label} must be normalized repository-relative")
    return path


def _parse_codec_pin(row: Mapping[str, object]) -> CodecPackagePin:
    raw_identity = row.get("package_identity")
    if not isinstance(raw_identity, dict):
        raise ArchitectureEdgeError("ARCH-001 external codec package_identity must be an object")
    identity = cast(Mapping[str, object], raw_identity)
    raw_projections = row.get("permitted_projections")
    if not isinstance(raw_projections, list) or not all(
        isinstance(item, str) for item in raw_projections
    ):
        raise ArchitectureEdgeError("ARCH-001 external codec permitted_projections is invalid")
    checksum = _require_nonempty_str(identity, "cargo_lock_checksum", "package_identity")
    if _SHA256_PATTERN.fullmatch(checksum) is None:
        raise ArchitectureEdgeError("ARCH-001 package_identity.cargo_lock_checksum is not sha256")
    return CodecPackagePin(
        name=_require_nonempty_str(identity, "name", "package_identity"),
        version=_require_nonempty_str(identity, "version", "package_identity"),
        checksum=checksum,
        registry_source=_require_nonempty_str(identity, "registry_source", "package_identity"),
        default_features=_require_bool(identity, "default_features", "package_identity"),
        permitted_projections=frozenset(cast(list[str], raw_projections)),
    )


def _parse_shim_identity(row: Mapping[str, object]) -> ShimRetainedIdentity | None:
    raw_shim = row.get("mojo_ffi_shim")
    if raw_shim is None:
        return None
    if not isinstance(raw_shim, dict):
        raise ArchitectureEdgeError("ARCH-001 mojo_ffi_shim must be an object")
    shim = cast(Mapping[str, object], raw_shim)
    raw_package = shim.get("package_identity")
    raw_sources = shim.get("source_identity")
    if not isinstance(raw_package, dict) or not isinstance(raw_sources, dict):
        raise ArchitectureEdgeError("ARCH-001 mojo_ffi_shim identities must be objects")
    package = cast(Mapping[str, object], raw_package)
    sources_map = cast(Mapping[str, object], raw_sources)
    missing = [key for key in _REQUIRED_SOURCE_KEYS if key not in sources_map]
    if missing:
        raise ArchitectureEdgeError(f"ARCH-001 mojo_ffi_shim.source_identity missing {missing}")
    source_paths: list[tuple[str, str]] = []
    for role, raw_entry in sorted(sources_map.items()):
        if not isinstance(raw_entry, dict):
            raise ArchitectureEdgeError(f"ARCH-001 mojo_ffi_shim.source_identity.{role} malformed")
        relative = _require_normalized_relative_path(
            _require_nonempty_str(
                cast(Mapping[str, object], raw_entry), "path", f"source_identity.{role}"
            ),
            f"source_identity.{role}.path",
        )
        source_paths.append((role, relative))
    version: str | None = None
    if "version" in package:
        version = _require_nonempty_str(package, "version", "mojo_ffi_shim.package_identity")
    return ShimRetainedIdentity(
        name=_require_nonempty_str(package, "name", "mojo_ffi_shim.package_identity"),
        publish=_require_bool(package, "publish", "mojo_ffi_shim.package_identity"),
        version=version,
        source_paths=tuple(source_paths),
    )


def _drift_finding(
    path: str, line: int, message: str, target_name: str, target_role: str
) -> EdgeFinding:
    return EdgeFinding(
        RULE_EXCEPTION_SCOPE,
        path,
        line,
        message,
        "configuration",
        DependencyTarget("external_codec", target_name, target_role),
    )


def _read_regular_bytes(repository_root: Path, relative: str) -> tuple[bytes | None, str | None]:
    resolved_root = repository_root.resolve()
    target = resolved_root / relative
    if target.is_symlink() or not target.is_file():
        return None, f"{relative} is missing or not a regular file"
    resolved = target.resolve()
    if not resolved.is_relative_to(resolved_root):
        return None, f"{relative} resolves outside repository root"
    return resolved.read_bytes(), None


def _line_of_match(text: str, needle: str) -> int:
    for number, line in enumerate(text.splitlines(), start=1):
        if needle in line:
            return number
    return 1


def _audit_cargo_lock(
    repository_root: Path, lock_relative: Path, pin: CodecPackagePin
) -> Iterator[EdgeFinding]:
    relative = lock_relative.as_posix()
    raw_bytes, error = _read_regular_bytes(repository_root, relative)
    if raw_bytes is None:
        yield _drift_finding(
            relative, 1, f"{error} for ARCH-001 codec {pin.name} {pin.version}", pin.name, "lock"
        )
        return
    try:
        text = raw_bytes.decode("utf-8")
        document = tomllib.loads(text)
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as parse_error:
        yield _drift_finding(
            relative, 1, f"{relative} is not valid Cargo.lock TOML: {parse_error}", pin.name, "lock"
        )
        return
    packages = document.get("package")
    if not isinstance(packages, list):
        yield _drift_finding(relative, 1, f"{relative} has no [[package]] list", pin.name, "lock")
        return
    matches = [
        cast(Mapping[str, object], entry)
        for entry in packages
        if isinstance(entry, dict) and entry.get("name") == pin.name
    ]
    if len(matches) != 1:
        yield _drift_finding(
            relative,
            1,
            f"ARCH-001 codec {pin.name} {pin.version} appears {len(matches)} time(s) in {relative}",
            f"{pin.name}:count",
            "cargo_lock",
        )
        return
    entry = matches[0]
    line = _line_of_match(text, f'name = "{pin.name}"')
    checks = (
        ("version", pin.version, entry.get("version")),
        ("checksum", pin.checksum, entry.get("checksum")),
        ("source", pin.registry_source, entry.get("source")),
    )
    for field, expected, observed in checks:
        if observed != expected:
            yield _drift_finding(
                relative,
                line,
                f"ARCH-001 codec {pin.name} {field} drift in {relative}: "
                f"ARCH-001 declares {expected!r}, lockfile has {observed!r}",
                f"{pin.name}:{field}",
                "cargo_lock",
            )


def _workspace_pin_findings(
    relative: str, text: str, dependencies: Mapping[str, object], pin: CodecPackagePin
) -> Iterator[EdgeFinding]:
    if pin.name not in dependencies:
        return
    spec = dependencies[pin.name]
    observed_version = (
        spec if isinstance(spec, str) else (spec.get("version") if isinstance(spec, dict) else None)
    )
    expected_req = f"={pin.version}"
    line = _line_of_match(text, f"{pin.name} ")
    if observed_version != expected_req:
        yield _drift_finding(
            relative,
            line,
            f"ARCH-001 workspace pin for {pin.name} drifted: "
            f"ARCH-001 declares {expected_req!r}, {relative} has {observed_version!r}",
            f"{pin.name}:workspace_version",
            "workspace_manifest",
        )
    if isinstance(spec, dict) and "default-features" in spec:
        observed_default = spec.get("default-features")
        if observed_default is not pin.default_features:
            yield _drift_finding(
                relative,
                line,
                f"ARCH-001 workspace default-features for {pin.name} drifted: "
                f"expected {pin.default_features!r}, observed {observed_default!r}",
                f"{pin.name}:default_features",
                "workspace_manifest",
            )


def _audit_workspace_manifest(repository_root: Path, pin: CodecPackagePin) -> Iterator[EdgeFinding]:
    relative = WORKSPACE_MANIFEST_PATH.as_posix()
    raw_bytes, error = _read_regular_bytes(repository_root, relative)
    if raw_bytes is None:
        yield _drift_finding(
            relative, 1, f"{error} for ARCH-001 codec {pin.name}", pin.name, "workspace_manifest"
        )
        return
    try:
        text = raw_bytes.decode("utf-8")
        document = tomllib.loads(text)
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as parse_error:
        yield _drift_finding(
            relative,
            1,
            f"{relative} is invalid TOML: {parse_error}",
            pin.name,
            "workspace_manifest",
        )
        return
    workspace = document.get("workspace")
    dependencies = workspace.get("dependencies") if isinstance(workspace, dict) else None
    if isinstance(dependencies, dict):
        yield from _workspace_pin_findings(
            relative, text, cast(Mapping[str, object], dependencies), pin
        )


def _audit_shim_manifest(
    repository_root: Path, shim: ShimRetainedIdentity, manifest_path: str
) -> Iterator[EdgeFinding]:
    raw_bytes, error = _read_regular_bytes(repository_root, manifest_path)
    if raw_bytes is None:
        yield _drift_finding(
            manifest_path, 1, f"{error} for ARCH-001 shim {shim.name}", shim.name, "shim_manifest"
        )
        return
    try:
        text = raw_bytes.decode("utf-8")
        document = tomllib.loads(text)
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as parse_error:
        yield _drift_finding(
            manifest_path,
            1,
            f"{manifest_path} invalid TOML: {parse_error}",
            shim.name,
            "shim_manifest",
        )
        return
    package = document.get("package")
    if not isinstance(package, dict):
        yield _drift_finding(
            manifest_path, 1, f"{manifest_path} has no [package] table", shim.name, "shim_manifest"
        )
        return
    checks: list[tuple[str, object, object]] = [
        ("name", shim.name, package.get("name")),
        ("publish", shim.publish, package.get("publish")),
    ]
    if shim.version is not None:
        checks.append(("version", shim.version, package.get("version")))
    for field, expected, observed in checks:
        if type(observed) is not type(expected) or observed != expected:
            line = _line_of_match(text, f"{field} =")
            yield _drift_finding(
                manifest_path,
                line,
                f"ARCH-001 mojo_ffi_shim.package_identity.{field} drift in {manifest_path}: "
                f"ARCH-001 declares {expected!r}, manifest has {observed!r}",
                f"{shim.name}:{field}",
                "shim_manifest",
            )


def _audit_shim_retained_identity(
    repository_root: Path, shim: ShimRetainedIdentity
) -> Iterator[EdgeFinding]:
    for role, relative in shim.source_paths:
        if role == "manifest":
            yield from _audit_shim_manifest(repository_root, shim, relative)
            continue
        raw_bytes, error = _read_regular_bytes(repository_root, relative)
        if raw_bytes is None:
            yield _drift_finding(
                relative,
                1,
                f"{error} for ARCH-001 mojo_ffi_shim.source_identity.{role}",
                f"{shim.name}:{role}",
                "shim_source",
            )


def _audit_exception_pointers(
    normative: Mapping[str, object], index: int, pin: CodecPackagePin
) -> Iterator[EdgeFinding]:
    pointer = f"/normative_value/allowed_external_codecs/{index}"
    expected = f"external_codec:{pin.name}:{pin.version}"
    rows = normative.get("allowed_dependency_edges")
    if not isinstance(rows, list):
        return
    for raw_row in rows:
        if not isinstance(raw_row, dict):
            continue
        for raw_exc in cast(list[object], raw_row.get("named_projection_scoped_exceptions", [])):
            if not isinstance(raw_exc, dict) or raw_exc.get("registry_pointer") != pointer:
                continue
            observed = raw_exc.get("dependency")
            if observed != expected:
                yield _drift_finding(
                    _DECISION_PATH,
                    1,
                    f"ARCH-001 named exception at {pointer} declares {observed!r}, "
                    f"expected {expected!r}",
                    f"{pin.name}:exception_dependency",
                    "decision_consistency",
                )


def audit_external_codec_identities(
    repository_root: Path, decision: Mapping[str, object]
) -> Iterator[EdgeFinding]:
    """Fail-closed audit of ARCH-001 allowed_external_codecs pins and retained shim identity."""

    normative = decision.get("normative_value")
    if not isinstance(normative, dict):
        raise ArchitectureEdgeError("ARCH-001 decision normative_value is malformed")
    raw_codecs = normative.get("allowed_external_codecs")
    if not isinstance(raw_codecs, list) or not raw_codecs:
        raise ArchitectureEdgeError("ARCH-001 allowed_external_codecs must be a nonempty array")
    for index, raw_row in enumerate(raw_codecs):
        if not isinstance(raw_row, dict):
            raise ArchitectureEdgeError("ARCH-001 allowed_external_codecs row must be an object")
        row = cast(Mapping[str, object], raw_row)
        pin = _parse_codec_pin(row)
        yield from _audit_exception_pointers(cast(Mapping[str, object], normative), index, pin)
        if "rust" in pin.permitted_projections:
            for lock_path in CARGO_LOCK_PATHS:
                yield from _audit_cargo_lock(repository_root, lock_path, pin)
            yield from _audit_workspace_manifest(repository_root, pin)
        shim = _parse_shim_identity(row)
        if shim is not None:
            yield from _audit_shim_retained_identity(repository_root, shim)


def bind_fixture_codec_files(decision: dict[str, object]) -> dict[str, str]:
    """Synthesize Cargo.lock and retained shim files consistent with a fixture ARCH-001."""

    normative = cast(dict[str, object], decision["normative_value"])
    raw_codecs = cast(list[dict[str, object]], normative["allowed_external_codecs"])
    files: dict[str, str] = {}
    for row in raw_codecs:
        pin = _parse_codec_pin(row)
        lock_text = (
            "# Synthetic fixture Cargo.lock matching ARCH-001.\nversion = 4\n\n"
            f'[[package]]\nname = "{pin.name}"\nversion = "{pin.version}"\n'
            f'source = "{pin.registry_source}"\nchecksum = "{pin.checksum}"\n'
        )
        for lock_path in CARGO_LOCK_PATHS:
            files[lock_path.as_posix()] = lock_text
        shim = _parse_shim_identity(row)
        if shim is not None:
            publish_literal = "true" if shim.publish else "false"
            version_value = shim.version if shim.version is not None else "0.1.0"
            for role, relative in shim.source_paths:
                if role == "manifest":
                    files[relative] = (
                        f'[package]\nname = "{shim.name}"\nversion = "{version_value}"\n'
                        f"publish = {publish_literal}\n"
                    )
                else:
                    files[relative] = "//! Synthetic fixture shim matching ARCH-001.\n"
    return files


__all__ = [
    "CARGO_LOCK_PATHS",
    "WORKSPACE_MANIFEST_PATH",
    "CodecPackagePin",
    "ShimRetainedIdentity",
    "audit_external_codec_identities",
    "bind_fixture_codec_files",
]
