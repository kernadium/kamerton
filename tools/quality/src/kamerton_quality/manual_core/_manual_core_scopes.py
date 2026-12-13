"""Authenticate the closed manual-core exception and source-scope registries."""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

import rfc8785
from kamerton_build.strict_json import StrictJsonError, loads_unique_json

from ._manual_core_scopes_native import (
    _EXPECTED_MOJO_OPTIMIZER_DEVICE_ROLE,
    registered_julia_optimizer_roles,
    registered_native_optimizer_roles,
    registered_python_optimizer_roles,
)

_SCOPE_REGISTRY_PATH = "spec/manual-core-scopes.json"
_EXCEPTION_REGISTRY_PATH = "spec/manual-core-exceptions.json"
_DOCUMENT_FIELDS = {
    "exception_registry",
    "optimizer_device_roles",
    "revision",
    "schema",
    "scopes",
}
_BINDING_FIELDS = {"path"}
_EXCEPTION_DOCUMENT_FIELDS = {
    "contract_surface",
    "entries",
    "revision",
    "schema",
    "status",
}
_EXCEPTION_ENTRY_FIELDS = {
    "allowed_scope",
    "configuration_scope",
    "family_id",
    "family_name",
    "forbidden_delegations",
    "independent_gradient_path",
    "mechanism",
}
_SCOPE_FIELDS = {"family_id", "source_root"}
_OPTIMIZER_DEVICE_ROLE_FIELDS = {
    "adapter_selector",
    "device_permitted_compiler_namespaces",
    "device_program_selector",
    "engine_id",
    "host_forbidden_namespaces",
    "host_optimizer_selector",
    "projection_id",
    "static_program_bindings",
}
_SELECTOR_FIELDS = {"files", "roots"}
_FORBIDDEN_DELEGATIONS = (
    "model_definition",
    "optimizer",
    "conformance_semantics",
    "state_layout",
    "result_verification",
)
_EXPECTED_EXCEPTIONS = (
    ("rust_burn", "Burn", "burn_autodiff", "spec_exact_manual_or_reference_backward"),
    (
        "python_jax",
        "JAX",
        "jax_grad",
        "spec_exact_reference_backward",
    ),
)
_EXPECTED_SCOPES = (
    ("rust_burn", "src/rust/burn/src"),
    ("python_jax", "src/python/jax"),
)
_SCOPE_REVISION = 1
_FAMILY_ID = re.compile(r"[a-z][a-z0-9_]*\Z", flags=re.ASCII)


class ScopeRegistryError(ValueError):
    """Raised when the scope registry or its bound denominator is invalid."""

    def __init__(self, rule_id: str, subject: str, message: str) -> None:
        super().__init__(f"{rule_id} {subject}: {message}")
        self.rule_id = rule_id
        self.subject = subject
        self.message = message


@dataclass(frozen=True, order=True, slots=True)
class ManualCoreScope:
    """One exact source root owned by a closed autodiff exception."""

    family_id: str
    source_root: PurePosixPath


@dataclass(frozen=True, order=True, slots=True)
class SourceSelector:
    """Exact files and roots assigned to one optimizer-device source role."""

    files: tuple[PurePosixPath, ...]
    roots: tuple[PurePosixPath, ...]

    def contains(self, path: PurePosixPath) -> bool:
        """Return whether a repository-relative path has this exact role."""

        return path in self.files or any(path.is_relative_to(root) for root in self.roots)


OptimizerDeviceRoleKind = Literal["adapter", "device_program", "host_optimizer"]


@dataclass(frozen=True, order=True, slots=True)
class OptimizerDeviceRole:
    """One approved consumer's closed host, program, and adapter selectors."""

    engine_id: str
    projection_id: str
    host_optimizer_selector: SourceSelector
    device_program_selector: SourceSelector
    adapter_selector: SourceSelector
    device_permitted_compiler_namespaces: tuple[str, ...]
    host_forbidden_namespaces: tuple[str, ...]
    static_program_bindings: tuple[str, ...]
    data_only_program_files: tuple[PurePosixPath, ...] = ()

    @property
    def explicit_source_files(self) -> tuple[PurePosixPath, ...]:
        """Files named individually in the three source roles, excluding directory selectors."""
        return (
            *self.host_optimizer_selector.files,
            *self.device_program_selector.files,
            *self.adapter_selector.files,
        )

    def source_kind(self, path: PurePosixPath) -> OptimizerDeviceRoleKind | None:
        """Classify a path by this role's selectors: device program, host optimizer, adapter."""

        if self.device_program_selector.contains(path):
            return "device_program"
        if self.host_optimizer_selector.contains(path):
            return "host_optimizer"
        if self.adapter_selector.contains(path):
            return "adapter"
        return None


@dataclass(frozen=True, slots=True)
class ScopeRegistry:
    """Authenticated manual-core scope denominator and byte identity."""

    scopes: tuple[ManualCoreScope, ...]
    optimizer_device_roles: tuple[OptimizerDeviceRole, ...]
    byte_count: int
    sha256: str

    @property
    def family_ids(self) -> tuple[str, ...]:
        """Return family identifiers in their authenticated registry order."""

        return tuple(scope.family_id for scope in self.scopes)


def _fail(rule_id: str, subject: str, message: str) -> ScopeRegistryError:
    return ScopeRegistryError(rule_id, subject, message)


def _repository_root(path: Path) -> Path:
    try:
        metadata = path.lstat()
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise _fail("MCORE_SCOPE_ROOT", str(path), "repository root is unavailable") from error
    if (
        not path.is_absolute()
        or path != resolved
        or path.is_symlink()
        or not stat.S_ISDIR(metadata.st_mode)
    ):
        raise _fail("MCORE_SCOPE_ROOT", str(path), "repository root is not canonical")
    return resolved


def _fixed_file(root: Path, logical_path: str, subject: str) -> Path:
    current = root
    for part in PurePosixPath(logical_path).parts:
        current /= part
        if current.is_symlink():
            raise _fail("MCORE_SCOPE_PATH", subject, "path traverses a symlink")
    try:
        resolved = current.resolve(strict=True)
    except OSError as error:
        raise _fail("MCORE_SCOPE_FILE", subject, "file is missing") from error
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise _fail("MCORE_SCOPE_PATH", subject, "file escapes its repository root")
    return resolved


def _regular_bytes(path: Path, subject: str) -> bytes:
    try:
        metadata = path.lstat()
        if path.is_symlink() or not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise OSError
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
                raise OSError
            return stream.read()
    except OSError as error:
        raise _fail("MCORE_SCOPE_FILE", subject, "file is missing or not singly linked") from error


def _strict_object(serialized: bytes, subject: str, *, canonical: bool) -> Mapping[str, object]:
    try:
        parsed = loads_unique_json(serialized.decode("utf-8", errors="strict"))
    except (StrictJsonError, UnicodeError) as error:
        raise _fail("MCORE_SCOPE_JSON", subject, "file is not strict UTF-8 JSON") from error
    if not isinstance(parsed, dict) or not all(isinstance(key, str) for key in parsed):
        raise _fail("MCORE_SCOPE_SCHEMA", subject, "top level must be an object")
    if canonical and rfc8785.dumps(cast(Any, parsed)) != serialized:
        raise _fail("MCORE_SCOPE_CANONICAL", subject, "bytes are not RFC 8785 canonical")
    return cast(Mapping[str, object], parsed)


def _object(value: object, subject: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise _fail("MCORE_SCOPE_SCHEMA", subject, "value must be an object")
    return cast(Mapping[str, object], value)


def _exception_identity(entry_value: object) -> tuple[str, str, str, str]:
    entry = _object(entry_value, "exception_registry.entries")
    identity = (
        entry.get("family_id"),
        entry.get("family_name"),
        entry.get("mechanism"),
        entry.get("independent_gradient_path"),
    )
    delegations = entry.get("forbidden_delegations")
    if (
        set(entry) != _EXCEPTION_ENTRY_FIELDS
        or not all(isinstance(value, str) for value in identity)
        or entry.get("allowed_scope") != "gradient_derivation_only"
        or entry.get("configuration_scope") != "autodiff_configuration_only"
        or not isinstance(delegations, list)
        or tuple(delegations) != _FORBIDDEN_DELEGATIONS
    ):
        raise _fail(
            "MCORE_EXCEPTION_POLICY",
            "exception_registry.entries",
            "closed exception policy differs",
        )
    typed_identity = cast(tuple[str, str, str, str], identity)
    if _FAMILY_ID.fullmatch(typed_identity[0]) is None:
        raise _fail(
            "MCORE_EXCEPTION_FAMILIES",
            "exception_registry",
            "closed family denominator is malformed",
        )
    return typed_identity


def _bound_family_ids(root: Path, binding_value: object) -> tuple[str, ...]:
    binding = _object(binding_value, "exception_registry")
    if set(binding) != _BINDING_FIELDS or binding.get("path") != _EXCEPTION_REGISTRY_PATH:
        raise _fail("MCORE_SCOPE_BINDING", "exception_registry", "binding fields/path differ")
    path = _fixed_file(root, _EXCEPTION_REGISTRY_PATH, _EXCEPTION_REGISTRY_PATH)
    serialized = _regular_bytes(path, _EXCEPTION_REGISTRY_PATH)
    registry = _strict_object(serialized, _EXCEPTION_REGISTRY_PATH, canonical=False)
    entries = registry.get("entries")
    if (
        set(registry) != _EXCEPTION_DOCUMENT_FIELDS
        or registry.get("contract_surface") is not False
        or registry.get("schema") != "kamerton.manual-core-exceptions/v1"
        or type(registry.get("revision")) is not int
        or registry.get("revision") != 1
        or registry.get("status") != "closed"
        or not isinstance(entries, list)
    ):
        raise _fail("MCORE_EXCEPTION_POLICY", "exception_registry", "closed registry differs")
    identities = tuple(_exception_identity(entry) for entry in entries)
    if identities != _EXPECTED_EXCEPTIONS:
        raise _fail(
            "MCORE_EXCEPTION_FAMILIES",
            "exception_registry",
            "closed family denominator is malformed",
        )
    return tuple(identity[0] for identity in identities)


def _scope_rows(value: object) -> tuple[ManualCoreScope, ...]:
    if not isinstance(value, list):
        raise _fail("MCORE_SCOPE_SCHEMA", _SCOPE_REGISTRY_PATH, "scopes must be an array")
    rows: list[ManualCoreScope] = []
    for raw_row in value:
        row = _object(raw_row, "scopes")
        family_id = row.get("family_id")
        source_root = row.get("source_root")
        if (
            set(row) != _SCOPE_FIELDS
            or not isinstance(family_id, str)
            or not isinstance(source_root, str)
        ):
            raise _fail("MCORE_SCOPE_SCHEMA", "scopes", "scope row fields differ")
        path = PurePosixPath(source_root)
        if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
            raise _fail("MCORE_SCOPE_SCHEMA", "scopes", "source root is unsafe")
        rows.append(ManualCoreScope(family_id, path))
    observed = tuple((row.family_id, row.source_root.as_posix()) for row in rows)
    if observed != _EXPECTED_SCOPES:
        raise _fail(
            "MCORE_SCOPE_SCHEMA", "scopes", "exact rust_burn/python_jax source roots differ"
        )
    return tuple(rows)


def _safe_paths(value: object, subject: str) -> tuple[PurePosixPath, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise _fail("MCORE_SCOPE_SCHEMA", subject, "selector paths must be strings")
    paths = tuple(PurePosixPath(item) for item in cast(list[str], value))
    if any(
        path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts) for path in paths
    ):
        raise _fail("MCORE_SCOPE_SCHEMA", subject, "selector path is unsafe")
    return paths


def _selector(value: object, subject: str) -> SourceSelector:
    row = _object(value, subject)
    if set(row) != _SELECTOR_FIELDS:
        raise _fail("MCORE_SCOPE_SCHEMA", subject, "selector fields differ")
    return SourceSelector(
        files=_safe_paths(row.get("files"), f"{subject}.files"),
        roots=_safe_paths(row.get("roots"), f"{subject}.roots"),
    )


def _string_tuple(value: object, subject: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise _fail("MCORE_SCOPE_SCHEMA", subject, "values must be strings")
    return tuple(cast(list[str], value))


def _hip_data_only_files(row: Mapping[str, object]) -> tuple[PurePosixPath, ...]:
    """Authenticate the one data header and its two already registered consumers."""
    root = "src/cpp/hip/source/optimizer/device_program"
    namespace = "kamerton::hip::optimizer::device_program"
    header = f"{root}/q8_moment_views.hpp"
    consumers = [
        f"{root}/hybrid_q8_program.hpp#{namespace}::UpdateHybridQ8Block",
        f"{root}/reset_program.hpp#{namespace}::ResetHybridQ8Block",
    ]
    if row.get("data_only_program_dependencies") != {header: consumers}:
        raise _fail("MCORE_SCOPE_SCHEMA", header, "expected the two registered HIP Q8 consumers")
    return (PurePosixPath(header),)


def _optimizer_device_role(value: object) -> OptimizerDeviceRole:
    row = _object(value, "optimizer_device_roles")
    engine_id = row.get("engine_id")
    projection_id = row.get("projection_id")
    fields = _OPTIMIZER_DEVICE_ROLE_FIELDS
    if engine_id == "cpp_hip":
        fields = fields | {"data_only_program_dependencies"}
    if (
        set(row) != fields
        or not isinstance(engine_id, str)
        or not isinstance(projection_id, str)
        or _FAMILY_ID.fullmatch(engine_id) is None
    ):
        raise _fail("MCORE_SCOPE_SCHEMA", "optimizer_device_roles", "role fields differ")
    return OptimizerDeviceRole(
        engine_id=engine_id,
        data_only_program_files=_hip_data_only_files(row) if engine_id == "cpp_hip" else (),
        projection_id=projection_id,
        host_optimizer_selector=_selector(
            row.get("host_optimizer_selector"), "host_optimizer_selector"
        ),
        device_program_selector=_selector(
            row.get("device_program_selector"), "device_program_selector"
        ),
        adapter_selector=_selector(row.get("adapter_selector"), "adapter_selector"),
        device_permitted_compiler_namespaces=_string_tuple(
            row.get("device_permitted_compiler_namespaces"),
            "device_permitted_compiler_namespaces",
        ),
        host_forbidden_namespaces=_string_tuple(
            row.get("host_forbidden_namespaces"), "host_forbidden_namespaces"
        ),
        static_program_bindings=_string_tuple(
            row.get("static_program_bindings"), "static_program_bindings"
        ),
    )


def _optimizer_device_roles(value: object, root: Path) -> tuple[OptimizerDeviceRole, ...]:
    if not isinstance(value, list):
        raise _fail("MCORE_SCOPE_SCHEMA", "optimizer_device_roles", "roles must be an array")
    roles = tuple(_optimizer_device_role(item) for item in value)
    observed = tuple(
        (
            role.engine_id,
            role.projection_id,
            tuple(path.as_posix() for path in role.host_optimizer_selector.files),
            tuple(path.as_posix() for path in role.host_optimizer_selector.roots),
            tuple(path.as_posix() for path in role.device_program_selector.files),
            tuple(path.as_posix() for path in role.device_program_selector.roots),
            tuple(path.as_posix() for path in role.adapter_selector.files),
            tuple(path.as_posix() for path in role.adapter_selector.roots),
            role.device_permitted_compiler_namespaces,
            role.host_forbidden_namespaces,
            role.static_program_bindings,
        )
        for role in roles
    )
    try:
        native = registered_native_optimizer_roles(root)
        julia = registered_julia_optimizer_roles(root)
        python = registered_python_optimizer_roles(root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise _fail("MCORE_SCOPE_BINDING", "optimizer_device_roles", str(error)) from error
    non_julia = tuple(role for role in observed if role[1] != "julia")
    expected_non_julia = tuple(
        sorted(
            (_EXPECTED_MOJO_OPTIMIZER_DEVICE_ROLE, *native, *python),
            key=lambda role: str(role[0]),
        )
    )
    if non_julia != expected_non_julia:
        raise _fail(
            "MCORE_SCOPE_SCHEMA",
            "optimizer_device_roles",
            "exact registered optimizer-device roles differ",
        )
    if tuple(role for role in observed if role[1] == "julia") != julia or tuple(
        role[0] for role in observed
    ) != tuple(sorted(role[0] for role in observed)):
        raise _fail(
            "MCORE_SCOPE_SCHEMA", "optimizer_device_roles", "exact registered Julia roles differ"
        )
    return roles


def load_scope_registry(repository_root: Path) -> ScopeRegistry:
    """Authenticate the exact v1 exception and optimizer-device roles."""

    root = _repository_root(repository_root)
    path = _fixed_file(root, _SCOPE_REGISTRY_PATH, _SCOPE_REGISTRY_PATH)
    serialized = _regular_bytes(path, _SCOPE_REGISTRY_PATH)
    document = _strict_object(serialized, _SCOPE_REGISTRY_PATH, canonical=True)
    if (
        set(document) != _DOCUMENT_FIELDS
        or document.get("schema") != "kamerton.manual-core-scopes/v1"
        or type(document.get("revision")) is not int
        or document.get("revision") != _SCOPE_REVISION
    ):
        raise _fail("MCORE_SCOPE_SCHEMA", _SCOPE_REGISTRY_PATH, "v1 envelope differs")
    family_ids = _bound_family_ids(root, document.get("exception_registry"))
    scopes = _scope_rows(document.get("scopes"))
    optimizer_device_roles = _optimizer_device_roles(document.get("optimizer_device_roles"), root)
    if tuple(scope.family_id for scope in scopes) != family_ids:
        raise _fail("MCORE_SCOPE_BINDING", "scopes", "scope and exception families differ")
    return ScopeRegistry(
        scopes,
        optimizer_device_roles,
        len(serialized),
        hashlib.sha256(serialized).hexdigest(),
    )


__all__: list[str] = []
