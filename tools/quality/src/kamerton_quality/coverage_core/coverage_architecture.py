"""Run-start binding of active ARCH-001 architecture-conformance artifacts."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, cast

import rfc8785
from kamerton_build.strict_json import StrictJsonError, loads_unique_json

from ..coverage_dotnet import coverage_dotnet_build
from ..decision_contracts.decision_contract_errors import DecisionContractError
from ..decision_contracts.dotnet_design import validate_dotnet_layout_document

_ARCH_PATH = "spec/decisions/ARCH-001.json"
_COV_PATH = "spec/decisions/COV-001.json"
_DOTNET_ENGINE_ID = "dotnet_educational"
_DOTNET_OPTIMIZED_ENGINE_ID = "dotnet_optimized"
_ENGINE_PROJECTION_IDS = {
    "cpp_hip": "cpp",
    "cpp_kokkos": "cpp",
    _DOTNET_ENGINE_ID: "csharp_dotnet",
    _DOTNET_OPTIMIZED_ENGINE_ID: "csharp_dotnet",
    "julia": "julia",
    "mojo": "mojo",
    "python_triton": "python",
    "python_jax": "python",
    "python_iree": "python",
    "rust_educational": "rust",
    "rust_cubecl": "rust",
    "rust_burn": "rust",
    "rust_optimized": "rust",
}
_PROJECTION_ID = re.compile(r"^[a-z][a-z0-9_]*$")
_DESIGNATION_KEY = "architecture_conformance_artifacts"


class ArchitectureDesignationError(coverage_dotnet_build.DotnetBuildError):
    rule_id = "COV001_ARCH_ARTIFACT_DESIGNATION_INVALID"


class ArchitectureArtifactSetDriftError(coverage_dotnet_build.DotnetBuildError):
    rule_id = "COV001_ARCH_ARTIFACT_SET_DRIFT"


@dataclass(frozen=True, slots=True)
class ArchitectureBinding:
    active_arch_001_sha256: str
    artifacts: tuple[Mapping[str, str], ...]
    artifact_set_sha256: str

    def receipt_document(self) -> Mapping[str, object]:
        return {
            "active_arch_001_sha256": self.active_arch_001_sha256,
            "artifacts": list(self.artifacts),
            "artifact_set_sha256": self.artifact_set_sha256,
        }

    def portable_fields(self) -> Mapping[str, object]:
        return {
            "active_arch_001_sha256": self.active_arch_001_sha256,
            "architecture_conformance_artifact_set_sha256": self.artifact_set_sha256,
        }


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _require_canonical_relative(
    relative: str,
    *,
    error_type: type[
        coverage_dotnet_build.DotnetBuildError
    ] = coverage_dotnet_build.DotnetBuildError,
) -> PurePosixPath:
    pure = PurePosixPath(relative)
    if (
        not relative
        or "\0" in relative
        or "\\" in relative
        or pure.is_absolute()
        or any(part in {"", ".", ".."} for part in pure.parts)
        or pure.as_posix() != relative
    ):
        raise error_type("architecture-conformance artifact path is not canonical")
    return pure


def _regular_bytes(
    repository_root: Path,
    relative: str,
    *,
    error_type: type[
        coverage_dotnet_build.DotnetBuildError
    ] = coverage_dotnet_build.DotnetBuildError,
) -> bytes:
    _require_canonical_relative(relative, error_type=error_type)
    path = repository_root / relative
    if path.is_symlink() or not path.is_file():
        raise error_type("architecture-conformance artifact is not a regular file")
    try:
        path.resolve(strict=True).relative_to(repository_root.resolve(strict=True))
    except (OSError, ValueError) as error:
        raise error_type("architecture-conformance artifact escapes the workspace") from error
    return path.read_bytes()


def _designation_row(raw_row: object) -> tuple[str, str]:
    if not isinstance(raw_row, dict) or set(raw_row) != {"projection_id", "path"}:
        raise ArchitectureDesignationError(
            "architecture-conformance artifact designation is invalid"
        )
    projection_id = raw_row.get("projection_id")
    path = raw_row.get("path")
    if not isinstance(projection_id, str) or _PROJECTION_ID.fullmatch(projection_id) is None:
        raise ArchitectureDesignationError(
            "architecture-conformance artifact designation is invalid"
        )
    if not isinstance(path, str) or not path:
        raise ArchitectureDesignationError(
            "architecture-conformance artifact designation is invalid"
        )
    return projection_id, path


def _designation_rows(raw_rows: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ArchitectureDesignationError(
            "architecture-conformance artifact designation is invalid"
        )
    rows = tuple(_designation_row(raw_row) for raw_row in raw_rows)
    projection_ids = tuple(projection_id for projection_id, _path in rows)
    paths = tuple(path for _projection_id, path in rows)
    if (
        len(rows) != len(set(rows))
        or len(projection_ids) != len(set(projection_ids))
        or len(paths) != len(set(paths))
    ):
        raise ArchitectureDesignationError(
            "architecture-conformance artifact designation is invalid"
        )
    return tuple(sorted(rows))


def _registered_projection_ids(engine_ids: Sequence[str]) -> tuple[str, ...]:
    try:
        projection_ids = tuple(_ENGINE_PROJECTION_IDS[engine_id] for engine_id in engine_ids)
    except KeyError as error:
        raise ArchitectureDesignationError(
            "registered engine has no architecture projection"
        ) from error
    return tuple(dict.fromkeys(projection_ids))


def _dotnet_layout_path(repository_root: Path) -> str:
    content = _regular_bytes(
        repository_root, _COV_PATH, error_type=ArchitectureArtifactSetDriftError
    )
    try:
        document = loads_unique_json(content.decode("utf-8", errors="strict"))
    except (UnicodeError, StrictJsonError) as error:
        raise ArchitectureArtifactSetDriftError("active COV-001 is invalid") from error
    if not isinstance(document, dict):
        raise ArchitectureArtifactSetDriftError("active COV-001 is invalid")
    denominator = document.get("denominator")
    dotnet = denominator.get("csharp_dotnet") if isinstance(denominator, dict) else None
    profile = dotnet.get("two_engine_profile") if isinstance(dotnet, dict) else None
    activation = profile.get("activation") if isinstance(profile, dict) else None
    layout_relative = activation.get("layout_final_path") if isinstance(activation, dict) else None
    if not isinstance(layout_relative, str) or not layout_relative:
        raise ArchitectureArtifactSetDriftError("COV-001 layout_final_path is invalid")
    _require_canonical_relative(layout_relative, error_type=ArchitectureArtifactSetDriftError)
    return layout_relative


def _validate_dotnet_activation(repository_root: Path, engine_ids: Sequence[str]) -> None:
    """Reject either half of the atomic dotnet_optimized registry/layout activation."""

    layout_relative = _dotnet_layout_path(repository_root)
    layout_path = repository_root / layout_relative
    optimized_registered = _DOTNET_OPTIMIZED_ENGINE_ID in engine_ids
    if not layout_path.exists() and not layout_path.is_symlink():
        if optimized_registered:
            raise ArchitectureArtifactSetDriftError("dotnet_optimized package layout is absent")
        return
    layout = _regular_bytes(
        repository_root,
        layout_relative,
        error_type=ArchitectureArtifactSetDriftError,
    )
    try:
        document = loads_unique_json(layout.decode("utf-8", errors="strict"))
        if not isinstance(document, dict):
            raise ValueError("layout is not an object")
        validate_dotnet_layout_document(document, optimized_registered)
    except (UnicodeError, StrictJsonError, ValueError, DecisionContractError) as error:
        raise ArchitectureArtifactSetDriftError(
            "ARCH-001 dotnet_optimized registry/layout activation or guarantee differs"
        ) from error


def _active_designations(content: bytes) -> tuple[tuple[str, str], ...]:
    try:
        document = loads_unique_json(content.decode("utf-8", errors="strict"))
    except (UnicodeError, StrictJsonError) as error:
        raise coverage_dotnet_build.DotnetBuildError("active ARCH-001 is invalid") from error
    if not isinstance(document, dict) or document.get("decision_id") != "ARCH-001":
        raise coverage_dotnet_build.DotnetBuildError("active ARCH-001 identity differs")
    if rfc8785.dumps(cast(Any, document)) != content:
        raise coverage_dotnet_build.DotnetBuildError("active ARCH-001 is not canonical")
    revision = document.get("revision")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise coverage_dotnet_build.DotnetBuildError("active ARCH-001 revision is invalid")
    normative = document.get("normative_value")
    if not isinstance(normative, dict):
        raise coverage_dotnet_build.DotnetBuildError("active ARCH-001 normative value is invalid")
    if _DESIGNATION_KEY not in normative:
        raise ArchitectureDesignationError(
            "architecture-conformance artifact designation is absent"
        )
    return _designation_rows(normative[_DESIGNATION_KEY])


def resolve_architecture_binding(
    repository_root: Path, engine_ids: Sequence[str]
) -> ArchitectureBinding:
    arch_bytes = _regular_bytes(repository_root, _ARCH_PATH)
    designations = _active_designations(arch_bytes)
    if _DOTNET_ENGINE_ID in engine_ids or _DOTNET_OPTIMIZED_ENGINE_ID in engine_ids:
        _validate_dotnet_activation(repository_root, engine_ids)
    expected_projection_ids = frozenset(_registered_projection_ids(engine_ids))
    designated_projection_ids = frozenset(projection_id for projection_id, _path in designations)
    if designated_projection_ids != expected_projection_ids:
        raise ArchitectureDesignationError(
            "architecture-conformance projection denominator differs"
        )
    rows = tuple(
        {
            "projection_id": projection_id,
            "path": path,
            "sha256": _sha256(
                _regular_bytes(repository_root, path, error_type=ArchitectureDesignationError)
            ),
        }
        for projection_id, path in designations
    )
    set_digest = _sha256(rfc8785.dumps(cast(Any, list(rows))))
    return ArchitectureBinding(_sha256(arch_bytes), rows, set_digest)


def input_fields(
    repository_root: Path,
    engine_ids: Sequence[str],
    binding: ArchitectureBinding | None,
) -> Mapping[str, object]:
    resolved = binding or resolve_architecture_binding(repository_root, engine_ids)
    return resolved.portable_fields()


def validate_receipt_binding(value: object, portable_digests: Mapping[str, object]) -> None:
    if not isinstance(value, dict) or set(value) != {
        "active_arch_001_sha256",
        "artifacts",
        "artifact_set_sha256",
    }:
        raise ArchitectureArtifactSetDriftError("architecture-conformance receipt fields differ")
    rows = value.get("artifacts")
    if not isinstance(rows, list) or not rows:
        raise ArchitectureArtifactSetDriftError("architecture-conformance receipt rows differ")
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != {"projection_id", "path", "sha256"}
            or not all(isinstance(item, str) for item in row.values())
        ):
            raise ArchitectureArtifactSetDriftError("architecture-conformance receipt row differs")
    ordered = sorted(rows, key=lambda row: (row["projection_id"], row["path"]))
    set_digest = _sha256(rfc8785.dumps(cast(Any, ordered)))
    valid = (
        rows == ordered
        and value.get("active_arch_001_sha256") == portable_digests.get("active_arch_001_sha256")
        and value.get("artifact_set_sha256") == set_digest
        and set_digest == portable_digests.get("architecture_conformance_artifact_set_sha256")
    )
    if not valid:
        raise ArchitectureArtifactSetDriftError("architecture-conformance receipt binding differs")


__all__ = [
    "ArchitectureArtifactSetDriftError",
    "ArchitectureBinding",
    "ArchitectureDesignationError",
    "input_fields",
    "resolve_architecture_binding",
    "validate_receipt_binding",
]
