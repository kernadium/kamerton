"""Declared source census and registered language inputs for the existing coverage gate."""

from __future__ import annotations

import configparser
import importlib
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..coverage_cpp import coverage_cpp, coverage_cpp_input
from ..coverage_julia import coverage_julia, coverage_julia_input
from ..coverage_rust import coverage_rust, coverage_rust_input
from ..source_ownership.source_ownership import (
    SourceOwnershipError,
    load_source_ownership,
    owner_for_path,
)
from . import coverage_artifacts
from .coverage_source import census_document

if TYPE_CHECKING:
    from .coverage_gate import CoveragePaths
    from .coverage_source import CensusFile


def verify_python_configuration(path: Path, decision: Mapping[str, object]) -> None:
    """Keep the measurement invariant, not a second fingerprint/copy of its INI file."""
    gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")
    configuration = configparser.ConfigParser(interpolation=None)
    try:
        if path.is_symlink() or not path.is_file():
            raise ValueError("coverage configuration is not a regular file")
        configuration.read_string(path.read_text(encoding="utf-8"))
        python = cast(
            Mapping[str, object], cast(Mapping[str, object], decision["denominator"])["python"]
        )
        exclusions = cast(Mapping[str, object], python["type_scaffolding_exclusions"])
        expected = {
            "run": {
                "branch": "true",
                "parallel": "true",
                "patch": ["subprocess"],
                "relative_files": "true",
                "source": sorted(cast(list[str], python["production_roots"])),
            },
            "report": {
                "precision": "6",
                "skip_empty": "false",
                "include_namespace_packages": "true",
                "exclude_lines": list(cast(list[str], exclusions["patterns"])),
                "partial_branches": ["(?!)"],
            },
        }
        if configuration.defaults() or set(configuration.sections()) != set(expected):
            raise ValueError("coverage configuration sections differ")
        for section, values in expected.items():
            if set(configuration[section]) != set(values):
                raise ValueError("coverage configuration options differ")
            for name, value in values.items():
                actual: object = configuration[section][name].strip()
                if isinstance(value, list):
                    actual = [line.strip() for line in str(actual).splitlines() if line.strip()]
                    if name == "source":
                        actual = sorted(actual)
                if actual != value:
                    raise ValueError(f"coverage {section}.{name} differs")
    except (OSError, UnicodeError, ValueError, KeyError, TypeError, configparser.Error) as error:
        raise gate.CoverageError(
            "COV001_TAMPERED_CONFIGURATION",
            f"{error}. Why: every owned source and branch must be measured consistently. "
            "Fix the INI source roots/exclusions to match the current denominator; do not "
            "omit code, relax branch collection or re-pin file bytes. This measurement "
            "invariant is non-waivable; changing it requires updating the coverage decision file.",
        ) from error


def read_mojo_admission(
    repository_root: Path,
    decision: Mapping[str, object] | None,
    engine_ids: Sequence[str],
    owners: Sequence[str],
) -> tuple[Mapping[str, object] | None, tuple[str, ...]]:
    """Read only the dated Mojo coverage exception, never an arbitrary engine waiver."""
    del repository_root  # Policy is current; no retained historical receipt is consulted.
    gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")
    policy = decision.get("symmetry_and_change_control") if decision is not None else None
    leaf = policy.get("mojo_admission") if isinstance(policy, dict) else None
    if "mojo" not in engine_ids or leaf is None:
        return None, tuple(engine_ids)
    if not isinstance(leaf, dict) or not _valid_mojo_admission(leaf):
        raise gate.CoverageError("COV001_TAMPERED_DECISION", "invalid Mojo coverage allowance")
    if "engine:mojo" in owners:
        raise gate.CoverageError(
            "COV001_INVALID_INPUT", "not_measured Mojo cannot supply a measured or wrapper report"
        )
    return cast(Mapping[str, object], leaf), tuple(key for key in engine_ids if key != "mojo")


def _valid_mojo_admission(leaf: Mapping[str, object]) -> bool:
    fields = {
        "disclosure",
        "finding",
        "installed_tools",
        "read_scope",
        "recheck_date_utc",
        "recheck_trigger",
        "status",
    }
    if set(leaf) != fields or leaf.get("status") != "not_measured":
        return False
    texts = ("disclosure", "finding", "read_scope", "recheck_trigger")
    if any(not isinstance(leaf[key], str) or not leaf[key] for key in texts):
        return False
    tools = leaf["installed_tools"]
    if not isinstance(tools, dict) or set(tools) != {
        "max",
        "max_core",
        "max_mojo_libs",
        "mojo",
        "mojo_compiler",
    }:
        return False
    try:
        date.fromisoformat(cast(str, leaf["recheck_date_utc"]))
    except TypeError, ValueError:
        return False
    return all(isinstance(value, str) and value for value in tools.values())


def _string_array(value: object, label: str) -> tuple[str, ...]:
    gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")

    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise gate.CoverageError("COV001_INVALID_INPUT", f"{label} must be a string array")
    return tuple(cast(list[str], value))


def _contained_relative(raw_path: str) -> str:
    gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")

    candidate = Path(raw_path)
    if candidate.is_absolute() or ".." in candidate.parts or raw_path != candidate.as_posix():
        raise gate.CoverageError("COV001_UNCLASSIFIED_SOURCE", f"invalid path {raw_path!r}")
    return raw_path


def _regular_python_files(repository_root: Path, roots: Sequence[str]) -> tuple[Path, ...]:
    gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")

    paths: list[Path] = []
    for raw_root in roots:
        root = repository_root / _contained_relative(raw_root)
        if not root.is_dir() or root.is_symlink():
            raise gate.CoverageError("COV001_MISSING_SOURCE_REPORT", f"missing root {raw_root}")
        for candidate in root.rglob("*.py"):
            if candidate.is_symlink():
                continue
            if candidate.is_file():
                paths.append(candidate)
    return tuple(sorted(set(paths)))


def _classify_repository_python(
    repository_root: Path,
    production_roots: Sequence[str],
    non_source_roots: Sequence[str],
) -> None:
    gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")

    production_prefixes = tuple(f"{root.rstrip('/')}/" for root in production_roots)
    non_source_prefixes = tuple(f"{root.rstrip('/')}/" for root in non_source_roots)
    for candidate in repository_root.rglob("*.py"):
        relative = candidate.relative_to(repository_root).as_posix()
        if relative.startswith(non_source_prefixes):
            continue
        if candidate.is_symlink():
            raise gate.CoverageError("COV001_UNCLASSIFIED_SOURCE", f"Python symlink {relative}")
        if not candidate.is_file():
            continue
        if not relative.startswith(production_prefixes):
            raise gate.CoverageError(
                "COV001_UNCLASSIFIED_SOURCE",
                f"repository Python source is outside declared roots: {relative}",
            )


def build_census(
    repository_root: Path,
    decision: Mapping[str, object],
    source_ownership_path: Path,
    engine_ids: Sequence[str] = (),
) -> tuple[tuple[CensusFile, ...], tuple[CensusFile, ...]]:
    gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")

    denominator = gate._mapping(decision.get("denominator"), "denominator")
    python = gate._mapping(denominator.get("python"), "denominator.python")
    production_roots = _string_array(python.get("production_roots"), "production_roots")
    test_roots = _string_array(python.get("test_roots"), "test_roots")
    non_source_roots = _string_array(denominator.get("non_source_roots"), "non_source_roots")
    _classify_repository_python(repository_root, production_roots, non_source_roots)
    try:
        ownership = load_source_ownership(source_ownership_path, engine_ids)
    except (OSError, SourceOwnershipError, ValueError) as error:
        rule_id = (
            "COV001_DUPLICATE_OWNER"
            if str(error).startswith(("OWN103", "OWN106"))
            else "COV001_UNCLASSIFIED_SOURCE"
        )
        raise gate.CoverageError(rule_id, str(error)) from error
    production: list[CensusFile] = []
    for path in _regular_python_files(repository_root, production_roots):
        relative = path.relative_to(repository_root).as_posix()
        content = path.read_bytes()
        owner = owner_for_path(relative, ownership)
        production.append(
            gate.CensusFile(relative, len(content), gate.sha256_bytes(content), owner)
        )
    if not production:
        raise gate.CoverageError("COV001_EMPTY_DENOMINATOR", "production census is empty")
    if gate.CANONICAL_REFERENCE_SOURCE_ROOT in production_roots and not any(
        item.path.startswith(f"{gate.CANONICAL_REFERENCE_SOURCE_ROOT}/") for item in production
    ):
        raise gate.CoverageError(
            "COV001_CANONICAL_REFERENCE_BELOW", "reference denominator is zero"
        )
    tests: list[CensusFile] = []
    for path in _regular_python_files(repository_root, test_roots):
        relative = path.relative_to(repository_root).as_posix()
        content = path.read_bytes()
        tests.append(gate.CensusFile(relative, len(content), gate.sha256_bytes(content), "test"))
    return tuple(production), tuple(tests)


def registered_input_fields(
    repository_root: Path,
    paths: CoveragePaths,
    engine_ids: Sequence[str],
    quality_component_ids: Sequence[str],
    decision: Mapping[str, object],
) -> Mapping[str, object]:
    gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")

    fields: dict[str, object] = {}
    if coverage_rust_input.is_active(quality_component_ids):
        try:
            rust_census = coverage_rust_input.build_census(
                repository_root, paths.source_ownership_path, engine_ids, decision
            )
            fields.update(coverage_rust_input.input_fields(repository_root, rust_census))
        except coverage_rust.RustCoverageError as error:
            raise gate.CoverageError(error.rule_id, str(error)) from error
    if coverage_cpp_input.is_active(quality_component_ids):
        try:
            cpp_census = coverage_cpp_input.build_census(
                repository_root, paths.source_ownership_path, engine_ids
            )
            fields.update(coverage_cpp_input.input_fields(repository_root, cpp_census))
        except coverage_cpp.CppCoverageError as error:
            raise gate.CoverageError(error.rule_id, str(error)) from error
    if coverage_julia_input.is_active(engine_ids):
        try:
            fields.update(
                coverage_julia_input.registered_input_fields(
                    repository_root, paths.source_ownership_path, engine_ids
                )
            )
        except (
            coverage_julia.JuliaCoverageError,
            coverage_cpp.CppCoverageError,
            coverage_artifacts.CoverageArtifactError,
        ) as error:
            raise gate.CoverageError(error.rule_id, str(error)) from error
    return fields


def _mapping(value: object, label: str) -> Mapping[str, object]:
    gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")

    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise gate.CoverageError("COV001_INVALID_INPUT", f"{label} must be an object")
    return cast(Mapping[str, object], value)


def write_census(
    path: Path,
    coverage_input_sha256: str,
    digests: Mapping[str, object],
    production: Sequence[CensusFile],
    tests: Sequence[CensusFile],
) -> None:
    gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")

    gate.write_canonical_json(
        path,
        {
            "coverage_input_sha256": coverage_input_sha256,
            "input_digests": dict(digests),
            "production": census_document(production),
            "tests": census_document(tests),
        },
    )
