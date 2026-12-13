"""Replay original collector artifacts without a new whole-generation claim."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ..coverage_core import coverage_gate, coverage_source
from ..coverage_core.coverage_gate import canonical_json_bytes, load_coverage_decision
from ..coverage_cpp import coverage_cpp, coverage_cpp_input
from ..coverage_dotnet import coverage_dotnet, coverage_dotnet_build
from ..coverage_execution.coverage_execution_commands import default_coverage_paths
from ..coverage_execution.coverage_execution_dependencies import (
    collector_policy_bytes,
    registered_part_commands,
)
from ..coverage_execution.coverage_execution_parallel import _raw_paths
from ..coverage_julia import coverage_julia, coverage_julia_bridge, coverage_julia_input
from ..coverage_part_data import dotnet_records as native_records
from ..coverage_part_data import python_parts
from ..coverage_part_data.records import historical_bytes as _historical_bytes
from ..coverage_part_data.records import record as _record
from ..coverage_part_data.records import require_current as _require_current_part
from ..coverage_part_data.records import source_proof as _source_proof
from ..coverage_rust import coverage_rust, coverage_rust_input
from ..development import development_selection
from ..development.development_runtime import RuntimeIdentity, observe_runtime
from ..gate_registry import (
    QualityComponent,
    load_engine_ids,
    load_json_object,
    validate_quality_registry,
)
from ..language_verification.model import part_owners
from .coverage_parts_annex import load_parts_annex
from .coverage_raw_bindings import CoverageArtifactError
from .coverage_retention_results import load_integrity_receipt
from .coverage_scope import FULL_COVERAGE_SCOPE, CoverageScope

__all__ = [
    "authenticate_join_request",
    "authenticated_commands",
    "collector_inputs",
    "integrity_inputs",
    "part_inputs",
    "part_owners",
    "part_report_record",
    "replay_part",
    "require_part_policy",
    "validation_inputs",
]

if TYPE_CHECKING:
    from .coverage_raw_reuse import CoveragePart, PartJoinRequest


def require_part_policy(root: Path) -> None:
    policy = load_parts_annex(root)["part_reuse"]
    if not isinstance(policy, dict) or policy.get("scope") != "development":
        raise CoverageArtifactError("coverage part policy is not selected")
    if policy.get("release_reuses_parts") is not False:
        raise CoverageArtifactError("release coverage cannot carry parts")


def _required_part_ids(root: Path) -> set[str]:
    expected = {"python", "integrity"}
    for identifier in ("rust", "cpp", "dotnet", "julia", "tooling"):
        try:
            registered_part_commands(root, identifier)
        except ValueError as error:
            if str(error) != "coverage part has no registered commands":
                raise
        else:
            expected.add(identifier)
    return expected


def authenticate_join_request(request: PartJoinRequest) -> None:
    """Authenticate current policy, complete collector census, Python census and runtime inputs."""
    root = request.repository_root
    paths = default_coverage_paths(root)
    decision = load_coverage_decision(paths)
    require_part_policy(root)
    engines = load_engine_ids(paths.engine_registry_path)
    if canonical_json_bytes(request.decision) != canonical_json_bytes(decision) or tuple(
        request.engine_ids
    ) != tuple(engines):
        raise CoverageArtifactError("coverage join policy or engine census differs")
    expected = _required_part_ids(root)
    if set(request.sources) != expected or set(request.input_digests) != expected:
        raise CoverageArtifactError("coverage join collector census differs")
    production, _tests = coverage_gate.build_census(
        root, decision, paths.source_ownership_path, engines
    )
    if (
        tuple(request.sources["python"]) != production
        or request.sources["integrity"]
        or ("tooling" in expected and tuple(request.sources["tooling"]) != production)
    ):
        raise CoverageArtifactError("coverage join current Python census differs")
    components = validate_quality_registry(paths.quality_registry_path, root)
    current = observe_runtime(root, components)
    if current is None or not current.complete():
        raise CoverageArtifactError("coverage join current runtime is unavailable")
    for identifier, inputs in request.input_digests.items():
        actual = (
            integrity_inputs(root, components, current)
            if identifier == "integrity"
            else collector_inputs(root, components, part_owners(identifier, components), current)
        )
        if dict(inputs) != dict(actual):
            raise CoverageArtifactError("coverage join current input closure differs")


def part_inputs(
    part: CoveragePart,
    root: Path,
    *,
    identity: RuntimeIdentity | None = None,
    for_reuse: bool = True,
    scope: CoverageScope = FULL_COVERAGE_SCOPE,
) -> Mapping[str, str]:
    """Bind the consumed source/read set to the original genuine runtime observation."""
    components = validate_quality_registry(root / "spec/quality-gates.json", root)
    if part.part_id == "integrity":
        return integrity_inputs(
            root, components, identity or _source_proof(part), for_reuse=for_reuse
        )
    owners = part_owners(part.part_id, components, scope=scope)
    return collector_inputs(
        root, components, owners, identity or _source_proof(part), for_reuse=for_reuse
    )


def collector_inputs(
    root: Path,
    components: Sequence[QualityComponent],
    owners: frozenset[str],
    identity: RuntimeIdentity,
    *,
    for_reuse: bool = True,
) -> Mapping[str, str]:
    """Consumes actual collector/validator/configuration inputs as shared inputs."""
    inputs = (
        development_selection.component_input_digests(
            root, components, owners, identity, instrumented=True
        )
        if for_reuse
        else development_selection.current_component_inputs(root, components, owners, identity)
    )
    result = dict(inputs)
    policy = root / "spec/decisions/COV-001.json"
    if policy.is_symlink() or not policy.is_file():
        raise CoverageArtifactError("collector policy is not a regular current file")
    result["collector_policy_sha256"] = hashlib.sha256(
        collector_policy_bytes(policy.read_bytes(), owners)
    ).hexdigest()
    return result


def validation_inputs(
    part: CoveragePart,
    root: Path,
    *,
    current_runtime: RuntimeIdentity | None = None,
    scope: CoverageScope = FULL_COVERAGE_SCOPE,
) -> Mapping[str, str]:
    """The default is strict reuse; the current path requires its actual execution context."""
    if current_runtime is None:
        return part_inputs(part, root, scope=scope)
    _require_current_part(part, root, current_runtime)
    return part_inputs(part, root, for_reuse=False, scope=scope)


def integrity_inputs(
    root: Path,
    components: tuple[QualityComponent, ...],
    identity: RuntimeIdentity,
    *,
    for_reuse: bool = True,
) -> Mapping[str, str]:
    """Bind all checked source/tests, checker and fixture code, registries and census inputs."""
    result = dict(
        collector_inputs(
            root,
            components,
            frozenset(row.component_id for row in components),
            identity,
            for_reuse=for_reuse,
        )
    )
    _digest, census, _production, _tests = coverage_gate.coverage_input(
        root, default_coverage_paths(root), prebuild=True
    )
    result["coverage_prebuild_census"] = hashlib.sha256(canonical_json_bytes(census)).hexdigest()
    if any(row.component_id.startswith("dotnet_") for row in components):
        try:
            artifacts: object = coverage_dotnet_build.consumed_identities(root)
        except (coverage_dotnet_build.DotnetBuildError, OSError) as error:
            artifacts = {"unavailable": f"{type(error).__name__}: {error}"}
        result["dotnet_consumed_artifacts"] = hashlib.sha256(
            canonical_json_bytes(artifacts)
        ).hexdigest()
    return result


def _integrity(part: CoveragePart, root: Path) -> None:
    census = load_json_object(_record(part, "census"))
    digests = census.get("input_digests")
    expected = census.get("coverage_input_sha256")
    if (
        not isinstance(digests, dict)
        or expected != hashlib.sha256(canonical_json_bytes(digests)).hexdigest()
    ):
        raise CoverageArtifactError("original coverage census identity differs")
    original_registry = _historical_bytes(
        root, part.attempt["source_commit"], "spec/checker-registry.json"
    )
    if (
        hashlib.sha256(original_registry).hexdigest() != digests.get("checker_registry_sha256")
        or original_registry != (root / "spec/checker-registry.json").read_bytes()
    ):
        raise CoverageArtifactError("original mutation registry differs from current validation")
    policy = _historical_bytes(root, part.attempt["source_commit"], "spec/decisions/COV-001.json")
    if hashlib.sha256(policy).hexdigest() != digests.get("cov_001_decision_sha256"):
        raise CoverageArtifactError("original validation policy differs from source")
    if collector_policy_bytes(policy, frozenset()) != collector_policy_bytes(
        (root / "spec/decisions/COV-001.json").read_bytes(), frozenset()
    ):
        raise CoverageArtifactError("current validation policy changes original guard meaning")
    for name, kind in (("check", "check"), ("mutation", "mutation")):
        load_integrity_receipt(_record(part, name), kind=kind, repository_root=root)
    if "dotnet_prebuild_input_sha256" in digests:
        native_records.validate_dotnet_records(part, census)


def authenticated_commands(part: CoveragePart) -> tuple[Mapping[str, object], ...]:
    before = load_json_object(_record(part, "before"))
    if before.get("schema") != "kamerton.coverage-part-execution/v1":
        raise CoverageArtifactError(
            "Coverage needs a current collector execution record. Run the affected collector "
            "and keep its raw result outside the repository. A synthesized receipt or relabeled "
            "log cannot establish which commands ran."
        )
    document = load_json_object(_record(part, "observations"))
    if document.get("schema") != "kamerton.coverage-part-execution/v1":
        raise CoverageArtifactError("selected command execution schema differs")
    observed = document.get("commands")
    if not isinstance(observed, list):
        raise CoverageArtifactError("original command observations are absent")
    indexed = {row.get("id"): row for row in observed if isinstance(row, dict)}
    if len(indexed) != len(observed):
        raise CoverageArtifactError("original command observations are duplicated")
    for row in part.commands:
        if row != indexed.get(row.get("id")):
            raise CoverageArtifactError("part command differs from its captured observation")
    _raw_bindings(part, document)
    _record(part, "log")
    return part.commands


def _raw_bindings(part: CoveragePart, document: Mapping[str, object]) -> None:
    bindings = document.get("raw_bindings")
    if not isinstance(bindings, dict):
        raise CoverageArtifactError("selected raw bindings are absent")
    paths = _raw_paths()
    for command in part.commands:
        relative = paths.get(str(command["id"]))
        if relative is None:
            continue
        role = (
            "bridge_raw"
            if "bridge" in relative
            else "canonical_raw"
            if "canonical-suite" in relative
            else "raw"
        )
        actual = hashlib.sha256(_record(part, role).read_bytes()).hexdigest()
        if bindings.get(relative) != actual:
            raise CoverageArtifactError("selected raw differs from its actual execution binding")


def _contribution(
    part: CoveragePart,
    root: Path,
    *,
    scope: CoverageScope = FULL_COVERAGE_SCOPE,
) -> coverage_source.CoverageContribution:
    paths = default_coverage_paths(root)
    decision = load_coverage_decision(paths)
    engines = load_engine_ids(paths.engine_registry_path)
    if part.part_id == "rust":
        selected_rust = scope.rust_engines
        census = coverage_rust_input.build_census(
            root, paths.source_ownership_path, engines, decision, selected_engines=selected_rust
        )
        _, report = coverage_rust.load_llvm_report(
            _record(part, "raw"),
            census,
            Path(part.attempt["repository_root"]) / "src/rust/Cargo.toml",
        )
        project_engines = (
            engines
            if selected_rust is None
            else tuple(engine for engine in engines if engine in selected_rust)
        )
        return coverage_rust.project_rust_coverage(
            report, project_engines, include_in_aggregate="rust_educational" in project_engines
        )
    if part.part_id == "cpp":
        cpp_census = coverage_cpp_input.build_census(root, paths.source_ownership_path, engines)
        _, cpp_report = coverage_cpp.load_llvm_report(
            _record(part, "raw"), cpp_census, Path(part.attempt["repository_root"])
        )
        return coverage_cpp.project_cpp_coverage(
            cpp_report, engines, include_in_aggregate="cpp_hip" in engines
        )
    if part.part_id == "dotnet":
        native_records.validate_dotnet_records(part, load_json_object(_record(part, "census")))
        dotnet_census = coverage_dotnet.build_dotnet_census(root)
        _, dotnet_report = coverage_dotnet.load_coverlet_report(
            Path(part.attempt["repository_root"]), _record(part, "raw"), dotnet_census.reportable
        )
        return coverage_source.project_dotnet_coverage(dotnet_report, engines)
    if part.part_id != "julia":
        raise CoverageArtifactError("coverage part collector is unknown")
    request = coverage_julia_input.verification_input(
        root, paths.source_ownership_path, engines, {}, decision
    )
    native_census = coverage_julia_input.build_census(request)
    _, native = coverage_julia.load_lcov_report(
        _record(part, "raw"), native_census, Path(part.attempt["repository_root"])
    )
    bridge_census = coverage_julia_input.build_bridge_census(request)
    bridge_raw, bridge = coverage_cpp.load_llvm_report(
        _record(part, "bridge_raw"), bridge_census, Path(part.attempt["repository_root"])
    )
    reports = coverage_julia_input.JuliaCollectedReports(
        native,
        bridge_raw,
        bridge,
        coverage_julia_bridge.declared_unit(request.bridge_policy),
        coverage_julia_bridge.observed_tools(root, request.bridge_toolchain),
    )
    return coverage_julia_input.coverage_contributions(reports, engines)[0]


def replay_part(
    part: CoveragePart,
    root: Path,
    *,
    scope: CoverageScope = FULL_COVERAGE_SCOPE,
) -> Mapping[str, object]:
    """Authenticate original execution and parse raw coverage through the existing adapters."""
    _source_proof(part)
    authenticated_commands(part)
    if part.part_id == "integrity":
        _integrity(part, root)
        required = {str(row["id"]) for row in registered_part_commands(root, "integrity")}
        if set(part.command_ids) != required:
            raise CoverageArtifactError("original integrity command census differs")
        return {"status": "passed"}
    if part.part_id in {"python", "tooling"}:
        return python_parts.replay_python_part(part, root)
    contribution = _contribution(part, root, scope=scope)
    files = [
        {**row, "source_sha256": hashlib.sha256((root / str(row["path"])).read_bytes()).hexdigest()}
        for row in contribution.files
    ]
    return {
        "status": "passed",
        "language_id": contribution.language_id,
        "files": files,
        "include_in_aggregate": contribution.include_in_aggregate,
        **({"language_total": contribution.language_total} if contribution.language_total else {}),
    }


def part_report_record(part: CoveragePart, *, fresh: bool) -> Mapping[str, object]:
    """Describe an authenticated producer without replacing its source attempt or commands."""
    return {
        "part_id": part.part_id,
        "source_attempt": dict(part.attempt),
        "disposition": "fresh"
        if fresh
        else "original_validation"
        if part.part_id == "integrity"
        else "carried",
        "input_digests": dict(part.input_digests),
        "artifacts": dict(part.artifacts),
        "commands": list(part.commands),
        "records": dict(part.records),
        "projection_sha256": part.projection_sha256,
    }
