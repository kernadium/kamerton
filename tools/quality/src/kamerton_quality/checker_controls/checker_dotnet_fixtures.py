"""Authenticated synthetic .NET build inputs for isolated checker controls."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from ..coverage_core import coverage_artifacts
from ..coverage_core.coverage_gate import CoveragePaths, coverage_input
from ..coverage_dotnet import coverage_dotnet_build
from ..coverage_execution import coverage_environment
from ..gate_registry import load_engine_ids


def seed_dotnet_coverage_input(
    repository: Path, source_repository: Path, *, artifact_payload: bytes = b"fixture"
) -> None:
    """Seed an authenticated synthetic .NET build input for isolated checker controls."""

    decision_path = repository / "spec/decisions/COV-001.json"
    decision = cast(dict[str, object], json.loads(decision_path.read_bytes()))
    execution = cast(Mapping[str, object], decision["execution"])
    _stage_fixture_coverlet(repository, source_repository, execution, os.environ)
    paths = CoveragePaths(
        checker_registry_path=repository / "spec/checker-registry.json",
        configuration_path=repository / "spec/coverage/python.coveragerc",
        decision_path=decision_path,
        engine_registry_path=repository / "spec/engines.json",
        quality_lock_path=repository / "requirements/quality.lock.txt",
        quality_registry_path=repository / "spec/quality-gates.json",
        source_ownership_path=repository / "spec/source-ownership.json",
    )
    engine_ids = load_engine_ids(paths.engine_registry_path)
    for path in coverage_dotnet_build.consumed_paths(repository):
        path.parent.mkdir(parents=True, exist_ok=True)
        prefix = b"BSJB" if path.suffix == ".pdb" else b"MZ\x90\x00"
        path.write_bytes(prefix + artifact_payload)
    prebuild_sha256 = coverage_input(repository, paths, prebuild=True)[0]
    commands = coverage_artifacts.active_commands(execution, engine_ids)[:2]
    receipt = coverage_dotnet_build.build_receipt_document(
        coverage_dotnet_build.BuildReceiptInputs(
            prebuild_sha256,
            commands,
            (0, 0),
            coverage_dotnet_build.consumed_identities(repository),
            len(coverage_dotnet_build.restore_paths(repository)),
            coverage_dotnet_build.RUNTIME_ATTESTATION_FIXTURE,
            {"byte_count": 1, "path": "/fixture/dotnet", "sha256": "c" * 64},
        )
    )
    coverage_dotnet_build.write_build_receipt(repository, receipt)


def _stage_fixture_coverlet(
    repository: Path,
    source_repository: Path,
    execution: Mapping[str, object],
    runner_environment: Mapping[str, str],
) -> None:
    """Stage exact Coverlet bytes from an authenticated source, never build residue."""

    coverage_dotnet_build.validate_staged_coverlet_residue(source_repository, execution)
    staged_source = coverage_dotnet_build.staged_coverlet_path(source_repository)
    if staged_source.exists() or staged_source.is_symlink():
        staged_target = coverage_dotnet_build.staged_coverlet_path(repository)
        if staged_target.exists() or staged_target.is_symlink():
            coverage_dotnet_build.validate_staged_coverlet_residue(repository, execution)
            return
        staged_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(staged_source, staged_target)
        coverage_dotnet_build.validate_staged_coverlet_residue(repository, execution)
        return

    inherited_packages = runner_environment.get("NUGET_PACKAGES")
    if inherited_packages is not None:
        global_packages = Path(inherited_packages)
        try:
            resolved_packages = global_packages.resolve(strict=True)
        except OSError as error:
            raise coverage_dotnet_build.DotnetToolCacheMissingError(
                "the fixture NuGet cache is absent"
            ) from error
        if (
            not global_packages.is_absolute()
            or global_packages.is_symlink()
            or not resolved_packages.is_dir()
            or resolved_packages != global_packages
        ):
            raise coverage_dotnet_build.DotnetToolCacheMissingError(
                "the fixture NuGet cache is not a canonical real directory"
            )
    else:
        runner_path = runner_environment.get("PATH")
        runner = {} if runner_path is None else {"PATH": runner_path}
        host = coverage_environment.resolve_dotnet_host(runner)
        activated = coverage_environment.activate_dotnet_environment(
            source_repository,
            execution,
            runner,
            host,
        )
        resolved_packages = activated.global_packages
    coverage_dotnet_build.stage_coverlet(repository, execution, resolved_packages)
