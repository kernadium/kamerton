"""Synthetic .NET source inputs, execution decisions and build-receipt fixtures."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import kamerton_quality.coverage_core.coverage_artifacts as artifacts
import kamerton_quality.coverage_dotnet.coverage_dotnet_build as dotnet_build
from kamerton_quality.coverage_dotnet.coverage_dotnet import (
    DOTNET_NONREPORTABLE_PATH,
    DOTNET_PRODUCTION_ROOTS,
    DOTNET_TEST_ROOTS,
    DotnetCoverageCensus,
    DotnetSourceFile,
)


def _command_arguments(command: Mapping[str, object]) -> tuple[str, ...]:
    value = command.get("argv")
    assert isinstance(value, list)
    arguments: list[str] = []
    for argument in value:
        assert isinstance(argument, str)
        arguments.append(argument)
    return tuple(arguments)


def _dotnet_input_fixture(repository_root: Path) -> DotnetCoverageCensus:
    names = dotnet_build.project_names()
    projects = []
    for name in names:
        relative = f"src/dotnet/{name}/{name}.csproj"
        path = repository_root / relative
        path.parent.mkdir(parents=True)
        project = "<Project />\n"
        if name in ("Kamerton.Educational", "Kamerton.Educational.Runner"):
            project = '<Project><Import Project="../SnapshotProducer.targets" /></Project>\n'
        elif name.endswith(".Tests"):
            project = '<Project><Import Project="../TestCoverage.targets" /></Project>\n'
        path.write_text(project, encoding="utf-8")
        projects.append({"path": relative})
    spec = repository_root / "spec"
    spec.mkdir()
    (spec / "dotnet-package-layout.json").write_text(
        json.dumps({"projects": projects, "solution_path": "src/dotnet/Kamerton.slnx"}),
        encoding="utf-8",
    )
    coverage_spec = spec / "coverage"
    coverage_spec.mkdir()
    (coverage_spec / "dotnet-nonreportable-files.json").write_bytes(b'{"files":[],"revision":1}\n')
    (repository_root / "src/dotnet/Kamerton.slnx").write_text("<Solution />\n", encoding="utf-8")
    for relative in (
        ".editorconfig",
        "Directory.Build.props",
        "Directory.Packages.props",
        "global.json",
        *(f"src/dotnet/{name}/packages.lock.json" for name in names),
    ):
        path = repository_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    for target_path in ("src/dotnet/SnapshotProducer.targets", "src/dotnet/TestCoverage.targets"):
        (repository_root / target_path).write_bytes(
            (Path(__file__).resolve().parents[4] / target_path).read_bytes()
        )
    staged = repository_root / dotnet_build.OFFLINE_FEED_ROOT / "coverlet.msbuild.10.1.1.nupkg"
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"fixture")
    return DotnetCoverageCensus(
        (
            DotnetSourceFile(
                "src/dotnet/Kamerton.Optimized/Fixture.cs",
                1,
                "a" * 64,
                "engine:dotnet_optimized",
            ),
        ),
        (),
        (),
        (),
    )


def _dotnet_execution() -> dict[str, object]:
    live = json.loads(
        (Path(__file__).resolve().parents[4] / "spec/decisions/COV-001.json").read_bytes()
    )
    return {
        "artifact_staging": {
            "destination": (f"{dotnet_build.OFFLINE_FEED_ROOT}/coverlet.msbuild.10.1.1.nupkg"),
            "identity": {
                "artifact": "coverlet.msbuild.10.1.1.nupkg",
                "byte_count": 7,
                "sha256": artifacts.sha256_bytes(b"fixture"),
            },
        },
        "commands": [
            {
                "argv": ["verify", "--input", artifacts.PYTHON_CLI_INPUT, "--output-root", "out"],
                "expected_exit": 0,
                "id": "coverage_verify",
            }
        ],
        "dotnet_coverlet_merge_commands": live["execution"]["dotnet_coverlet_merge_commands"],
        "dotnet_preparation_commands": [
            {
                "activation_engine_id": "dotnet_educational",
                "argv": ["dotnet", "nuget", "locals", "global-packages", "--list"],
                "environment_id": "dotnet_global_packages_discovery",
                "expected_exit": 0,
                "id": "dotnet_global_packages_query",
                "phase": "activation_before_staging",
            },
            {
                "activation_engine_id": "dotnet_educational",
                "argv": ["restore"],
                "expected_exit": 0,
                "id": "dotnet_restore_locked",
                "phase": "before_integrity",
            },
            {
                "activation_engine_id": "dotnet_educational",
                "argv": ["build"],
                "expected_exit": 0,
                "id": "dotnet_build_release",
                "phase": "before_integrity",
            },
        ],
    }


def _build_receipt(
    prebuild: str,
    consumed: list[dict[str, object]],
    restore: str = "restore",
) -> dict[str, object]:
    inputs = dotnet_build.BuildReceiptInputs(
        prebuild,
        ({"argv": [restore]}, {"argv": ["build"]}),
        (0, 0),
        consumed,
        85,
        dotnet_build.RUNTIME_ATTESTATION_FIXTURE,
        {"byte_count": 1, "path": "/trusted/dotnet", "sha256": "c" * 64},
    )
    return dict(dotnet_build.build_receipt_document(inputs))


def create_dotnet_roots(repository_root: Path) -> None:
    for root in (*DOTNET_PRODUCTION_ROOTS, *DOTNET_TEST_ROOTS):
        (repository_root / root).mkdir(parents=True, exist_ok=True)
    manifest = repository_root / DOTNET_NONREPORTABLE_PATH
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_bytes(b'{"files":[],"revision":1}\n')


def write_dotnet_source(
    repository_root: Path, root: str, name: str, content: str = "class Source {}\n"
) -> str:
    path = repository_root / root / name
    path.write_text(content, encoding="utf-8")
    return path.relative_to(repository_root).as_posix()


def coverlet_method(
    lines: dict[str, object] | None = None,
    branches: object | None = None,
) -> dict[str, object]:
    return {
        "Branches": [] if branches is None else branches,
        "Lines": {"10": 1} if lines is None else lines,
    }


def coverlet_document(method: dict[str, object] | None = None) -> dict[str, object]:
    return {
        "Example.Type": {"System.Void Execute()": coverlet_method() if method is None else method}
    }
