"""Verify unified .NET setup, ordinary gate, and COV-001 package cache behavior."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from kamerton_build import dotnet_stamp, process_environment
from kamerton_build.adapters import dotnet_tools
from kamerton_build.registry import BuildError
from kamerton_quality import gate_registry
from kamerton_quality.coverage_core import coverage_artifacts
from kamerton_quality.coverage_dotnet import coverage_dotnet_build
from kamerton_quality.coverage_execution import coverage_environment
from kamerton_quality.dependencies import third_party_document

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_ROOT = Path(__file__).resolve().parents[4]
_COVERLET_ARTIFACT = "coverlet.msbuild.10.1.1.nupkg"
_COVERLET_RELATIVE = f"coverlet.msbuild/10.1.1/{_COVERLET_ARTIFACT}"
_TOOL_NAME = "csharpier"
_TOOL_VERSION = "1.4.0"
_TOOL_ARTIFACT = f"{_TOOL_NAME}.{_TOOL_VERSION}.nupkg"
_DOTNET_TOOL_RESTORE_TIMEOUT_SECONDS = 60
_TOOL_NUSPEC = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://schemas.microsoft.com/packaging/2012/06/nuspec.xsd">
  <metadata>
    <id>CSharpier</id>
    <version>1.4.0</version>
    <authors>Test</authors>
    <description>Synthetic local tool package for resolver cache tests.</description>
    <packageTypes>
      <packageType name="DotnetTool" />
    </packageTypes>
  </metadata>
</package>
"""
_TOOL_SETTINGS = """<?xml version="1.0" encoding="utf-8"?>
<DotNetCliTool Version="1">
  <Commands>
    <Command Name="csharpier" EntryPoint="CSharpier.dll" Runner="dotnet" />
  </Commands>
</DotNetCliTool>
"""


def _live_execution_with_coverlet(payload: bytes) -> tuple[dict[str, object], str]:
    decision = cast(
        dict[str, object], json.loads((_ROOT / "spec/decisions/COV-001.json").read_bytes())
    )
    execution = dict(cast(Mapping[str, object], decision["execution"]))
    destination = f"{coverage_dotnet_build.OFFLINE_FEED_ROOT}/{_COVERLET_ARTIFACT}"
    execution["artifact_staging"] = {
        "destination": destination,
        "identity": {
            "artifact": _COVERLET_ARTIFACT,
            "byte_count": len(payload),
            "sha256": coverage_artifacts.sha256_bytes(payload),
        },
    }
    return execution, destination


def _prepare_checkout(tmp_path: Path) -> coverage_environment.DotnetHost:
    shutil.copyfile(_ROOT / "global.json", tmp_path / "global.json")
    return coverage_environment.resolve_dotnet_host(
        {"PATH": str(fixture_executable("dotnet").parent)}
    )


@pytest.mark.parametrize(
    "precreate_empty_coverage_cache",
    (
        pytest.param(False, id="absent-coverage-cache"),
        pytest.param(True, id="empty-coverage-cache"),
    ),
)
def test_should_activate_and_stage_coverlet_when_setup_populates_nuget_packages(
    tmp_path: Path, precreate_empty_coverage_cache: bool
) -> None:
    # Given: a fresh checkout whose setup restore writes Coverlet into setup's NUGET_PACKAGES
    host = _prepare_checkout(tmp_path)
    payload = b"exact coverlet package payload"
    execution, destination = _live_execution_with_coverlet(payload)
    if precreate_empty_coverage_cache:
        (tmp_path / "build/coverage/dotnet/home/.nuget/packages").mkdir(parents=True)
    setup_env = process_environment.environment({}, setup=True, root=tmp_path)
    setup_packages = Path(setup_env["NUGET_PACKAGES"])
    coverlet = setup_packages / _COVERLET_RELATIVE
    coverlet.parent.mkdir(parents=True, exist_ok=True)
    coverlet.write_bytes(payload)

    # When: the real closed global-packages discovery and Coverlet staging run
    activated = coverage_environment.activate_dotnet_environment(tmp_path, execution, {}, host)
    coverage_dotnet_build.stage_coverlet(tmp_path, execution, activated.global_packages)

    # Then: setup and coverage share one package folder, with no duplicate setup copy
    assert activated.global_packages == setup_packages.resolve()
    assert activated.child["NUGET_PACKAGES"] == activated.global_packages.as_posix()
    assert (tmp_path / destination).read_bytes() == payload
    assert not (tmp_path / "build/setup/dotnet/packages").exists()
    assert dotnet_tools.PACKAGES == process_environment.DOTNET_PACKAGES
    caches = third_party_document.discover_caches(tmp_path, {})
    assert caches.nuget_packages[0] == tmp_path / process_environment.DOTNET_PACKAGES


def test_should_refuse_cold_cache_when_setup_has_not_populated_nuget_packages(
    tmp_path: Path,
) -> None:
    # Given: a fresh checkout where setup has not populated any NuGet packages
    host = _prepare_checkout(tmp_path)
    execution, _destination = _live_execution_with_coverlet(b"unused")

    # When: closed .NET coverage activation queries global-packages
    with pytest.raises(
        coverage_dotnet_build.DotnetToolCacheMissingError,
        match="COV001_DOTNET_TOOL_CACHE_MISSING",
    ):
        # Then: cold-cache refusal remains enforced without downloading or fabricating a folder
        coverage_environment.activate_dotnet_environment(tmp_path, execution, {}, host)


def test_should_supply_shared_dotnet_package_cache_when_ordinary_dotnet_gates_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: ordinary .NET format and build gates in a clean shell without NUGET_PACKAGES
    monkeypatch.delenv("NUGET_PACKAGES", raising=False)
    monkeypatch.delenv("DOTNET_CLI_HOME", raising=False)
    component = gate_registry.QualityComponent(
        "dotnet_educational",
        "compiled",
        Path("src/dotnet"),
        {
            "format": (("dotnet", "csharpier", "check", "src/dotnet"),),
            "build": (("dotnet", "build", "src/dotnet/Example.csproj", "--no-restore"),),
        },
        gate_registry.APPROVED_BUDGETS,
    )
    observed: list[tuple[tuple[str, ...], Mapping[str, str]]] = []

    def capture(command: tuple[str, ...], **kwargs: object) -> int:
        observed.append((tuple(command), dict(cast(Mapping[str, str], kwargs["env"]))))
        return 0

    monkeypatch.setattr(gate_registry, "run_forwarded", capture)
    monkeypatch.setattr(dotnet_stamp, "after_row", lambda *_args: None)

    # When: integrated gate execution dispatches the ordinary non-test .NET rows
    passed = gate_registry.run_registered_gates(tmp_path, (component,))

    # Then: every ordinary .NET row points at the single shared NuGet package folder and CLI home
    expected_packages = str(tmp_path.resolve() / "build/coverage/dotnet/home/.nuget/packages")
    expected_home = str(tmp_path.resolve() / "build/setup/dotnet/home")
    assert passed is True
    assert {argv for argv, _env in observed} == {
        ("dotnet", "csharpier", "check", "src/dotnet"),
        ("dotnet", "build", "src/dotnet/Example.csproj", "--no-restore"),
    }
    for _argv, environment in observed:
        assert environment["NUGET_PACKAGES"] == expected_packages
        assert environment["DOTNET_CLI_HOME"] == expected_home


def _synthetic_tool_nupkg() -> bytes:
    buffer = io.BytesIO()
    members = {
        "CSharpier.nuspec": _TOOL_NUSPEC.encode("utf-8"),
        "tools/net11.0/any/DotnetToolSettings.xml": _TOOL_SETTINGS.encode("utf-8"),
        "tools/net11.0/any/CSharpier.dll": b"synthetic-csharpier-assembly",
    }
    with zipfile.ZipFile(buffer, "w") as archive:
        for member_name, body in members.items():
            archive.writestr(zipfile.ZipInfo(member_name, date_time=(2026, 1, 1, 0, 0, 0)), body)
    return buffer.getvalue()


def _seed_reused_tool_checkout(tmp_path: Path) -> tuple[Path, Path, bytes, Path]:
    root = tmp_path / "reused"
    shared = tmp_path / "offline"
    payload = _synthetic_tool_nupkg()
    (root / ".config").mkdir(parents=True)
    (root / "spec").mkdir()
    shutil.copyfile(_ROOT / "global.json", root / "global.json")
    (root / dotnet_tools.MANIFEST).write_text(
        json.dumps(
            {
                "version": 1,
                "isRoot": True,
                "tools": {
                    _TOOL_NAME: {
                        "version": _TOOL_VERSION,
                        "commands": [_TOOL_NAME],
                        "rollForward": False,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    entry = {
        "artifact": _TOOL_ARTIFACT,
        "byte_count": len(payload),
        "name": _TOOL_NAME,
        "obligations": {"notice": "retain"},
        "package_url": (
            f"https://api.nuget.org/v3-flatcontainer/{_TOOL_NAME}/{_TOOL_VERSION}/{_TOOL_ARTIFACT}"
        ),
        "redistributed": False,
        "review_status": "reviewed",
        "scope": "quality",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "source_url": "https://example.invalid/csharpier",
        "spdx": "MIT",
        "version": _TOOL_VERSION,
    }
    (root / dotnet_tools.DEPENDENCY_LIST).write_text(
        json.dumps({"dotnet_tools": [entry]}), encoding="utf-8"
    )
    offline_dir = shared / dotnet_tools.OFFLINE_FOLDER
    offline_dir.mkdir(parents=True)
    (offline_dir / _TOOL_ARTIFACT).write_bytes(payload)
    stale_dll = root / "build/setup/dotnet/packages/csharpier/1.4.0/tools/net11.0/any/CSharpier.dll"
    stale_dll.parent.mkdir(parents=True)
    stale_dll.write_bytes(b"stale-csharpier-assembly")
    resolver_entry = root / "build/setup/dotnet/home/.dotnet/toolResolverCache/1/csharpier"
    resolver_entry.parent.mkdir(parents=True)
    resolver_entry.write_text(
        json.dumps(
            [
                {
                    "Version": _TOOL_VERSION,
                    "TargetFramework": "net11.0",
                    "RuntimeIdentifier": "any",
                    "Name": _TOOL_NAME,
                    "Runner": "dotnet",
                    "PathToExecutable": str(stale_dll),
                }
            ]
        ),
        encoding="utf-8",
    )
    return root, shared, payload, resolver_entry


def test_should_rebind_stale_tool_resolver_cache_when_reused_checkout_restores_local_tools(
    tmp_path: Path,
) -> None:
    # Given: a reused checkout whose toolResolverCache points at build/setup/dotnet/packages
    root, shared, payload, resolver_entry = _seed_reused_tool_checkout(tmp_path)
    dotnet_env = process_environment.environment(
        {"PATH": str(fixture_executable("dotnet").parent)}, root=root
    )

    def run_real_dotnet(argv: list[str]) -> int:
        completed = subprocess.run(
            argv,
            cwd=root,
            env=dotnet_env,
            check=False,
            capture_output=True,
            text=True,
            timeout=_DOTNET_TOOL_RESTORE_TIMEOUT_SECONDS,
        )
        return completed.returncode

    # When: setup restores local .NET tools with the real dotnet CLI
    restored = dotnet_tools.restore_local_tools(root, shared, run_real_dotnet)

    # Then: csharpier is restored into the unified package cache and toolResolverCache points there
    unified_package_dir = (root / dotnet_tools.PACKAGES / _TOOL_NAME / _TOOL_VERSION).resolve()
    assert restored == {dotnet_tools.TOOL_RESTORE}
    assert (unified_package_dir / _TOOL_ARTIFACT).read_bytes() == payload
    cached = json.loads(resolver_entry.read_text(encoding="utf-8"))
    assert len(cached) == 1
    executable = Path(cached[0]["PathToExecutable"]).resolve()
    assert executable.is_relative_to(unified_package_dir)


@pytest.mark.parametrize(
    ("symlink_kind", "pattern"),
    [
        pytest.param("cache-root", "symbolic link", id="cache-root-symlink"),
        pytest.param("version-dir", "symbolic link", id="version-dir-symlink"),
        pytest.param("entry-file", "regular file", id="entry-file-symlink"),
    ],
)
def test_should_refuse_symlinked_tool_resolver_cache_when_restoring_local_tools(
    tmp_path: Path, symlink_kind: str, pattern: str
) -> None:
    # Given: a reused checkout whose toolResolverCache contains a symlink at the tested level
    root, shared, _payload, resolver_entry = _seed_reused_tool_checkout(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "target"
    outside_file.write_text("do-not-delete", encoding="utf-8")
    if symlink_kind == "cache-root":
        shutil.rmtree(resolver_entry.parents[1])
        resolver_entry.parents[1].symlink_to(outside, target_is_directory=True)
    elif symlink_kind == "version-dir":
        shutil.rmtree(resolver_entry.parent)
        resolver_entry.parent.symlink_to(outside, target_is_directory=True)
    else:
        resolver_entry.unlink()
        resolver_entry.symlink_to(outside_file)
    invocations: list[list[str]] = []

    def record(argv: list[str]) -> int:
        invocations.append(argv)
        return 0

    # When: setup restores local .NET tools
    with pytest.raises(BuildError, match=pattern):
        # Then: setup refuses the symlink before invoking dotnet or unlinking the external target
        dotnet_tools.restore_local_tools(root, shared, record)
    assert invocations == []
    assert outside_file.exists()
