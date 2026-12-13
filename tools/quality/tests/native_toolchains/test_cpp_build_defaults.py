"""Real CMake job dispatch over empty host projects, never engine or numerical evidence."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest
from kamerton_build.generate import products
from kamerton_build.registry import Registry

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_DEFAULT_BUILD_JOBS = 10


@pytest.mark.parametrize(
    "engine",
    (pytest.param("cpp_hip", id="hip"), pytest.param("cpp_kokkos", id="kokkos")),
)
def test_should_request_default_jobs_when_registered_cpp_builds_are_selected(engine: str) -> None:
    # Given: actual source-owned gate commands and their normal generated documentation.
    registry = Registry.load(ROOT)
    row = registry.select(None, engine)[0]
    commands = [
        command
        for group in row["gates"].values()
        for command in group
        if command[:2] == ["cmake", "--build"]
    ]
    document = products(registry)["tools/native-commands.md"]
    # When: every actual native build command is collected.
    # Then: each has the same explicit default, not mere CPU affinity.
    assert commands
    for command in commands:
        assert command.count("--parallel") == 1
        assert command[command.index("--parallel") + 1] == str(_DEFAULT_BUILD_JOBS)
        assert shlex.join(command) in document


@pytest.mark.parametrize(
    "project",
    (pytest.param("hip", id="hip"), pytest.param("kokkos", id="kokkos")),
)
def test_should_keep_preset_defaults_when_real_cmake_reads_cpp_configuration(project: str) -> None:
    # Given: every actual build preset, including lint/format prerequisites and native variants.
    directory = ROOT / "src/cpp" / project
    document = json.loads((directory / "CMakePresets.json").read_bytes())
    presets = document["buildPresets"]
    # When: the actual installed CMake parses that source configuration without executing a build.
    completed = subprocess.run(
        [str(fixture_executable("cmake")), "--list-presets=build"],
        cwd=directory,
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    # Then: the defaults are recognized natively; no configure/compile/numerical result is claimed.
    assert presets
    assert all(preset["jobs"] == _DEFAULT_BUILD_JOBS for preset in presets)
    assert all('"' + preset["name"] + '"' in completed.stdout for preset in presets)


@pytest.mark.parametrize(
    "project",
    (pytest.param("hip", id="hip"), pytest.param("kokkos", id="kokkos")),
)
@pytest.mark.parametrize(
    "override",
    (pytest.param(None, id="default"), pytest.param(2, id="explicit-lower-override")),
)
def test_should_preserve_explicit_job_override_when_native_preset_dispatches(
    tmp_path: Path, project: str, override: int | None
) -> None:
    # Given: a real source preset's job setting and an authored no-language/no-engine project.
    source = json.loads((ROOT / "src/cpp" / project / "CMakePresets.json").read_bytes())
    preset = dict(source["buildPresets"][0])
    preset.update(configurePreset="probe", targets=["probe"])
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.28)\nproject(JobDispatch NONE)\n"
        'add_custom_target(probe COMMAND "${CMAKE_COMMAND}" -E true)\n'
    )
    (tmp_path / "CMakePresets.json").write_text(
        json.dumps(
            {
                "version": source["version"],
                "configurePresets": [
                    {
                        "name": "probe",
                        "generator": "Ninja",
                        "binaryDir": "${sourceDir}/build",
                        "cacheVariables": {"CMAKE_MAKE_PROGRAM": str(fixture_executable("ninja"))},
                    }
                ],
                "buildPresets": [preset],
            }
        )
    )
    cmake = str(fixture_executable("cmake"))
    environment = {"PATH": os.defpath}
    subprocess.run(
        [cmake, "--preset", "probe"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    command = [cmake, "--build", "--preset", preset["name"], "--verbose"]
    if override is not None:
        command.extend(("--parallel", str(override)))
    # When: real CMake dispatches real Ninja; no fake compiler/host locator or device is involved.
    completed = subprocess.run(
        command,
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    native = next(
        line.removeprefix("Run Build Command(s): ")
        for line in completed.stdout.splitlines()
        if line.startswith("Run Build Command(s): ")
    )
    arguments = shlex.split(native)
    # Then: the actual build-tool argv uses 10 by default, and the explicit lower value wins.
    assert arguments[arguments.index("-j") + 1] == str(
        _DEFAULT_BUILD_JOBS if override is None else override
    )
