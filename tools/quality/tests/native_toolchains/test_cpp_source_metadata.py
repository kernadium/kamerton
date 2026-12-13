"""New native producer-source controls; no engine build or numerical execution."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from kamerton_quality.development.cpp_producer_metadata import configured_metadata
from kamerton_smoke.source_inputs import SourceInputError

from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_executable,
    stage_fixture_git,
)

_REPOSITORY = Path(__file__).resolve().parents[4]
_VERSIONS = {
    "spec_versions": {"graph": "test_graph_v1"},
    "file_format_versions": {"tensorpack": "test_tensorpack_v1"},
    "protocol_versions": {"engine": "test_protocol_v1"},
}
_KNOWN_KEYS = {category: sorted(mapping) for category, mapping in _VERSIONS.items()}


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        (str(fixture_executable()), "-C", str(root), *arguments),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(root: Path) -> None:
    _git(root, "add", ".")
    _git(
        root,
        "-c",
        "user.name=Native source control",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "fixture",
    )


def _source(root: Path) -> tuple[str, ...]:
    _git(root, "init", "-q")
    stage_fixture_git(root)
    (root / "src").mkdir()
    (root / "src/input.cpp").write_text("int source_value = 1;\n", encoding="utf-8")
    (root / "src/input.hpp").write_text("#pragma once\n", encoding="utf-8")
    paths = tuple(
        sorted(
            (
                "src/input.cpp",
                "src/input.hpp",
                "spec/cpp-package-layout.json",
                "spec/assets/consumed-versions.json",
            )
        )
    )
    (root / "spec/assets").mkdir(parents=True)
    (root / "spec/assets/consumed-versions.json").write_text(
        json.dumps(_VERSIONS, sort_keys=True, separators=(",", ":")), encoding="utf-8"
    )
    declaration = {
        "compiler_inputs": "build/native/compiler-source-inputs.json",
        "versions_path": "spec/assets/consumed-versions.json",
        "version_keys": {category: sorted(mapping) for category, mapping in _VERSIONS.items()},
    }
    (root / "spec/cpp-package-layout.json").write_text(
        json.dumps({"consumed_inputs": {"cpp_hip": declaration}}), encoding="utf-8"
    )
    _commit(root)
    return paths


@pytest.mark.parametrize(
    "defect",
    [
        pytest.param("exact", id="exact"),
        pytest.param("version", id="version"),
        pytest.param("absent", id="absent"),
    ],
)
def test_should_reject_unknown_meanings_when_cmake_projects_configured_native_versions(
    tmp_path: Path, defect: str
) -> None:
    # Given: a native compiler provider instead of a manually maintained shipping vector.
    paths = _source(tmp_path)
    layout = json.loads((tmp_path / "spec/cpp-package-layout.json").read_bytes())
    if defect == "version":
        layout["consumed_inputs"]["cpp_hip"]["version_keys"]["spec_versions"] = ["unknown_meaning"]
    elif defect == "absent":
        layout = {}
    (tmp_path / "spec/cpp-package-layout.json").write_text(json.dumps(layout), encoding="utf-8")
    if defect != "exact":
        _commit(tmp_path)
    # When: CMake projects the source-owned version carrier and requested key roster.
    if defect in ("version", "absent"):
        with pytest.raises((SourceInputError, KeyError)):
            configured_metadata(tmp_path, paths, "cpp_hip")
        return
    result = configured_metadata(tmp_path, paths, "cpp_hip")
    # Then: meanings remain exact; compiler read-set completeness has its own real native controls.
    assert result["versions"] == _VERSIONS
    assert result["known_version_keys"] == _KNOWN_KEYS


@pytest.mark.parametrize(
    "testing", [pytest.param(False, id="tests-off"), pytest.param(True, id="tests-on")]
)
def test_should_collect_only_configured_target_sources_when_test_option_changes(
    tmp_path: Path, testing: bool
) -> None:
    # Given: a tiny compiler-free CMake graph with an option-controlled test source.
    source = tmp_path / "source"
    source.mkdir()
    (source / "production.cpp").write_text("source\n", encoding="utf-8")
    (source / "test.cpp").write_text("test\n", encoding="utf-8")
    helper = _REPOSITORY / "src/cpp/configuration/cmake/producer_metadata.cmake"
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.28)\nproject(Control LANGUAGES NONE)\n"
        f'include("{helper}")\n'
        "add_custom_target(production SOURCES production.cpp)\n"
        "if(BUILD_TESTING)\nadd_custom_target(test SOURCES test.cpp)\nendif()\n"
        'kamerton_cpp_target_inputs("${CMAKE_SOURCE_DIR}" "${CMAKE_SOURCE_DIR}" inputs roots)\n'
        'list(SORT inputs)\nlist(JOIN inputs "\\n" lines)\n'
        'file(WRITE "${CMAKE_BINARY_DIR}/observed.txt" "${lines}\\n")\n',
        encoding="utf-8",
    )
    # When: real CMake configures only the selected targets; nothing is compiled.
    subprocess.run(
        (
            str(fixture_executable("cmake")),
            "-S",
            str(source),
            "-B",
            str(tmp_path / "build"),
            "-G",
            "Ninja",
            "-DCMAKE_MAKE_PROGRAM=" + str(fixture_executable("ninja")),
            f"-DBUILD_TESTING={'ON' if testing else 'OFF'}",
        ),
        check=True,
        capture_output=True,
        text=True,
    )
    observed = (tmp_path / "build/observed.txt").read_text(encoding="utf-8").splitlines()
    # Then: unused neighboring sources are not a conservative ownership union.
    assert observed == sorted(
        [str(source / "production.cpp")] + ([str(source / "test.cpp")] if testing else [])
    )


@pytest.mark.parametrize(
    "engine,diagnostic",
    [pytest.param("cpp_hip", True, id="hip"), pytest.param("cpp_kokkos", False, id="kokkos")],
)
def test_should_project_only_native_meanings_when_configured_inputs_contain_the_carrier(
    engine: str, diagnostic: bool
) -> None:
    # Given: one actual neutral carrier and the engine's source-owned key roster.
    paths = ("spec/assets/consumed-versions.json", "spec/cpp-package-layout.json")
    # When: only this deliberately incomplete metadata set is supplied.
    result = configured_metadata(_REPOSITORY, paths, engine)
    versions = result["versions"]
    assert isinstance(versions, dict)
    formats = versions["file_format_versions"]
    assert isinstance(formats, dict)
    # Then: source-owned meanings are not widened by configuration bookkeeping.
    assert "suite_manifest" not in formats
    assert ("diagnostic_capture" in formats) is diagnostic
    assert formats["activation_cache"] == "activation_cache_v1"
    assert formats["optimizer_q8"] == "dynamic_blockwise_q8_moment_tensors_v1"
