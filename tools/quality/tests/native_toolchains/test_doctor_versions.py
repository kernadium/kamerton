"""Exact native analyzer versions are independent prerequisites, not executable-name claims."""

from pathlib import Path

import pytest
from kamerton_build import doctor
from kamerton_build.adapters import cpp

from tools.quality.tests.build_frontdoor.build_frontdoor_support import (
    repository,
    stub_cpp_doctor_probes,
)


@pytest.mark.parametrize(
    ("tool", "observed", "ready"),
    (
        ("clang-tidy", "23.1.6", True),
        ("clang-tidy", "17.0.6", False),
        ("clang-tidy", "23.1.60", False),
        (cpp.DEFAULT_ROCM_CLANG_TIDY, "24.0.0git", True),
        (cpp.DEFAULT_ROCM_CLANG_TIDY, "23.1.6", False),
        (cpp.DEFAULT_ROCM_CLANG_TIDY, "24.0.0git9", False),
    ),
    ids=("system-required", "system-old", "system-prefix", "sdk-required", "sdk-old", "sdk-prefix"),
)
def test_should_require_each_registered_analyzer_version_when_cpp_doctor_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, observed: str, ready: bool
) -> None:
    # Given: admitted CMake/Python probes and a separately observed native analysis tool, with the
    # SDK at its standard location (ROCM_PATH relocation has its own tests).
    registry = repository(tmp_path)
    stub_cpp_doctor_probes(
        monkeypatch, registry, override_tool=tool, override_output=f"LLVM version {observed}"
    )
    # When: native prerequisites are inspected without running a compiler or downloading tools.
    report = doctor.inspect(registry, registry.select(None, "cpp_hip"))
    cpp = next(row for row in report["toolchains"] if row["family"] == "cpp")
    # Then: finding an executable or a prefix-similar version never admits the wrong tool.
    assert (cpp["status"] == "ready") is ready
    assert cpp["tool_versions"][tool]["matching"] is ready
