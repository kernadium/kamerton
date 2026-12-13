"""Formatter selection emits native write modes without executing formatting or generation."""

import json
from pathlib import Path

import pytest
from kamerton_build.formatting import formatter_commands

from tools.quality.tests.build_frontdoor.build_frontdoor_support import repository


@pytest.mark.parametrize(
    "engine",
    ("python_triton", "rust_educational", "dotnet_educational", "julia"),
    ids=("python", "rust", "dotnet", "julia"),
)
def test_should_replace_check_only_modes_when_actual_native_format_commands_are_selected(
    tmp_path: Path, engine: str
) -> None:
    # Given: actual source-owned format recipes, never an executed formatter.
    registry = repository(tmp_path)
    row = registry.select(None, engine)[0]
    original = [list(command) for command in row["gates"]["format"]]
    # When: the existing formatter adapter projects its native write-mode commands.
    commands = formatter_commands(registry, row)
    # Then: check-only flags disappear but the registered source recipe is unchanged.
    assert commands
    assert not {"--check", "--verify-no-changes", "--dry-run", "--Werror"}.intersection(
        argument for command in commands for argument in command
    )
    assert row["gates"]["format"] == original
    if engine == "dotnet_educational":
        assert all("--no-restore" in command for command in commands[:-1])
        assert commands[-1] == ["dotnet", "csharpier", "format", "src/dotnet"]
    if engine == "julia":
        (registered,) = (args for args in original if "src/julia/Kamerton/quality.jl" in args)
        (formatter,) = (args for args in commands if "-e" in args)
        start = registered.index("src/julia/Kamerton/quality.jl")
        assert formatter[:start] == registered[:start]
        assert "overwrite=true" in formatter[start + 1]
        assert formatter[start + 2 :] == ["src/julia/Kamerton"]


def test_should_select_only_owned_cpp_sources_when_native_write_mode_is_requested(
    tmp_path: Path,
) -> None:
    # Given: owned project/shared source beside a vendor file and a symlink alias.
    registry = repository(tmp_path)
    (tmp_path / "spec/cpp-package-layout.json").write_text(
        json.dumps({"shared_packages": [{"path": "src/cpp/shared"}]}), encoding="utf-8"
    )
    for relative in (
        "src/cpp/hip/operation.hip",
        "src/cpp/shared/contracts.hpp",
        "src/cpp/test/shared_runner_tests.cpp",
        "src/cpp/test/vendor/doctest/doctest.h",
        "src/cpp/hip/vendor/x.cpp",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("int value();\n", encoding="utf-8")
    (tmp_path / "src/cpp/hip/alias.cpp").symlink_to(tmp_path / "src/cpp/hip/operation.hip")
    # When: native write-mode arguments discover actual owned regular C++ files.
    commands = formatter_commands(registry, registry.select(None, "cpp_hip")[0])
    # Then: no vendored or aliased source is accidentally formatted.
    assert commands == [
        [
            "clang-format",
            "-i",
            "src/cpp/hip/operation.hip",
            "src/cpp/shared/contracts.hpp",
            "src/cpp/test/shared_runner_tests.cpp",
        ]
    ]
