"""Recorded versions are observed once and assigned to existing registered consumers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from kamerton_quality.development import development_runtime as runtime
from kamerton_quality.gate_registry import validate_quality_registry
from kamerton_quality.language_verification import tool_versions

from tools.quality.tests.development.test_development_selection import _COMPONENTS
from tools.quality.tests.language_verification.version_observation_support import (
    install_metadata_hosts,
)


def test_should_include_actual_fixture_readers_when_native_and_sdk_commands_are_registered() -> (
    None
):
    # Given: The actual registered command census and existing cross-reading tooling edges.
    root = Path(__file__).resolve().parents[4]
    components = validate_quality_registry(root / "spec/quality-gates.json", root)
    # When: Version ownership closes actual nested fixture consumers through input_consumers.
    owners = tool_versions.command_consumers(root, components)
    rust = next(row for row in components if row.component_id == "rust_educational")
    cargo = next(
        command
        for rows in rust.gates.values()
        for command in rows
        if runtime._command(root, command)[1][0] == "cargo"
    )
    iree = next(
        command
        for command in owners
        if command[0] == "build/quality/python_iree/runtime/bin/python"
    )
    # Then: Both fixture-owning tools languages rerun, without unrelated engine fanout.
    assert owners[cargo] == {"rust_educational", "rust_optimized", "quality_tools", "smoke_harness"}
    assert owners[iree] == {"python_iree", "quality_tools", "smoke_harness"}


def test_should_assign_registered_owners_when_ordinary_and_collector_hosts_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Actual ordinary command membership and one registered collector per owning family.
    common = ("cmake", "--version")
    components = tuple(
        type(row)(row.component_id, row.kind, row.path, {"test": (common,)}, row.source_budgets)
        for row in _COMPONENTS[:2]
    )
    monkeypatch.setattr(
        tool_versions,
        "registered_part_commands",
        lambda _root, part: ({"id": part + "_coverage_run", "argv": [part + "-collector"]},),
    )
    # When: The production ownership census reads both ordinary and existing collector APIs.
    owners = tool_versions.command_consumers(tmp_path, components)
    # Then: Multi-language tools have every consumer, while each collector keeps its own family.
    assert owners[common] == {"dotnet_educational", "julia"}
    assert owners[("dotnet-collector",)] == {"dotnet_educational"}
    assert owners[("julia-collector",)] == {"julia"}


def test_should_record_own_python_and_mojo_versions_when_registered_hosts_are_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Shared quality Python, a dedicated IREE SDK, and the actual Mojo/MAX make seams.
    mojo = tmp_path / "mojo/bin"
    commands = (
        (".venv/bin/python", "-m", "pytest"),
        ("build/quality/python_iree/runtime/bin/python", "-m", "pytest"),
        ("make", f"MOJO={mojo}/mojo", f"MAX_PYTHON={mojo}/python", "test"),
        ("env", "PYTHONHASHSEED=0", ".venv/bin/python", "-m", "pytest"),
    )
    owners = {
        commands[0]: frozenset({"quality_tools"}),
        commands[1]: frozenset({"python_iree"}),
        commands[2]: frozenset({"mojo"}),
        commands[3]: frozenset({"quality_tools"}),
    }
    calls: list[str] = []
    for relative in (
        ".venv/bin/python",
        "build/quality/python_iree/runtime/bin/python",
        str(mojo / "python"),
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True)
        path.symlink_to(sys.executable)

    def inventory(_root: Path, executable: str) -> dict[str, object]:
        calls.append(executable)
        return {"python": "3.14", "distributions": [["engine-sdk", executable]]}

    monkeypatch.setattr(runtime, "_python_inventory", inventory)
    install_metadata_hosts(tmp_path, monkeypatch)
    # When: Metadata-only recording observes the hosts without running their recipes.
    observed = runtime._tools_and_python(tmp_path, commands, owners)
    # Then: Package versions are scoped to the real environment, and Mojo is not just make.
    assert ".venv/bin/python" in observed
    assert "python_iree::build/quality/python_iree/runtime/bin/python" in observed
    assert "mojo::mojo/bin/python" in observed
    assert observed[f"mojo::{mojo}/mojo --version"] == "observed-version"
    assert sorted(calls) == sorted(
        (
            str(tmp_path / ".venv/bin/python"),
            str(tmp_path / "build/quality/python_iree/runtime/bin/python"),
            str(mojo / "python"),
        )
    )


def test_should_keep_shared_fingerprint_when_only_an_own_recorded_version_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Stable shared metadata and a mutable observed (not source-pinned) own tool version.
    versions = {"python": "3.14", "dotnet_educational::dotnet --version": "version-1"}
    monkeypatch.setattr(runtime, "_registered_commands", lambda *_args: ())
    monkeypatch.setattr(runtime, "_tools_and_python", lambda *_args: dict(versions))
    monkeypatch.setattr(runtime, "_gpu_identity", lambda: "firmware")
    monkeypatch.setattr(runtime, "_rocm_version", lambda _root: "observed-rocm")
    monkeypatch.setattr(runtime, "_probe", lambda *_args: "actual-package-1")
    before = runtime.observe_runtime(tmp_path, ())
    versions["dotnet_educational::dotnet --version"] = "version-2"
    # When: The real observer constructs its second version-based identity.
    after = runtime.observe_runtime(tmp_path, ())
    # Then: Real development retention is enabled; the unrelated shared context is unchanged.
    assert before is not None and after is not None
    assert before.reusable() and after.reusable()
    assert before.environment_fingerprint == after.environment_fingerprint
    assert before.tool_versions != after.tool_versions


@pytest.mark.parametrize(
    "contents",
    (
        pytest.param('set(PACKAGE_VERSION "5.2.2")\n', id="installed-version"),
        pytest.param("invalid\n", id="unrecordable-version"),
    ),
)
def test_should_read_selected_package_version_when_kokkos_is_not_an_rpm(
    tmp_path: Path, contents: str
) -> None:
    # Given: The registered CMake prefix with its installed package-version metadata only.
    path = tmp_path / "lib64/cmake/Kokkos/KokkosConfigVersion.cmake"
    path.parent.mkdir(parents=True)
    path.write_text(contents)
    # When: The recorder reads this version, without walking or fingerprinting the SDK tree.
    observed = tool_versions.kokkos_version((("cmake", "-DCMAKE_PREFIX_PATH=" + str(tmp_path)),))
    # Then: Missing/malformed versions remain missing, not values presumed from a source pin.
    assert observed == ("5.2.2" if contents.startswith("set(") else "")
