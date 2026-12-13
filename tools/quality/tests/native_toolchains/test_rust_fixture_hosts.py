"""Optional real Rust fixture locators stay closed, strict and non-authoritative."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from kamerton_quality.coverage_rust.coverage_rust_environment import reject_caller_overrides
from kamerton_smoke.process import StagedExecutableError, staged_executable, staged_rust_tools

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable
from tools.quality.tests.rust_inputs.rust_source_inputs_test_support import (
    _rust_fixture_environment,
)

_REPOSITORY = Path(__file__).resolve().parents[4]


@pytest.mark.rust_toolchain
@pytest.mark.parametrize(
    "defect",
    [
        pytest.param("none", id="actual-locator"),
        pytest.param("missing-rust", id="missing-rust"),
        pytest.param("missing-field", id="missing-field"),
        pytest.param("extra-field", id="extra-field"),
        pytest.param("relative-host", id="relative-host"),
        pytest.param("symlink-host", id="symlink-host"),
        pytest.param("relative-root", id="relative-root"),
        pytest.param("symlink-root", id="symlink-root"),
        pytest.param("missing-root", id="missing-root"),
        pytest.param("channel", id="channel-token"),
    ],
)
def test_should_validate_the_optional_rust_object_when_fixture_locators_are_read(
    tmp_path: Path, defect: str
) -> None:
    # Given: actual staged native hosts/roots, not invented executables or guessed homes.
    original = staged_rust_tools(_REPOSITORY)
    tools = original.copy()
    if defect == "missing-field":
        tools.pop("rustc_executable")
    elif defect == "extra-field":
        tools["unapproved"] = "extra"
    elif defect in {"relative-host", "relative-root", "channel"}:
        field, invalid = {
            "relative-host": ("cargo_executable", "cargo"),
            "relative-root": ("cargo_home", "cargo-home"),
            "channel": ("channel", "../other-channel"),
        }[defect]
        tools[field] = invalid
    elif defect == "symlink-host":
        link = tmp_path / "cargo"
        link.symlink_to(tools["cargo_executable"])
        tools["cargo_executable"] = str(link)
    elif defect == "symlink-root":
        link = tmp_path / "cargo-home"
        link.symlink_to(tools["cargo_home"], target_is_directory=True)
        tools["cargo_home"] = str(link)
    elif defect == "missing-root":
        tools["cargo_home"] = str(tmp_path / "absent")
    document: dict[str, object] = {
        "schema": "kamerton.coverage-test-tools/v1",
        "git_executable": str(fixture_executable()),
    }
    if defect != "missing-rust":
        document["rust"] = tools
    path = tmp_path / "build/coverage/tmp/test-tools.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(document))
    # When: the same strict reader resolves the optional object or its adjacent malformed form.
    if defect != "none":
        with pytest.raises(StagedExecutableError):
            staged_rust_tools(tmp_path)
        return
    actual = staged_rust_tools(tmp_path)
    # Then: exact real values survive without broadening the original Git reader's surface.
    assert actual == original
    assert staged_executable(tmp_path, "git") == fixture_executable()


@pytest.mark.rust_toolchain
def test_should_leave_pytest_closed_when_the_native_fixture_environment_is_constructed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a closed pytest process with actual runner-owned Rust fixture hosts staged.
    monkeypatch.setenv("PATH", "")
    before = dict(os.environ)
    tools = staged_rust_tools(_REPOSITORY)
    # When: the tiny subprocess receives its own private host-only tool directory.
    child = _rust_fixture_environment(tmp_path)
    # Then: only that child's explicit values change; no outer source claims or ambient PATH leak.
    assert dict(os.environ) == before and os.environ["PATH"] == ""
    assert child["RUSTC"] == tools["rustc_executable"]
    assert child["CARGO_HOME"] == tools["cargo_home"]
    assert child["RUSTUP_HOME"] == tools["rustup_home"]
    assert set(Path(child["PATH"]).iterdir()) == {
        tmp_path / "build/rust-fixture-path" / name
        for name in ("cargo", "rustc", "cc", "ld", "env")
    }
    assert not {"KAMERTON_SOURCE_COMMIT", "KAMERTON_SOURCE_TREE"} & child.keys()
    builder = _rust_fixture_environment(tmp_path, builder=True)
    reject_caller_overrides(builder)
    assert not {"RUSTC", "CC", "CARGO_NET_OFFLINE", "RUSTUP_AUTO_INSTALL"} & builder.keys()
    assert dict(os.environ) == before
