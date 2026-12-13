"""Authenticated Rust host custody across the closed .NET coverage child."""

from pathlib import Path

import pytest
from kamerton_quality.coverage_rust import coverage_rust_environment, coverage_rust_mutation_runtime


@pytest.mark.usefixtures("isolated_rust_source")
def test_should_reuse_authenticated_rust_hosts_when_dotnet_child_removes_runner_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: combined activation has authenticated Rust hosts before closing the .NET child
    cargo_home = tmp_path / "cargo-home"
    rustup_home = tmp_path / "rustup-home"
    host_root = tmp_path / "runner-bin"
    protected_path = tmp_path / "build/coverage/rust/path"
    for directory in (cargo_home, rustup_home, host_root, protected_path):
        directory.mkdir(parents=True, exist_ok=True)
    rustup = host_root / "rustup"
    native_linker = host_root / "cc"
    native_ld = host_root / "ld"
    for executable in (rustup, native_linker, native_ld):
        executable.write_bytes(b"fixture executable\n")
        executable.chmod(0o700)
    cargo = host_root / "cargo"
    cargo.symlink_to(rustup)
    ld_entry = protected_path / "ld"
    ld_entry.symlink_to(native_ld)
    host = coverage_rust_environment.RustCargoHost(
        cargo,
        rustup,
        native_linker,
        native_ld,
        ld_entry,
    )
    activated = coverage_rust_environment.RustCoverageEnvironment(
        {
            "CARGO_HOME": cargo_home.as_posix(),
            "RUSTUP_HOME": rustup_home.as_posix(),
        },
        host,
    )
    runner_environment = {
        "CARGO_HOME": cargo_home.as_posix(),
        "PATH": host_root.as_posix(),
        "RUSTUP_HOME": rustup_home.as_posix(),
    }
    coverage_rust_mutation_runtime.stage_runner_environment(tmp_path, runner_environment, activated)
    monkeypatch.delenv("CARGO_HOME", raising=False)
    monkeypatch.delenv("RUSTUP_HOME", raising=False)
    monkeypatch.setenv("PATH", (tmp_path / "build/coverage/path").as_posix())

    # When: the mutation control activates from the .NET-closed Python child
    observed = coverage_rust_mutation_runtime._activated_environment(tmp_path)

    # Then: the authenticated Rust roots and hosts are recovered without widening that child
    assert observed.host == host
    assert observed.child["CARGO_HOME"] == cargo_home.as_posix()
    assert observed.child["RUSTUP_HOME"] == rustup_home.as_posix()
    assert set(observed.child) == {
        "CARGO_HOME",
        "CARGO_NET_OFFLINE",
        "CARGO_TARGET_DIR",
        "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER",
        "LC_ALL",
        "PATH",
        "RUSTUP_HOME",
        "KAMERTON_SOURCE_COMMIT",
        "KAMERTON_SOURCE_TREE",
        "SOURCE_DATE_EPOCH",
        "TMPDIR",
        "TZ",
    }
