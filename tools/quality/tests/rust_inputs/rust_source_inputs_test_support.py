"""Tiny tracked Cargo workspaces for compiler-input and bound-build controls."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

from kamerton_smoke.process import StagedExecutableError, staged_rust_tools

from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_executable,
    stage_fixture_git,
)

_REPOSITORY = Path(__file__).resolve().parents[4]


def _rust_fixture_environment(root: Path, *, builder: bool = False) -> dict[str, str]:
    """Give only the tiny native subprocess its staged hosts; never mutate pytest's env."""
    tools = staged_rust_tools(_REPOSITORY)
    channel = tomllib.loads((_REPOSITORY / "src/rust/rust-toolchain.toml").read_text())[
        "toolchain"
    ]["channel"]
    if tools["channel"] != channel:
        raise StagedExecutableError("Rust fixture channel differs from the selected pin")
    directory = root / "build/rust-fixture-path"
    directory.mkdir(parents=True, exist_ok=True)
    hosts = {
        "cargo": tools["rustup_executable"],
        "rustc": tools["rustc_executable"],
        "cc": tools["c_compiler_executable"],
        "ld": tools["native_ld_executable"],
        "env": str(fixture_executable("env")),
    }
    for name, target in hosts.items():
        entry = directory / name
        if not entry.is_symlink():
            entry.symlink_to(target)
        if entry.resolve(strict=True) != Path(target):
            raise StagedExecutableError("Rust fixture tool directory differs")
    environment = {
        "CARGO_HOME": tools["cargo_home"],
        "RUSTUP_HOME": tools["rustup_home"],
        "PATH": str(directory),
        "CARGO_NET_OFFLINE": "true",
        "RUSTUP_AUTO_INSTALL": "0",
        "LC_ALL": "C.UTF-8",
        "SOURCE_DATE_EPOCH": "0",
        "TZ": "UTC",
    }
    if not builder:
        environment.update(
            RUSTC=tools["rustc_executable"],
            CC=tools["c_compiler_executable"],
            CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=tools["native_linker_executable"],
        )
    else:
        # The real builder rejects ambient Cargo/Rust options before it creates its own
        # unchanged OFFLINE child. Do not inject those options into that runner boundary.
        environment.pop("CARGO_NET_OFFLINE")
        environment.pop("RUSTUP_AUTO_INSTALL")
    return environment


def _bound_build(root: Path, *, gate: str, test_filter: str | None = None) -> int:
    """Execute the actual builder/unchanged logical recipe in its own fixture process."""
    environment = _rust_fixture_environment(root, builder=True)
    environment["PYTHONPATH"] = os.pathsep.join(
        str(_REPOSITORY / path)
        for path in (
            "canonical-reference/src",
            "canonical-reference",
            "tools/quality/src",
            "tools/test-harness/src",
        )
    )
    environment.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    command = [
        sys.executable,
        "-B",
        "-m",
        "kamerton_build.adapters.rust_source_build",
        "rust_educational",
        gate,
        "0",
    ]
    if test_filter is not None:
        command.append(test_filter)
    # Same ordinary stage ceiling; the outer operator still owns the inclusive deadline.
    return subprocess.run(command, cwd=root, env=environment, check=False, timeout=600).returncode


def _run(root: Path, argv: list[str]) -> bytes:
    environment = {**os.environ, "CARGO_NET_OFFLINE": "true"}
    if argv[0] == "git":
        argv = [str(fixture_executable()), *argv[1:]]
    elif argv[0] == "cargo":
        tools = staged_rust_tools(_REPOSITORY)
        if argv[1:2] != ["+" + tools["channel"]]:
            raise StagedExecutableError("Rust fixture Cargo pin differs")
        argv = [tools["cargo_executable"], *argv[2:]]
        environment = _rust_fixture_environment(root)
    result = subprocess.run(
        argv,
        cwd=root,
        env=environment,
        capture_output=True,
        check=False,
        timeout=30,
    )
    print(
        json.dumps(
            {
                "argv": argv,
                "exit": result.returncode,
                "stdout": result.stdout.decode(),
                "stderr": result.stderr.decode(),
            }
        )
    )
    assert result.returncode == 0
    return result.stdout


def _fixture(root: Path) -> list[str]:
    files = {
        "src/rust/Cargo.toml": (
            '[package]\nname="closure-control"\nversion="0.0.0"\nedition="2024"\n'
            '[workspace]\nmembers=["macros"]\n[dependencies]\nclosure-macro={path="macros"}\n'
        ),
        "src/rust/src/lib.rs": 'include!(concat!(env!("OUT_DIR"), "/value.rs"));\n',
        "src/rust/src/main.rs": (
            "fn main() { assert_eq!(closure_control::VALUE, closure_macro::same!(1)); }\n"
        ),
        "src/rust/build.rs": (
            'fn main() { println!("cargo::rerun-if-changed=assets/program.txt");'
            ' let text=std::fs::read_to_string("assets/program.txt").unwrap();'
            ' std::fs::write(std::path::Path::new(&std::env::var("OUT_DIR").unwrap())'
            '.join("value.rs"), text).unwrap(); }\n'
        ),
        "src/rust/assets/program.txt": "pub const VALUE: u8 = 1;",
        "src/rust/macros/Cargo.toml": (
            '[package]\nname="closure-macro"\nversion="0.0.0"\nedition="2024"\n'
            "[lib]\nproc-macro=true\n"
        ),
        "src/rust/macros/src/lib.rs": (
            "extern crate proc_macro;\n#[proc_macro]\n"
            "pub fn same(input: proc_macro::TokenStream) -> proc_macro::TokenStream { input }\n"
        ),
        "src/rust/.cargo/config.toml": "",
        "spec/quality-gates.json": "{}",
        "spec/engines.json": "{}",
        "spec/rust-package-layout.json": "{}",
        "spec/assets/consumed-versions.json": "{}",
        "spec/decisions/COV-001.json": "{}",
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _run(root, ["git", "init", "-q"])
    stage_fixture_git(root)
    # Real host symlinks are fixture-generated tools, never compiler source inputs.
    with (root / ".git/info/exclude").open("a", encoding="utf-8") as exclude:
        exclude.write("\n/build/rust-fixture-path/\n")
    channel = tomllib.loads(
        (Path(__file__).parents[4] / "src/rust/rust-toolchain.toml").read_text()
    )["toolchain"]["channel"]
    cargo = ["cargo", "+" + channel]
    _run(root, [*cargo, "generate-lockfile", "--manifest-path", "src/rust/Cargo.toml", "--offline"])
    _run(root, ["git", "add", "."])
    assert _run(root, ["git", "ls-files", "--", "build/rust-fixture-path"]) == b""
    assert _run(root, ["git", "check-ignore", "build/rust-fixture-path/cargo"]).strip() == (
        b"build/rust-fixture-path/cargo"
    )
    _run(
        root,
        [
            "git",
            "-c",
            "user.name=control",
            "-c",
            "user.email=control@example.invalid",
            "commit",
            "-qm",
            "bounded source inputs",
        ],
    )
    return cargo


def _declare_bound_test_recipe(root: Path, original: Path, cargo: list[str]) -> None:
    for name in ("spec/assets/consumed-versions.json", "spec/engines.json"):
        (root / name).write_bytes((original / name).read_bytes())
    registry_source = json.loads((root / "spec/engines.json").read_bytes())
    for engine in registry_source["engines"]:
        for name in engine["documentation"].values():
            path = root / name
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("control fixture\n", encoding="utf-8")
    command = [
        *cargo,
        "test",
        "--manifest-path",
        "src/rust/Cargo.toml",
        "--all-targets",
        "--locked",
        "--offline",
        "--target",
        "x86_64-unknown-linux-gnu",
        "--target-dir",
        "build/control",
    ]
    registry = {"components": [{"component_id": "rust_educational", "gates": {"test": [command]}}]}
    (root / "spec/quality-gates.json").write_text(json.dumps(registry), encoding="utf-8")
    declaration = {
        "versions_path": "spec/assets/consumed-versions.json",
        "version_keys": {
            key: [] for key in ("spec_versions", "file_format_versions", "protocol_versions")
        },
    }
    layout = {
        "consumed_inputs": {"rust_educational": declaration},
        "crates": [
            {
                "owner": "engine:rust_educational",
                "crate_name": "closure-control",
                "manifest_path": "src/rust/Cargo.toml",
            }
        ],
    }
    (root / "spec/rust-package-layout.json").write_text(json.dumps(layout), encoding="utf-8")


def _bound_test_fixture(root: Path) -> list[str]:
    cargo = _fixture(root)
    original = Path(__file__).parents[4]
    helper = root / "src/runner_support/build_support/rustc_identity.rs"
    helper.parent.mkdir(parents=True)
    helper.write_bytes(
        (original / "src/rust/runner_support/build_support/rustc_identity.rs").read_bytes()
    )
    script = root / "src/rust/build.rs"
    script.write_text(
        '#[path="../runner_support/build_support/rustc_identity.rs"] mod identity;\n'
        + script.read_text().replace("fn main() {", "fn main() { identity::main().unwrap();", 1),
        encoding="utf-8",
    )
    main = root / "src/rust/src/main.rs"
    main.write_text(
        main.read_text().replace(
            "fn main() {",
            'fn main() { println!("{}", include_str!(concat!(env!("OUT_DIR"),'
            '"/source-binding.json")));',
            1,
        ),
        encoding="utf-8",
    )
    test = root / "src/rust/tests/producer.rs"
    test.parent.mkdir()
    test.write_text(
        "#[test] fn verifies_compiled_source() { let output=std::process::Command::new("
        'env!("CARGO_BIN_EXE_closure-control")).output().unwrap();'
        " let text=String::from_utf8(output.stdout).unwrap();"
        ' assert!(text.contains("source_tree")); assert_ne!(text.trim(), "null"); }',
        encoding="utf-8",
    )
    _declare_bound_test_recipe(root, original, cargo)
    _run(root, ["git", "add", "."])
    _run(
        root,
        [
            "git",
            "-c",
            "user.name=control",
            "-c",
            "user.email=control@example.invalid",
            "commit",
            "-qm",
            "actual source-bound test recipe",
        ],
    )
    return cargo
