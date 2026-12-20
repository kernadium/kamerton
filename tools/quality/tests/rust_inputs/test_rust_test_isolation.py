"""Isolation and closed-syntax controls for registered Rust release build and test recipes."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from kamerton_build.registry import BuildError, Registry
from kamerton_build.validation.rust_test_isolation import (
    rust_release_test_isolation_errors,
    validate_rust_release_test_isolation,
)
from kamerton_quality.registry_values import require_registry_gate_declarations


def _argv(command: str) -> list[str]:
    return command.split()


def _cargo_build(
    target_dir: str = "build/rust",
    *,
    manifest: str = "src/rust/Cargo.toml",
    triple: str = "x86_64-unknown-linux-gnu",
    package: str = "kamerton-burn",
) -> list[str]:
    return _argv(
        f"env CARGO_TARGET_DIR={target_dir} cargo +1.100.1 build "
        f"--manifest-path {manifest} -p {package} --locked --offline "
        f"--target {triple} --release"
    )


def _cargo_test(
    target_dir: str = "build/rust-release-test",
    *,
    manifest: str = "src/rust/Cargo.toml",
    triple: str = "x86_64-unknown-linux-gnu",
    package: str = "kamerton-burn",
    extra_flags: tuple[str, ...] = ("--all-targets", "--release"),
) -> list[str]:
    return [
        *_argv(
            f"env CARGO_TARGET_DIR={target_dir} cargo +1.100.1 test "
            f"--manifest-path {manifest} -p {package} --locked --offline --target {triple}"
        ),
        *extra_flags,
    ]


def _component(
    component_id: str,
    *,
    builds: list[list[str]] | None = None,
    tests: list[list[str]] | None = None,
    standalone_builds: list[list[str]] | None = None,
    standalone_tests: list[list[str]] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "component_id": component_id,
        "gates": {"build": builds or [], "test": tests or []},
    }
    if standalone_builds is not None or standalone_tests is not None:
        row["development"] = {
            "standalone_cpu_gates": {
                "build": standalone_builds or [],
                "test": standalone_tests or [],
            }
        }
    return row


def test_should_accept_isolated_release_tests_and_nonbinary_targets_when_recipes_are_valid() -> (
    None
):
    # Given: ordinary and standalone Burn shipping builds alongside isolated release tests.
    components = [
        _component(
            "rust_burn",
            builds=[_cargo_build("build/rust")],
            tests=[
                _cargo_test("build/rust", extra_flags=("--lib", "--release")),
                _cargo_test("build/rust", extra_flags=("--doc", "--release")),
                _cargo_test("build/rust", extra_flags=("--all-targets",)),
                _cargo_test("build/rust-release-test", extra_flags=("--all-targets", "--release")),
                _cargo_test("build/rust", manifest="src/rust/wasm/Cargo.toml"),
                *[
                    _argv(f"env CARGO_TARGET_DIR=build/rust cargo +1.100.1 {sub}")
                    for sub in ("fmt --check", "clippy", "check", "doc --no-deps")
                ],
            ],
            standalone_builds=[_cargo_build("build/rust-burn-cpu")],
            standalone_tests=[_cargo_test("build/rust-burn-cpu-release-test")],
        )
    ]
    # When: the isolation guard validates all registered build and test commands.
    errors = rust_release_test_isolation_errors(components)
    # Then: isolated release tests, debug tests, lib/doc-only tests and separate manifests pass.
    assert errors == []
    validate_rust_release_test_isolation(components)


def _pair(component_id: str, build_cmd: list[str], test_cmd: list[str]) -> list[dict[str, Any]]:
    return [_component(component_id, builds=[build_cmd], tests=[test_cmd])]


def _burn_collision(extra_flags: tuple[str, ...]) -> list[dict[str, Any]]:
    return _pair(
        "rust_burn", _cargo_build("build/rust"), _cargo_test("build/rust", extra_flags=extra_flags)
    )


def _opt_collision(
    test_dir: str = "build/rust", *, manifest: str = "src/rust/Cargo.toml"
) -> list[dict[str, Any]]:
    return _pair(
        "rust_optimized",
        _cargo_build("build/rust", package="kamerton-optimized"),
        _cargo_test(test_dir, manifest=manifest, package="kamerton-optimized"),
    )


@pytest.mark.parametrize(
    ("case_components", "expected_fragment"),
    [
        pytest.param(_opt_collision(), "rust_optimized.gates.test[0]", id="direct-same-target-dir"),
        pytest.param(
            _opt_collision("./build//rust"), "target_dir='build/rust'", id="normalized-path-alias"
        ),
        pytest.param(
            [
                _component(
                    "rust_educational",
                    builds=[_cargo_build("build/rust", package="kamerton-educational")],
                ),
                _component(
                    "rust_optimized",
                    tests=[_cargo_test("build/rust", package="kamerton-optimized")],
                ),
            ],
            "rust_educational.gates.build[0]",
            id="cross-engine-shipping-collision",
        ),
        pytest.param(
            [
                _component(
                    "rust_burn",
                    builds=[_cargo_build("build/rust")],
                    standalone_builds=[_cargo_build("build/rust-burn-cpu")],
                    standalone_tests=[_cargo_test("build/rust")],
                )
            ],
            "rust_burn.standalone_cpu_gates.test[0]",
            id="burn-standalone-test-collides-with-ordinary-build",
        ),
        pytest.param(
            [
                _component(
                    "rust_burn",
                    builds=[_cargo_build("build/rust")],
                    tests=[_cargo_test("build/rust-burn-cpu")],
                    standalone_builds=[_cargo_build("build/rust-burn-cpu")],
                )
            ],
            "rust_burn.standalone_cpu_gates.build[0]",
            id="burn-ordinary-test-collides-with-standalone-build",
        ),
        pytest.param(
            _burn_collision(("--lib", "--bins", "--release")),
            "collides with shipping",
            id="lib-plus-bins-fails-closed",
        ),
        pytest.param(
            _burn_collision(("--lib", "--tests", "--release")),
            "collides with shipping",
            id="lib-plus-tests-fails-closed",
        ),
        pytest.param(
            _burn_collision(("--release",)),
            "collides with shipping",
            id="bare-release-test-fails-closed",
        ),
        pytest.param(
            _pair(
                "rust_optimized",
                _cargo_build("build/rust", package="kamerton-optimized"),
                _argv(
                    "cargo +1.100.1 test --manifest-path src/rust/Cargo.toml "
                    "-p kamerton-optimized --locked --offline --target "
                    "x86_64-unknown-linux-gnu --target-dir build/rust --all-targets --release"
                ),
            ),
            "collides with shipping",
            id="cli-target-dir-collides-with-env-build",
        ),
        pytest.param(
            [
                {
                    **_component("rust_burn", builds=[_cargo_build("build/rust")]),
                    "pre_push_gates": {"test": [_cargo_test("build/rust")]},
                }
            ],
            "rust_burn.pre_push_gates.test[0]",
            id="pre-push-release-test-collides-with-shipping-build",
        ),
        pytest.param(
            _opt_collision(manifest="src/rust/optimized/Cargo.toml"),
            "release_output_dir='build/rust/x86_64-unknown-linux-gnu/release'",
            id="workspace-member-manifest-still-collides",
        ),
        pytest.param(
            _pair(
                "rust_optimized",
                _cargo_build("build/rust", package="kamerton-optimized"),
                _argv(
                    "env CARGO_TARGET_DIR=build/rust/x86_64-unknown-linux-gnu "
                    "cargo +1.100.1 test --manifest-path src/rust/Cargo.toml "
                    "-p kamerton-optimized --locked --offline --all-targets --release"
                ),
            ),
            "release_output_dir='build/rust/x86_64-unknown-linux-gnu/release'",
            id="triple-folded-into-target-dir-collides",
        ),
        pytest.param(
            _pair(
                "rust_educational",
                _cargo_build(
                    "build/wasm-educational",
                    manifest="src/rust/wasm/Cargo.toml",
                    triple="wasm32-unknown-unknown",
                    package="kamerton-wasm",
                ),
                _cargo_test(
                    "build/wasm-educational",
                    manifest="src/rust/wasm/Cargo.toml",
                    triple="wasm32-unknown-unknown",
                    package="kamerton-wasm",
                ),
            ),
            "release_output_dir='build/wasm-educational/wasm32-unknown-unknown/release'",
            id="wasm-test-colliding-with-wasm-shipping-build-refused",
        ),
    ],
)
def test_should_refuse_release_test_when_effective_target_collides_with_any_shipping_build(
    case_components: list[dict[str, Any]],
    expected_fragment: str,
) -> None:
    # Given: a registry where a binary-building release test shares a shipping build key.
    # When: the isolation guard evaluates all components together.
    with pytest.raises(ValueError, match="collides with shipping") as caught:
        validate_rust_release_test_isolation(case_components)
    # Then: the collision error identifies the colliding test or shipping build.
    assert expected_fragment in str(caught.value)


@pytest.mark.parametrize(
    ("bad_command", "expected_fragment"),
    [
        pytest.param(
            _argv(
                "env CARGO_TARGET_DIR=build/rust-release-test cargo +1.100.1 test "
                "--manifest-path src/rust/Cargo.toml --target-dir build/rust --release"
            ),
            "conflicting or duplicate",
            id="env-and-cli-target-dir-conflict",
        ),
        pytest.param(
            _argv("env CARGO_TARGET_DIR=build/../build/rust cargo +1.100.1 test --release"),
            "without '..'",
            id="parent-traversal-in-target-dir",
        ),
        pytest.param(
            _argv(
                "env CARGO_TARGET_DIR=build/rust-release-test cargo +1.100.1 test "
                "--target-dir=build/rust --release"
            ),
            "--option=value",
            id="equals-option-form-refused",
        ),
        pytest.param(
            _argv("env CARGO_TARGET_DIR=build/rust-release-test cargo +1.100.1 test -r"),
            "forbidden Cargo profile flag",
            id="short-release-flag-refused",
        ),
        pytest.param(
            _argv(
                "env CARGO_TARGET_DIR=build/rust-release-test cargo +1.100.1 test --profile release"
            ),
            "forbidden Cargo profile flag",
            id="profile-flag-refused",
        ),
        pytest.param(
            _argv("env CARGO_BUILD_TARGET_DIR=build/rust cargo +1.100.1 test --release"),
            "CARGO_BUILD_TARGET_DIR",
            id="cargo-build-target-dir-env-refused",
        ),
        pytest.param(
            _argv(
                "env CARGO_TARGET_DIR=build/rust-release-test "
                "CARGO_BUILD_TARGET=x86_64-unknown-linux-gnu cargo +1.100.1 test --release"
            ),
            "CARGO_BUILD_TARGET",
            id="cargo-build-target-env-refused",
        ),
        pytest.param(
            _argv("cargo +1.100.1 test --manifest-path src/rust/Cargo.toml --release"),
            "lacks a target directory",
            id="missing-explicit-target-dir",
        ),
        pytest.param(
            _argv(
                "env CARGO_TARGET_DIR=build/rust-release-test cargo +1.100.1 test "
                '--config build.target-dir="build/rust" --release'
            ),
            "forbidden Cargo override option",
            id="cargo-config-override-refused",
        ),
        pytest.param(
            _argv("env CARGO_TARGET_DIR=build/rust-release-test cargo +1.100.1 test -rq"),
            "forbidden Cargo profile flag",
            id="short-release-cluster-refused",
        ),
        pytest.param(
            _argv(
                "env CARGO_TARGET_DIR=build/rust-release-test cargo +1.100.1 "
                "--locked test --release"
            ),
            "unsupported Cargo options before subcommand",
            id="pre-subcommand-option-refused",
        ),
        pytest.param(
            _argv("/usr/bin/cargo +1.100.1 test --manifest-path src/rust/Cargo.toml --release"),
            "lacks a target directory",
            id="path-qualified-cargo-parsed-and-refused",
        ),
        pytest.param(
            _argv("env CARGO_TARGET_DIR=build/rust cargo +1.100.1 t --all-targets --release"),
            "unsupported Cargo subcommand 't'",
            id="short-test-alias-refused",
        ),
        pytest.param(
            _argv("env CARGO_TARGET_DIR=build/rust cargo +1.100.1 b --release"),
            "unsupported Cargo subcommand 'b'",
            id="short-build-alias-refused",
        ),
        pytest.param(
            _argv("env CARGO_TARGET_DIR=build/rust cargo +1.100.1 run --release"),
            "unsupported Cargo subcommand 'run'",
            id="cargo-run-subcommand-refused",
        ),
        pytest.param(
            _argv("env CARGO_TARGET_DIR=build/rust cargo +1.100.1 bench --no-run"),
            "unsupported Cargo subcommand 'bench'",
            id="cargo-bench-subcommand-refused",
        ),
        pytest.param(
            _argv("env CARGO_TARGET_DIR=build/rust cargo +1.100.1 r --release"),
            "unsupported Cargo subcommand 'r'",
            id="short-run-alias-refused",
        ),
        pytest.param(
            _argv("env CARGO_TARGET_DIR=build/rust cargo +1.100.1 --locked t --release"),
            "unsupported Cargo options before subcommand",
            id="pre-subcommand-option-before-alias-refused",
        ),
        pytest.param(
            _argv("env CARGO_TARGET_DIR=build/rust cargo +1.100.1 test --target host-tuple"),
            "invalid Cargo --target value 'host-tuple'",
            id="host-tuple-target-alias-refused",
        ),
        pytest.param(
            _argv("env CARGO_TARGET_DIR=build/rust cargo +1.100.1 build --release"),
            "Cargo build command is not allowed in test gate",
            id="cargo-build-inside-test-gate-refused",
        ),
        pytest.param(
            _argv("env CARGO_TARGET_DIR=build/rust cargo +1.100.1"),
            "lacks a subcommand",
            id="cargo-missing-subcommand-refused",
        ),
    ],
)
def test_should_refuse_ambiguous_or_unsupported_cargo_syntax_when_rust_recipes_are_audited(
    bad_command: list[str],
    expected_fragment: str,
) -> None:
    # Given: a registered Cargo recipe using closed-syntax violations or ambiguous target overrides.
    components = [_component("rust_burn", tests=[bad_command])]
    # When: the isolation guard audits the registry.
    with pytest.raises(ValueError) as caught:
        validate_rust_release_test_isolation(components)
    # Then: the unsupported syntax or override is refused fail-closed.
    assert expected_fragment in str(caught.value)


@pytest.mark.parametrize(
    ("gate_name", "bad_command", "expected_fragment"),
    [
        pytest.param(
            "build",
            _cargo_test("build/rust-release-test"),
            "not allowed in build gate",
            id="cargo-test-inside-build-gate-refused",
        ),
        pytest.param(
            "lint",
            _argv("env CARGO_TARGET_DIR=build/rust cargo +1.100.1 run --release"),
            "unsupported Cargo subcommand 'run'",
            id="refused-subcommand-in-lint-gate",
        ),
    ],
)
def test_should_audit_non_test_gates_when_build_or_lint_contains_invalid_cargo(
    gate_name: str,
    bad_command: list[str],
    expected_fragment: str,
) -> None:
    # Given: a Cargo test command in a build gate or a refused subcommand in a lint gate.
    components = [{"component_id": "rust_burn", "gates": {gate_name: [bad_command]}}]
    # When: the isolation guard audits all declared gate lists.
    with pytest.raises(ValueError) as caught:
        validate_rust_release_test_isolation(components)
    # Then: the offending gate and reason are reported fail-closed.
    assert f"rust_burn.gates.{gate_name}[0]" in str(caught.value)
    assert expected_fragment in str(caught.value)


def test_should_pass_live_quality_registry_when_rust_release_tests_are_isolated() -> None:
    # Given: the live spec/quality-gates.json registry.
    root = Path(__file__).resolve().parents[4]
    document = json.loads((root / "spec/quality-gates.json").read_bytes())
    # When: the full-registry Rust release-test isolation guard validates every component.
    errors = rust_release_test_isolation_errors(document["components"])
    # Then: zero release-test collisions or closed-syntax violations remain.
    assert errors == []
    validate_rust_release_test_isolation(document["components"])


def _apply_rust_optimized_mutation(command: list[str], dir_index: int, mode: str) -> None:
    if mode == "folded-triple":
        command[dir_index] = "CARGO_TARGET_DIR=build/rust/x86_64-unknown-linux-gnu"
        target_index = command.index("--target")
        del command[target_index : target_index + 2]
        return
    command[dir_index] = "CARGO_TARGET_DIR=build/rust"
    if mode == "member-manifest":
        command[command.index("src/rust/Cargo.toml")] = "src/rust/optimized/Cargo.toml"
        pkg_index = command.index("-p")
        del command[pkg_index : pkg_index + 2]
    elif mode in {"alias-t", "run-subcommand", "build-in-test"}:
        replacement = {"alias-t": "t", "run-subcommand": "run", "build-in-test": "build"}[mode]
        command[command.index("test")] = replacement
    elif mode == "host-tuple":
        command[command.index("x86_64-unknown-linux-gnu")] = "host-tuple"


def _mutate_rust_optimized_release_test(
    document: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    mutated = copy.deepcopy(document)
    for component in mutated["components"]:
        if component["component_id"] == "rust_optimized":
            for command in component["gates"]["test"]:
                if "--release" in command and "CARGO_TARGET_DIR=build/rust-release-test" in command:
                    dir_index = command.index("CARGO_TARGET_DIR=build/rust-release-test")
                    _apply_rust_optimized_mutation(command, dir_index, mode)
                    return mutated
    raise AssertionError("rust_optimized isolated release test command not found")


@pytest.mark.parametrize(
    ("mode", "expected_pattern"),
    [
        pytest.param("direct", "collides with shipping", id="direct-shipping-target"),
        pytest.param("member-manifest", "collides with shipping", id="workspace-member-manifest"),
        pytest.param("folded-triple", "collides with shipping", id="triple-folded-into-target-dir"),
        pytest.param("alias-t", "unsupported Cargo subcommand 't'", id="cargo-test-alias"),
        pytest.param("run-subcommand", "unsupported Cargo subcommand 'run'", id="cargo-run"),
        pytest.param("build-in-test", "not allowed in test gate", id="cargo-build-in-test-gate"),
        pytest.param("host-tuple", "invalid Cargo --target value 'host-tuple'", id="host-tuple"),
    ],
)
def test_should_reject_colliding_release_test_when_build_and_quality_registries_load(
    tmp_path: Path,
    mode: str,
    expected_pattern: str,
) -> None:
    # Given: a temporary registry tree where rust_optimized release test violates isolation/syntax.
    root = Path(__file__).resolve().parents[4]
    document = json.loads((root / "spec/quality-gates.json").read_bytes())
    mutated = _mutate_rust_optimized_release_test(document, mode)
    spec_dir = tmp_path / "spec"
    spec_dir.mkdir()
    (spec_dir / "quality-gates.json").write_text(json.dumps(mutated), encoding="utf-8")
    (spec_dir / "engines.json").write_bytes((root / "spec/engines.json").read_bytes())
    # When: both Registry.load and require_registry_gate_declarations validate the registry.
    expected_config_error_exit_code = 2
    with pytest.raises(BuildError, match=expected_pattern) as build_error:
        Registry.load(tmp_path)
    with pytest.raises(ValueError, match=expected_pattern) as quality_error:
        require_registry_gate_declarations(mutated)
    # Then: both entry points fail closed with the offending Rust test command identified.
    assert build_error.value.code == expected_config_error_exit_code
    assert "rust_optimized.gates.test" in str(build_error.value)
    assert "rust_optimized.gates.test" in str(quality_error.value)
