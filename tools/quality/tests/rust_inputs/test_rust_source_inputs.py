"""New bounded Cargo closure controls; no engine, numerical suite or GPU is run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.route_outputs import require_current_build
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_build.adapters.rust_source_inputs import (
    artifact_dep_info,
    cargo_messages,
    compiler_input_paths,
    compiler_read_paths,
    dep_info_paths,
)
from kamerton_build.adapters.rust_source_recipes import metadata_command, metadata_manifest
from kamerton_quality.coverage_rust.coverage_rust_environment import (
    RustSemanticOverrideError,
    reject_caller_overrides,
)
from kamerton_smoke.source_inputs import SourceInputError, verified_input_tree

from tools.quality.tests.rust_inputs.rust_source_inputs_test_support import (
    _bound_build,
    _bound_test_fixture,
    _fixture,
    _run,
)


@pytest.mark.rust_toolchain
def test_should_match_real_check_build_sources_when_scripts_and_proc_macros_are_consumed(
    tmp_path: Path,
) -> None:
    # Given: a tiny tracked workspace with a real proc macro, build script and declared asset.
    cargo = _fixture(tmp_path)
    common = [
        "--manifest-path",
        "src/rust/Cargo.toml",
        "--locked",
        "--offline",
        "--release",
        "--target-dir",
        "build/control",
        "--message-format=json",
    ]
    metadata = json.loads(
        _run(
            tmp_path,
            [
                *cargo,
                "metadata",
                "--format-version=1",
                "--manifest-path",
                "src/rust/Cargo.toml",
                "--locked",
                "--offline",
            ],
        )
    )
    metadata["target_directory"] = str(tmp_path / "build/control")
    # When: the same configured release package is checked, then ordinarily compiled once.
    checked = cargo_messages(_run(tmp_path, [*cargo, "check", *common]))
    expected = compiler_input_paths(tmp_path, metadata, checked)
    native = compiler_read_paths(tmp_path, metadata, checked)
    before = verified_input_tree(tmp_path, expected)
    built = cargo_messages(_run(tmp_path, [*cargo, "build", *common]))
    # Then: own compiler inputs match; script/proc-macro originals and metadata stay traceable.
    final_native = set(compiler_read_paths(tmp_path, metadata, built))
    assert set(native).issubset(final_native)
    assert final_native.issubset(expected)
    assert compiler_input_paths(tmp_path, metadata, built) == expected
    assert "src/rust/macros/src/lib.rs" in native
    assert "src/rust/build.rs" in native
    assert "src/rust/assets/program.txt" in expected
    assert "src/rust/Cargo.lock" in expected
    assert "spec/decisions/COV-001.json" not in expected
    assert verified_input_tree(tmp_path, expected).tree == before.tree
    (tmp_path / "src/rust/assets/program.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(SourceInputError, match="differs from its exact commit"):
        verified_input_tree(tmp_path, expected)


@pytest.mark.parametrize(
    ("artifact_name", "dependency_name"),
    [
        ("libcurrent.a", "libcurrent.d"),
        ("deps/libcurrent-123.a", "deps/current-123.d"),
        ("current.wasm", "current.d"),
    ],
    ids=["canonical-staticlib", "compiler-staticlib", "wasm-binary"],
)
def test_should_follow_exact_depinfo_when_current_linked_output_is_declared(
    tmp_path: Path, artifact_name: str, dependency_name: str
) -> None:
    # Given: Cargo's canonical or hashed static library or Wasm binary and exact dep-info.
    artifact = tmp_path / artifact_name
    directory = artifact.parent
    directory.mkdir(exist_ok=True)
    artifact.write_bytes(b"current archive")
    dependency = tmp_path / dependency_name
    dependency.write_text("archive: source.rs\n", encoding="utf-8")
    kind = "staticlib" if artifact.suffix == ".a" else "bin"
    row = {"filenames": [str(artifact)], "target": {"kind": [kind]}}
    # When: the exact artifact selects its compiler-emitted dependency file.
    # Then: neither an appended-suffix guess nor a neighboring artifact is used.
    assert artifact_dep_info(row) == (dependency,)
    dependency.unlink()
    (directory / "unrelated.d").write_text("old: old.rs\n", encoding="utf-8")
    with pytest.raises(SourceInputError, match="no exact compiler dep-info"):
        artifact_dep_info(row)
    dependency.symlink_to(directory / "unrelated.d")
    with pytest.raises(SourceInputError, match="no exact compiler dep-info"):
        artifact_dep_info(row)


def test_should_refuse_absent_depinfo_when_current_artifact_is_declared(tmp_path: Path) -> None:
    # Given: a current artifact record with no compiler-emitted dependency file.
    row = {"filenames": [str(tmp_path / "libmissing-123.rmeta")], "target": {"kind": ["lib"]}}
    # When: input discovery follows that artifact, rather than any older neighboring file.
    # Then: missing dep-info cannot become a broad source-folder guess.
    with pytest.raises(SourceInputError, match="no exact compiler dep-info"):
        artifact_dep_info(row)


@pytest.fixture
def native_binary_outputs(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, object]]:
    artifact = tmp_path / "current"
    artifact.write_bytes(b"current executable")
    alias = tmp_path / "deps/current-123"
    alias.parent.mkdir()
    alias.hardlink_to(artifact)
    dependency = alias.with_name(alias.name + ".d")
    dependency.write_text("current: source.rs\n", encoding="utf-8")
    row: dict[str, object] = {
        "filenames": [str(artifact)],
        "target": {"kind": ["bin"], "name": "current"},
    }
    return artifact, alias, dependency, row


@pytest.mark.parametrize("canonical_present", [False, True], ids=["absent", "stale-present"])
def test_should_follow_samefile_depinfo_when_canonical_native_depinfo_is_absent_or_stale(
    native_binary_outputs: tuple[Path, Path, Path, dict[str, object]], canonical_present: bool
) -> None:
    # Given: the current exact linked compiler output, with an absent or stale canonical .d.
    artifact, _, dependency, row = native_binary_outputs
    if canonical_present:
        artifact.with_name(artifact.name + ".d").write_text("old: deleted.rs\n", encoding="utf-8")
    # When: input discovery associates dep-info with the actual Cargo binary.
    # Then: the exact hardlinked compiler output wins, never a historical canonical path.
    assert artifact_dep_info(row) == (dependency,)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("unlinked", "unique exact linked"),
        ("ambiguous", "unique exact linked"),
        ("symlinked-alias", "unique exact linked"),
        ("symlinked-output", "regular unsymlinked"),
    ],
    ids=["same-bytes-not-hardlinked", "two-hardlinks", "symlink-alias", "symlink-output"],
)
def test_should_refuse_nonexact_native_output_even_when_canonical_depinfo_exists(
    native_binary_outputs: tuple[Path, Path, Path, dict[str, object]], fault: str, reason: str
) -> None:
    # Given: misleading canonical dep-info and no unique regular samefile compiler association.
    artifact, alias, _, row = native_binary_outputs
    artifact.with_name(artifact.name + ".d").write_text("old: deleted.rs\n", encoding="utf-8")
    if fault == "ambiguous":
        alias.with_name("current-456").hardlink_to(artifact)
    elif fault == "symlinked-output":
        artifact.unlink()
        artifact.symlink_to(alias)
    else:
        alias.unlink()
        if fault == "unlinked":
            alias.write_bytes(artifact.read_bytes())
        else:
            alias.symlink_to(artifact)
    # When: input discovery resolves the declared native output's compiler association.
    # Then: nonexact or substituted outputs refuse instead of accepting canonical decoy dep-info.
    with pytest.raises(SourceInputError, match=reason):
        artifact_dep_info(row)


@pytest.mark.parametrize("symlinked", [False, True], ids=["missing", "symlinked"])
def test_should_refuse_missing_or_symlinked_exact_depinfo_when_canonical_decoy_exists(
    native_binary_outputs: tuple[Path, Path, Path, dict[str, object]], symlinked: bool
) -> None:
    # Given: one exact binary hardlink but invalid dep-info, alongside a canonical decoy.
    artifact, _, dependency, row = native_binary_outputs
    canonical = artifact.with_name(artifact.name + ".d")
    canonical.write_text("old: deleted.rs\n", encoding="utf-8")
    dependency.unlink()
    if symlinked:
        dependency.symlink_to(canonical)
    # When: input discovery follows the exact hardlinked compiler output.
    # Then: its invalid dep-info refuses without accepting the canonical decoy.
    with pytest.raises(SourceInputError, match="no exact compiler dep-info"):
        artifact_dep_info(row)


def test_should_preserve_build_selection_when_metadata_query_is_derived() -> None:
    # Given: the registered Cargo-shaped target, features and exact offline controls.
    command = [
        "env",
        "RUSTFLAGS=-Dwarnings",
        "cargo",
        "+1.98.1",
        "build",
        "-p",
        "engine",
        "--release",
        "--target",
        "target",
        "--locked",
        "--offline",
        "--no-default-features",
        "--features",
        "cpu,fusion",
    ]
    # When: only the metadata action, which does not have a profile option, is derived.
    actual = metadata_command(command, "src/rust/engine/Cargo.toml")
    # Then: platform, feature selection, toolchain and existing compiler flags survive unchanged.
    assert actual == [
        "env",
        "RUSTFLAGS=-Dwarnings",
        "cargo",
        "+1.98.1",
        "metadata",
        "--manifest-path",
        "src/rust/engine/Cargo.toml",
        "--format-version",
        "1",
        "--locked",
        "--offline",
        "--filter-platform",
        "target",
        "--no-default-features",
        "--features",
        "cpu,fusion",
    ]


@pytest.mark.rust_toolchain
def test_should_bind_actual_test_binary_and_invalidate_stale_source_when_direct_cargo_resumes(
    tmp_path: Path,
) -> None:
    # Given: a real tiny all-target test build, using the actual production invalidation helper.
    cargo = _bound_test_fixture(tmp_path)
    # When: the existing adapter checks, compiles and tests the intended Cargo binary.
    assert _bound_build(tmp_path, gate="test", test_filter="verifies_compiled_source") == 0
    reports = list((tmp_path / "build/rust-source/rust_educational").glob("*/source-binding.json"))
    # Then: source is actual verified Git data, and later unverified rebuilds cannot retain it.
    assert len(reports) == 1
    source = json.loads(reports[0].read_bytes())
    assert source["source_tree"] == verified_input_tree(tmp_path, source["source_input_paths"]).tree
    assert source["source_commit"] is None
    assert "src/rust/tests/producer.rs" in source["source_input_paths"]
    assert "src/rust/assets/program.txt" in source["source_input_paths"]
    asset = tmp_path / "src/rust/assets/program.txt"
    original_asset = asset.read_bytes()
    asset.write_bytes(b"uncommitted producing input")
    with pytest.raises(SourceInputError, match="differs from its exact commit"):
        verified_input_tree(tmp_path, source["source_input_paths"])
    asset.write_bytes(original_asset)
    untracked = tmp_path / "src/rust/assets/untracked.txt"
    untracked.write_bytes(b"prospective consumed source")
    with pytest.raises(SourceInputError, match="untracked, ignored or unsupported"):
        verified_input_tree(
            tmp_path,
            sorted([*source["source_input_paths"], untracked.relative_to(tmp_path).as_posix()]),
        )
    untracked.unlink()
    _run(
        tmp_path,
        [
            *cargo,
            "build",
            "--manifest-path",
            "src/rust/Cargo.toml",
            "--locked",
            "--offline",
            "--target",
            "x86_64-unknown-linux-gnu",
            "--target-dir",
            "build/control",
        ],
    )
    output = _run(
        tmp_path, [str(tmp_path / "build/control/x86_64-unknown-linux-gnu/debug/closure-control")]
    )
    assert output.strip() == b"null"


def test_should_refuse_private_phase_when_a_caller_claims_verified_builder() -> None:
    # Given: the private invalidation marker, not an authenticated source projection.
    environment = {"KAMERTON_RUST_SOURCE_PHASE": "verified-builder"}
    # When: an ordinary caller tries to select the private phase.
    # Then: the existing caller override guard refuses that specific variable.
    with pytest.raises(RustSemanticOverrideError, match="KAMERTON_RUST_SOURCE_PHASE"):
        reject_caller_overrides(environment)


@pytest.mark.parametrize(
    "text",
    ["unframed", "output: $unresolved", "output: "],
    ids=["missing-colon", "make-variable", "empty-input"],
)
def test_should_refuse_unsupported_make_forms_when_depinfo_is_read(
    tmp_path: Path,
    text: str,
) -> None:
    # Given: no supported compiler input list, rather than an arbitrary guessed file set.
    path = tmp_path / "current.d"
    path.write_text(text, encoding="utf-8")
    # When: the current exact dependency file is decoded.
    # Then: unsupported syntax refuses explicitly.
    with pytest.raises(SourceInputError, match="dep-info"):
        dep_info_paths(path, tmp_path)


def test_should_select_workspace_manifest_when_features_are_package_qualified() -> None:
    # Given: a consolidated multi-package recipe using package-qualified features and a plain one.
    qualified = [
        "env",
        "CARGO_TARGET_DIR=build/rust",
        "cargo",
        "+1.100.1",
        "build",
        "--manifest-path",
        "src/rust/Cargo.toml",
        "-p",
        "kamerton-burn",
        "-p",
        "kamerton-cubecl",
        "--no-default-features",
        "--features",
        "kamerton-burn/cpu,kamerton-burn/fusion,kamerton-burn/rocm,kamerton-cubecl/hip",
        "--target",
        "x86_64-unknown-linux-gnu",
    ]
    plain = [
        "cargo",
        "+1.100.1",
        "build",
        "--manifest-path",
        "src/rust/Cargo.toml",
        "-p",
        "kamerton-burn",
        "--features",
        "cpu,fusion",
        "--target",
        "x86_64-unknown-linux-gnu",
    ]
    # When: metadata manifest selection runs for each command shape.
    # Then: package-qualified features resolve from the workspace manifest; plain keeps the crate.
    assert metadata_manifest(qualified, "src/rust/burn/Cargo.toml") == "src/rust/Cargo.toml"
    assert metadata_manifest(plain, "src/rust/burn/Cargo.toml") == "src/rust/burn/Cargo.toml"


@pytest.mark.rust_toolchain
def test_should_preserve_shipping_binary_and_refuse_stale_when_release_tests_are_isolated(
    tmp_path: Path,
) -> None:
    # Given: a tracked Cargo fixture with isolated shipping release build and release test dirs.
    cargo = _bound_test_fixture(tmp_path)
    build_cmd = [
        *cargo,
        "build",
        "--manifest-path",
        "src/rust/Cargo.toml",
        "--locked",
        "--offline",
        "--target",
        "x86_64-unknown-linux-gnu",
        "--target-dir",
        "build/control",
        "--release",
    ]
    test_cmd = [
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
        "build/control-release-test",
        "--release",
    ]
    registry_path = tmp_path / "spec/quality-gates.json"
    registry = json.loads(registry_path.read_bytes())
    registry["components"][0]["gates"]["build"] = [build_cmd]
    registry["components"][0]["gates"]["test"] = [test_cmd]
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    layout_path = tmp_path / "spec/rust-package-layout.json"
    layout = json.loads(layout_path.read_bytes())
    layout["configured_inputs"] = {"rust_educational": [{"argv": build_cmd}]}
    layout_path.write_text(json.dumps(layout), encoding="utf-8")
    _run(tmp_path, ["git", "add", "spec/quality-gates.json", "spec/rust-package-layout.json"])
    _run(
        tmp_path,
        [
            "git",
            "-c",
            "user.name=control",
            "-c",
            "user.email=control@example.invalid",
            "commit",
            "-qm",
            "isolated release build and test recipes",
        ],
    )
    # When: the shipping release build runs, followed by the isolated release test suite.
    assert _bound_build(tmp_path, gate="build") == 0
    receipt = json.loads(
        (tmp_path / "build/rust-source/rust_educational/build-0-compiler-inputs.json").read_bytes()
    )
    shipping_rel = "build/control/x86_64-unknown-linux-gnu/release/closure-control"
    shipping_binary = tmp_path / shipping_rel
    before_bytes = shipping_binary.read_bytes()
    assert _bound_build(tmp_path, gate="test", test_filter="verifies_compiled_source") == 0
    # Then: shipping binary bytes stay untouched and pass require_current_build; stale builds fail.
    assert shipping_binary.read_bytes() == before_bytes
    outputs: list[JsonObject] = [{"path": shipping_rel}]
    require_current_build(tmp_path, "rust_educational", str(receipt["source_tree"]), outputs)
    stale_tree = "0" * len(str(receipt["source_tree"]))
    if stale_tree == str(receipt["source_tree"]):
        stale_tree = "1" * len(str(receipt["source_tree"]))
    with pytest.raises(BenchmarkError, match="was built from another source tree") as caught:
        require_current_build(tmp_path, "rust_educational", stale_tree, outputs)
    assert caught.value.code == "BENCH_ENGINE_BUILD"
