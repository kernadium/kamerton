"""Pure auxiliary feature/object custody controls; no compiler or LLVM process is launched."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_build.adapters import rust_source_build
from kamerton_build.adapters.rust_source_build import CompilerBinding
from kamerton_quality.coverage_rust import coverage_rust_roots
from kamerton_quality.coverage_rust.coverage_rust_environment import reject_caller_overrides
from kamerton_quality.coverage_rust_build import auxiliary, outputs
from kamerton_smoke.source_inputs import SourceInputError

_ROOT = Path(__file__).resolve().parents[4]
_NATIVE_CRATE_COUNT = 18


def _declarations(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    layout = json.loads((_ROOT / "spec/rust-package-layout.json").read_bytes())
    decision = json.loads((_ROOT / "spec/decisions/COV-001.json").read_bytes())
    for relative in ("src/rust/wasm/Cargo.toml", "src/rust/wasm/Cargo.lock"):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((_ROOT / relative).read_bytes())
    _save(root, layout, decision)
    return layout, decision


def _save(root: Path, layout: dict[str, Any], decision: dict[str, Any]) -> None:
    (root / "spec/decisions").mkdir(parents=True, exist_ok=True)
    (root / "spec/rust-package-layout.json").write_text(json.dumps(layout))
    (root / "spec/decisions/COV-001.json").write_text(json.dumps(decision))


def test_should_declare_two_exclusive_native_features_when_recipes_are_read() -> None:
    # Given: the live package/layout and coverage declarations.
    # When: the controller reads its explicit auxiliary recipes.
    recipes = auxiliary.recipes(_ROOT)
    # Then: both features run real all-target tests, never a combined or default-only build.
    assert [row.feature for row in recipes] == ["educational", "optimized"]
    assert len(coverage_rust_roots.crate_names(_ROOT)) == _NATIVE_CRATE_COUNT
    for row in recipes:
        assert {"--all-targets", "--no-default-features", "--locked", "--offline"}.issubset(
            row.argv
        )
        assert row.argv[row.argv.index("--features") + 1] == row.feature
    assert "src/rust/wasm/src" in coverage_rust_roots.production_roots(_ROOT)
    assert {"src/rust/wasm/Cargo.toml", "src/rust/wasm/Cargo.lock"}.issubset(
        coverage_rust_roots.input_paths(_ROOT)
    )


def _change_recipe_declaration(
    fault: str, layout: dict[str, Any], decision: dict[str, Any]
) -> None:
    """Change the authentic declaration pair at exactly one boundary."""
    rows = decision["execution"]["rust_compiler_input_preparation"]["auxiliary_collections"]
    if fault == "missing-feature":
        rows.pop()
    elif fault == "combined-features":
        argv = rows[0]["argv"]
        argv[argv.index("--features") + 1] = "educational,optimized"
    elif fault == "substituted-command":
        rows[0]["argv"][2] = "check"
    else:
        layout["auxiliary_crates"][0]["owner"] = "engine:rust_optimized"


@pytest.mark.parametrize(
    "fault",
    ["missing-feature", "combined-features", "substituted-command", "layout"],
    ids=["missing-feature", "combined-features", "substituted-command", "layout"],
)
def test_should_refuse_auxiliary_recipe_when_a_required_identity_changes(
    tmp_path: Path, fault: str
) -> None:
    # Given: the authentic declaration pair, changed at exactly one boundary.
    layout, decision = _declarations(tmp_path)
    _change_recipe_declaration(fault, layout, decision)
    _save(tmp_path, layout, decision)
    # When: the controller reads its auxiliary recipes.
    # Then: an incomplete or changed build cannot quietly remove a source-body denominator.
    with pytest.raises((SourceInputError, ValueError)):
        auxiliary.recipes(tmp_path)


def _collection(root: Path, feature: str) -> auxiliary.AuxiliaryCollection:
    target = root / feature
    target.mkdir()
    path = target / "actual-test-object"
    path.write_bytes(b"current linked object fixture")
    path.chmod(0o755)
    return auxiliary.AuxiliaryCollection(
        recipe=auxiliary.AuxiliaryRecipe(feature, ()),
        target=target,
        environment={},
        compile_argv=(),
        binding=cast(CompilerBinding, None),
        objects=(path,),
        prepared={path: outputs.output_identity(path)},
        profile_files=frozenset(),
    )


def test_should_feed_each_object_once_to_one_llvm_export_when_collections_succeed(
    tmp_path: Path,
) -> None:
    # Given: separate successful feature objects sharing one controller/profile pool.
    collections = [_collection(tmp_path, name) for name in ("educational", "optimized")]
    # When: the controller generates its extra object operands, not another summary report.
    flag, response, identity = auxiliary.export_objects(tmp_path, tmp_path, collections)
    # Then: only -object operands exist, both features appear once, and the file is bound.
    assert flag == "@auxiliary-objects.rsp"
    assert response.read_text().splitlines() == [
        "-object",
        '"educational/actual-test-object"',
        "-object",
        '"optimized/actual-test-object"',
    ]
    assert outputs.output_identity(response) == identity
    with pytest.raises(ValueError, match="LLVM_COV_FLAGS"):
        reject_caller_overrides({"LLVM_COV_FLAGS": flag})


def _damage_collections(
    fault: str, collections: list[auxiliary.AuxiliaryCollection]
) -> list[auxiliary.AuxiliaryCollection]:
    """Damage the custody of the second feature's object in exactly one way."""
    changed = collections[1]
    if fault == "missing-feature":
        collections.pop()
    elif fault == "missing-object":
        collections[1] = replace(changed, objects=())
    elif fault == "substituted":
        changed.objects[0].write_bytes(b"substituted output")
    elif fault == "stale":
        changed.objects[0].unlink()
        changed.objects[0].write_bytes(b"current linked object fixture")
    elif fault == "alias":
        changed.objects[0].unlink()
        changed.objects[0].hardlink_to(collections[0].objects[0])
        collections = [
            replace(row, prepared={path: outputs.output_identity(path) for path in row.objects})
            for row in collections
        ]
    else:
        collections[1] = replace(
            changed, objects=collections[0].objects, prepared=collections[0].prepared
        )
    return collections


@pytest.mark.parametrize(
    "fault",
    ["missing-feature", "missing-object", "substituted", "stale", "duplicate", "alias"],
    ids=["missing-feature", "missing-object", "substituted", "stale", "duplicate", "alias"],
)
def test_should_refuse_export_when_auxiliary_object_custody_is_incomplete(
    tmp_path: Path, fault: str
) -> None:
    # Given: two feature objects whose exact current identities were captured, then damaged.
    collections = _damage_collections(
        fault, [_collection(tmp_path, name) for name in ("educational", "optimized")]
    )
    # When: the controller generates the export operands.
    # Then: missing features, stale or substituted objects and repeats cannot authorize export.
    with pytest.raises(SourceInputError):
        auxiliary.export_objects(tmp_path, tmp_path, collections)


@pytest.mark.parametrize(
    "missing",
    ["library-test", "binary-test", "host-binary"],
    ids=["library-test", "binary-test", "host-binary"],
)
def test_should_refuse_object_graph_when_real_export_or_executable_tests_are_absent(
    tmp_path: Path, missing: str
) -> None:
    # Given: compiler messages naming actual current linked files, with one required unit absent.
    messages = []
    for label, kinds, test in (
        ("library-test", ["cdylib", "rlib"], True),
        ("binary-test", ["bin"], True),
        ("host-binary", ["bin"], False),
    ):
        if label == missing:
            continue
        path = tmp_path / label
        path.write_bytes(b"linked fixture")
        path.chmod(0o755)
        messages.append(
            {
                "reason": "compiler-artifact",
                "package_id": "wasm",
                "profile": {"test": test},
                "target": {"kind": kinds},
                "executable": str(path),
                "filenames": [str(path)],
            }
        )
    # When: the object paths are collected from those messages.
    # Then: a zero-test compile cannot be presented as real export or executable coverage.
    with pytest.raises(SourceInputError, match="tests"):
        auxiliary.object_paths(tmp_path, "wasm", messages)


def _mock_wasm_artifacts(target: Path) -> list[dict[str, Any]]:
    deps = target / "debug/deps"
    deps.mkdir(parents=True, exist_ok=True)
    messages: list[dict[str, Any]] = []
    for label, target_name, kinds, is_test in (
        ("lib-test", "kamerton-wasm", ["cdylib", "rlib"], True),
        ("bin-test", "kamerton-memory", ["bin"], True),
        ("host-bin", "kamerton-memory", ["bin"], False),
    ):
        executable = deps / label
        if not executable.exists():
            executable.write_bytes(b"linked fixture")
            executable.chmod(0o755)
            (deps / f"{label}.d").write_text(f"{executable}: src/rust/wasm/src/lib.rs\n")
        messages.append(
            {
                "reason": "compiler-artifact",
                "package_id": "wasm-pkg",
                "fresh": True,
                "profile": {"test": is_test},
                "target": {"name": target_name, "kind": kinds},
                "executable": str(executable),
                "filenames": [str(executable)],
            }
        )
    messages.append({"reason": "build-finished", "success": True})
    return messages


def _mock_wasm_metadata(root: Path, target: Path) -> bytes:
    return json.dumps(
        {
            "workspace_members": ["wasm-pkg"],
            "workspace_root": str(root / "src/rust/wasm"),
            "target_directory": str(target),
            "packages": [
                {
                    "id": "wasm-pkg",
                    "name": "kamerton-wasm",
                    "manifest_path": str(root / "src/rust/wasm/Cargo.toml"),
                    "targets": [{"name": "kamerton_wasm"}, {"name": "kamerton-memory"}],
                }
            ],
        }
    ).encode()


def test_should_scope_standalone_crate_names_and_remap_flags_when_auxiliary_prepares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a workspace instrumentation environment with all workspace crate names and remap.
    _declarations(tmp_path)
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    embedded = tmp_path / "embedded.rs"
    embedded.write_text("pub const BOUND: u8 = 1;\n")
    workspace_flags = "\x1f".join(
        (
            "-C",
            "instrument-coverage",
            "-Z",
            "coverage-options=branch",
            "--cfg=coverage",
            "--cfg=coverage_nightly",
            "--remap-path-prefix",
            f"{tmp_path}/src/rust/=",
        )
    )
    instrumented = {
        auxiliary._CRATE_NAMES: "kamerton_contracts,kamerton_educational",
        auxiliary._WRAPPER_RUSTFLAGS: workspace_flags,
        "KAMERTON_SOURCE_COMMIT": "a" * 40,
        auxiliary._PHASE: "verified-builder",
    }
    recipe = auxiliary.recipes(tmp_path)[0]
    seen_envs: dict[str, Mapping[str, str]] = {}

    def capture(command: Sequence[str], environment: Mapping[str, str], name: str) -> bytes:
        del command
        seen_envs[name] = dict(environment)
        target = Path(environment["CARGO_TARGET_DIR"])
        if name.endswith("metadata.json"):
            return _mock_wasm_metadata(tmp_path, target)
        if name.endswith(".jsonl"):
            return (
                "\n".join(json.dumps(row) for row in _mock_wasm_artifacts(target)) + "\n"
            ).encode()
        return b""

    binding = cast(CompilerBinding, type("_Binding", (), {"embedded": embedded})())
    monkeypatch.setattr(rust_source_build, "bind_discovered_inputs", lambda *_args: binding)
    monkeypatch.setattr(rust_source_build, "verify_final_inputs", lambda *_args: None)
    # When: auxiliary.prepare configures standalone compilation and test execution.
    collection = auxiliary.prepare(tmp_path, attempt, recipe, instrumented, capture)
    # Then: standalone instrumentation names only kamerton-wasm targets and remaps wasm cwd cleanly.
    compile_env = seen_envs["wasm-educational-compile.jsonl"]
    assert compile_env[auxiliary._CRATE_NAMES] == (
        "kamerton_wasm,kamerton_wasm_tests,kamerton_memory"
    )
    assert "kamerton_contracts" not in compile_env[auxiliary._CRATE_NAMES]
    flags = compile_env[auxiliary._WRAPPER_RUSTFLAGS].split("\x1f")
    assert flags[-10:] == [
        "--remap-path-prefix",
        f"{tmp_path}/src/rust/wasm=",
        "--remap-path-prefix",
        f"{tmp_path}/src/rust/wasm/src=wasm/src",
        "--remap-path-prefix",
        f"{tmp_path}/src/rust/wasm/tests=wasm/tests",
        "--remap-path-prefix",
        "src/=wasm/src/",
        "--remap-path-prefix",
        "tests/=wasm/tests/",
    ]
    assert collection.environment[auxiliary._CRATE_NAMES] == compile_env[auxiliary._CRATE_NAMES]
    with pytest.raises(SourceInputError, match="remap flags differ"):
        auxiliary._standalone_rustflags(tmp_path, "-C\x1finstrument-coverage")
