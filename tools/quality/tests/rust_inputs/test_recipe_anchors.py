"""Registered Cargo metadata anchors source discovery without a manual compiler read vector."""

import json
from pathlib import Path

import pytest
from kamerton_build.adapters import rust_source_inputs as inputs
from kamerton_build.adapters import rust_source_recipes
from kamerton_quality.registry_values import require_literal_argv
from kamerton_smoke.source_inputs import SourceInputError

from tools.quality.tests.rust_inputs.rust_source_inputs_test_support import (
    _declare_bound_test_recipe,
)

_ROOT = Path(__file__).resolve().parents[4]
_REGISTRY = "spec/quality-gates.json"
_LAYOUT = "spec/rust-package-layout.json"


def _source(root: Path) -> list[str]:
    (root / "spec/assets").mkdir(parents=True)
    manifest = root / "src/rust/Cargo.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('[package]\nname="closure-control"\nversion="0.0.0"\n')
    _declare_bound_test_recipe(root, _ROOT, ["cargo", "+1.98.1"])
    command = json.loads((root / _REGISTRY).read_bytes())["components"][0]["gates"]["test"][0]
    return list(require_literal_argv(command, "fixture test command"))


def test_should_anchor_only_actual_recipe_metadata_when_test_inputs_are_not_yet_discovered(
    tmp_path: Path,
) -> None:
    # Given: source-owned Cargo argv and version projection, with no manual paths declaration.
    command = _source(tmp_path)
    # When: the ordinary adapter resolves its producing-commit anchor before compiler discovery.
    recipe = rust_source_recipes.load_recipe(tmp_path, "rust_educational", "test", 0)
    # Then: the final compiler closure is not guessed from a persisted input vector.
    assert recipe.command == command
    assert "paths" not in recipe.declaration
    assert recipe.anchor == tuple(
        sorted({_REGISTRY, _LAYOUT, "spec/assets/consumed-versions.json", "src/rust/Cargo.toml"})
    )


@pytest.mark.parametrize("crossed", (False, True), ids=("registered-argv", "crossed-argv"))
def test_should_preserve_configured_argv_equality_when_build_recipe_inputs_are_discovered(
    tmp_path: Path, crossed: bool
) -> None:
    # Given: a source-owned build command and a configured argv with one possible mismatch.
    command = _source(tmp_path)
    command[command.index("test")] = "build"
    registry = json.loads((tmp_path / _REGISTRY).read_bytes())
    registry["components"][0]["gates"]["build"] = [command]
    (tmp_path / _REGISTRY).write_text(json.dumps(registry))
    layout = json.loads((tmp_path / _LAYOUT).read_bytes())
    configured = [*command, "-p", "foreign"] if crossed else command
    layout["configured_inputs"] = {"rust_educational": [{"argv": configured}]}
    (tmp_path / _LAYOUT).write_text(json.dumps(layout))
    # When: the existing configured/native command boundary resolves the actual recipe.
    # Then: removing a manual file vector never permits an unrelated configured command.
    if crossed:
        with pytest.raises(SourceInputError, match="differs from registered argv"):
            rust_source_recipes.load_recipe(tmp_path, "rust_educational", "build", 0)
    else:
        recipe = rust_source_recipes.load_recipe(tmp_path, "rust_educational", "build", 0)
        assert recipe.command == command
        assert "paths" not in recipe.declaration


def test_should_bind_coverage_recipe_when_configuration_is_actually_consumed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: real configuration files and an empty compiler stream; only Git discovery is isolated.
    paths = [
        "src/rust/Cargo.toml",
        "spec/quality-gates.json",
        "spec/engines.json",
        _LAYOUT,
        "spec/assets/consumed-versions.json",
        "spec/decisions/COV-001.json",
    ]
    for path in paths:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}")
    output = tmp_path / "build/target"
    output.mkdir(parents=True)
    metadata = {
        "workspace_root": str(tmp_path / "src/rust"),
        "target_directory": str(output),
        "packages": [],
    }
    monkeypatch.setattr(inputs, "tracked_input_paths", lambda _root: tuple(paths))
    # When: coverage supplies its actually interpreted recipe through the shared discovery packet.
    ordinary = inputs.compiler_input_paths(tmp_path, metadata, [])
    coverage = inputs.compiler_input_paths(tmp_path, metadata, [], configuration_paths=(paths[-1],))
    # Then: its COV bytes join the exact consumed tree, without claiming them for ordinary builds.
    assert paths[-1] not in ordinary and set(coverage) == {*ordinary, paths[-1]}
    evidence = inputs.compiler_input_evidence(
        tmp_path, metadata, [], configuration_paths=(paths[-1],)
    )
    assert paths[-1] in evidence["build_inputs"]
    with pytest.raises(SourceInputError, match="not tracked"):
        inputs.compiler_input_paths(
            tmp_path, metadata, [], configuration_paths=("spec/missing.json",)
        )
