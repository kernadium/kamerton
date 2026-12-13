"""Unlisted candidate and rule-only controls for source admission, never numerical evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_object
from kamerton_benchmark.runtime import source_binding
from kamerton_quality.development import development_selection as selection
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets
from kamerton_smoke.source_inputs import (
    SourceInputError,
    untracked_input_candidates,
    verified_input_tree,
)

from sources.test_benchmark_consumed_source import _ENGINE, _LAYOUT, declared_repository
from sources.test_source_input_tree import _git, source_repository

__all__ = ["declared_repository", "source_repository"]


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param("untracked", id="untracked-new-source"),
        pytest.param("ignored", id="ignored-new-source"),
    ],
)
def test_should_refuse_unlisted_candidate_when_the_existing_owner_map_finds_new_input(
    declared_repository: Path,
    kind: str,
) -> None:
    # Given: a reviewed exact declaration that predates a new potential family input.
    root = declared_repository
    path = "src/julia/Kamerton/unlisted.jl"
    (root / path).write_text("new potential build input\n")
    if kind == "ignored":
        with (root / ".git/info/exclude").open("a") as stream:
            stream.write(path + "\n")
        assert not _git(root, "status", "--porcelain", "--", path)
    # When: capture uses the same conservative candidate ownership as ordinary selection.
    with pytest.raises(BenchmarkError) as caught:
        source_binding.capture_source_binding(root, _ENGINE)
    # Then: omitted untracked/ignored input is refused, not silently omitted from the tree.
    assert caught.value.code == "BENCH_ENGINE_SOURCE"
    assert "candidate input" in str(caught.value.__cause__)


def test_should_preserve_exact_tree_when_only_declared_generated_outputs_are_added(
    declared_repository: Path,
) -> None:
    # Given: source whose actual consumed closure is fully committed.
    root = declared_repository
    before = source_binding.capture_source_binding(root, _ENGINE)
    (root / "build").mkdir(exist_ok=True)
    # When: an existing excluded generated-output root receives a new output.
    (root / "build/result.bin").write_bytes(b"generated output, not a build input")
    after = source_binding.capture_source_binding(root, _ENGINE)
    # Then: source identity stays exact without ignoring arbitrary new source or fixture suffixes.
    assert after == before


@pytest.mark.parametrize(
    "path",
    (
        ".mypy_cache/3.14/cache.0.db",
        ".ruff_cache/0.16.2/cache-entry",
        "canonical-reference/.ruff_cache/0.16.2/cache-entry",
        "src/python/jax/.ruff_cache/0.16.2/cache-entry",
        ".venv",
    ),
    ids=["mypy-cache", "ruff-cache", "nested-ruff-cache", "engine-ruff-cache", "venv"],
)
def test_should_preserve_source_when_known_tool_caches_and_environment_locator_exist(
    declared_repository: Path, path: str
) -> None:
    # Given: an authenticated tree, plus the exact generated output seen in a normal checkout.
    root = declared_repository
    before = source_binding.capture_source_binding(root, _ENGINE)
    output = root / path
    output.parent.mkdir(parents=True, exist_ok=True)
    if path == ".venv":
        environment = root / "build/environment"
        environment.mkdir(parents=True)
        output.symlink_to(environment, target_is_directory=True)
    else:
        output.write_bytes(b"generated tool cache")
    # When: real Git enumeration omits only the existing named generated-output responsibilities.
    assert path not in untracked_input_candidates(root)
    after = source_binding.capture_source_binding(root, _ENGINE)
    # Then: output leaves source unchanged, but declaring it as an input still authenticates it.
    assert after == before
    with pytest.raises(SourceInputError):
        verified_input_tree(root, (path,))


@pytest.mark.parametrize(
    "path",
    (
        "canonical-reference/Unlisted.cs",
        "src/julia/Kamerton/unlisted.jl",
        "unknown-root.dat",
        ".ruff_cache_source/program.py",
    ),
    ids=["unlisted-csharp", "unlisted-julia", "unknown-root", "cache-lookalike"],
)
def test_should_refuse_ignored_source_and_unknown_inputs_when_generated_cache_exclusions_apply(
    declared_repository: Path, path: str
) -> None:
    # Given: new source or an unknown input, hidden from ordinary status by a caller's ignore rule.
    root = declared_repository
    source = root / path
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("potential build input\n")
    with (root / ".git/info/exclude").open("a") as stream:
        stream.write(path + "\n")
    assert not _git(root, "status", "--porcelain", "--", path)
    # When: the real candidate scan and unchanged conservative owner map inspect this checkout.
    assert path in untracked_input_candidates(root)
    with pytest.raises(BenchmarkError) as caught:
        source_binding.capture_source_binding(root, _ENGINE)
    # Then: cache exclusions do not authorize ignoring actual source, unknown roots or lookalikes.
    assert caught.value.code == "BENCH_ENGINE_SOURCE"
    assert "candidate input" in str(caught.value.__cause__)


def test_should_keep_engine_pass_when_only_a_known_rule_input_changes(
    declared_repository: Path,
) -> None:
    # Given: a rule file judged by tooling but not consumed by the fixture program.
    root = declared_repository
    rule = root / "spec/decisions/COV-001.json"
    rule.parent.mkdir()
    rule.write_text('{"fixture_rule":1}')
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture judgment rule")
    baseline = _git(root, "rev-parse", "HEAD")
    before = source_binding.capture_source_binding(root, _ENGINE)
    components = tuple(
        QualityComponent(
            row.component_id,
            "interpreted",
            row.path,
            {},
            SourceBudgets(450, 80, 300, 10),
        )
        for row in source_binding.source_components(root)
    )
    identity = selection.RuntimeIdentity(
        "sha256:" + "1" * 64, {"python": "fixture"}, "kernel", "driver"
    )
    # When: the rule alone changes under unchanged observed-context fixtures.
    rule.write_text('{"fixture_rule":2}')
    after = source_binding.capture_source_binding(root, _ENGINE)
    selected = selection.select_components(
        root,
        components,
        dict.fromkeys((row.component_id for row in components), baseline),
        (identity, identity),
    )
    # Then: identity stays unchanged and only the real rule checker reruns.
    assert after == before
    assert selected.run == frozenset({"quality_tools"})
    assert selected.kept[_ENGINE] == baseline


def test_should_allow_empty_category_when_source_declares_no_consumed_version_in_it(
    declared_repository: Path,
) -> None:
    # Given: explicit source-owned absence, not a fabricated unused spec/protocol version.
    root = declared_repository
    layout: JsonObject = json.loads((root / _LAYOUT).read_text())
    declaration = require_object(
        require_object(layout["consumed_inputs"], "declarations")[_ENGINE],
        "declaration",
    )
    keys = require_object(declaration["version_keys"], "consumer version keys")
    keys["spec_versions"] = []
    keys["protocol_versions"] = []
    (root / _LAYOUT).write_text(json.dumps(layout))
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture consumes only a file-format version")
    # When: source capture and result checking enforce exactly the consumed version set.
    binding = source_binding.capture_source_binding(root, _ENGINE)
    source_binding.verify_source_binding(root, root, _ENGINE, binding)
    # Then: unused categories remain empty while the real consumed format stays enforced.
    assert binding["spec_versions"] == {}
    assert binding["protocol_versions"] == {}
    assert binding["file_format_versions"]
