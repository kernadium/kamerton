"""Docs site component split: docs-only changes select docs checks with zero GPU work."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from kamerton_benchmark.runtime import source_binding
from kamerton_build import changed_components, generate
from kamerton_build.registry import Registry
from kamerton_quality import gate_registry, resource_classification
from kamerton_quality.architecture_edges import architecture_edges
from kamerton_quality.dependencies import dependency_inventory
from kamerton_quality.development import development_selection as selection
from kamerton_quality.development.development_runtime import RuntimeIdentity
from kamerton_quality.language_verification import (
    judgment,
    model,
    quick_checks,
    refactoring,
)
from kamerton_smoke.input_ownership import DOCS_SITE_SUBTREES, input_consumers

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_ROOT = Path(__file__).resolve().parents[4]
_BASELINE = "a" * 40
_RUNTIME = RuntimeIdentity(
    "sha256:" + "1" * 64,
    {"python": "observed-3.14"},
    "observed-host-kernel",
    "observed-amdgpu-driver",
)


def _git(root: Path, *arguments: str) -> None:
    subprocess.run(
        [
            str(fixture_executable("git")),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-C",
            str(root),
            *arguments,
        ],
        check=True,
        capture_output=True,
    )


def _git_changes(
    monkeypatch: pytest.MonkeyPatch,
    paths: tuple[str, ...],
) -> None:
    def fake_git(_root: Path, *arguments: str) -> tuple[str, ...]:
        if arguments[0] == "diff":
            return paths
        return () if arguments[0] == "ls-files" else (_BASELINE,)

    monkeypatch.setattr(selection, "_git", fake_git)


def test_should_register_docs_site_with_zero_gpu_resources_when_registry_loads() -> None:
    # Given: the live component registry and frontdoor configuration.
    components = gate_registry.validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)
    registry = Registry.load(_ROOT)
    docs_site = next(row for row in components if row.component_id == "docs_site")
    quality_tools = next(row for row in components if row.component_id == "quality_tools")

    # When: inspecting docs_site gates, resource tags, language grouping and generated files.
    gpu_commands = [
        (gate, command)
        for gate, commands in docs_site.gates.items()
        for command in commands
        if "gpu" in resource_classification.gate_resources("docs_site", gate, command)
    ]
    grouped = model.languages(components)
    docs_language = next(row for row in grouped if row.language_id == "docs_site")
    generate.verify(registry)

    # Then: docs_site is an independent zero-GPU unit and quality_tools drops docs commands.
    assert "docs_site" in registry.configuration["shared_components"]
    assert docs_site.path == Path("tools/docs-site")
    assert set(docs_site.gates) == gate_registry.REQUIRED_INTERPRETED_GATES
    assert gpu_commands == []
    assert docs_language.component_ids == {"docs_site"}
    assert docs_language.part_id is None
    assert all(
        "kamerton_quality.docs_site" not in command and "node" not in command
        for command in quality_tools.gates["test"]
    )
    examples_commands = [
        command
        for command in docs_site.gates["test"]
        if "kamerton_quality.docs_site.reference_examples" in command and "--check" in command
    ]
    assert len(examples_commands) == 1
    assert "OPENBLAS_CORETYPE=Haswell" in examples_commands[0]
    assert "OPENBLAS_L2_SIZE=2048" in examples_commands[0]
    assert "OPENBLAS_NUM_THREADS=1" in examples_commands[0]
    assert "NPY_DISABLE_CPU_FEATURES=X86_V4" in examples_commands[0]


@pytest.mark.parametrize(
    "changed_path",
    (
        pytest.param("tools/docs-site/content/index.md", id="docs-content"),
        pytest.param("tools/docs-site/assets/site.css", id="docs-asset"),
        pytest.param("tools/quality/src/kamerton_quality/docs_site/build.py", id="docs-builder"),
        pytest.param(
            "tools/quality/tests/docs_site/site_build/test_build.py", id="docs-python-test"
        ),
        pytest.param(
            "tools/quality/tests/docs_site/interactions/search.test.mjs", id="docs-node-test"
        ),
    ),
)
def test_should_select_only_docs_site_and_no_gpu_when_change_is_docs_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed_path: str,
) -> None:
    # Given: the full registered roster with genuine prior passes and one docs-only changed file.
    components = gate_registry.validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)
    baselines = dict.fromkeys((row.component_id for row in components), _BASELINE)
    _git_changes(monkeypatch, (changed_path,))

    # When: ordinary development selection resolves affected components and language units.
    selected = selection.select_components(
        tmp_path, components, baselines, (_RUNTIME, _RUNTIME), instrumented=False
    )
    affected_languages = [
        group.language_id
        for group in model.languages(components)
        if selected.run & group.component_ids
    ]
    selected_gpu = [
        (row.component_id, gate, command)
        for row in components
        if row.component_id in selected.run
        for gate, commands in row.gates.items()
        for command in commands
        if "gpu" in resource_classification.gate_resources(row.component_id, gate, command)
    ]

    # Then: only docs_site is selected, zero GPU commands run, and every other unit is kept.
    assert selected.run == {"docs_site"}
    assert affected_languages == ["docs_site"]
    assert selected_gpu == []
    assert not selected.requires_full
    assert set(selected.kept) == set(baselines) - {"docs_site"}


@pytest.mark.parametrize(
    ("changed_path", "instrumented", "expected"),
    (
        pytest.param(
            "tools/docs-site/content/index.md",
            True,
            {"docs_site", "quality_tools"},
            id="content-instrumented-cov",
        ),
        pytest.param(
            "tools/docs-site/content/learning.md",
            False,
            {"docs_site", "smoke_harness"},
            id="learning-md-harness-read",
        ),
        pytest.param(
            "tools/docs-site/content/learning.md",
            True,
            {"docs_site", "smoke_harness", "quality_tools"},
            id="learning-md-instrumented-cov",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/docs_site/explorations.py",
            False,
            {"docs_site", "quality_tools"},
            id="explorations-recipe-import",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/docs_site/build.py",
            True,
            {"docs_site", "quality_tools"},
            id="builder-instrumented-cov",
        ),
        pytest.param(
            "tools/quality/tests/docs_site/site_build/test_build.py",
            True,
            {"docs_site", "quality_tools"},
            id="docs-test-instrumented-cov",
        ),
    ),
)
def test_should_keep_real_cross_component_and_coverage_edges_when_docs_inputs_change(
    changed_path: str,
    instrumented: bool,
    expected: set[str],
) -> None:
    # Given: the full registered component roster and one cross-read or instrumented docs path.
    components = gate_registry.validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)

    # When: input_consumers resolves its owners in the requested mode.
    owners = input_consumers(changed_path, components, instrumented=instrumented)

    # Then: real non-docs test/coverage consumers stay included, with zero engine fanout.
    assert owners == expected


def test_should_fail_closed_to_all_components_when_docs_site_is_absent_from_roster() -> None:
    # Given: a partial component roster that omits docs_site.
    components = tuple(
        row
        for row in gate_registry.validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)
        if row.component_id != "docs_site"
    )
    all_partial = {row.component_id for row in components}

    # When: input_consumers resolves docs content paths without docs_site registered.
    content_owners = input_consumers("tools/docs-site/content/index.md", components)
    learning_owners = input_consumers(
        "tools/docs-site/content/learning.md", components, instrumented=True
    )

    # Then: both paths fail closed to every remaining component instead of returning empty.
    assert content_owners == all_partial
    assert learning_owners == all_partial


@pytest.mark.parametrize(
    ("changed_paths", "expected_run"),
    (
        pytest.param(
            ("tools/docs-site/content/index.md", "src/mojo/x.mojo"),
            {"docs_site", "mojo", "canonical_reference", "quality_tools", "smoke_harness"},
            id="docs-plus-mojo",
        ),
        pytest.param(
            ("tools/docs-site/content/index.md", "src/rust/educational/src/lib.rs"),
            {
                "docs_site",
                "rust_educational",
                "rust_burn",
                "rust_cubecl",
                "rust_optimized",
                "canonical_reference",
                "quality_tools",
                "smoke_harness",
            },
            id="docs-plus-rust",
        ),
    ),
)
def test_should_select_exact_components_when_docs_and_non_docs_files_both_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed_paths: tuple[str, ...],
    expected_run: set[str],
) -> None:
    # Given: a mixed change touching both a docs content page and a non-docs engine file.
    components = gate_registry.validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)
    baselines = dict.fromkeys((row.component_id for row in components), _BASELINE)
    _git_changes(monkeypatch, changed_paths)

    # When: ordinary development selection resolves affected components.
    selected = selection.select_components(
        tmp_path, components, baselines, (_RUNTIME, _RUNTIME), instrumented=False
    )

    # Then: the exact expected component set runs and every unaffected component stays kept.
    assert selected.run == expected_run
    assert set(selected.kept) == set(baselines) - expected_run


@pytest.mark.parametrize(
    "spec_path",
    (
        pytest.param("spec/quality-gates.json", id="quality-gates"),
        pytest.param("spec/engines.json", id="engines"),
        pytest.param("spec/decisions/GRAPH-001.json", id="decision"),
    ),
)
def test_should_fan_out_to_all_components_when_spec_files_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec_path: str,
) -> None:
    # Given: a change touching a shared specification file under spec/.
    components = gate_registry.validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)
    baselines = dict.fromkeys((row.component_id for row in components), _BASELINE)
    _git_changes(monkeypatch, (spec_path,))

    # When: ordinary development selection resolves affected components.
    selected = selection.select_components(
        tmp_path, components, baselines, (_RUNTIME, _RUNTIME), instrumented=False
    )

    # Then: every registered component including docs_site is selected fail-closed.
    assert selected.run == set(baselines)
    assert "docs_site" in selected.run
    assert not selected.kept


@pytest.mark.parametrize(
    ("edited_path", "expected"),
    (
        pytest.param("tools/docs-site/content/index.md", {"docs_site"}, id="docs-content"),
        pytest.param(
            "tools/docs-site/content/results.md",
            {"docs_site"},
            id="docs-unrelated-results-page",
        ),
        pytest.param(
            "tools/docs-site/content/learning.md",
            {"docs_site", "smoke_harness"},
            id="docs-learning-md-cross-read",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/docs_site/results/models.py",
            {"docs_site", "smoke_harness"},
            id="docs-results-models-cross-read",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/docs_site/results/reader.py",
            {"docs_site", "smoke_harness"},
            id="docs-results-reader-cross-read",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/docs_site/results/hardware_binding.py",
            {"docs_site", "smoke_harness"},
            id="docs-results-hardware-binding-cross-read",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/docs_site/render.py",
            {"docs_site", "smoke_harness"},
            id="docs-render-cross-read",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/docs_site/build.py",
            {"docs_site"},
            id="docs-builder",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/docs_site/explorations.py",
            {"docs_site", "quality_tools"},
            id="docs-explorations-cross-read",
        ),
        pytest.param(
            "tools/quality/tests/docs_site/site_build/test_build.py",
            {"docs_site"},
            id="docs-tests",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/gate_registry.py",
            {"quality_tools"},
            id="quality-non-docs",
        ),
    ),
)
def test_should_route_docs_and_quality_subtrees_distinctly_when_changed_shared_runs(
    tmp_path: Path,
    edited_path: str,
    expected: set[str],
) -> None:
    # Given: a real git fixture with docs_site, quality_tools, and smoke_harness shared components.
    files = (
        "tools/docs-site/content/index.md",
        "tools/docs-site/content/results.md",
        "tools/docs-site/content/learning.md",
        "tools/quality/src/kamerton_quality/docs_site/build.py",
        "tools/quality/src/kamerton_quality/docs_site/explorations.py",
        "tools/quality/src/kamerton_quality/docs_site/render.py",
        "tools/quality/src/kamerton_quality/docs_site/results/hardware_binding.py",
        "tools/quality/src/kamerton_quality/docs_site/results/models.py",
        "tools/quality/src/kamerton_quality/docs_site/results/reader.py",
        "tools/quality/tests/docs_site/site_build/test_build.py",
        "tools/quality/src/kamerton_quality/gate_registry.py",
    )
    for relative in files:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("base\n", encoding="utf-8")
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    (tmp_path / edited_path).write_text("edited\n", encoding="utf-8")
    components = (
        {"component_id": "docs_site", "path": "tools/docs-site"},
        {"component_id": "quality_tools", "path": "tools/quality"},
        {"component_id": "smoke_harness", "path": "tools/test-harness"},
    )

    # When: changed_shared computes affected shared components against HEAD.
    changed = changed_components.changed_shared(
        tmp_path, components, ("docs_site", "quality_tools", "smoke_harness"), "HEAD"
    )

    # Then: docs subtrees agree with input_consumers, including cross-reader exceptions.
    assert changed == expected


def test_should_run_quick_checks_and_support_docs_policy_when_docs_only_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: repository quick checks and docs_site coverage mode.
    monkeypatch.setattr(quick_checks, "run_forwarded", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(gate_registry, "run_source_tree_checks", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(architecture_edges, "run_gate", lambda _root: True)
    monkeypatch.setattr(dependency_inventory, "verify_dependency_inventory", lambda _root: None)
    monkeypatch.setattr(dependency_inventory, "check_dependency_document", lambda _root: None)
    monkeypatch.setattr(gate_registry, "run_registered_gates", lambda *_args, **_kwargs: True)
    policy_path = tmp_path / refactoring.POLICY_PATH
    policy_path.parent.mkdir(parents=True)
    suspended_values = dict.fromkeys(refactoring.UNITS, refactoring.SUSPENDED)
    policy_path.write_text(
        json.dumps(
            {"schema": "kamerton.development-verification/v1", "coverage": suspended_values}
        ),
        encoding="utf-8",
    )
    docs_component = next(
        row
        for row in gate_registry.validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)
        if row.component_id == "docs_site"
    )
    docs_language = model.Language("docs_site", (docs_component,))

    # When: quick_checks runs for docs_site and policy/judgment evaluate docs_site.
    results = quick_checks.run(tmp_path, "base", (docs_component,))
    suspended_policy = refactoring.load(tmp_path)
    enforced_policy = refactoring.Policy(dict.fromkeys(refactoring.UNITS, refactoring.ENFORCED))
    verdict = judgment.judge_language(tmp_path, docs_language, (), {})

    # Then: quick globals execute cleanly and docs_site policy holds.
    assert [row["check_id"] for row in results] == [
        "format",
        "source",
        "architecture",
        "dependency_inventory",
        "dependency_document",
        "duplication",
    ]
    assert all(row["status"] == "passed" for row in results)
    assert not suspended_policy.enabled("docs_site")
    assert enforced_policy.enabled("docs_site")
    assert verdict["status"] == "not_measured"


def test_should_exclude_docs_site_when_python_producers_resolve_consumed_inputs() -> None:
    # Given: the live registry and all registered Python engines.
    components = source_binding.source_components(_ROOT)
    producers = tuple(row for row in components if row.path.parts[:2] == ("src", "python"))
    assert producers

    # When: each Python engine resolves its exact consumed source closure.
    for producer in producers:
        paths, _ = source_binding.declared_source_inputs(_ROOT, producer.component_id)
        # Then: docs_site sources stay excluded and every kept path agrees with input_consumers.
        assert not any(path.startswith(DOCS_SITE_SUBTREES) for path in paths)
        assert all(producer.component_id in input_consumers(path, components) for path in paths)
