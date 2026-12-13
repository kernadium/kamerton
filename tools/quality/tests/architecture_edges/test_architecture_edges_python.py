"""Behavior of the Python import graph used by the ARCH-001 edge audit."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.architecture_edges.architecture_edges import check_architecture_edges
from kamerton_quality.architecture_edges.architecture_edges_fixtures import write_known_good_fixture
from kamerton_quality.architecture_edges.architecture_edges_python import (
    PythonUnitSpec,
    classify_python_target,
    python_file_edges,
    python_file_roles,
)

_ROLES = {
    "kernels": "kernels",
    "runner": "runner",
    "configuration": "config",
    "_internal": "adapter",
}


@pytest.mark.parametrize(
    "module,owner,symbol,allowed",
    [
        ("source_inputs", "runner/suite/generation_source.py", "verified_input_tree", True),
        ("source_inputs", "runner/selftest/selftest_generation.py", "input_tree_file", True),
        ("source_inputs", "runner/selftest/selftest_generation.py", "verified_input_tree", False),
        ("source_inputs", "runner/foreign.py", "input_tree_file", False),
        ("source_inputs", "engine/foreign.py", "input_tree_file", False),
        ("source_inputs", "runner/suite/generation_source.py", "unselected_function", False),
        ("source_inputs", "runner/suite/generation_source.py", "python_project_inputs", True),
        ("source_inputs", "runner/selftest/selftest_generation.py", "python_project_inputs", False),
        ("source_inputs", "runner/suite/generation_source.py", "selected_executable", False),
        (
            "process",
            "runner/suite/generation_source.py",
            "StagedExecutableError, selected_executable",
            True,
        ),
        ("process", "runner/foreign.py", "selected_executable", False),
        ("process", "runner/suite/generation_source.py", "run_direct_child", False),
    ],
    ids=(
        "generation-input",
        "selftest-input",
        "wrong-selftest-input",
        "wrong-runner",
        "wrong-engine",
        "unselected-input",
        "project-input-discovery",
        "wrong-project-input-owner",
        "wrong-project-input-symbol",
        "both-locator-symbols",
        "wrong-locator-owner",
        "unselected-locator-symbol",
    ),
)
def test_should_limit_metadata_sharing_when_canonical_generation_owners_are_audited(
    tmp_path: Path, module: str, owner: str, symbol: str, allowed: bool
) -> None:
    # Given: a backend-free input primitive and one exact admitted or foreign import owner.
    root = write_known_good_fixture(Path(__file__).resolve().parents[4], tmp_path / "fixture")
    primitive = root / "tools/test-harness/src/kamerton_smoke" / (module + ".py")
    primitive.parent.mkdir(parents=True, exist_ok=True)
    primitive.write_text(
        "class StagedExecutableError(ValueError): pass\n"
        "def selected_executable(): pass\n"
        "def run_direct_child(): pass\n"
        if module == "process"
        else "def input_tree_file(): pass\ndef verified_input_tree(): pass\n"
        "def python_project_inputs(): pass\ndef selected_executable(): pass\n",
        encoding="utf-8",
    )
    consumer = root / "canonical-reference/src/kamerton_canonical" / owner
    consumer.parent.mkdir(parents=True, exist_ok=True)
    if not (consumer.parent / "__init__.py").exists():
        (consumer.parent / "__init__.py").write_text("", encoding="utf-8")
    consumer.write_text(f"from kamerton_smoke.{module} import {symbol}\n", encoding="utf-8")
    # When: the existing import scanner and exact symbol-owner rule inspect the actual source.
    result = check_architecture_edges(root)
    # Then: neither a broad runner/engine owner nor a different primitive becomes admitted.
    assert result.status == ("passed" if allowed else "failed")
    assert allowed or any(
        hit.path == consumer.relative_to(root).as_posix()
        and hit.rule_id == "ARCH_EDGE_UNCLASSIFIED"
        for hit in result.findings
    )


def _package(
    tmp_path: Path, files: dict[str, str], recorded: dict[str, str] | None = None
) -> PythonUnitSpec:
    root = tmp_path / "pkg"
    shared = tmp_path / "shared_pkg"
    for relative, text in {
        "__init__.py": "",
        "runner/__init__.py": "",
        "configuration/__init__.py": "",
        **files,
    }.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")
    (shared / "api.py").parent.mkdir(parents=True, exist_ok=True)
    (shared / "__init__.py").write_text("", encoding="utf-8")
    (shared / "api.py").write_text("", encoding="utf-8")
    return PythonUnitSpec(
        package_name="pkg",
        package_root=root,
        role_paths=tuple((root / path, role) for path, role in (recorded or _ROLES).items()),
        package_roots={"pkg": root, "shared_pkg": shared},
        shared_names=frozenset({"shared_pkg"}),
        engine_names=frozenset({"other_engine"}),
        local_names=frozenset({"witnesses"}),
    )


def _targets(tmp_path: Path, source: str) -> list[tuple[int, str, str, str]]:
    spec = _package(tmp_path, {"kernels/probe.py": source, "kernels/__init__.py": ""})
    probe = next(row for row in python_file_roles(spec) if row.path.name == "probe.py")
    return [
        (edge.line, edge.target.kind, edge.target.name, edge.target.role)
        for edge in python_file_edges(spec, probe, tmp_path)
    ]


def test_should_resolve_absolute_relative_and_submodule_imports_when_scanned(
    tmp_path: Path,
) -> None:
    # Given: absolute, parent-relative and from-imported submodule forms
    source = "import pkg.runner\nfrom .. import runner\nfrom pkg import configuration\n"
    # When: the module is scanned
    observed = _targets(tmp_path, source)
    # Then: each resolves to its owning facade, never to the package root
    assert observed == [
        (1, "role", "pkg.runner", "runner"),
        (2, "role", "pkg.runner", "runner"),
        (3, "role", "pkg.configuration", "config"),
    ]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "import pkg\nVALUE = pkg.runner\n\ndef late():\n    import pkg.runner as bound\n",
            {
                (1, "role", "pkg", "composition_root"),
                (2, "role", "pkg.runner", "runner"),
                (5, "role", "pkg.runner", "runner"),
            },
            id="attribute-chain-and-function-local-import",
        ),
        pytest.param(
            "import importlib\nimportlib.import_module('pkg.runner')\n"
            "__import__('numpy')\nimportlib.import_module(str(object()))\n",
            {
                (2, "role", "pkg.runner", "runner"),
                (3, "external", "numpy", ""),
                (4, "unclassified", "<nonliteral dynamic import>", ""),
            },
            id="literal-and-nonliteral-dynamic-imports",
        ),
    ],
)
def test_should_record_every_resolvable_form_when_imports_are_indirect(
    tmp_path: Path, source: str, expected: set[tuple[int, str, str, str]]
) -> None:
    # Given: indirect import forms that bypass a plain import statement
    module_source = source
    # When: the module is scanned
    observed = set(_targets(tmp_path, module_source))
    # Then: each form resolves, and a nonliteral dynamic target fails closed
    assert expected <= observed


def test_should_separate_every_target_class_when_imports_are_scanned(tmp_path: Path) -> None:
    # Given: one import of every non-package target class
    source = (
        "import json\nimport numpy\nfrom shared_pkg import api\nimport other_engine\n"
        "import witnesses.study\n"
    )
    # When: the module is scanned
    observed = {(line, kind) for line, kind, _name, _role in _targets(tmp_path, source)}
    # Then: each target keeps its own class
    assert observed == {
        (1, "standard_library"),
        (2, "external"),
        (3, "shared"),
        (4, "engine"),
        (5, "unclassified"),
    }


def test_should_leave_an_unmapped_module_without_a_role_when_roles_are_derived(
    tmp_path: Path,
) -> None:
    # Given: a package whose errors module lies outside every recorded role
    spec = _package(tmp_path, {"errors.py": "", "kernels/__init__.py": ""})
    # When: file roles are derived
    roles = {row.module: row.role for row in python_file_roles(spec)}
    # Then: the root is the composition root and the unmapped module has no role
    assert roles["pkg"] == "composition_root"
    assert roles["pkg.errors"] is None
    assert roles["pkg.kernels"] == "kernels"


def test_should_designate_only_the_recorded_file_when_a_nested_path_is_recorded(
    tmp_path: Path,
) -> None:
    # Given: a layout recording one adapter file inside a directory that also holds another module
    recorded = {"kernels": "kernels", "runner": "runner", "_internal/storage.py": "adapter"}
    spec = _package(
        tmp_path,
        {"kernels/__init__.py": "", "_internal/storage.py": "", "_internal/composition.py": ""},
        recorded,
    )
    # When: file roles and the two sibling modules as import targets are classified
    roles = {row.module: row.role for row in python_file_roles(spec)}
    storage = classify_python_target(spec, "pkg._internal.storage")
    composition = classify_python_target(spec, "pkg._internal.composition")
    # Then: only the recorded file is the adapter; its unrecorded sibling fails closed
    assert (roles["pkg._internal.storage"], roles["pkg._internal.composition"]) == ("adapter", None)
    assert (storage.kind, storage.role) == ("role", "adapter")
    assert composition.kind == "unclassified"
