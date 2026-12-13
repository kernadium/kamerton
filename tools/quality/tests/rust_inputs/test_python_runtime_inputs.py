"""Python runtime prefixes do not replace the verified project import closure."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest
from kamerton_build.adapters import rust_source_inputs as inputs
from kamerton_smoke.source_inputs import SourceInputError

from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_git,
    stage_fixture_git,
)


def _module(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    module = ModuleType("rust_input_runtime_control")
    module.__file__ = str(path)
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize(
    ("prefix", "relationship"),
    [
        pytest.param("prefix", "equal", id="current-prefix-equals-root"),
        pytest.param("prefix", "ancestor", id="current-prefix-contains-root"),
        pytest.param("base_prefix", "equal", id="base-prefix-equals-root"),
        pytest.param("base_prefix", "ancestor", id="base-prefix-contains-root"),
    ],
)
def test_should_refuse_runtime_exemption_when_prefix_contains_the_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str, relationship: str
) -> None:
    # Given: a runtime prefix whose resolved ownership would encompass project code.
    root = tmp_path / "repository"
    root.mkdir()
    project = root / "project.py"
    project.write_text("VALUE = 1\n", encoding="utf-8")
    runtime = root if relationship == "equal" else tmp_path
    monkeypatch.setattr(sys, prefix, str(runtime))
    _module(monkeypatch, project)
    # When: runtime ownership is checked before projecting imported modules.
    with pytest.raises(
        SourceInputError, match="repository root is inside the Python runtime prefix"
    ):
        inputs._python_inputs(root)
    # Then: project inputs cannot disappear behind an encompassing runtime exemption.
    assert project.is_file()


@pytest.mark.parametrize(
    "prefix",
    [
        pytest.param("prefix", id="current-venv"),
        pytest.param("base_prefix", id="base-runtime"),
    ],
)
def test_should_separate_runtime_package_when_loaded_through_local_lib64_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    # Given: an interpreter runtime inside the checkout, with its ordinary local alias.
    runtime = tmp_path / "runtime"
    module = runtime / "lib/python3.14/site-packages/runtime_control.py"
    module.parent.mkdir(parents=True)
    module.write_text("VALUE = 1\n", encoding="utf-8")
    (runtime / "lib64").symlink_to("lib", target_is_directory=True)
    monkeypatch.setattr(sys, prefix, str(runtime))
    _module(monkeypatch, runtime / "lib64/python3.14/site-packages/runtime_control.py")
    # When: the existing source-input owner collects the loaded Python closure.
    observed = inputs._python_inputs(tmp_path)
    # Then: runtime packages remain runtime evidence, not fabricated tracked project files.
    assert observed == set()


@pytest.mark.parametrize(
    "location",
    [
        pytest.param("project_alias.py", id="project-alias"),
        pytest.param("runtime/project_alias.py", id="runtime-escape-alias"),
    ],
)
def test_should_refuse_project_module_when_a_symlink_hides_its_source_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    # Given: a real tracked project module and an import through another spelling.
    project = tmp_path / "project.py"
    project.write_text("VALUE = 1\n", encoding="utf-8")
    fixture_git(tmp_path, "init", "-q")
    fixture_git(tmp_path, "add", "project.py")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setattr(sys, "prefix", str(runtime))
    alias = tmp_path / location
    alias.symlink_to(project)
    _module(monkeypatch, alias)
    # When: project imports are projected, even if a runtime-looking alias is supplied.
    with pytest.raises(SourceInputError, match="not a regular unsymlinked file"):
        inputs._python_inputs(tmp_path)
    # Then: the project path guard still refuses rather than resolving the alias away.
    assert alias.is_symlink() and project.is_file()


def test_should_refuse_untracked_project_module_when_runtime_packages_are_separated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: actual tracked Cargo/configuration inputs and a new, unstaged project helper.
    required = (
        "src/rust/Cargo.toml",
        "spec/quality-gates.json",
        "spec/engines.json",
        "spec/rust-package-layout.json",
        "spec/assets/consumed-versions.json",
    )
    for relative in required:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    fixture_git(tmp_path, "init", "-q")
    fixture_git(tmp_path, "add", *required)
    stage_fixture_git(tmp_path)
    project = tmp_path / "untracked.py"
    project.write_text("VALUE = 1\n", encoding="utf-8")
    _module(monkeypatch, project)
    target = tmp_path / "build/target"
    target.mkdir(parents=True)
    metadata = {
        "workspace_root": str(tmp_path / "src/rust"),
        "target_directory": str(target),
        "packages": [],
    }
    # When: the complete existing builder checks the imported helper against the Git census.
    with pytest.raises(SourceInputError, match="configured Cargo input is not tracked"):
        inputs.compiler_input_paths(tmp_path, metadata, [])
    # Then: runtime classification has not become a blanket untracked-source exemption.
    assert "untracked.py" not in fixture_git(tmp_path, "ls-files").splitlines()


def test_should_retain_project_module_when_lexical_parent_leaves_the_runtime_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a regular project file whose import spelling passes lexically through the prefix.
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    project = tmp_path / "project.py"
    project.write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setattr(sys, "prefix", str(runtime))
    _module(monkeypatch, runtime / "../project.py")
    # When: lexical normalization establishes the actual ownership boundary.
    observed = inputs._python_inputs(tmp_path)
    # Then: the real project file remains in the import census.
    assert observed == {"project.py"}


def test_should_refuse_project_module_when_symlink_parent_has_a_runtime_decoy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: parent traversal after a symlink reaches tracked project code, not its decoy.
    project = tmp_path / "project"
    (project / "subdir").mkdir(parents=True)
    helper = project / "helper.py"
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    fixture_git(tmp_path, "init", "-q")
    fixture_git(tmp_path, "add", "project/helper.py")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "helper.py").write_text("VALUE = 2\n", encoding="utf-8")
    (runtime / "alias").symlink_to(project / "subdir", target_is_directory=True)
    monkeypatch.setattr(sys, "prefix", str(runtime))
    imported = runtime / "alias/../helper.py"
    _module(monkeypatch, imported)
    # When: runtime ownership and the project guard resolve the original import spelling.
    with pytest.raises(SourceInputError, match="not a regular unsymlinked file"):
        inputs._python_inputs(tmp_path)
    # Then: normalization cannot substitute and exclude the existing runtime decoy.
    assert imported.resolve(strict=True) == helper
    assert (runtime / "helper.py").read_text(encoding="utf-8") != helper.read_text(encoding="utf-8")
