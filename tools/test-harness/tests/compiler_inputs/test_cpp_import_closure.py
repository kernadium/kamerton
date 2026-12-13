"""Imported Python module closure controls for C++ compiler metadata discovery."""

from __future__ import annotations

import importlib.util
import sys
import types
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.runtime.source_binding import capture_source_binding
from kamerton_smoke.source_inputs import SourceInputError
from sources.test_source_input_tree import _git

from compiler_inputs.cpp_compiler_fixture import receipt, write_native_metadata
from compiler_inputs.test_cpp_consumed_inputs import native_repository, source_repository

__all__ = ["native_repository", "source_repository"]


def _synthetic_proxy(module_name: str, filename: str) -> types.ModuleType:
    proxy = types.ModuleType(module_name)
    proxy.__file__ = filename
    proxy.__spec__ = None
    return proxy


def _file_backed_module(module_name: str, location: Path) -> types.ModuleType:
    module = types.ModuleType(module_name)
    spec = importlib.util.spec_from_file_location(module_name, location)
    assert spec is not None and spec.has_location
    module.__spec__ = spec
    module.__file__ = str(location)
    return module


def test_should_skip_synthetic_proxy_modules_when_discovering_cpp_import_closure(
    native_repository: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: synthetic proxy modules alongside real committed file-backed project modules.
    root = native_repository
    project_module = root / "tools/synthetic_project_module.py"
    direct_script = root / "tools/direct_entry_script.py"
    project_module.parent.mkdir(parents=True, exist_ok=True)
    project_module.write_text("VALUE = 1\n", encoding="utf-8")
    direct_script.write_text("VALUE = 2\n", encoding="utf-8")
    _git(root, "add", "tools/synthetic_project_module.py", "tools/direct_entry_script.py")
    _git(root, "commit", "-m", "project python import closure controls")

    non_location = types.ModuleType("synthetic.non_location")
    non_location_spec = ModuleSpec("synthetic.non_location", loader=None)
    assert not non_location_spec.has_location
    non_location.__spec__ = non_location_spec
    non_location.__file__ = "/nonexistent/synthetic_frozen.py"

    monkeypatch.setitem(sys.modules, "synthetic.ops", _synthetic_proxy("synthetic.ops", "_ops.py"))
    monkeypatch.setitem(
        sys.modules, "synthetic.classes", _synthetic_proxy("synthetic.classes", "_classes.py")
    )
    monkeypatch.setitem(sys.modules, "synthetic.non_location", non_location)
    monkeypatch.setitem(
        sys.modules,
        "synthetic.project",
        _file_backed_module("synthetic.project", project_module),
    )
    monkeypatch.setitem(
        sys.modules,
        "synthetic.direct",
        _synthetic_proxy("synthetic.direct", str(direct_script)),
    )

    # When: C++ compiler metadata captures the live project Python import closure.
    write_native_metadata(root)

    # Then: synthetic proxies are ignored while every real project module stays bound.
    configure_inputs = cast(list[str], receipt(root)["configure_inputs"])
    assert "tools/synthetic_project_module.py" in configure_inputs
    assert "tools/direct_entry_script.py" in configure_inputs
    assert "_ops.py" not in configure_inputs
    assert "_classes.py" not in configure_inputs
    binding = capture_source_binding(root, "cpp_hip")
    bound_paths = cast(list[str], binding["source_input_paths"])
    assert "tools/synthetic_project_module.py" in bound_paths
    assert "tools/direct_entry_script.py" in bound_paths


@pytest.mark.parametrize(
    ("defect", "expected"),
    [
        pytest.param("missing", "No such file", id="missing-file-backed"),
        pytest.param("symlink", "symlink or alias", id="symlinked-file-backed"),
    ],
)
def test_should_refuse_invalid_file_backed_modules_when_discovering_cpp_import_closure(
    native_repository: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    defect: str,
    expected: str,
) -> None:
    # Given: a file-backed imported module whose location is missing or traverses a symlink.
    root = native_repository
    if defect == "missing":
        location = root / "tools/missing_project_module.py"
    else:
        target = root / "tools/real_project_module.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("VALUE = 3\n", encoding="utf-8")
        location = tmp_path / "aliased_project_module.py"
        location.symlink_to(target)
    monkeypatch.setitem(
        sys.modules,
        "synthetic.invalid_file_backed",
        _file_backed_module("synthetic.invalid_file_backed", location),
    )

    # When: compiler metadata discovery inspects the live Python import closure.
    # Then: missing or aliased file-backed module locations still fail closed.
    with pytest.raises(SourceInputError, match=expected):
        write_native_metadata(root)
