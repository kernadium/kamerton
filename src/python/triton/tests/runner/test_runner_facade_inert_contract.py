"""Given/When/Then contracts for the inert runner package init.

The runner package init imports nothing and exports nothing, like the canonical reference's
package root; every caller imports the owning runner submodule explicitly. No dependency is
deferred behind a module-level ``__getattr__``, so importing the package or one runner-owned
module loads only what that module itself imports, and the isolation tests see every edge.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from typing import Final, cast

import pytest

from kamerton_triton import runner
from tests.architecture.canonical_closure_test_support import (
    CANONICAL_SOURCE_ROOT,
    ENGINE_SOURCE_ROOT,
    REPOSITORY_ROOT,
)

_RUNNER_INIT: Final = ENGINE_SOURCE_ROOT / "kamerton_triton/runner/__init__.py"
_LOADED_MODULES_PROBE: Final = """
import importlib
import json
import sys

roots, target = json.loads(sys.argv[1])
sys.path[:0] = roots
importlib.import_module(target)
print(json.dumps(sorted(
    name
    for name in sys.modules
    if name.startswith(("kamerton_canonical", "kamerton_triton.runner."))
    and name != target
)))
"""


def _loaded_after_importing(target: str) -> list[str]:
    roots = [
        ENGINE_SOURCE_ROOT.as_posix(),
        CANONICAL_SOURCE_ROOT.as_posix(),
        (REPOSITORY_ROOT / "src/python/shared/src").as_posix(),
    ]
    completed = subprocess.run(
        (sys.executable, "-I", "-B", "-c", _LOADED_MODULES_PROBE, json.dumps([roots, target])),
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    return cast(list[str], json.loads(completed.stdout.splitlines()[-1]))


class WhenTheRunnerPackageIsImportedInAFreshInterpreter:
    @pytest.mark.parametrize(
        "target",
        (
            pytest.param("kamerton_triton.runner", id="package"),
            pytest.param(
                "kamerton_triton.runner.data_type_binding", id="data-type-composition-root"
            ),
        ),
    )
    def should_load_no_canonical_module_and_no_other_runner_module(self, target: str) -> None:
        # Given: a fresh isolated interpreter with engine, canonical and family source paths
        module = target

        # When: the module is imported there
        loaded = _loaded_after_importing(module)

        # Then: no canonical module and no other runner module has been loaded
        assert loaded == []


class WhenTheRunnerPackageInitIsInspected:
    def should_import_nothing_export_nothing_and_define_no_attribute_hook(self) -> None:
        # Given: the runner package init's source and the imported package
        tree = ast.parse(_RUNNER_INIT.read_text(encoding="utf-8"))

        # When: its import statements and module-level attribute hooks are collected
        imports = [node for node in ast.walk(tree) if isinstance(node, ast.Import | ast.ImportFrom)]
        hooks = sorted(name for name in vars(runner) if name in {"__getattr__", "__dir__"})

        # Then: it imports nothing, exports nothing and resolves nothing on attribute access
        assert (imports, runner.__all__, hooks) == ([], [], [])

    def should_refuse_request_parser_access_through_the_package(self) -> None:
        # Given: a name that the package does not export
        name = "parse_request"

        # When: it is resolved through the package
        with pytest.raises(AttributeError) as refused:
            getattr(runner, name)

        # Then: the standard module attribute error is raised; callers import the owning module
        assert str(refused.value) == (
            "module 'kamerton_triton.runner' has no attribute 'parse_request'"
        )
