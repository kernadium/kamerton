"""Given/When/Then tests for backend-free public-facade imports and the engine's adapter firewall.

ARCH-001 keeps engine -> backend_adapter illegal: the engine borrows device mechanics
through its own ports, never by importing ``kamerton_triton._internal``. The static scan reads
every engine module's source (no import, no bytecode) and names each form that would reach the
adapter package: absolute and relative imports, literal dynamic imports and attribute chains.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import kamerton_canonical
import pytest

_SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src"
_FAMILY_SOURCE_ROOT = Path(__file__).resolve().parents[3] / "shared/src"
_CANONICAL_SOURCE_ROOT = Path(kamerton_canonical.__file__).resolve().parent.parent
_ADAPTER_PACKAGE = "kamerton_triton._internal"
_DYNAMIC_IMPORTS = frozenset({"__import__", "import_module"})


def _targets(node: ast.AST, package: tuple[str, ...]) -> list[str]:
    """Return every dotted module one syntax node can reach, relative forms resolved."""

    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        base = list(package[: len(package) - node.level + 1]) if node.level else []
        module = ".".join((*base, *((node.module,) if node.module else ())))
        return [module, *(f"{module}.{alias.name}" for alias in node.names)]
    if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
        function = node.func
        name = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
        return [str(node.args[0].value)] if name in _DYNAMIC_IMPORTS else []
    if isinstance(node, ast.Attribute):
        return [ast.unparse(node)]
    return []


def _is_adapter(target: str) -> bool:
    return target == _ADAPTER_PACKAGE or target.startswith(_ADAPTER_PACKAGE + ".")


def _adapter_imports(package_root: Path, package: str) -> list[str]:
    """Name every reach into the backend adapter package from one package, as path:line."""

    found: set[str] = set()
    for path in sorted(package_root.rglob("*.py")):
        parts = (*package.split("."), *path.parent.relative_to(package_root).parts)
        relative = path.relative_to(package_root).as_posix()
        found.update(
            f"{relative}:{node.lineno}"
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, (ast.stmt, ast.expr))
            and any(_is_adapter(target) for target in _targets(node, parts))
        )
    return sorted(found)


class WhenBackendFreeFacadesAreImported:
    def should_not_load_device_runtime_when_backend_free_facades_are_imported(self) -> None:
        # Given: an isolated interpreter containing the engine and shared Python sources
        probe = "\n".join(
            (
                "import sys",
                f"sys.path.insert(0, {_CANONICAL_SOURCE_ROOT.as_posix()!r})",
                f"sys.path.insert(0, {_SOURCE_ROOT.as_posix()!r})",
                f"sys.path.insert(0, {_FAMILY_SOURCE_ROOT.as_posix()!r})",
                "import kamerton_triton.data_type",
                "import kamerton_triton.diagnostics",
                "import kamerton_triton.optimizer",
                "import kamerton_triton.tensorpack",
                "assert 'torch' not in sys.modules, 'Torch leaked into facade imports'",
                "assert 'triton' not in sys.modules, 'Triton leaked into facade imports'",
            )
        )

        # When: all backend-free facades are imported from a clean module registry
        completed = subprocess.run(
            (sys.executable, "-I", "-B", "-c", probe),
            check=False,
            capture_output=True,
            text=True,
        )

        # Then: the import firewall holds without relying on the parent test process state
        assert completed.returncode == 0, completed.stderr

    def should_not_load_device_runtime_when_shared_random_facade_is_imported(self) -> None:
        # Given: an isolated interpreter containing the engine and shared Python sources
        probe = "\n".join(
            (
                "import sys",
                f"sys.path.insert(0, {_CANONICAL_SOURCE_ROOT.as_posix()!r})",
                f"sys.path.insert(0, {_SOURCE_ROOT.as_posix()!r})",
                f"sys.path.insert(0, {_FAMILY_SOURCE_ROOT.as_posix()!r})",
                "import kamerton_triton.random_number_generation",
                "assert 'torch' not in sys.modules, 'Torch leaked into host PRNG import'",
                "assert 'triton' not in sys.modules, 'Triton leaked into host PRNG import'",
            )
        )

        # When: the shared host PRNG facade is imported from a clean module registry
        completed = subprocess.run(
            (sys.executable, "-I", "-B", "-c", probe),
            check=False,
            capture_output=True,
            text=True,
        )

        # Then: host determinism remains usable without pretending a device runtime exists
        assert completed.returncode == 0, completed.stderr

    def should_not_load_triton_when_kernel_facade_is_imported(self) -> None:
        # Given: an isolated interpreter containing the engine and its backend-free family source
        probe = "\n".join(
            (
                "import sys",
                f"sys.path.insert(0, {_SOURCE_ROOT.as_posix()!r})",
                f"sys.path.insert(0, {_FAMILY_SOURCE_ROOT.as_posix()!r})",
                "import kamerton_triton.kernels",
                "assert 'triton' not in sys.modules, 'Triton leaked into kernel facade import'",
            )
        )

        # When: the public kernel facade is imported without launching an operation
        completed = subprocess.run(
            (sys.executable, "-I", "-B", "-c", probe),
            check=False,
            capture_output=True,
            text=True,
        )

        # Then: importing contracts alone does not claim an executable Triton runtime
        assert completed.returncode == 0, completed.stderr


class WhenTheEngineSourceIsScannedForAdapterImports:
    def should_find_no_engine_module_reaching_the_backend_adapter_package(self) -> None:
        # Given: every module of the engine facade, read as source only
        engine_root = _SOURCE_ROOT / "kamerton_triton" / "engine"

        # When: each import form is resolved against the adapter package
        found = _adapter_imports(engine_root, "kamerton_triton.engine")

        # Then: the engine reaches device mechanics only through its own ports
        assert found == []

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            pytest.param("import kamerton_triton._internal.torch_backend\n", 1, id="absolute"),
            pytest.param("from kamerton_triton._internal import torch_backend\n", 1, id="from"),
            pytest.param("from .._internal import compile_policy\n", 1, id="relative_module"),
            pytest.param("from .. import _internal\n", 1, id="relative_name"),
            pytest.param(
                "import importlib\nimportlib.import_module('kamerton_triton._internal')\n",
                1,
                id="dynamic_literal",
            ),
            pytest.param(
                "import kamerton_triton\nkamerton_triton._internal.torch_backend\n",
                1,
                id="attribute_chain",
            ),
            pytest.param("from ..kernels import _activation_support\n", 0, id="kernels_allowed"),
            pytest.param("from .._internal_notes import x\n", 0, id="similar_name"),
        ],
    )
    def should_name_exactly_the_forms_that_reach_the_adapter_package(
        self, source: str, expected: int, tmp_path: Path
    ) -> None:
        # Given: one control module placed inside an engine-shaped package
        package_root = tmp_path / "engine"
        package_root.mkdir()
        (package_root / "control.py").write_text(source, encoding="utf-8")

        # When: the scan reads the control package
        found = _adapter_imports(package_root, "kamerton_triton.engine")

        # Then: only a real reach into the adapter package is reported
        assert len(found) == expected
