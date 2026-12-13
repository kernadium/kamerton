"""String-constant census closing the dynamic-import route the static import census cannot see."""

from __future__ import annotations

import ast
import re
from typing import Final

from tests.architecture.canonical_closure_test_support import FORBIDDEN_CANONICAL_MODULES

_DOCUMENTED_NODES: Final = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
# Dotted module or slash path spelling, bounded so a longer identifier never matches.
_FORBIDDEN_SPELLINGS: Final = {
    module: re.compile(
        r"(?<![A-Za-z0-9_])" + "[./]".join(map(re.escape, module.split("."))) + r"(?![A-Za-z0-9_])"
    )
    for module in FORBIDDEN_CANONICAL_MODULES
}


def _docstring_nodes(tree: ast.Module) -> frozenset[int]:
    owners = (tree, *(node for node in ast.walk(tree) if isinstance(node, _DOCUMENTED_NODES)))
    return frozenset(
        id(owner.body[0].value)
        for owner in owners
        if owner.body
        and isinstance(owner.body[0], ast.Expr)
        and isinstance(owner.body[0].value, ast.Constant)
        and isinstance(owner.body[0].value.value, str)
    )


def forbidden_module_strings(source: str, filename: str) -> tuple[str, ...]:
    """List non-docstring string constants naming a forbidden canonical module or its path.

    An importlib, sys.modules or file-path lookup needs the module's name as data, so this guard
    closes the dynamic route that the static import census cannot see.
    """

    tree = ast.parse(source, filename=filename)
    docstrings = _docstring_nodes(tree)
    return tuple(
        f"{filename}:{node.lineno}: {node.value!r} names {module}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
        for module, spelling in _FORBIDDEN_SPELLINGS.items()
        if spelling.search(node.value)
    )
