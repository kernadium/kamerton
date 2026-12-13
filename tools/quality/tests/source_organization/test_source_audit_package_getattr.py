"""Lazy package bindings stay refused outside the exact canonical data-type facade."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.checker_controls import checker_mutations
from kamerton_quality.source_audit.source_audit import (
    PACKAGE_GETATTR_ROOTS,
    PACKAGE_GETATTR_RULE,
    audit_package_getattr,
    package_getattr_findings,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("source", "line"),
    (
        ("def __getattr__(name: str) -> object:\n    raise AttributeError(name)\n", 1),
        ("async def __getattr__(name: str) -> object:\n    raise AttributeError(name)\n", 1),
        ("import importlib\n\n__getattr__ = importlib.import_module\n", 3),
        ("__getattr__: object = print\n", 1),
        ("first, __getattr__ = print, print\n", 1),
        ("from importlib import import_module as __getattr__\n", 1),
        (
            "import sys\n\nif sys.platform:\n    def __getattr__(name: str) -> object:\n"
            "        raise AttributeError(name)\n",
            4,
        ),
        ("try:\n    pass\nexcept ImportError:\n    __getattr__ = print\n", 4),
    ),
    ids=(
        "def",
        "async-def",
        "assign",
        "annotated",
        "unpacked",
        "import-alias",
        "if-block",
        "except",
    ),
)
def test_should_fire_when_a_package_initializer_binds_module_getattr(
    tmp_path: Path, source: str, line: int
) -> None:
    # Given: a package initializer that binds __getattr__ at module scope in one of its forms
    initializer = _write(tmp_path / "package" / "__init__.py", source)
    # When: the initializer is audited
    findings = package_getattr_findings(initializer)
    # Then: the lazy-import rule fires at the binding
    assert [(item.rule_id, item.line_number) for item in findings] == [(PACKAGE_GETATTR_RULE, line)]


@pytest.mark.parametrize(
    ("name", "source"),
    (
        (
            "__init__.py",
            "class Proxy:\n    def __getattr__(self, name: str) -> object:\n"
            "        raise AttributeError(name)\n",
        ),
        (
            "__init__.py",
            "def build() -> None:\n    def __getattr__(name: str) -> None:\n        return None\n",
        ),
        ("module.py", "def __getattr__(name: str) -> object:\n    raise AttributeError(name)\n"),
    ),
    ids=("class-method", "function-local", "plain-module"),
)
def test_should_pass_when_getattr_is_not_a_package_level_binding(
    tmp_path: Path, name: str, source: str
) -> None:
    # Given: __getattr__ inside a class or a function, or in a module that is not a package
    source_path = _write(tmp_path / "package" / name, source)
    # When: the file is audited
    findings = package_getattr_findings(source_path)
    # Then: nothing fires, because none of these is the lazy package initializer
    assert findings == []


def test_should_scan_every_python_root_when_a_repository_is_audited(tmp_path: Path) -> None:
    # Given: a lazy initializer under each scanned root and one outside every root
    lazy = "def __getattr__(name: str) -> object:\n    raise AttributeError(name)\n"
    inside = [f"{root}/package/__init__.py" for root in PACKAGE_GETATTR_ROOTS]
    for relative in [*inside, "docs/package/__init__.py"]:
        _write(tmp_path / relative, lazy)
    # When: the repository is audited
    findings = audit_package_getattr(tmp_path)
    # Then: every scanned root is covered and nothing outside them is read
    assert sorted(item.path.relative_to(tmp_path).as_posix() for item in findings) == sorted(inside)


def test_should_fire_the_registered_mutation_when_the_builtin_route_runs(tmp_path: Path) -> None:
    # Given: the registered source-audit mutation for the lazy package initializer
    # When: the builtin mutation route seeds and audits it
    observed = checker_mutations.execute_builtin_mutation(
        _REPOSITORY_ROOT, PACKAGE_GETATTR_RULE, tmp_path
    )
    # Then: the seeded initializer is rejected with exactly that rule
    assert observed == PACKAGE_GETATTR_RULE


def test_should_pass_the_repository_when_only_the_approved_facade_is_lazy() -> None:
    # Given: the repository's own package initializers
    # When: every scanned root is audited
    findings = audit_package_getattr(_REPOSITORY_ROOT)
    # Then: no initializer has an unapproved module-level __getattr__ binding.
    assert findings == ()


@pytest.mark.parametrize(
    ("owner", "source", "allowed"),
    (
        (
            "data_type",
            "def __getattr__(name: str) -> object:\n    raise AttributeError(name)\n",
            True,
        ),
        (
            "configuration",
            "def __getattr__(name: str) -> object:\n    raise AttributeError(name)\n",
            False,
        ),
        ("data_type", "__getattr__ = print\n", False),
        (
            "data_type",
            "if True:\n    def __getattr__(name: str) -> object:\n"
            "        raise AttributeError(name)\n",
            False,
        ),
    ),
    ids=("exact-facade-definition", "foreign-owner", "rebound-facade", "conditional-definition"),
)
def test_should_keep_the_exception_narrow_when_a_lazy_facade_binding_changes(
    tmp_path: Path, owner: str, source: str, allowed: bool
) -> None:
    # Given: the approved canonical owner or an adjacent binding/ownership defect.
    initializer = _write(
        tmp_path / "canonical-reference/src/kamerton_canonical" / owner / "__init__.py", source
    )
    # When: the existing package-binding audit evaluates the actual source file.
    findings = package_getattr_findings(initializer)
    # Then: only the exact directly defined facade is excepted; other binding checks still fire.
    assert bool(findings) is not allowed
    assert all(item.rule_id == PACKAGE_GETATTR_RULE for item in findings)
