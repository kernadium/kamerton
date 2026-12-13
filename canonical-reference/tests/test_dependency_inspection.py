"""Adversarial checks for semantic Python dependency inspection."""

from pathlib import Path

import pytest

from tests.dependency_inspection import depends_on, inspect_module_dependencies

_PROVIDER = "kamerton_canonical.engine.registry"


class WhenAProtectedConsumerSpellsAProviderDependencyDifferently:
    @pytest.mark.parametrize(
        "source",
        (
            "from .engine import registry\n",
            "from .engine.registry import parameter_specs\n",
            "import kamerton_canonical.engine.registry\n",
            "from kamerton_canonical.engine import registry\n",
            "import kamerton_canonical as canonical\nvalue = canonical.engine.registry\n",
            (
                "import importlib\n"
                'value = importlib.import_module("kamerton_canonical.engine.registry")\n'
            ),
            (
                "from importlib import import_module as load\n"
                'value = load("kamerton_canonical.engine.registry")\n'
            ),
            'value = __import__("kamerton_canonical.engine.registry")\n',
            (
                "import builtins\n"
                'value = builtins.__import__("kamerton_canonical.engine.registry")\n'
            ),
            'value = __builtins__.__import__("kamerton_canonical.engine.registry")\n',
            'value = __import__("kamerton_canonical.engine").registry\n',
            ('value = getattr(__builtins__, "__import__")("kamerton_canonical.engine.registry")\n'),
            ('import sys\nvalue = sys.modules["kamerton_canonical.engine.registry"]\n'),
            (
                "import importlib\n"
                "load = importlib.import_module\n"
                'value = load("kamerton_canonical.engine.registry")\n'
            ),
            (
                "import kamerton_canonical as canonical\n"
                'value = getattr(canonical.engine, "registry")\n'
            ),
        ),
        ids=(
            "relative-package-member",
            "relative-module",
            "absolute-module",
            "absolute-package-member",
            "top-package-attribute",
            "importlib-module",
            "aliased-importlib-function",
            "builtin-import",
            "builtins-qualified-import",
            "dunder-builtins-import",
            "chained-builtin-import",
            "reflected-dunder-builtins-import",
            "sys-modules",
            "assigned-importlib-function",
            "literal-getattr",
        ),
    )
    def should_resolve_the_same_forbidden_module(self, tmp_path: Path, source: str) -> None:
        # Given: one lexical disguise for the same concrete provider dependency
        module_path = tmp_path / "optimizer_attack.py"
        module_path.write_text(source, encoding="utf-8")

        # When: the dependency is inspected without executing attacker-controlled code
        result = inspect_module_dependencies(module_path, "kamerton_canonical.optimizer_attack")

        # Then: the concrete provider is resolved and cannot bypass the boundary gate
        assert depends_on(result, _PROVIDER)
        assert result.nonliteral_dynamic_import_lines == ()


class WhenAProtectedConsumerUsesAForbiddenReflectionPrimitive:
    @pytest.mark.parametrize(
        "source",
        (
            (
                "import importlib\n"
                'load = getattr(importlib, "import_module")\n'
                'value = load("kamerton_canonical.engine.registry")\n'
            ),
            'value = eval("1 + 1")\n',
            'exec("value = 1")\n',
        ),
        ids=("reflective-importlib", "eval", "exec"),
    )
    def should_report_the_closed_forbidden_primitive(self, tmp_path: Path, source: str) -> None:
        # Given: a reflective primitive unused by lawful protected production modules
        module_path = tmp_path / "optimizer_reflection_attack.py"
        module_path.write_text(source, encoding="utf-8")

        # When: dependency evidence is collected
        result = inspect_module_dependencies(
            module_path, "kamerton_canonical.optimizer_reflection_attack"
        )

        # Then: the boundary gate receives a concrete source location to reject
        assert result.forbidden_primitive_lines


class WhenAProtectedConsumerUsesANonliteralDynamicImport:
    @pytest.mark.parametrize(
        "source",
        (
            (
                "import importlib\n"
                'provider = "kamerton_canonical.engine.registry"\n'
                "value = importlib.import_module(provider)\n"
            ),
            ('provider = "kamerton_canonical.engine.registry"\nvalue = __import__(provider)\n'),
            (
                "import kamerton_canonical.engine as engine\n"
                'provider = "registry"\n'
                "value = getattr(engine, provider)\n"
            ),
            (
                "import sys\n"
                'provider = "kamerton_canonical.engine.registry"\n'
                "value = sys.modules[provider]\n"
            ),
        ),
        ids=("importlib-module", "builtin-import", "package-getattr", "sys-modules"),
    )
    def should_refuse_the_unresolvable_target(self, tmp_path: Path, source: str) -> None:
        # Given: runtime import selection whose target cannot be proven statically
        module_path = tmp_path / "optimizer_dynamic_attack.py"
        module_path.write_text(source, encoding="utf-8")

        # When: dependency evidence is collected
        result = inspect_module_dependencies(
            module_path, "kamerton_canonical.optimizer_dynamic_attack"
        )

        # Then: the exact unsafe call site is reported instead of being treated as clean
        assert result.nonliteral_dynamic_import_lines
