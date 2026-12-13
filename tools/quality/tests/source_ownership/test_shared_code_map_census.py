"""Repo-wide census verifying coarse shared-code map paths, consumers, and import isolation."""

from __future__ import annotations

import ast
from pathlib import Path

from kamerton_benchmark.runtime import source_binding
from kamerton_quality.gate_registry import validate_quality_registry
from kamerton_smoke.input_ownership import input_consumers
from kamerton_smoke.shared_code_map import (
    SHARED_CODE_RULES,
    is_non_python_shared_code_path,
    shared_code_rule,
)

_ROOT = Path(__file__).resolve().parents[4]
_PYTHON_SOURCE_ROOTS = ("src/python", "canonical-reference/src")
_PYTHON_TOOL_ROOTS = ("tools/quality/src/", "tools/test-harness/src/")


def _module_name_for_path(relative: str) -> str | None:
    if not relative.endswith(".py"):
        return None
    for prefix in _PYTHON_TOOL_ROOTS:
        if relative.startswith(prefix):
            dotted = relative.removeprefix(prefix).removesuffix(".py").replace("/", ".")
            return dotted.removesuffix(".__init__")
    return None


def _non_python_rule_modules(root: Path) -> dict[str, str]:
    modules: dict[str, str] = {}
    for rule in SHARED_CODE_RULES:
        if rule.includes_python_producers:
            continue
        for entry in rule.paths:
            target = root / entry.rstrip("/")
            if entry.endswith("/"):
                for file_path in sorted(target.rglob("*.py")):
                    relative = file_path.relative_to(root).as_posix()
                    module_name = _module_name_for_path(relative)
                    if module_name is not None:
                        modules[module_name] = rule.category
            else:
                module_name = _module_name_for_path(entry)
                if module_name is not None:
                    modules[module_name] = rule.category
    return modules


def _imported_targets(source: str, filename: str) -> set[str]:
    tree = ast.parse(source, filename=filename)
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            targets.add(node.module)
            targets.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "import_module"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                targets.add(node.args[0].value)
    return targets


def _find_forbidden_imports(
    root: Path, scan_paths: tuple[Path, ...], forbidden_modules: dict[str, str]
) -> dict[str, tuple[str, ...]]:
    violations: dict[str, tuple[str, ...]] = {}
    for file_path in scan_paths:
        relative = file_path.relative_to(root).as_posix()
        imports = _imported_targets(file_path.read_text(encoding="utf-8"), relative)
        matched = sorted(
            target
            for target in imports
            if any(
                target == module_name or target.startswith(module_name + ".")
                for module_name in forbidden_modules
            )
        )
        if matched:
            violations[relative] = tuple(matched)
    return violations


def test_should_keep_all_shared_code_rule_paths_and_consumers_live_when_audited() -> None:
    # Given: the live component registry and the declarative coarse shared-code map.
    components = validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)
    registered_ids = {row.component_id for row in components}
    seen_paths: list[str] = []

    # When: auditing every declared rule entry against the live filesystem and registry.
    for rule in SHARED_CODE_RULES:
        assert rule.category == f"shared:{rule.family}"
        assert {"quality_tools", "smoke_harness"} <= set(rule.consumers)
        assert set(rule.consumers) <= registered_ids
        for entry in rule.paths:
            target = _ROOT / entry.rstrip("/")
            if entry.endswith("/"):
                assert target.is_dir(), entry
                assert any(target.rglob("*.py")), entry
            else:
                assert target.is_file(), entry
            seen_paths.append(entry)

    # Then: no two rule entries duplicate or overlap each other.
    assert len(seen_paths) == len(set(seen_paths))
    for left in seen_paths:
        for right in seen_paths:
            if left != right and left.endswith("/"):
                assert not right.startswith(left), (left, right)


def test_should_keep_python_producers_isolated_when_non_python_helpers_are_mapped() -> None:
    # Given: all live Python engine producers and the non-Python shared-code rules.
    components = source_binding.source_components(_ROOT)
    producers = tuple(row for row in components if row.path.parts[:2] == ("src", "python"))
    assert producers
    forbidden_modules = _non_python_rule_modules(_ROOT)
    assert forbidden_modules

    # When: scanning all Python engine/canonical sources for forbidden imports and source closures.
    scan_paths = tuple(
        sorted(
            file_path
            for source_root in _PYTHON_SOURCE_ROOTS
            for file_path in (_ROOT / source_root).rglob("*.py")
        )
    )
    violations = _find_forbidden_imports(_ROOT, scan_paths, forbidden_modules)

    # Then: Python/canonical sources stay isolated and closures agree with input_consumers.
    assert violations == {}
    for producer in producers:
        paths, _ = source_binding.declared_source_inputs(_ROOT, producer.component_id)
        assert not any(is_non_python_shared_code_path(path) for path in paths)
        assert all(producer.component_id in input_consumers(path, components) for path in paths)


def test_should_trip_census_when_python_source_imports_non_python_shared_helper(
    tmp_path: Path,
) -> None:
    # Given: a temporary Python engine file importing a Rust-only shared adapter helper.
    planted = tmp_path / "src/python/jax/planted_cross_family_import.py"
    planted.parent.mkdir(parents=True)
    planted.write_text("from kamerton_build.adapters import rust\n", encoding="utf-8")
    forbidden_modules = _non_python_rule_modules(_ROOT)

    # When: the import isolation census scans the planted file.
    violations = _find_forbidden_imports(tmp_path, (planted,), forbidden_modules)

    # Then: the census reports the undeclared cross-family import deterministically.
    assert violations == {
        "src/python/jax/planted_cross_family_import.py": ("kamerton_build.adapters.rust",)
    }
    assert shared_code_rule("tools/quality/src/kamerton_build/adapters/rust.py") is not None


def test_should_keep_family_rules_free_of_cross_family_imports_when_audited() -> None:
    # Given: every Python module owned by one family rule in SHARED_CODE_RULES.
    module_to_family: dict[str, str] = {}
    files_by_family: list[tuple[str, Path]] = []
    for rule in SHARED_CODE_RULES:
        for entry in rule.paths:
            target = _ROOT / entry.rstrip("/")
            candidates = sorted(target.rglob("*.py")) if entry.endswith("/") else [target]
            for file_path in candidates:
                relative = file_path.relative_to(_ROOT).as_posix()
                module_name = _module_name_for_path(relative)
                if module_name is not None:
                    module_to_family[module_name] = rule.family
                    files_by_family.append((rule.family, file_path))

    # When: checking each family helper's imports against every other family's helper modules.
    cross_family: list[tuple[str, str, str]] = []
    for owner_family, file_path in files_by_family:
        relative = file_path.relative_to(_ROOT).as_posix()
        for target_import in _imported_targets(file_path.read_text(encoding="utf-8"), relative):
            for module_name, target_family in module_to_family.items():
                if target_family != owner_family and (
                    target_import == module_name or target_import.startswith(module_name + ".")
                ):
                    cross_family.append((relative, owner_family, target_import))

    # Then: zero cross-family imports exist between distinct family rules.
    assert cross_family == []
