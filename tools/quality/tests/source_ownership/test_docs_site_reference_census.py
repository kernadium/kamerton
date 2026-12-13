"""Repo-wide tripwire ensuring no undeclared file outside docs subtrees reads docs inputs."""

from __future__ import annotations

import ast
import re
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest
from kamerton_smoke.input_ownership import (
    DOCS_SITE_CROSS_READERS,
    DOCS_SITE_SUBTREES,
    docs_site_consumers,
)

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_PATH_CONSTRUCTORS = frozenset({"Path", "PurePath", "PurePosixPath", "PosixPath"})
_DYNAMIC_IMPORT_NAMES = frozenset({"import_module", "__import__"})
_MIN_GETATTR_ARGS = 2

_ROOT = Path(__file__).resolve().parents[4]
_DOCS_REFERENCE_TOKENS = ("docs-site/", "kamerton_quality.docs_site", "docs_site/")
_TOKEN_IMPORT = "import:kamerton_quality.docs_site"
_TOKEN_SYNTAX_ERROR = "syntax-error"
_TOKEN_SEGMENT_HYPHEN = "segment:docs-site"
_TOKEN_SEGMENT_UNDERSCORE = "segment:docs_site"
_PATH_SEGMENT_RE = re.compile(r"(?:^|[/\\])(docs-site|docs_site)(?:$|[/\\])")

_PROSE_DOCS_LINK = frozenset({"docs-site/"})
_CID = frozenset({_TOKEN_SEGMENT_UNDERSCORE})
_PROSE_DOCS_PYTHON = frozenset({"docs-site/", _TOKEN_SEGMENT_HYPHEN})
_DOCS_DIR_PYTHON = frozenset({"docs_site/", _TOKEN_SEGMENT_UNDERSCORE})
_DOCS_ALL_TOKENS = frozenset(
    {
        "docs-site/",
        "docs_site/",
        "kamerton_quality.docs_site",
        _TOKEN_SEGMENT_HYPHEN,
        _TOKEN_SEGMENT_UNDERSCORE,
    }
)

_DOCS_IMPORT_TOKENS = frozenset(
    {"docs_site/", "kamerton_quality.docs_site", _TOKEN_SEGMENT_UNDERSCORE, _TOKEN_IMPORT}
)
_DOCS_PATHS_BOTH = frozenset(
    {"docs-site/", "docs_site/", _TOKEN_SEGMENT_HYPHEN, _TOKEN_SEGMENT_UNDERSCORE}
)
_DOCS_MODULE_ONLY = frozenset({"kamerton_quality.docs_site"})

# Declared cross-component readers mapped to the exact reference classes their contract requires.
_DECLARED_CROSS_READER_TOKENS: Mapping[str, frozenset[str]] = {
    **dict.fromkeys(
        (
            "tools/test-harness/tests/benchmark_campaign/test_campaign_defects_and_commit_controls.py",
            "tools/test-harness/tests/benchmark_campaign/test_campaign_duration_and_bundle_controls.py",
            "tools/test-harness/tests/benchmark_campaign/test_campaign_reader_and_secrets_e2e.py",
            "tools/test-harness/tests/train_session/test_benchmark_method_end_to_end.py",
            "tools/quality/tests/shell_execution/test_recipe_semantics.py",
        ),
        _DOCS_IMPORT_TOKENS,
    ),
    "tools/test-harness/tests/learning/test_learning_generation.py": _PROSE_DOCS_PYTHON,
    "tools/test-harness/tests/publication/test_public_result.py": _PROSE_DOCS_PYTHON,
    "tools/quality/src/kamerton_quality/bootstrap.py": _DOCS_DIR_PYTHON,
    "tools/quality/tests/shared_tools/test_bootstrap.py": _DOCS_DIR_PYTHON,
}
_DECLARED_CROSS_READERS = frozenset(entry.reader_path for entry in DOCS_SITE_CROSS_READERS)

# Non-reader files outside DOCS_SITE_SUBTREES paired with their exact allowed token classes.
# Per-path token sets ensure a declared prose or registry file cannot start importing the builder.
_DECLARED_NON_READER_REFERENCES: Mapping[str, frozenset[str]] = {
    ".github/workflows/pages.yml": _DOCS_MODULE_ONLY,
    ".github/workflows/quality.yml": _DOCS_MODULE_ONLY,
    "CONTRIBUTING.md": _PROSE_DOCS_LINK,
    "README.md": _PROSE_DOCS_LINK,
    "canonical-reference/Makefile": _DOCS_MODULE_ONLY,
    "spec/generated-assets.json": frozenset({"docs-site/", "docs_site/"}),
    "spec/quality-gates.json": frozenset({"docs_site/", "kamerton_quality.docs_site"}),
    "src/cpp/hip/README.md": _PROSE_DOCS_LINK,
    "src/cpp/kokkos/README.md": _PROSE_DOCS_LINK,
    "src/dotnet/Kamerton.Educational/ModelGuide.md": _PROSE_DOCS_LINK,
    "src/dotnet/Kamerton.Educational/README.md": _PROSE_DOCS_LINK,
    "src/dotnet/Kamerton.Optimized/README.md": _PROSE_DOCS_LINK,
    "src/julia/Kamerton/README.md": _PROSE_DOCS_LINK,
    "src/mojo/README.md": _PROSE_DOCS_LINK,
    "src/python/iree/README.md": _PROSE_DOCS_LINK,
    "src/python/iree/src/kamerton_iree/engine/execution_profiles.py": _PROSE_DOCS_PYTHON,
    "src/python/iree/tests/engine/graph/bfloat16_forward_qualification.py": _PROSE_DOCS_PYTHON,
    "src/python/jax/README.md": _PROSE_DOCS_LINK,
    "src/python/triton/README.md": _PROSE_DOCS_LINK,
    "src/rust/burn/README.md": _PROSE_DOCS_LINK,
    "src/rust/cubecl/README.md": _PROSE_DOCS_LINK,
    "src/rust/educational/README.md": _PROSE_DOCS_LINK,
    "src/rust/optimized/README.md": _PROSE_DOCS_LINK,
    "tools/quality/src/kamerton_build/changed_components.py": _CID,
    "tools/quality/src/kamerton_build/generate.py": _DOCS_PATHS_BOTH,
    "tools/quality/src/kamerton_build/registry.py": _CID,
    "tools/quality/src/kamerton_quality/architecture_edges/architecture_edges_fixtures.py": _CID,
    "tools/quality/src/kamerton_quality/development/affected_routes.py": _CID,
    "tools/quality/src/kamerton_quality/development/selection_explanation.py": _CID,
    "tools/quality/src/kamerton_quality/gate_registry.py": _CID,
    "tools/quality/src/kamerton_quality/language_verification/judgment.py": _CID,
    "tools/quality/src/kamerton_quality/language_verification/model.py": _CID,
    "tools/quality/src/kamerton_quality/language_verification/refactoring.py": _CID,
    "tools/quality/src/kamerton_quality/resource_classification.py": _CID,
    "tools/quality/tests/build_frontdoor/test_docs_site_component_split.py": _DOCS_ALL_TOKENS,
    "tools/quality/tests/checker_controls/test_cli_coverage.py": _CID,
    "tools/quality/tests/checker_controls/test_engine_registry_status.py": _CID,
    "tools/quality/tests/coverage_execution/test_coverage_environment_edges.py": _DOCS_DIR_PYTHON,
    "tools/quality/tests/development/test_affected_routes.py": _DOCS_PATHS_BOTH,
    "tools/quality/tests/development/test_shared_code_change_map.py": frozenset(
        {"docs-site/", _TOKEN_SEGMENT_HYPHEN, _TOKEN_SEGMENT_UNDERSCORE}
    ),
    "tools/quality/tests/gate_execution/test_gate_registry.py": _CID,
    "tools/quality/tests/gate_execution/test_gate_registry_comparison_anchors.py": _CID,
    "tools/quality/tests/gate_execution/test_gate_registry_edges.py": frozenset(
        {"kamerton_quality.docs_site", _TOKEN_SEGMENT_HYPHEN, _TOKEN_SEGMENT_UNDERSCORE}
    ),
    "tools/quality/tests/gate_execution/test_timed_test_command.py": _DOCS_DIR_PYTHON,
    "tools/quality/tests/hardware_limits/test_hardware_limits_native_registration.py": _CID,
    "tools/quality/tests/language_verification/test_language_workflow.py": _CID,
    "tools/quality/tests/language_verification/test_scheduling_and_timings.py": _CID,
    "tools/quality/tests/shell_execution/test_pages_workflow.py": _DOCS_MODULE_ONLY,
    "tools/quality/tests/source_ownership/test_docs_site_reference_census.py": _DOCS_ALL_TOKENS,
    "tools/quality/tests/source_ownership/test_shared_code_map_census.py": _CID,
    "tools/test-harness/src/kamerton_smoke/input_ownership.py": _DOCS_PATHS_BOTH,
}
_DECLARED_ALLOWED_TOKENS: Mapping[str, frozenset[str]] = {
    **_DECLARED_NON_READER_REFERENCES,
    **_DECLARED_CROSS_READER_TOKENS,
}


def _is_inside_docs_subtrees(relative: str) -> bool:
    return any(
        relative == prefix.rstrip("/") or relative.startswith(prefix)
        for prefix in DOCS_SITE_SUBTREES
    )


def _repository_files(root: Path) -> tuple[str, ...]:
    result = subprocess.run(
        [
            str(fixture_executable("git")),
            "-C",
            str(root),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
        ],
        check=True,
        capture_output=True,
    )
    return tuple(name for name in result.stdout.decode("utf-8").split("\0") if name)


def _package_parts(relative: str) -> tuple[str, ...]:
    parts = Path(relative).with_suffix("").parts
    if "src" in parts:
        last_src = len(parts) - 1 - parts[::-1].index("src")
        parts = parts[last_src + 1 :]
    return tuple(parts[:-1]) if parts else ()


def _is_docs_site_module(module_name: str) -> bool:
    return (
        module_name == "kamerton_quality.docs_site"
        or module_name.startswith("kamerton_quality.docs_site.")
        or module_name.endswith(".kamerton_quality.docs_site")
        or ".kamerton_quality.docs_site." in module_name
    )


def _resolve_relative_module(package: tuple[str, ...], level: int, module: str | None) -> str:
    drop = level - 1
    anchor = package[: len(package) - drop] if drop <= len(package) else ()
    tail = tuple(module.split(".")) if module else ()
    return ".".join((*anchor, *tail))


def _eval_str_exprs(node: ast.AST, bindings: Mapping[str, frozenset[str]]) -> set[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.Name):
        return set(bindings.get(node.id, ()))
    if isinstance(node, ast.JoinedStr):
        acc = {""}
        for item in node.values:
            pieces = _eval_str_exprs(
                item.value if isinstance(item, ast.FormattedValue) else item, bindings
            )
            acc = {prefix + piece for prefix in acc for piece in (pieces or {"*"})}
        return acc
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Div)):
        left, right = _eval_str_exprs(node.left, bindings), _eval_str_exprs(node.right, bindings)
        sep = "/" if isinstance(node.op, ast.Div) else ""
        return {
            f"{lhs.rstrip('/')}{sep}{rhs.lstrip('/')}" if sep else lhs + rhs
            for lhs in left
            for rhs in right
        }
    if isinstance(node, ast.Call) and (
        (isinstance(node.func, ast.Name) and node.func.id in _PATH_CONSTRUCTORS)
        or (isinstance(node.func, ast.Attribute) and node.func.attr in _PATH_CONSTRUCTORS)
    ):
        acc_parts: set[str] = set()
        for arg in node.args:
            seg = _eval_str_exprs(arg, bindings)
            acc_parts = (
                {f"{lhs.rstrip('/')}/{rhs.lstrip('/')}" for lhs in acc_parts for rhs in seg}
                if acc_parts
                else seg
            )
        return acc_parts
    return set()


def _collect_string_bindings(tree: ast.AST) -> dict[str, frozenset[str]]:
    collected: dict[str, set[str]] = {}
    for _ in range(3):
        frozen = {name: frozenset(values) for name, values in collected.items()}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets, value = list(node.targets), node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            else:
                continue
            resolved = _eval_str_exprs(value, frozen)
            for target in targets:
                if isinstance(target, ast.Name) and resolved:
                    collected.setdefault(target.id, set()).update(resolved)
    return {name: frozenset(values) for name, values in collected.items()}


def _is_dynamic_import_callee(func: ast.AST, bindings: Mapping[str, frozenset[str]]) -> bool:
    if isinstance(func, ast.Name) and func.id in _DYNAMIC_IMPORT_NAMES:
        return True
    if isinstance(func, ast.Attribute) and func.attr in _DYNAMIC_IMPORT_NAMES:
        return True
    return (
        isinstance(func, ast.Call)
        and isinstance(func.func, ast.Name)
        and func.func.id == "getattr"
        and len(func.args) >= _MIN_GETATTR_ARGS
        and bool(_eval_str_exprs(func.args[1], bindings) & _DYNAMIC_IMPORT_NAMES)
    )


def _dynamic_import_targets(node: ast.Call, bindings: Mapping[str, frozenset[str]]) -> set[str]:
    if not _is_dynamic_import_callee(node.func, bindings):
        return set()
    name_arg = (
        node.args[0]
        if node.args
        else next((kw.value for kw in node.keywords if kw.arg == "name"), None)
    )
    pkg_arg = (
        node.args[1]
        if len(node.args) > 1
        else next((kw.value for kw in node.keywords if kw.arg == "package"), None)
    )
    if name_arg is None:
        return set()
    targets = _eval_str_exprs(name_arg, bindings)
    packages = _eval_str_exprs(pkg_arg, bindings) if pkg_arg is not None else set()
    resolved: set[str] = set()
    for target in targets:
        if target.startswith(".") and packages:
            dots = len(target) - len(target.lstrip("."))
            tail = target.lstrip(".") or None
            for package in packages:
                resolved.add(_resolve_relative_module(tuple(package.split(".")), dots, tail))
        else:
            resolved.add(target)
    return resolved


def _is_docs_site_import_from(node: ast.ImportFrom, package: tuple[str, ...]) -> bool:
    base = (
        _resolve_relative_module(package, node.level, node.module)
        if node.level > 0
        else (node.module or "")
    )
    if _is_docs_site_module(base):
        return True
    is_quality_pkg = base == "kamerton_quality" or base.endswith(".kamerton_quality")
    return is_quality_pkg and any(alias.name == "docs_site" for alias in node.names)


def _node_import_tokens(
    node: ast.AST, package: tuple[str, ...], bindings: Mapping[str, frozenset[str]]
) -> set[str]:
    if isinstance(node, ast.Import):
        return (
            {_TOKEN_IMPORT}
            if any(_is_docs_site_module(alias.name) for alias in node.names)
            else set()
        )
    if isinstance(node, ast.ImportFrom):
        return {_TOKEN_IMPORT} if _is_docs_site_import_from(node, package) else set()
    if isinstance(node, ast.Call):
        for target in _dynamic_import_targets(node, bindings):
            if (
                _is_docs_site_module(target)
                or target.endswith(".docs_site")
                or ".docs_site." in target
            ):
                return {_TOKEN_IMPORT}
    return set()


def _node_string_tokens(node: ast.AST, bindings: Mapping[str, frozenset[str]]) -> set[str]:
    if not isinstance(node, (ast.Constant, ast.BinOp, ast.JoinedStr, ast.Call)):
        return set()
    tokens: set[str] = set()
    for resolved in _eval_str_exprs(node, bindings):
        if _is_docs_site_module(resolved):
            tokens.add("kamerton_quality.docs_site")
        for segment, token in (
            ("docs-site", _TOKEN_SEGMENT_HYPHEN),
            ("docs_site", _TOKEN_SEGMENT_UNDERSCORE),
        ):
            if resolved == segment or (
                segment in resolved and _PATH_SEGMENT_RE.search(resolved) is not None
            ):
                tokens.add(token)
    return tokens


def _python_ast_tokens(relative: str, text: str) -> set[str]:
    try:
        tree = ast.parse(text, filename=relative)
    except SyntaxError:
        return {_TOKEN_SYNTAX_ERROR}
    bindings = _collect_string_bindings(tree)
    package = _package_parts(relative)
    tokens: set[str] = set()
    for node in ast.walk(tree):
        tokens |= _node_import_tokens(node, package, bindings)
        tokens |= _node_string_tokens(node, bindings)
    return tokens


def _matched_tokens(relative: str, path: Path) -> tuple[str, ...]:
    if not path.is_file():
        return ()
    text = path.read_bytes().decode("utf-8", errors="ignore")
    found = {token for token in _DOCS_REFERENCE_TOKENS if token in text}
    if relative.endswith(".py"):
        found |= _python_ast_tokens(relative, text)
    return tuple(sorted(found))


def _scan_external_docs_references(
    root: Path,
    relative_paths: Iterable[str],
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    observed: dict[str, tuple[str, ...]] = {}
    undeclared: dict[str, tuple[str, ...]] = {}
    for relative in relative_paths:
        if _is_inside_docs_subtrees(relative):
            continue
        tokens = _matched_tokens(relative, root / relative)
        if not tokens:
            continue
        observed[relative] = tokens
        allowed = _DECLARED_ALLOWED_TOKENS.get(relative, frozenset())
        extra = tuple(token for token in tokens if token not in allowed)
        if extra:
            undeclared[relative] = extra
    return observed, undeclared


def test_should_declare_every_external_docs_reference_when_live_repository_census_runs() -> None:
    # Given: every tracked or untracked non-ignored file outside the three docs subtrees.
    files = _repository_files(_ROOT)

    # When: the census scans text tokens, Python AST imports, importlib calls, and path segments.
    observed, undeclared = _scan_external_docs_references(_ROOT, files)

    # Then: zero undeclared files or unexpected token classes exist, and cross-readers stay live.
    assert set(_DECLARED_CROSS_READER_TOKENS) == _DECLARED_CROSS_READERS
    assert undeclared == {}
    assert set(observed) >= _DECLARED_CROSS_READERS
    for entry in DOCS_SITE_CROSS_READERS:
        assert (_ROOT / entry.reader_path).is_file()
        assert (_ROOT / entry.docs_path).is_file()
        owners = docs_site_consumers(entry.docs_path, instrumented=False)
        assert owners is not None and entry.consumer_component in owners


@pytest.mark.parametrize(
    ("planted_path", "planted_source", "expected_token"),
    (
        pytest.param(
            "tools/quality/tests/x/test_probe.py",
            'DATA = Path("tools/docs-site/content/index.md").read_text(encoding="utf-8")\n',
            "docs-site/",
            id="planted-docs-content-read",
        ),
        pytest.param(
            "tools/quality/tests/x/test_import_probe.py",
            "import kamerton_quality.docs_site.build\n",
            _TOKEN_IMPORT,
            id="planted-docs-module-import",
        ),
        pytest.param(
            "tools/test-harness/tests/x/test_dir_probe.py",
            'TARGET = "tools/quality/tests/docs_site/interactions/search.test.mjs"\n',
            "docs_site/",
            id="planted-docs-test-path",
        ),
        pytest.param(
            "src/python/jax/zz_probe.py",
            "from kamerton_quality import docs_site\n",
            _TOKEN_IMPORT,
            id="planted-from-package-import-docs-site",
        ),
        pytest.param(
            "src/python/jax/zz_probe_sub.py",
            "from kamerton_quality.docs_site import build\n",
            _TOKEN_IMPORT,
            id="planted-from-docs-site-import-submodule",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/zz_rel_probe.py",
            "from . import docs_site\n",
            _TOKEN_IMPORT,
            id="planted-relative-import-sibling",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/source_audit/zz_rel_probe.py",
            "from ..docs_site import build\n",
            _TOKEN_IMPORT,
            id="planted-relative-import-parent",
        ),
        pytest.param(
            "src/python/jax/zz_importlib_concat.py",
            'import importlib\nMOD = importlib.import_module("kamerton_quality." + "docs_site")\n',
            _TOKEN_IMPORT,
            id="planted-importlib-concat",
        ),
        pytest.param(
            "src/python/jax/zz_importlib_fstring.py",
            'import importlib\nPKG = "kamerton_quality"\n'
            'MOD = importlib.import_module(f"{PKG}.docs_site")\n',
            _TOKEN_IMPORT,
            id="planted-importlib-fstring",
        ),
        pytest.param(
            "src/python/jax/zz_importlib_relative.py",
            'import importlib\nMOD = importlib.import_module(".docs_site", "kamerton_quality")\n',
            _TOKEN_IMPORT,
            id="planted-importlib-relative",
        ),
        pytest.param(
            "src/python/jax/zz_path_join_hyphen.py",
            'from pathlib import Path\nTARGET = Path("tools") / "docs-site" / "content"\n',
            _TOKEN_SEGMENT_HYPHEN,
            id="planted-path-segment-docs-site",
        ),
        pytest.param(
            "src/python/jax/zz_path_join_underscore.py",
            'from pathlib import Path\nTARGET = Path("tools") / "docs_site" / "build.py"\n',
            _TOKEN_SEGMENT_UNDERSCORE,
            id="planted-path-segment-docs_site",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/gate_registry.py",
            'COMPONENT = "docs_site"\nfrom kamerton_quality import docs_site\n',
            _TOKEN_IMPORT,
            id="planted-builder-import-in-declared-non-reader",
        ),
        pytest.param(
            "src/python/jax/zz_syntax_error.py",
            "def broken(:\n",
            _TOKEN_SYNTAX_ERROR,
            id="planted-syntax-error-fails-closed",
        ),
    ),
)
def test_should_fail_census_when_undeclared_reader_is_planted_while_existing_readers_pass(
    tmp_path: Path,
    planted_path: str,
    planted_source: str,
    expected_token: str,
) -> None:
    # Given: a workspace containing all declared cross-readers and an undeclared probe.
    existing_paths: list[str] = []
    for entry in DOCS_SITE_CROSS_READERS:
        target = tmp_path / entry.reader_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f'TARGET = "{entry.docs_path}"\n', encoding="utf-8")
        existing_paths.append(entry.reader_path)

    # When: the census runs before and after planting the undeclared cross-reader file.
    observed_before, undeclared_before = _scan_external_docs_references(tmp_path, existing_paths)
    planted = tmp_path / planted_path
    planted.parent.mkdir(parents=True, exist_ok=True)
    planted.write_text(planted_source, encoding="utf-8")
    _, undeclared_after = _scan_external_docs_references(tmp_path, (*existing_paths, planted_path))

    # Then: the declared cross-readers pass, and the planted undeclared file trips the census.
    assert set(observed_before) == _DECLARED_CROSS_READERS
    assert undeclared_before == {}
    assert planted_path in undeclared_after
    assert expected_token in undeclared_after[planted_path]
