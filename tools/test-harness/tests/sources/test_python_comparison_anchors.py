"""Controls for Python comparison_anchors source-closure resolution and collision checks."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from benchmark_source_support import _git_executable, stage_fixture_git
from benchmark_support import run_git
from kamerton_benchmark.runtime.benchmark_source_tree import BenchmarkSourceError
from kamerton_benchmark.runtime.python_source_closure import (
    python_project_inputs as benchmark_python_inputs,
)
from kamerton_smoke.input_ownership import SourceInputError
from kamerton_smoke.python_layout import (
    COMPARISON_ANCHOR_OWNER_PREFIX,
    PYTHON_LAYOUT_SCHEMA,
    PythonComparisonAnchor,
    PythonLayoutError,
    normalize_distribution_name,
    validate_python_comparison_anchors,
)
from kamerton_smoke.source_inputs import python_project_inputs as smoke_python_inputs

_VERSIONS_PATH = "spec/assets/consumed-versions.json"


def _anchor_package(**overrides: object) -> dict[str, object]:
    package: dict[str, object] = {
        "distribution_name": "kamerton-pytorch",
        "import_package": "kamerton_pytorch",
        "owner": f"{COMPARISON_ANCHOR_OWNER_PREFIX}python_pytorch",
        "production_root": "src/python/pytorch/src/kamerton_pytorch",
        "requires_python": ">=3.14,<3.15",
        "test_root": "src/python/pytorch/tests",
    }
    package.update(overrides)
    return package


def _base_layout() -> dict[str, object]:
    version_decl = {
        "versions_path": _VERSIONS_PATH,
        "version_keys": {
            "file_format_versions": ["configuration", "tensorpack"],
            "protocol_versions": ["engine"],
            "spec_versions": ["graph", "parameter_roles"],
        },
    }
    return {
        "schema": PYTHON_LAYOUT_SCHEMA,
        "consumed_inputs": {
            "python_jax": copy.deepcopy(version_decl),
            "python_pytorch": copy.deepcopy(version_decl),
        },
        "engines": [
            {
                "engine_id": "python_jax",
                "package": {
                    "distribution_name": "kamerton-jax",
                    "import_package": "kamerton_jax",
                    "owner": "engine:python_jax",
                    "production_root": "src/python/jax/src/kamerton_jax",
                    "requires_python": ">=3.14,<3.15",
                    "test_root": "src/python/jax/tests",
                },
            }
        ],
        "comparison_anchors": [
            {"anchor_id": "python_pytorch", "package": _anchor_package()},
        ],
        "shared_numeric_family_designation": {
            "consumers": ["python_jax"],
            "consumer_packages": [
                {
                    "engine_id": "python_jax",
                    "import_package": "kamerton_jax",
                    "production_root": "src/python/jax/src/kamerton_jax",
                }
            ],
            "import_package": "kamerton_python_shared",
            "shared_root": "src/python/shared/src/kamerton_python_shared",
        },
    }


def _seed_anchor_repo(root: Path, layout: dict[str, object]) -> None:
    files = {
        ".python-version": "3.14\n",
        "pyproject.toml": "[project]\nname = 'kamerton'\n",
        "canonical-reference/pyproject.toml": "[project]\nname = 'kamerton-canonical'\n",
        "canonical-reference/src/kamerton_canonical/__init__.py": "",
        "src/python/jax/pyproject.toml": "[project]\nname = 'kamerton-jax'\n",
        "src/python/jax/src/kamerton_jax/__init__.py": "",
        "src/python/pytorch/pyproject.toml": "[project]\nname = 'kamerton-pytorch'\n",
        "src/python/pytorch/src/kamerton_pytorch/__init__.py": "ANCHOR = True\n",
        "src/python/shared/src/kamerton_python_shared/__init__.py": "",
        "tools/test-harness/src/kamerton_benchmark/__init__.py": "",
        "tools/quality/src/kamerton_quality/__init__.py": "",
        "requirements/python_pytorch-rocm-runtime.lock.txt": "torch==2.10.0\n",
        "spec/quality-gates.json": '{"components":[]}',
        _VERSIONS_PATH: (
            '{"file_format_versions":{"configuration":"v1","tensorpack":"v1"},'
            '"protocol_versions":{"engine":"v1"},'
            '"spec_versions":{"graph":"v1","parameter_roles":"v1"}}'
        ),
        "spec/python-package-layout.json": json.dumps(layout, sort_keys=True),
    }
    for rel_path, content in files.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    run_git(root, "init", "--quiet")
    run_git(root, "config", "user.name", "Synthetic anchor fixture")
    run_git(root, "config", "user.email", "anchor@example.invalid")
    stage_fixture_git(root)
    run_git(root, "add", ".")
    run_git(root, "commit", "--quiet", "-m", "commit python comparison anchor fixture")


def _set_anchor_field(field: str, value: object) -> Callable[[dict[str, object]], None]:
    def mutate(layout: dict[str, object]) -> None:
        anchors = cast(list[dict[str, object]], layout["comparison_anchors"])
        cast(dict[str, object], anchors[0]["package"])[field] = value

    return mutate


def _mutate_anchors_not_list(layout: dict[str, object]) -> None:
    anchors = cast(list[dict[str, object]], layout["comparison_anchors"])
    layout["comparison_anchors"] = {"python_pytorch": anchors[0]}


def _mutate_extra_row_key(layout: dict[str, object]) -> None:
    cast(list[dict[str, object]], layout["comparison_anchors"])[0]["unexpected"] = True


def _mutate_duplicate_anchor(layout: dict[str, object]) -> None:
    cast(list[dict[str, object]], layout["comparison_anchors"]).append(
        {
            "anchor_id": "python_pytorch",
            "package": _anchor_package(
                distribution_name="kamerton-pytorch-two",
                import_package="kamerton_pytorch_two",
                production_root="src/python/pytorch_two/src/kamerton_pytorch_two",
                test_root="src/python/pytorch_two/tests",
            ),
        }
    )


def _mutate_sibling_anchor_same_src(layout: dict[str, object]) -> None:
    cast(list[dict[str, object]], layout["comparison_anchors"]).append(
        {
            "anchor_id": "python_sibling",
            "package": _anchor_package(
                distribution_name="kamerton-sibling",
                import_package="kamerton_sibling",
                owner=f"{COMPARISON_ANCHOR_OWNER_PREFIX}python_sibling",
                production_root="src/python/pytorch/src/kamerton_sibling",
                test_root="src/python/pytorch/alt_tests",
            ),
        }
    )


def _mutate_missing_versions_path(layout: dict[str, object]) -> None:
    cast(dict[str, dict[str, object]], layout["consumed_inputs"])["python_pytorch"].pop(
        "versions_path"
    )


def _mutate_missing_consumed_row(layout: dict[str, object]) -> None:
    cast(dict[str, dict[str, object]], layout["consumed_inputs"]).pop("python_pytorch")


_ANCHOR_MUTATIONS: dict[str, Callable[[dict[str, object]], None]] = {
    "anchors-not-list": _mutate_anchors_not_list,
    "extra-row-key": _mutate_extra_row_key,
    "wrong-owner-engine": _set_anchor_field("owner", "engine:python_pytorch"),
    "wrong-owner-mismatch": _set_anchor_field("owner", "comparison_anchor:python_other"),
    "duplicate-anchor-id": _mutate_duplicate_anchor,
    "sibling-anchor-same-src": _mutate_sibling_anchor_same_src,
    "colliding-import-package": _set_anchor_field("import_package", "kamerton_jax"),
    "import-package-alias-mismatch": _set_anchor_field("import_package", "reported_alias"),
    "non-src-production-layout": _set_anchor_field(
        "production_root", "src/python/pytorch/alt_src/kamerton_pytorch"
    ),
    "colliding-shared-import": _set_anchor_field("import_package", "kamerton_python_shared"),
    "colliding-canonical-import": _set_anchor_field("import_package", "kamerton_canonical"),
    "colliding-dist-pep503-underscore": _set_anchor_field("distribution_name", "kamerton_jax"),
    "colliding-dist-pep503-case-dot": _set_anchor_field("distribution_name", "Kamerton..JAX"),
    "colliding-canonical-dist-pep503": _set_anchor_field("distribution_name", "Kamerton_Canonical"),
    "colliding-production-root": _set_anchor_field(
        "production_root", "src/python/jax/src/kamerton_jax"
    ),
    "colliding-source-parent": _set_anchor_field(
        "production_root", "src/python/jax/src/kamerton_pytorch"
    ),
    "colliding-shared-root": _set_anchor_field(
        "production_root", "src/python/shared/src/kamerton_pytorch"
    ),
    "overlapping-own-test-root": _set_anchor_field("test_root", "src/python/pytorch/src/tests"),
    "non-python-production-root": _set_anchor_field(
        "production_root", "src/rust/pytorch/src/kamerton_pytorch"
    ),
    "traversal-production-root": _set_anchor_field(
        "production_root", "src/python/../rust/pytorch/src/kamerton_pytorch"
    ),
    "missing-versions-path": _mutate_missing_versions_path,
    "missing-consumed-inputs-row": _mutate_missing_consumed_row,
}


def test_should_resolve_anchor_and_refuse_untracked_source_when_layout_is_valid(
    tmp_path: Path,
) -> None:
    # Given: a committed Git fixture declaring python_jax engine and python_pytorch anchor
    layout = _base_layout()
    _seed_anchor_repo(tmp_path, layout)
    git_bin = _git_executable()

    # When: validator and both closure readers run, then an untracked anchor source file appears
    anchors = validate_python_comparison_anchors(layout, registered_engine_ids=("python_jax",))
    smoke_anchor = smoke_python_inputs(tmp_path, "python_pytorch", layout, git_executable=git_bin)
    bench_anchor = benchmark_python_inputs(
        tmp_path, "python_pytorch", layout, git_executable=git_bin
    )
    smoke_engine = smoke_python_inputs(tmp_path, "python_jax", layout, git_executable=git_bin)
    bench_engine = benchmark_python_inputs(tmp_path, "python_jax", layout, git_executable=git_bin)
    untracked = tmp_path / "src/python/pytorch/src/kamerton_pytorch/untracked_probe.py"
    untracked.write_text("UNTRACKED = 1\n", encoding="utf-8")
    with pytest.raises(SourceInputError, match="uncommitted producer source"):
        smoke_python_inputs(tmp_path, "python_pytorch", layout, git_executable=git_bin)
    with pytest.raises(BenchmarkSourceError, match="uncommitted Python source file"):
        benchmark_python_inputs(tmp_path, "python_pytorch", layout, git_executable=git_bin)

    # Then: validator and readers agree on anchor identity, exact closures, and untracked refusal
    assert anchors == (
        PythonComparisonAnchor(
            anchor_id="python_pytorch",
            distribution_name="kamerton-pytorch",
            import_package="kamerton_pytorch",
            owner="comparison_anchor:python_pytorch",
            production_root="src/python/pytorch/src/kamerton_pytorch",
            requires_python=">=3.14,<3.15",
            test_root="src/python/pytorch/tests",
        ),
    )
    assert normalize_distribution_name("Kamerton..PyTorch_1") == "kamerton-pytorch-1"
    assert smoke_anchor == bench_anchor
    assert smoke_engine == bench_engine
    assert "src/python/pytorch/src/kamerton_pytorch/__init__.py" in smoke_anchor
    assert "src/python/pytorch/pyproject.toml" in smoke_anchor
    assert "src/python/jax/src/kamerton_jax/__init__.py" not in smoke_anchor
    assert "src/python/pytorch/src/kamerton_pytorch/__init__.py" not in smoke_engine


@pytest.mark.parametrize(
    "queried_id",
    [
        pytest.param("python_pytorch", id="query-anchor"),
        pytest.param("python_jax", id="query-engine"),
    ],
)
def test_should_refuse_planted_fake_engine_row_when_anchor_id_also_appears_in_engines(
    tmp_path: Path, queried_id: str
) -> None:
    # Given: a layout planting python_pytorch in BOTH engines[] and comparison_anchors[]
    layout = _base_layout()
    engines = cast(list[dict[str, object]], layout["engines"])
    engines.append(
        {
            "engine_id": "python_pytorch",
            "package": {
                "distribution_name": "kamerton-pytorch-fake",
                "import_package": "kamerton_pytorch_fake",
                "owner": "engine:python_pytorch",
                "production_root": "src/python/pytorch_fake/src/kamerton_pytorch_fake",
                "requires_python": ">=3.14,<3.15",
                "test_root": "src/python/pytorch_fake/tests",
            },
        }
    )
    _seed_anchor_repo(tmp_path, layout)
    git_bin = _git_executable()

    # When: validating anchors directly and resolving either producer against the colliding layout
    with pytest.raises(PythonLayoutError, match="comparison anchor"):
        validate_python_comparison_anchors(layout)
    with pytest.raises(PythonLayoutError, match="comparison anchor"):
        validate_python_comparison_anchors(
            _base_layout(), registered_engine_ids=("python_pytorch",)
        )
    with pytest.raises(SourceInputError, match="comparison anchor"):
        smoke_python_inputs(tmp_path, queried_id, layout, git_executable=git_bin)
    with pytest.raises(BenchmarkSourceError, match="comparison anchor"):
        benchmark_python_inputs(tmp_path, queried_id, layout, git_executable=git_bin)

    # Then: single-source validator and both readers fail closed on fake or registered engine IDs
    assert queried_id in {"python_pytorch", "python_jax"}


@pytest.mark.parametrize(
    ("production_root", "test_root"),
    [
        pytest.param(
            "src/python/jax/src/kamerton_pytorch",
            "src/python/pytorch/tests",
            id="sibling-prod-in-jax-split-tests",
        ),
        pytest.param(
            "src/python/jax/src/kamerton_pytorch",
            "src/python/jax/pytorch_tests",
            id="sibling-prod-and-tests-in-jax",
        ),
        pytest.param(
            "src/python/shared/src/kamerton_pytorch",
            "src/python/shared/tests",
            id="anchor-inside-shared-folder",
        ),
        pytest.param(
            "src/python/pytorch/src/kamerton_pytorch",
            "src/python/jax/pytorch_tests",
            id="tests-alone-in-jax-folder",
        ),
    ],
)
def test_should_refuse_foreign_or_split_project_folder_when_validator_and_readers_run(
    tmp_path: Path, production_root: str, test_root: str
) -> None:
    # Given: a joint layout placing anchor prod/test roots inside an engine or shared folder
    layout = _base_layout()
    _set_anchor_field("production_root", production_root)(layout)
    _set_anchor_field("test_root", test_root)(layout)
    _seed_anchor_repo(tmp_path, layout)
    git_bin = _git_executable()

    # When: the shared validator and both source-closure readers evaluate the mutated layout
    with pytest.raises(PythonLayoutError, match="comparison anchor") as layout_err:
        validate_python_comparison_anchors(layout)
    with pytest.raises(SourceInputError, match="comparison anchor") as smoke_err:
        smoke_python_inputs(tmp_path, "python_pytorch", layout, git_executable=git_bin)
    with pytest.raises(BenchmarkSourceError, match="comparison anchor") as bench_err:
        benchmark_python_inputs(tmp_path, "python_pytorch", layout, git_executable=git_bin)
    with pytest.raises(SourceInputError, match="comparison anchor") as jax_err:
        smoke_python_inputs(tmp_path, "python_jax", layout, git_executable=git_bin)

    # Then: validator and both source readers agree and refuse every foreign or split folder case
    for caught in (layout_err, smoke_err, bench_err, jax_err):
        assert str(caught.value)


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("anchors-not-list", id="anchors-not-list"),
        pytest.param("extra-row-key", id="extra-row-key"),
        pytest.param("wrong-owner-engine", id="wrong-owner-engine"),
        pytest.param("wrong-owner-mismatch", id="wrong-owner-mismatch"),
        pytest.param("duplicate-anchor-id", id="duplicate-anchor-id"),
        pytest.param("sibling-anchor-same-src", id="sibling-anchor-same-src"),
        pytest.param("colliding-import-package", id="colliding-import-package"),
        pytest.param("import-package-alias-mismatch", id="import-package-alias-mismatch"),
        pytest.param("non-src-production-layout", id="non-src-production-layout"),
        pytest.param("colliding-shared-import", id="colliding-shared-import"),
        pytest.param("colliding-canonical-import", id="colliding-canonical-import"),
        pytest.param("colliding-dist-pep503-underscore", id="colliding-dist-pep503-underscore"),
        pytest.param("colliding-dist-pep503-case-dot", id="colliding-dist-pep503-case-dot"),
        pytest.param("colliding-canonical-dist-pep503", id="colliding-canonical-dist-pep503"),
        pytest.param("colliding-production-root", id="colliding-production-root"),
        pytest.param("colliding-source-parent", id="colliding-source-parent"),
        pytest.param("colliding-shared-root", id="colliding-shared-root"),
        pytest.param("overlapping-own-test-root", id="overlapping-own-test-root"),
        pytest.param("non-python-production-root", id="non-python-production-root"),
        pytest.param("traversal-production-root", id="traversal-production-root"),
        pytest.param("missing-versions-path", id="missing-versions-path"),
        pytest.param("missing-consumed-inputs-row", id="missing-consumed-inputs-row"),
    ],
)
def test_should_refuse_malformed_or_colliding_anchor_when_layout_violates_contract(
    tmp_path: Path, mutation: str
) -> None:
    # Given: a valid comparison_anchors layout mutated with one schema or collision violation
    layout = _base_layout()
    _ANCHOR_MUTATIONS[mutation](layout)
    _seed_anchor_repo(tmp_path, layout)
    git_bin = _git_executable()

    # When: shared validator (for layout errors) and both source-closure readers evaluate the layout
    if mutation not in {"missing-versions-path", "missing-consumed-inputs-row"}:
        with pytest.raises(PythonLayoutError):
            validate_python_comparison_anchors(layout)
    with pytest.raises(SourceInputError) as smoke_err:
        smoke_python_inputs(tmp_path, "python_pytorch", layout, git_executable=git_bin)
    with pytest.raises(BenchmarkSourceError) as bench_err:
        benchmark_python_inputs(tmp_path, "python_pytorch", layout, git_executable=git_bin)

    # Then: validator and both source readers fail closed with non-empty diagnostic errors
    assert str(smoke_err.value) and str(bench_err.value)
