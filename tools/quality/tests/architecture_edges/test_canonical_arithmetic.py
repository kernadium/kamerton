"""The narrow arithmetic exception within the general standard-library rule."""

import copy
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality.architecture_edges.architecture_edges_julia_contracts import (
    _semantic_leaf_guard,
)
from kamerton_quality.architecture_edges.architecture_edges_model import (
    KIND_EXTERNAL,
    KIND_ROLE,
    KIND_STANDARD_LIBRARY,
    RULE_FORBIDDEN,
    RULE_STANDARD_LIBRARY,
    ArchitectureEdgeError,
    DependencyTarget,
    SourceEdge,
    UnitContext,
    evaluate_edge,
    load_dependency_matrix,
)
from kamerton_quality.gate_registry import load_json_object

_ROOT = Path(__file__).resolve().parents[4]
_DECISION = load_json_object(_ROOT / "spec/decisions/ARCH-001.json")
_CANONICAL = UnitContext("canonical_reference", "python", None, frozenset(), {})
_LEAF = "kamerton_canonical.data_type.binary32"
_LEAF_PATH = "canonical-reference/src/kamerton_canonical/data_type/binary32.py"


@pytest.mark.parametrize(
    ("unit", "source", "module", "role", "expected"),
    (
        pytest.param(
            _CANONICAL,
            "random_number_generation",
            _LEAF,
            "data_type",
            None,
            id="exact-canonical-leaf",
        ),
        pytest.param(
            _CANONICAL,
            "random_number_generation",
            "kamerton_canonical.data_type",
            "data_type",
            RULE_FORBIDDEN,
            id="whole-package-refused",
        ),
        pytest.param(
            _CANONICAL,
            "random_number_generation",
            "kamerton_canonical.data_type.errors",
            "data_type",
            RULE_FORBIDDEN,
            id="other-leaf-refused",
        ),
        pytest.param(
            _CANONICAL,
            "configuration",
            _LEAF,
            "data_type",
            RULE_FORBIDDEN,
            id="foreign-owner-refused",
        ),
        pytest.param(
            UnitContext("python_triton", "python", "python_triton", frozenset(), {}),
            "random_number_generation",
            _LEAF,
            "data_type",
            RULE_FORBIDDEN,
            id="engine-not-canonical",
        ),
    ),
)
def test_should_admit_only_the_recorded_leaf_when_a_project_edge_is_checked(
    unit: UnitContext, source: str, module: str, role: str, expected: str | None
) -> None:
    # Given: the amended matrix and one exact or adjacent project dependency.
    matrix = load_dependency_matrix(_DECISION)
    edge = SourceEdge("fixture.py", 1, source, DependencyTarget(KIND_ROLE, module, role))
    # When: the real common edge evaluator handles the candidate.
    finding = evaluate_edge(matrix, unit, edge)
    # Then: only the canonical RNG-to-one-leaf exception exists, never a category-wide permission.
    assert (None if finding is None else finding.rule_id) == expected


@pytest.mark.parametrize(
    ("path", "source", "kind", "module", "expected"),
    (
        pytest.param(
            "fixture.py",
            "random_number_generation",
            KIND_STANDARD_LIBRARY,
            "math",
            None,
            id="standard-library",
        ),
        pytest.param(
            "fixture.py",
            "random_number_generation",
            KIND_EXTERNAL,
            "mpmath",
            None,
            id="pinned-mpmath",
        ),
        pytest.param(
            "fixture.py",
            "random_number_generation",
            KIND_EXTERNAL,
            "numpy",
            RULE_STANDARD_LIBRARY,
            id="rng-heavy-external-refused",
        ),
        pytest.param(
            _LEAF_PATH,
            "data_type",
            KIND_EXTERNAL,
            "numpy",
            RULE_STANDARD_LIBRARY,
            id="arithmetic-heavy-external-refused",
        ),
        pytest.param(
            _LEAF_PATH,
            "data_type",
            KIND_EXTERNAL,
            "mpmath",
            None,
            id="exact-leaf-pinned-mpmath",
        ),
        pytest.param(
            _LEAF_PATH,
            "configuration",
            KIND_EXTERNAL,
            "mpmath",
            RULE_STANDARD_LIBRARY,
            id="arithmetic-path-foreign-owner-refused",
        ),
        pytest.param(
            "fixture.py",
            "configuration",
            KIND_EXTERNAL,
            "numpy",
            RULE_STANDARD_LIBRARY,
            id="configuration-external-refused",
        ),
        pytest.param(
            "fixture.py",
            "data_type",
            KIND_EXTERNAL,
            "mpmath",
            RULE_STANDARD_LIBRARY,
            id="other-data-type-leaf-mpmath-refused",
        ),
        pytest.param(
            "fixture.py",
            "configuration",
            KIND_EXTERNAL,
            "rfc8785",
            RULE_STANDARD_LIBRARY,
            id="configuration-rfc8785-debt-retained",
        ),
        pytest.param(
            "fixture.py",
            "data_type",
            KIND_EXTERNAL,
            "numpy",
            RULE_STANDARD_LIBRARY,
            id="data-type-numpy-debt-retained",
        ),
    ),
)
def test_should_keep_the_narrow_exception_when_standard_library_edges_are_checked(
    path: str, source: str, kind: str, module: str, expected: str | None
) -> None:
    # Given: the exact exception within the unchanged general standard-library rule.
    edge = SourceEdge(path, 1, source, DependencyTarget(kind, module))
    # When: actual external and standard-library cases pass through the common evaluator.
    finding = evaluate_edge(load_dependency_matrix(_DECISION), _CANONICAL, edge)
    # Then: only canonical RNG/arithmetic admits pinned mpmath, never unrelated external debt.
    assert (None if finding is None else finding.rule_id) == expected


@pytest.mark.parametrize(
    "defect",
    ("old-token", "module", "version", "owner", "missing"),
    ids=(
        "unapproved-project-only-token",
        "foreign-module",
        "unpinned-version",
        "foreign-row",
        "missing-descriptor",
    ),
)
def test_should_refuse_a_changed_boundary_when_its_closed_policy_is_loaded(defect: str) -> None:
    # Given: one adjacent corruption of the ordinary candidate descriptor or owning matrix row.
    decision = cast(dict[str, Any], copy.deepcopy(dict(_DECISION)))
    value = decision["normative_value"]
    row = next(
        item
        for item in value["allowed_dependency_edges"]
        if item["owner"] == "random_number_generation"
    )
    if defect == "old-token":
        row["may_depend_on"] = ["no_other_project"]
    elif defect == "owner":
        row["named_projection_scoped_exceptions"] = []
    elif defect == "missing":
        del value["canonical_reference_binary32_boundary"]
    else:
        key = "module" if defect == "module" else "external_version"
        value["canonical_reference_binary32_boundary"][key] = "foreign"
    # When: the actual matrix reader processes the malformed policy.
    # Then: it fails closed rather than broadening the leaf or deleting the external ban.
    with pytest.raises(ArchitectureEdgeError):
        load_dependency_matrix(decision)


@pytest.mark.parametrize(
    "projection",
    (
        pytest.param("python", id="python"),
        pytest.param("julia", id="julia"),
        pytest.param("rust", id="rust"),
        pytest.param("cpp", id="cpp"),
        pytest.param("csharp_dotnet", id="dotnet"),
        pytest.param("mojo", id="mojo"),
    ),
)
@pytest.mark.parametrize(
    "owner",
    (
        pytest.param("configuration", id="configuration"),
        pytest.param("random_number_generation", id="rng"),
        pytest.param("data_type", id="data-type"),
    ),
)
def test_should_preserve_the_general_ban_when_a_foreign_unit_imports_mpmath(
    projection: str, owner: str
) -> None:
    # Given: every scanner's shared role evaluator outside the one canonical unit.
    unit = UnitContext("foreign", projection, None, frozenset(), {})
    edge = SourceEdge(_LEAF_PATH, 1, owner, DependencyTarget(KIND_EXTERNAL, "mpmath"))
    # When: even the exact arithmetic filename is presented from a foreign unit.
    finding = evaluate_edge(load_dependency_matrix(_DECISION), unit, edge)
    # Then: the exception never removes any projection's general external dependency ban.
    assert finding is not None and finding.rule_id == RULE_STANDARD_LIBRARY


def test_should_keep_closed_julia_semantics_when_the_canonical_exception_is_present() -> None:
    # Given: Julia's separate closed semantic-leaf designation, not the generic role row.
    # When: its actual parser inspects an ordinary standard import and an unrelated package.
    allowed = _semantic_leaf_guard("import", "using Base")
    refused = _semantic_leaf_guard("import", "using ForwardDiff")
    # Then: it does not silently weaken the independent closed Julia leaf rule.
    assert not allowed
    assert refused
