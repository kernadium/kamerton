"""Behavior of the ARCH-001 edge matrix and the single edge-to-rule decision."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality.architecture_edges.architecture_edges_model import (
    KIND_ENGINE,
    KIND_EXTERNAL,
    KIND_ROLE,
    KIND_SHARED,
    KIND_STANDARD_LIBRARY,
    KIND_UNCLASSIFIED,
    RULE_ADAPTER_BOUNDARY,
    RULE_ENGINE_IMPORT,
    RULE_ENGINE_OPTIM,
    RULE_EXCEPTION_SCOPE,
    RULE_FORBIDDEN,
    RULE_STANDARD_LIBRARY,
    RULE_UNCLASSIFIED,
    ArchitectureEdgeError,
    DependencyMatrix,
    DependencyTarget,
    NamedException,
    SharedPackage,
    SourceEdge,
    UnitContext,
    _exception_applies,
    evaluate_edge,
    load_dependency_matrix,
)
from kamerton_quality.gate_registry import load_json_object

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_DECISION = load_json_object(_REPOSITORY_ROOT / "spec/decisions/ARCH-001.json")
_SHARED = {
    "optimizer": SharedPackage("Kamerton.OptimizerSupport"),
    "runner_support": SharedPackage("Kamerton.RunnerSupport", frozenset({"dotnet_educational"})),
    "kamerton_canonical": SharedPackage(
        "kamerton_canonical", designated_modules=frozenset({"kamerton_canonical.errors"})
    ),
}


def _matrix() -> DependencyMatrix:
    return load_dependency_matrix(_DECISION)


def _unit(projection: str = "csharp_dotnet", families: frozenset[str] = frozenset()) -> UnitContext:
    return UnitContext("fixture", projection, "dotnet_educational", families, _SHARED)


def _rule(source: str, target: DependencyTarget, unit: UnitContext | None = None) -> str | None:
    edge = SourceEdge("fixture/source", 7, source, target)
    finding = evaluate_edge(_matrix(), unit or _unit(), edge)
    return None if finding is None else finding.rule_id


@pytest.mark.parametrize(
    ("unit", "source", "target", "expected"),
    (
        pytest.param(
            UnitContext("canonical_reference", "python", None, frozenset(), {}),
            "diagnostics",
            "tensorpack",
            None,
            id="canonical-backend-free-package",
        ),
        pytest.param(
            _unit(), "diagnostics", "tensorpack", RULE_FORBIDDEN, id="engine-facade-still-refused"
        ),
        pytest.param(
            UnitContext("canonical_reference", "python", None, frozenset(), {}),
            "diagnostics",
            "runner",
            RULE_FORBIDDEN,
            id="canonical-runner-refused",
        ),
        pytest.param(
            UnitContext("canonical_reference", "python", None, frozenset(), {}),
            "kernels",
            "optimizer",
            RULE_FORBIDDEN,
            id="canonical-optimizer-refused",
        ),
    ),
)
def test_should_admit_only_canonical_tensorpack_when_diagnostics_packages_are_checked(
    unit: UnitContext, source: str, target: str, expected: str | None
) -> None:
    # Given: the canonical package allowance, not an engine port-matrix exception.
    dependency = DependencyTarget(KIND_ROLE, "package", target)
    # When: The shared edge decision evaluates the exact unit and target.
    result = _rule(source, dependency, unit)
    # Then: Engine and implementation-boundary refusals remain unchanged.
    assert result == expected


def test_should_read_exact_rows_categories_and_codecs_when_arch_001_is_loaded() -> None:
    # Given: the repository's protected ARCH-001 decision
    # When: its allowed-edge matrix is loaded
    matrix = _matrix()
    # Then: rows, qualified categories, must-nots and the named codec match the decision text
    assert matrix.facades[0] == "configuration"
    assert matrix.rows["configuration"].standard_library_only
    assert matrix.rows["kernels"].qualified_roles == frozenset({"configuration", "backend_adapter"})
    assert matrix.rows["engine"].allowed_roles == frozenset(
        {"configuration", "random_number_generation", "data_type", "tensorpack", "kernels"}
    )
    assert "engine" not in matrix.rows["optimizer"].allowed_roles
    assert matrix.rows["backend_adapter"].must_not == frozenset(
        {"runner", "benchmark_conformance_harness"}
    )
    assert matrix.codecs[0].owners == frozenset({"configuration"})
    assert matrix.codecs[0].projections == frozenset({"rust", "mojo"})


def test_should_fail_closed_when_a_row_names_an_unknown_category() -> None:
    # Given: a decision whose kernels row names a dependency category the checker cannot map
    decision = cast(dict[str, Any], copy.deepcopy(dict(_DECISION)))
    rows = decision["normative_value"]["allowed_dependency_edges"]
    next(row for row in rows if row["owner"] == "kernels")["may_depend_on"].append("anything")
    # When: the matrix is loaded
    # Then: loading refuses instead of guessing an edge
    with pytest.raises(ArchitectureEdgeError, match="unknown dependency anything"):
        load_dependency_matrix(decision)


@pytest.mark.parametrize(
    ("source", "target", "expected"),
    [
        pytest.param(
            "kernels",
            DependencyTarget(KIND_ROLE, "r", "runner"),
            RULE_FORBIDDEN,
            id="kernels-runner",
        ),
        pytest.param(
            "engine",
            DependencyTarget(KIND_ROLE, "o", "optimizer"),
            RULE_ENGINE_OPTIM,
            id="engine-optimizer",
        ),
        pytest.param(
            "optimizer",
            DependencyTarget(KIND_ROLE, "e", "engine"),
            RULE_ENGINE_OPTIM,
            id="optimizer-engine",
        ),
        pytest.param(
            "backend_adapter",
            DependencyTarget(KIND_ROLE, "r", "runner"),
            RULE_ADAPTER_BOUNDARY,
            id="adapter-runner",
        ),
        pytest.param(
            "engine",
            DependencyTarget(KIND_ROLE, "a", "backend_adapter"),
            RULE_FORBIDDEN,
            id="engine-adapter",
        ),
        pytest.param(
            "kernels",
            DependencyTarget(KIND_ROLE, "c", "configuration"),
            None,
            id="kernels-configuration-qualified",
        ),
        pytest.param(
            "kernels",
            DependencyTarget(KIND_ROLE, "a", "backend_adapter"),
            None,
            id="kernels-adapter-qualified",
        ),
        pytest.param(
            "runner", DependencyTarget(KIND_ROLE, "o", "optimizer"), None, id="runner-optimizer"
        ),
        pytest.param(
            "configuration",
            DependencyTarget(KIND_EXTERNAL, "numpy"),
            RULE_STANDARD_LIBRARY,
            id="configuration-external",
        ),
        pytest.param(
            "engine",
            DependencyTarget(KIND_EXTERNAL, "numpy"),
            None,
            id="engine-external-unadjudicated",
        ),
        pytest.param(
            "random_number_generation",
            DependencyTarget(KIND_STANDARD_LIBRARY, "math"),
            None,
            id="random_number_generation-standard-library",
        ),
        pytest.param(
            "engine",
            DependencyTarget(KIND_ENGINE, "other"),
            RULE_ENGINE_IMPORT,
            id="engine-package",
        ),
        pytest.param(
            "runner", DependencyTarget(KIND_UNCLASSIFIED, "x"), RULE_UNCLASSIFIED, id="unclassified"
        ),
        pytest.param(
            "runner",
            DependencyTarget(KIND_ROLE, "p", "composition_root"),
            RULE_UNCLASSIFIED,
            id="package-root",
        ),
        pytest.param(
            "shared:contracts",
            DependencyTarget(KIND_ROLE, "k", "kernels"),
            RULE_ENGINE_IMPORT,
            id="shared-engine-role",
        ),
        pytest.param(
            "runner",
            DependencyTarget(KIND_SHARED, "s", "runner_support"),
            None,
            id="runner-support-runner",
        ),
        pytest.param(
            "kernels",
            DependencyTarget(KIND_SHARED, "s", "runner_support"),
            RULE_EXCEPTION_SCOPE,
            id="runner-support-kernels",
        ),
        pytest.param(
            "optimizer",
            DependencyTarget(KIND_SHARED, "kamerton_canonical.errors", "kamerton_canonical"),
            None,
            id="designated-shared",
        ),
        pytest.param(
            "optimizer",
            DependencyTarget(KIND_SHARED, "kamerton_canonical.engine", "kamerton_canonical"),
            RULE_EXCEPTION_SCOPE,
            id="undesignated-shared",
        ),
        pytest.param(
            "optimizer",
            DependencyTarget(KIND_SHARED, "s", "unrecorded"),
            RULE_UNCLASSIFIED,
            id="unrecorded-shared",
        ),
        pytest.param(
            "optimizer",
            DependencyTarget(KIND_SHARED, "s", "optimizer"),
            None,
            id="declared-shared-optimizer",
        ),
        pytest.param(
            "shared:optimizer",
            DependencyTarget(KIND_ROLE, "k", "kernels"),
            RULE_ENGINE_IMPORT,
            id="shared-optimizer-cannot-import-engine-kernels",
        ),
        pytest.param(
            "shared:optimizer",
            DependencyTarget(KIND_ENGINE, "other"),
            RULE_ENGINE_IMPORT,
            id="shared-optimizer-cannot-import-engine",
        ),
    ],
)
def test_should_return_the_matrix_rule_when_an_edge_is_evaluated(
    source: str, target: DependencyTarget, expected: str | None
) -> None:
    # Given: one classified edge of a .NET unit
    unit = _unit()
    # When: the edge is evaluated against the protected matrix
    observed = _rule(source, target, unit)
    # Then: exactly the expected rule applies
    assert observed == expected


def test_should_admit_the_codec_only_for_its_owner_when_projections_differ() -> None:
    # Given: ryu-js imports from Rust configuration/random_number_generation and C# configuration.
    codec = DependencyTarget(KIND_EXTERNAL, "ryu_js")
    rust = _unit("rust")
    # When: each edge is evaluated
    observed = (
        _rule("configuration", codec, rust),
        _rule("random_number_generation", codec, rust),
        _rule("configuration", codec),
    )
    # Then: only the Rust configuration owner is admitted
    assert observed == (None, RULE_EXCEPTION_SCOPE, RULE_EXCEPTION_SCOPE)


@pytest.mark.parametrize(
    ("projection", "owner", "expected"),
    [
        ("rust", "shared:kamerton-contracts", None),
        ("mojo", "configuration", None),
        ("rust", "configuration", RULE_EXCEPTION_SCOPE),
        ("mojo", "shared:kamerton-contracts", RULE_EXCEPTION_SCOPE),
        ("rust", "random_number_generation", RULE_EXCEPTION_SCOPE),
    ],
    ids=[
        "rust-contracts",
        "mojo-configuration",
        "rust-configuration",
        "mojo-contracts",
        "rust-random_number_generation",
    ],
)
def test_should_enforce_exact_codec_edge_pairs_when_projection_permissions_differ(
    projection: str, owner: str, expected: str | None
) -> None:
    # Given: prospective Rust contracts ownership and unchanged Mojo configuration ownership.
    decision = cast(dict[str, Any], copy.deepcopy(dict(_DECISION)))
    codec = decision["normative_value"]["allowed_external_codecs"][0]
    codec["permitted_owners"] = ["configuration", "shared:kamerton-contracts"]
    codec["dependency_edge"]["from_owner"] = "shared:kamerton-contracts"
    matrix = load_dependency_matrix(decision)
    edge = SourceEdge("fixture/source", 7, owner, DependencyTarget(KIND_EXTERNAL, "ryu_js"))
    # When: the same existing reader evaluates each allowed, crossed or nonowner pair.
    finding = evaluate_edge(matrix, _unit(projection), edge)
    # Then: the union of projections and owners cannot manufacture another permission.
    assert (None if finding is None else finding.rule_id) == expected


@pytest.mark.parametrize(
    "mutation",
    ["missing_mojo", "wrong_package", "undeclared_owner"],
    ids=["missing-mojo", "wrong-package", "undeclared-owner"],
)
def test_should_refuse_codec_scope_when_precise_edge_record_is_inconsistent(mutation: str) -> None:
    # Given: an existing precise codec row with one missing or inconsistent binding.
    decision = cast(dict[str, Any], copy.deepcopy(dict(_DECISION)))
    codec = decision["normative_value"]["allowed_external_codecs"][0]
    if mutation == "missing_mojo":
        del codec["mojo_dependency_edge"]
    elif mutation == "wrong_package":
        codec["dependency_edge"]["to"] = "external_codec:unselected:1.0"
    else:
        codec["dependency_edge"]["from_owner"] = "engine"
    # When: the same existing reader derives permissions from the incomplete record.
    # Then: a missing precise pair never falls back to the Cartesian owner/projection union.
    with pytest.raises(ArchitectureEdgeError, match="codec edge"):
        load_dependency_matrix(decision)


def test_should_admit_the_adapter_device_port_only_when_the_consumer_is_bound() -> None:
    # Given: an adapter-to-optimizer edge in a Python unit with and without the bound Triton family
    target = DependencyTarget(KIND_ROLE, "optimizer", "optimizer")
    bound = _unit("python", frozenset({"python_triton"}))
    unbound = _unit("python")
    # When: the edge is evaluated in both units
    observed = (
        _rule("backend_adapter", target, bound),
        _rule("backend_adapter", target, unbound),
    )
    # Then: only the bound consumer's named exception admits it
    assert observed == (None, RULE_FORBIDDEN)


def test_should_admit_an_owner_token_unqualified_when_a_row_names_the_whole_adapter() -> None:
    # Given: a decision whose runner row names the whole backend adapter
    decision = cast(dict[str, Any], copy.deepcopy(dict(_DECISION)))
    rows = decision["normative_value"]["allowed_dependency_edges"]
    next(row for row in rows if row["owner"] == "runner")["may_depend_on"].append("backend_adapter")
    # When: the matrix is loaded and a runner-to-adapter edge is evaluated
    matrix = load_dependency_matrix(decision)
    edge = SourceEdge(
        "fixture/runner", 3, "runner", DependencyTarget(KIND_ROLE, "a", "backend_adapter")
    )
    finding = evaluate_edge(matrix, _unit(), edge)
    # Then: the edge is admitted as a whole-owner dependency, not a qualified category
    assert finding is None
    assert "backend_adapter" in matrix.rows["runner"].allowed_roles
    assert "backend_adapter" not in matrix.rows["runner"].qualified_roles


@pytest.mark.parametrize(
    ("owner", "mutation", "match"),
    (
        pytest.param("optimizer", "stale-key", "unknown fields", id="unknown-scope-key"),
        pytest.param("optimizer", "unknown-key", "unknown fields", id="unknown-field"),
        pytest.param("optimizer", "missing-family", "consumer_family_ids", id="missing-family"),
        pytest.param("optimizer", "empty-family", "nonempty string array", id="empty-family"),
        pytest.param("runner", "missing-engine", "consumer_engine_ids", id="missing-engine"),
        pytest.param("runner", "empty-engine", "nonempty string array", id="empty-engine"),
        pytest.param("optimizer", "unknown-pointer", "unknown scope pointer", id="unknown-pointer"),
        pytest.param(
            "configuration",
            "selector-on-wide",
            "forbids consumer selectors",
            id="selector-on-projection-wide",
        ),
    ),
)
def test_should_fail_closed_when_named_exception_scope_keys_or_pointer_drift(
    owner: str, mutation: str, match: str
) -> None:
    # Given: a copy of ARCH-001 with one stale, unknown, empty, or mismatched exception scope.
    decision = cast(dict[str, Any], copy.deepcopy(dict(_DECISION)))
    rows = decision["normative_value"]["allowed_dependency_edges"]
    exception = next(row for row in rows if row["owner"] == owner)[
        "named_projection_scoped_exceptions"
    ][0]
    if mutation == "stale-key":
        exception["consumer_migration_family_ids"] = exception.pop("consumer_family_ids")
    elif mutation == "unknown-key":
        exception["unexpected_scope"] = ["python_triton"]
    elif mutation == "missing-family":
        exception.pop("consumer_family_ids")
    elif mutation == "empty-family":
        exception["consumer_family_ids"] = []
    elif mutation == "missing-engine":
        exception.pop("consumer_engine_ids")
    elif mutation == "empty-engine":
        exception["consumer_engine_ids"] = []
    elif mutation == "unknown-pointer":
        exception["registry_pointer"] = "/normative_value/unrecognized_scope/0"
    else:
        exception["consumer_family_ids"] = ["rust_educational"]
    # When: the allowed-edge matrix loads the drifted exception row.
    # Then: loading fails closed instead of widening the exception to the whole projection.
    with pytest.raises(ArchitectureEdgeError, match=match):
        load_dependency_matrix(decision)


def test_should_distinguish_projection_wide_and_unscoped_exceptions_when_evaluated() -> None:
    # Given: loaded projection-wide rows and a synthetic unscoped row (projection_wide=False).
    matrix = _matrix()
    codec_exceptions = matrix.rows["configuration"].exceptions
    binary32_exceptions = matrix.rows["random_number_generation"].exceptions
    unscoped = NamedException(
        dependency="consumer_owned_optimizer_device_port",
        projection_id="python",
        engine_ids=frozenset(),
        family_ids=frozenset(),
        registry_pointer="/normative_value/optimizer_device_ports/consumers/4",
    )
    python_unit = _unit("python", frozenset({"python_triton"}))
    rust_unit = _unit("rust")
    # When: deliberately projection-wide and fail-closed unscoped exceptions are evaluated.
    # Then: only deliberately projection-wide exceptions apply without engine or family selectors.
    assert all(item.projection_wide for item in (*codec_exceptions, *binary32_exceptions))
    assert _exception_applies(codec_exceptions[0], rust_unit) is True
    assert _exception_applies(binary32_exceptions[0], python_unit) is True
    assert _exception_applies(unscoped, python_unit) is False
