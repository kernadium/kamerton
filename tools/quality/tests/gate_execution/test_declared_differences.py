"""An approved row's declared argument differences are the only ones its reuse accepts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from kamerton_quality import gate_registry
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.gate_execution import GateRow
from kamerton_quality.gate_registry import (
    CoveredTests,
    GateRecording,
    RegistryError,
    load_quality_components,
    run_registered_gates,
)

from tools.quality.tests.gate_execution.test_gate_registry import _reuse_repository

_MOJO_COMPILED = "src/mojo/tests/max_gpu/compiled"


def _registered(
    root: Path, component_id: str, coverage_id: str, test_index: int = 0
) -> tuple[list[str], list[str]]:
    """The registered ordinary test row and its covered coverage row, as the fixture copies them."""
    components = load_quality_components(root / "spec/quality-gates.json", root)
    ordinary = next(item for item in components if item.component_id == component_id)
    execution = json.loads((root / "spec/decisions/COV-001.json").read_bytes())["execution"]
    covered = next(row for row in execution["commands"] if row["id"] == coverage_id)
    return list(ordinary.gates["test"][test_index]), list(covered["argv"])


def _proof(coverage_id: str, argv: list[str]) -> Mapping[str, object]:
    return {
        "commands": [{"argv": argv, "id": coverage_id, "observed_exit": 0}],
        "coverage_input_sha256": "a" * 64,
    }


@pytest.mark.parametrize(
    ("target", "mutation"),
    (
        pytest.param(
            ("quality_tools", 0, "python_quality_coverage_run"), "none", id="quality-declared"
        ),
        pytest.param(
            ("smoke_harness", 1, "python_harness_coverage_run"),
            "none",
            id="smoke-harness-declared",
        ),
        pytest.param(("python_jax", 0, "python_jax_coverage_run"), "none", id="jax-exact"),
        pytest.param(("python_iree", 0, "python_iree_coverage_run"), "none", id="iree-exact"),
        pytest.param(
            ("quality_tools", 0, "python_quality_coverage_run"),
            "covered_extra",
            id="undeclared-path",
        ),
        pytest.param(
            ("quality_tools", 0, "python_quality_coverage_run"),
            "declared_absent",
            id="declared-absent",
        ),
        pytest.param(
            ("smoke_harness", 1, "python_harness_coverage_run"),
            "ordinary_extra",
            id="smoke-harness-undeclared-filter",
        ),
        pytest.param(
            ("smoke_harness", 1, "python_harness_coverage_run"),
            "ordinary_declared_absent",
            id="smoke-harness-declared-absent",
        ),
        pytest.param(
            ("python_jax", 0, "python_jax_coverage_run"),
            "ordinary_extra",
            id="undeclared-filter",
        ),
        pytest.param(("python_jax", 0, "python_jax_coverage_run"), "config", id="jax-config"),
    ),
)
def test_should_accept_only_declared_differences_when_an_approved_row_reuses_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: tuple[str, int, str],
    mutation: str,
) -> None:
    # Given: the registered rows and any entry-specific declared argument differences.
    component_id, test_index, coverage_id = target
    root = _reuse_repository(tmp_path, monkeypatch)
    ordinary, covered = _registered(root, component_id, coverage_id, test_index)
    if mutation == "covered_extra":
        covered.insert(-1, "tools/test-harness/tests")
    elif mutation == "declared_absent":
        covered.remove(_MOJO_COMPILED)
    elif mutation == "ordinary_declared_absent":
        ordinary.remove("not coverage_bound_dotnet_educational_train")
        ordinary.remove("-m")
    elif mutation == "ordinary_extra":
        ordinary.extend(["-k", "only_one"])
    elif mutation == "config":
        covered.remove("-c")
        covered.remove("src/python/jax/pyproject.toml")
    # When: the existing matcher compares the ordinary row with the covered observation.
    try:
        reused = coverage_observations.reuse_observation(
            _proof(coverage_id, covered), tuple(ordinary), coverage_id, repository_root=root
        )
        outcome = str(reused["disposition"])
    except RegistryError as error:
        outcome = str(error)
    # Then: only the exact or declared form reuses; any other difference, or a declared one that
    # is not there, refuses reuse.
    assert outcome == (
        "reused_successful_coverage"
        if mutation == "none"
        else "coverage test reuse scope or configuration differs"
    )


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        pytest.param("missing", "missing or unsuccessful", id="missing"),
        pytest.param("failed", "missing or unsuccessful", id="failed"),
        pytest.param("duplicate", "missing or unsuccessful", id="duplicate"),
        pytest.param("direct_coverage", "scope or configuration differs", id="direct-coverage"),
    ],
)
def test_should_refuse_dotnet_direct_coverage_and_invalid_observations_when_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str, expected: str
) -> None:
    # Given: the registered ordinary .NET VSTest row and its exact direct-coverage msbuild row.
    root = _reuse_repository(tmp_path, monkeypatch)
    components = load_quality_components(root / "spec/quality-gates.json", root)
    dotnet = next(item for item in components if item.component_id == "dotnet_educational")
    decision = json.loads((root / "spec/decisions/COV-001.json").read_bytes())
    merge_rows = decision["execution"]["dotnet_coverlet_merge_commands"]["commands"]
    covered = next(row for row in merge_rows if row["id"] == "dotnet_coverlet_educational_json")
    rows = [{"id": covered["id"], "argv": list(covered["argv"]), "observed_exit": 0}]
    if mutation == "missing":
        rows.clear()
    elif mutation == "failed":
        rows[0]["observed_exit"] = 1
    elif mutation == "duplicate":
        rows.append(rows[0])
    # When: reuse admission evaluates the ordinary VSTest row against that observation.
    with pytest.raises(RegistryError, match=expected) as caught:
        coverage_observations.reuse_observation(
            {"commands": rows}, dotnet.gates["test"][0], covered["id"], repository_root=root
        )
    # Then: invalid observations fail admission, and exact .NET direct coverage never reuses.
    assert "coverage test reuse" in str(caught.value)


def _mutate_pytest_scope(root: Path, command: list[str], mutation: str) -> None:
    if mutation == "executable":
        other = root / ".venv/bin/other"
        other.write_bytes((root / ".venv/bin/python").read_bytes())
        command[command.index(".venv/bin/python")] = ".venv/bin/other"
    elif mutation == "warning":
        command[command.index("error")] = "default"
    elif mutation == "test_root":
        command[-1] = "different/witnesses"
    elif mutation == "filter":
        command.extend(["-k", "only_one"])
    elif mutation == "pin":
        command[command.index("OPENBLAS_CORETYPE=Haswell")] = "OPENBLAS_CORETYPE=SkylakeX"
    elif mutation == "path_order":
        index = next(
            index for index, token in enumerate(command) if token.startswith("PYTHONPATH=")
        )
        command[index] = "PYTHONPATH=tools/quality/src:canonical-reference/src"
    elif mutation == "unset":
        command.remove("PYTHONUTF8=1")
        command[1:1] = ["-u", "PYTHONUTF8"]


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("none", id="exact"),
        pytest.param("executable", id="executable"),
        pytest.param("warning", id="warning"),
        pytest.param("test_root", id="test_root"),
        pytest.param("filter", id="filter"),
        pytest.param("pin", id="pin"),
        pytest.param("path_order", id="path_order"),
        pytest.param("unset", id="unset"),
        pytest.param("argv_shape", id="argv_shape"),
        pytest.param("exit_bool", id="exit_bool"),
        pytest.param("exit_nonzero", id="exit_nonzero"),
        pytest.param("commands_empty", id="commands_empty"),
    ],
)
def test_should_require_exact_pytest_configuration_when_coverage_is_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    # Given: an explicit draft-aligned fake canonical observation and actual registered argv.
    root = _reuse_repository(tmp_path, monkeypatch)
    components = load_quality_components(root / "spec/quality-gates.json", root)
    canonical = next(item for item in components if item.component_id == "canonical_reference")
    command = list(canonical.gates["test"][0])
    execution = json.loads((root / "spec/decisions/COV-001.json").read_bytes())["execution"]
    covered = next(row for row in execution["commands"] if row["id"] == "python_coverage_run")
    row: dict[str, object] = {"argv": covered["argv"], "id": covered["id"], "observed_exit": 0}
    _mutate_pytest_scope(root, command, mutation)
    if mutation == "argv_shape":
        row["argv"] = "pytest"
    elif mutation == "exit_bool":
        row["observed_exit"] = False
    elif mutation == "exit_nonzero":
        row["observed_exit"] = 1
    rows = [] if mutation == "commands_empty" else [row]
    proof: dict[str, object] = {"commands": rows, "coverage_input_sha256": "a" * 64}
    # When: admission compares effective env, selected executable and the whole pytest scope.
    if mutation == "none":
        result = coverage_observations.reuse_observation(
            proof, tuple(command), "python_coverage_run", repository_root=root
        )
    else:
        with pytest.raises(RegistryError, match="coverage test reuse"):
            coverage_observations.reuse_observation(
                proof, tuple(command), "python_coverage_run", repository_root=root
            )
        result = None
    # Then: only an exact successful observation is reusable; no adjacent drift is ignored.
    assert (result is not None) == (mutation == "none")


@pytest.mark.parametrize("declared", (True, False), ids=("declared", "undeclared"))
def test_should_run_the_test_when_an_undeclared_difference_refuses_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, declared: bool
) -> None:
    # Given: the quality suite's covered run, with or without an undeclared extra test path.
    root = _reuse_repository(tmp_path, monkeypatch)
    _ordinary, covered = _registered(root, "quality_tools", "python_quality_coverage_run")
    if not declared:
        covered.insert(-1, "tools/test-harness/tests")
    launched: list[tuple[str, ...]] = []

    def fake_run(argv: tuple[str, ...], **_options: object) -> int:
        launched.append(argv)
        return 0

    monkeypatch.setattr("kamerton_quality.gate_registry.run_forwarded", fake_run)
    monkeypatch.setattr(
        "kamerton_build.adapters.rust_source_build.bound_build_argv",
        lambda _root, _engine, argv, **_kwargs: argv,
    )
    quality = tuple(
        item
        for item in load_quality_components(root / "spec/quality-gates.json", root)
        if item.component_id == "quality_tools"
    )
    approved = gate_registry.approved_duplicate_tests(root)
    assert approved[("quality_tools", 0)] == "python_quality_coverage_run"
    covered_tests = CoveredTests(
        approved, _proof("python_quality_coverage_run", covered), lambda: None
    )
    results: dict[str, Mapping[str, object]] = {}

    def observe(row: GateRow, result: Mapping[str, object]) -> None:
        results.setdefault(row.gate, result)

    logs = tmp_path / "logs"
    logs.mkdir()
    # When: the quality component's gates run with that covered run as proof.
    passed = run_registered_gates(
        root,
        quality,
        comparison_ref="fixture-base",
        recording=GateRecording(logs, observe, covered_tests),
    )
    # Then: the declared non-timing row reuses without launching while the serial timing row
    # always runs outside coverage; an undeclared difference runs it and records why.
    ran_tests = [argv for argv in launched if "pytest" in argv and "tools/quality/tests" in argv]
    ran_non_timing = [argv for argv in ran_tests if "not timing" in argv]
    ran_timing = [argv for argv in ran_tests if "timing" in argv]
    test_result = results["test"]
    assert passed and len(ran_non_timing) == (0 if declared else 1) and len(ran_timing) == 1
    assert test_result.get("disposition") == ("reused_successful_coverage" if declared else None)
    refused = "scope or configuration differs" in str(test_result.get("reuse_refused"))
    assert refused is not declared
    assert (logs / "quality_tools.test.0.reuse-refused.log").is_file() is not declared


@pytest.mark.parametrize(
    ("declaration", "accepted"),
    (
        pytest.param({"covered_only_arguments": ["extra"]}, True, id="named-list"),
        pytest.param({"environment_differences": ["HOME"]}, False, id="third-kind"),
        pytest.param({"covered_only_arguments": []}, False, id="empty-list"),
    ),
)
def test_should_refuse_a_declaration_outside_the_two_named_lists_when_cov001_is_read(
    tmp_path: Path, declaration: dict[str, list[str]], accepted: bool
) -> None:
    # Given: one approved entry with a declaration of argument differences.
    decision = tmp_path / "spec/decisions/COV-001.json"
    decision.parent.mkdir(parents=True)
    row = {
        "component_id": "quality_tools",
        "coverage_command_id": "x",
        "declared_differences": declaration,
        "test_command_index": 0,
    }
    decision.write_text(
        json.dumps({"execution": {"test_reuse": {"approved_duplicate_commands": [row]}}})
    )
    # When: the entry's declaration is read.
    try:
        outcome: object = gate_registry.declared_differences(tmp_path, "x")
    except RegistryError as error:
        outcome = str(error)
    # Then: the two named lists are read back exactly; anything else, or an empty list, is
    # malformed and refused.
    assert outcome == (
        ((), ("extra",))
        if accepted
        else "COV-001 approved duplicate test commands are absent or malformed"
    )
