"""Behavior tests for checker completeness and firing mutations."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from kamerton_quality.architecture_edges import architecture_edges_mutations
from kamerton_quality.checker_controls import (
    checker_controls,
    checker_mutations,
    checker_registry,
    reference_answer_mutations,
)
from kamerton_quality.checker_controls.checker_controls import MUTATION_IDS as ACCOUNTING_MUTATIONS
from kamerton_quality.checker_controls.checker_mutations import execute_builtin_mutation
from kamerton_quality.checker_controls.checker_registry import load_checker_registry
from kamerton_quality.coverage_core import coverage_mutations
from kamerton_quality.coverage_julia import coverage_julia_mutations
from kamerton_quality.decision_contracts import decision_contract_checks
from kamerton_quality.duplication_rules import gate_controls
from kamerton_quality.gate_registry import RegistryError
from kamerton_quality.manual_core import manual_core_mutations
from kamerton_quality.source_audit.source_audit_lexical import python_test_contract_findings
from kamerton_smoke.cli import ALL_RULE_IDS as SMOKE_RULE_IDS

from tools.quality.tests.checker_controls.engine_registry_fixture_support import (
    write_engine_registry,
)


@pytest.mark.parametrize("indent", [None, 2], ids=["compact", "pretty"])
def test_should_change_budget_when_quality_drift_mutates_either_json_format(
    tmp_path: Path, indent: int | None
) -> None:
    # Given: the actual registry content rendered with compact or pretty JSON spacing.
    repository_root = Path(__file__).resolve().parents[4]
    document = json.loads((repository_root / "spec/quality-gates.json").read_bytes())
    source = tmp_path / "source/spec"
    source.mkdir(parents=True)
    (source / "quality-gates.json").write_text(
        json.dumps(document, indent=indent), encoding="utf-8"
    )
    fixture = tmp_path / "mutation"
    fixture.mkdir()
    # When: the existing mutation edits the selected source-budget field and validates it.
    observed = execute_builtin_mutation(source.parent, "QUALITY_GATE_DRIFT", fixture)
    mutated = json.loads((fixture / "quality.json").read_bytes())
    # Then: it cannot report rejection without changing exactly that semantic budget.
    document["components"][0]["source_budgets"]["mccabe"] += 1
    assert mutated == document
    assert observed == "QUALITY_GATE_DRIFT"


@pytest.mark.parametrize(
    ("selected", "included", "admitted"),
    ((False, False, True), (True, True, True), (True, False, False), (False, True, False)),
    ids=("pre-julia", "exact-julia", "missing-julia-rules", "unselected-julia-rules"),
)
def test_should_bind_julia_mutations_when_the_engine_registry_selects_them(
    tmp_path: Path, selected: bool, included: bool, admitted: bool
) -> None:
    # Given: An isolated checker registry with explicit Julia selection and rule membership.
    root = Path(__file__).resolve().parents[4]
    document = json.loads((root / "spec/checker-registry.json").read_bytes())
    for row in document["checkers"]:
        if row["checker_id"] == "coverage_gate":
            rules = set(row["mutation_ids"]) - coverage_julia_mutations.MUTATION_IDS
            row["mutation_ids"] = sorted(
                rules | (coverage_julia_mutations.MUTATION_IDS if included else frozenset())
            )
    path = tmp_path / "spec/checker-registry.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    write_engine_registry(tmp_path, ("julia",) if selected else ())
    # When: The existing exact registry loader compares selected checker mutation identities.
    if admitted:
        registry = load_checker_registry(path)
    else:
        with pytest.raises(RegistryError, match="registered and exported"):
            load_checker_registry(path)
        registry = None
    # Then: Julia rules are required iff selected; extra or missing rules still refuse.
    if registry is not None:
        assert registry["coverage_gate"] & coverage_julia_mutations.MUTATION_IDS == (
            coverage_julia_mutations.MUTATION_IDS if selected else frozenset()
        )


def test_should_cover_all_required_mutations_when_registry_is_loaded() -> None:
    # Given: The repository's authoritative checker-registry document.
    repository_root = Path(__file__).resolve().parents[4]
    registry_path = repository_root / "spec/checker-registry.json"
    # When: The checker registry is loaded from that document.
    registry = load_checker_registry(registry_path)
    assert {"SOURCE_MODULE_SIZE", "SOURCE_FUNCTION_SIZE"} <= registry["source_audit"]
    assert {"SOURCE_CLASS_SIZE", "SOURCE_COMPLEXITY"} <= registry["source_audit"]
    # Then: Every required checker family is registered exactly once.
    assert set(registry) == {
        "architecture_edges",
        "coverage_gate",
        "decision_contracts",
        "dependency_inventory",
        "duplication",
        "manual_core",
        "quality_gate_registry",
        "reference_answers",
        "shell_tripwire",
        "smoke_harness",
        "source_audit",
        "source_ownership",
        "test_contract",
    }


def _builtin_mutation_ids() -> tuple[str, ...]:
    registered = set().union(*checker_registry._CHECKER_MUTATIONS.values())
    accounting = set().union(*ACCOUNTING_MUTATIONS.values())
    return tuple(
        sorted(
            registered
            - accounting
            - SMOKE_RULE_IDS
            - checker_registry._CHECKER_MUTATIONS["decision_contracts"]
            - manual_core_mutations.MUTATION_IDS
            - architecture_edges_mutations.MUTATION_IDS
            - gate_controls.MUTATION_IDS
            - reference_answer_mutations.MUTATION_IDS
            - checker_registry._CHECKER_MUTATIONS["test_contract"]
        )
    )


@pytest.mark.parametrize(
    "coverage_machinery",
    [pytest.param(False, id="ordinary"), pytest.param(True, id="coverage")],
)
def test_should_fire_every_builtin_rule_when_direct_controls_execute(
    tmp_path: Path,
    coverage_machinery: bool,
) -> None:
    # Given: Independently selected ordinary or coverage built-in mutations.
    repository_root = Path(__file__).resolve().parents[4]
    identifiers = tuple(
        name for name in _builtin_mutation_ids() if name.startswith("COV001_") == coverage_machinery
    )
    observed = {}
    # When: The selected mutations execute against isolated fixtures.
    for mutation_id in identifiers:
        fixture = tmp_path / mutation_id.lower()
        fixture.mkdir()
        observed[mutation_id] = execute_builtin_mutation(repository_root, mutation_id, fixture)
    # Then: Every selected mutation reports its own identifier; neither group is empty.
    assert identifiers
    assert observed == {name: name for name in identifiers}


def test_should_fire_all_dotnet_coverage_rules_when_adjacent_reports_mutate(
    tmp_path: Path,
) -> None:
    # Given: A clean coverage control and every registered .NET coverage mutation.
    control = tmp_path / "control"
    control.mkdir()
    repository_root = Path(__file__).resolve().parents[4]
    coverage_mutations.run_clean_control(repository_root, control)
    mutation_ids = sorted(coverage_mutations.DOTNET_MUTATION_IDS)
    # When: Each coverage mutation runs beside the clean control report.
    observed: dict[str, str] = {}
    for mutation_id in mutation_ids:
        fixture = tmp_path / mutation_id.lower()
        fixture.mkdir()
        observed[mutation_id] = coverage_mutations.execute_mutation(
            repository_root, mutation_id, fixture
        )
    # Then: Every .NET coverage rule fires with its registered identifier.
    assert observed == {mutation_id: mutation_id for mutation_id in mutation_ids}


def test_should_fire_every_test_contract_rule_when_adjacent_source_runs(
    tmp_path: Path,
) -> None:
    # Given: The complete registered test-contract mutation denominator.
    mutation_ids = sorted(checker_registry._CHECKER_MUTATIONS["test_contract"])
    # When: Each test-contract mutation runs in its own fixture directory.
    observed: list[str] = []
    for mutation_id in mutation_ids:
        fixture = tmp_path / mutation_id.lower()
        fixture.mkdir()
        observed.append(checker_registry._test_contract_mutation(mutation_id, fixture))
    # Then: Every registered test-contract rule reports its identifier.
    assert observed == mutation_ids


def test_should_reject_test_contract_probe_when_an_extra_rule_also_fires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a test-contract probe that reports its target rule and one unrelated rule
    monkeypatch.setattr(
        checker_registry,
        "_test_contract_findings",
        lambda _paths: (
            "test_mutation.py:1: TEST_NAME",
            "test_mutation.py:1: TEST_GIVEN_WHEN_THEN",
        ),
    )

    # When: the TEST_NAME mutation result is evaluated
    result = checker_registry._test_contract_mutation("TEST_NAME", tmp_path)

    # Then: the nonisolated probe is rejected instead of credited to its target rule
    assert result == "NOT_REJECTED"


@pytest.mark.parametrize(
    "serialized",
    (
        pytest.param(
            "import pytest\n"
            "class WhenValueIsParameterized:\n"
            "    @pytest.mark.parametrize('value_name', (pytest.param(1, id='one'),))\n"
            "    def should_preserve_value(self, value_name):\n"
            "        # Given: one expected row value\n        expected_name = 1\n"
            "        # When: the parameter row is observed\n"
            "        observed_name = value_name\n"
            "        # Then: the observed row matches the expectation\n"
            "        assert observed_name == expected_name\n",
            id="row-local-bdd",
        ),
        pytest.param(
            "import pytest\n"
            "@pytest.mark.parametrize('value_name', (1,), ids=('one',))\n"
            "def test_should_preserve_value_when_row_runs(value_name):\n"
            "    # Given: one expected row value\n    expected_name = 1\n"
            "    # When: the parameter row is observed\n    observed_name = value_name\n"
            "    # Then: the observed row matches the expectation\n"
            "    assert observed_name == expected_name\n",
            id="decorator-ids",
        ),
    ),
)
def test_should_accept_parameter_ids_when_literal_style_is_supported(
    tmp_path: Path, serialized: str
) -> None:
    # Given: A Python test using one supported literal parameter-ID style.
    test_path = tmp_path / "test_literal_ids.py"
    test_path.write_text(serialized, encoding="utf-8")
    # When: The Python test-contract checker audits the fixture.
    findings = python_test_contract_findings((test_path,))
    # Then: Literal row identifiers produce no contract findings.
    assert findings == ()


def test_should_reject_parameter_id_when_row_local_id_is_dynamic(tmp_path: Path) -> None:
    # Given: A parameterized Python test whose row identifier is dynamic.
    test_path = tmp_path / "test_dynamic.py"
    test_path.write_text(
        "import pytest\nIDENTIFIER = 'one'\n"
        "@pytest.mark.parametrize('value_name', (pytest.param(1, id=IDENTIFIER),))\n"
        "def test_should_preserve_value_when_row_runs(value_name):\n"
        "    # Given: one expected row value\n    expected_name = 1\n"
        "    # When: the dynamic parameter row is observed\n"
        "    observed_name = value_name\n"
        "    # Then: the observed row matches the expectation\n"
        "    assert observed_name == expected_name\n",
        encoding="utf-8",
    )
    # When: The Python test-contract checker audits the dynamic identifier.
    findings = python_test_contract_findings((test_path,))
    # Then: The parameter-identity rule rejects the nonliteral identifier.
    assert any("TEST_PARAMETER_IDS" in finding for finding in findings)


@pytest.mark.parametrize("optional_engine", ("mojo", "julia"), ids=("mojo", "julia"))
def test_should_reject_wrong_census_when_optional_registration_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    native_cut: tuple[str, ...],
    mojo_active: bool,
    optional_engine: str,
) -> None:
    # Given: The opposite registration phase's quality-component denominator.
    base_engines = (
        "cpp_hip",
        "cpp_kokkos",
        "dotnet_educational",
        "dotnet_optimized",
        "python_triton",
        "rust_educational",
        *native_cut,
    )
    engine_ids = tuple(sorted((*base_engines, *((optional_engine,) if mojo_active else ()))))
    wrong_components = {
        "canonical_reference",
        "hardware_limits_native",
        "quality_tools",
        "smoke_harness",
        *base_engines,
        *((optional_engine,) if not mojo_active else ()),
    }
    components = tuple(SimpleNamespace(component_id=name) for name in sorted(wrong_components))
    monkeypatch.setattr(checker_registry, "load_checker_registry", lambda _path: {})
    monkeypatch.setattr(checker_registry, "validate_quality_registry", lambda *_args: components)
    monkeypatch.setattr(checker_registry, "load_engine_ids", lambda _path: engine_ids)
    # When: Complete integrity validation admits the supplied component census.
    # Then: Both phase-mismatched denominators are rejected before any source audit.
    with pytest.raises(RegistryError, match="quality component or engine census differs"):
        checker_registry.run_integrity_checks(tmp_path, tmp_path / "receipt.json", True)
    assert not (tmp_path / "receipt.json").exists()


@pytest.mark.parametrize(
    ("observed_exit", "stderr", "accepted"),
    (
        pytest.param(1, "FIXTURE_MUTATION\n", True, id="exact-rejection"),
        pytest.param(1, "OSError: fixture unavailable\n", False, id="wrong-stderr"),
        pytest.param(-9, "", False, id="signal-exit"),
        pytest.param(0, "FIXTURE_MUTATION\n", False, id="unexpected-success"),
    ),
)
def test_should_retain_mutation_observation_when_child_reports_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    observed_exit: int,
    stderr: str,
    accepted: bool,
) -> None:
    # Given: One registered mutation with exact rejection or unexpected child evidence.
    output_path = tmp_path / "mutations.json"
    observation = {
        "argv": ["quality", "mutation-probe"],
        "mutation_id": "FIXTURE_MUTATION",
        "observed_exit": observed_exit,
        "stderr": stderr,
    }
    monkeypatch.setattr(
        checker_registry,
        "load_checker_registry",
        lambda _path: {"fixture": frozenset({"FIXTURE_MUTATION"})},
    )
    monkeypatch.setattr(
        checker_registry, "_run_clean_controls", lambda *_args: ("FIXTURE_CONTROL",)
    )
    monkeypatch.setattr(checker_mutations, "run_mutation_subprocess", lambda *_args: observation)
    monkeypatch.setattr(checker_mutations, "cleanup_mutation_fixtures", lambda _root: None)
    monkeypatch.setattr(
        checker_controls,
        "integrity_input_fields",
        lambda *_args, **_kwargs: {
            "source_commit": "c" * 40,
            "source_dirty": False,
            "build": {},
            "execution_scope": "full",
        },
    )
    # When: The mutation workflow evaluates the child's actual exit and stderr.
    if accepted:
        receipt = checker_registry.run_mutations(tmp_path, output_path, False)
    else:
        with pytest.raises(RegistryError) as caught:
            checker_registry.run_mutations(tmp_path, output_path, False)
    # Then: Valid rejection retains the receipt; failure retains raw evidence without a PASS.
    if accepted:
        assert receipt["executed_mutation_ids"] == ["FIXTURE_MUTATION"]
        assert receipt["mutations"] == {"FIXTURE_MUTATION": observation}
    else:
        assert str(caught.value) == (
            "checker mutations did not fire: ['FIXTURE_MUTATION']; "
            f"first observation: {observation!r}"
        )
        assert not output_path.exists()


def test_should_route_each_mutation_family_when_probe_executes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Representative mutations from every supported routing family.
    smoke_id = min(SMOKE_RULE_IDS)
    accounting_id = min(set().union(*ACCOUNTING_MUTATIONS.values()))
    decision_id = min(checker_registry._CHECKER_MUTATIONS["decision_contracts"])
    manual_core_id = min(manual_core_mutations.MUTATION_IDS)
    edge_id = min(architecture_edges_mutations.MUTATION_IDS)
    ref_answer_id = min(reference_answer_mutations.MUTATION_IDS)
    routes = (
        smoke_id,
        "TEST_NAME",
        accounting_id,
        decision_id,
        manual_core_id,
        edge_id,
        ref_answer_id,
        "COV001_ROUNDING",
    )
    monkeypatch.setattr(checker_registry, "_smoke_rule", lambda _root, mutation_id: mutation_id)
    monkeypatch.setattr(
        checker_registry,
        "_test_contract_mutation",
        lambda mutation_id, _path, **_kwargs: mutation_id,
    )
    monkeypatch.setattr(checker_registry, "_julia_test_contract_active", lambda _root: False)
    monkeypatch.setattr(
        checker_registry,
        "load_checker_registry",
        lambda _path: dict(checker_registry._CHECKER_MUTATIONS),
    )
    monkeypatch.setattr(
        checker_controls,
        "run_mutation",
        lambda _root, mutation_id, _path: mutation_id,
    )
    monkeypatch.setattr(
        decision_contract_checks,
        "run_mutation",
        lambda _root, mutation_id, _path: mutation_id,
    )
    monkeypatch.setattr(
        manual_core_mutations,
        "run_mutation",
        lambda _root, mutation_id, _path: mutation_id,
    )
    monkeypatch.setattr(
        architecture_edges_mutations,
        "run_mutation",
        lambda _root, mutation_id, _path: mutation_id,
    )
    monkeypatch.setattr(
        reference_answer_mutations,
        "run_mutation",
        lambda _root, mutation_id, _path: mutation_id,
    )
    monkeypatch.setattr(
        checker_mutations,
        "execute_builtin_mutation",
        lambda _root, mutation_id, _path: mutation_id,
    )
    # When: Each mutation is dispatched through the probe router.
    exits = [
        checker_registry.run_mutation_probe(tmp_path, mutation_id, tmp_path / str(index))
        for index, mutation_id in enumerate(routes)
    ]
    # Then: Every routed mutation produces the expected firing exit status.
    assert exits == [1] * len(routes)


def test_should_fire_every_reference_answer_rule_when_mutation_probe_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: The clean control and every registered committed reference-answer mutation.
    repository_root = Path(__file__).resolve().parents[4]
    mutation_ids = sorted(reference_answer_mutations.MUTATION_IDS)
    # When: The clean control runs and each mutation executes through run_mutation_probe.
    control_id = reference_answer_mutations.run_control(repository_root)
    exits = [
        checker_registry.run_mutation_probe(repository_root, mutation_id, tmp_path / mutation_id)
        for mutation_id in mutation_ids
    ]
    # Then: The clean control passes and every mutation exits 1 reporting only its own rule ID.
    assert control_id == reference_answer_mutations.CONTROL_ID
    assert checker_mutations.REFERENCE_ANSWER_CONTROL_ID == reference_answer_mutations.CONTROL_ID
    assert (
        checker_mutations.REFERENCE_ANSWER_MUTATION_IDS == reference_answer_mutations.MUTATION_IDS
    )
    assert exits == [1] * len(mutation_ids)
    assert capsys.readouterr().err.splitlines() == mutation_ids


def test_should_invoke_reference_answer_control_when_registered_controls_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: All registered control owners stubbed, with a spy on reference_answer_mutations.
    called: list[Path] = []
    for owner in (
        decision_contract_checks,
        manual_core_mutations,
        architecture_edges_mutations,
        gate_controls,
    ):
        monkeypatch.setattr(owner, "run_control", lambda _root: "control")
    monkeypatch.setattr(checker_controls, "run_control", lambda *_args: "control")

    def record_control(root: Path) -> str:
        called.append(root)
        return reference_answer_mutations.CONTROL_ID

    monkeypatch.setattr(checker_mutations, "run_reference_answer_control", record_control)
    # When: Registered controls execute in both full and development modes.
    checker_registry._run_registered_controls(tmp_path, development=False)
    checker_registry._run_registered_controls(tmp_path, development=True)
    # Then: The reference-answer clean control is invoked in both modes.
    assert called == [tmp_path, tmp_path]
