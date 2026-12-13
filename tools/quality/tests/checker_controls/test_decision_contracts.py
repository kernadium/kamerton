"""Common-schema controls, not parallel copies of protected decision meaning."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import rfc8785
from kamerton_quality.checker_controls.checker_registry import load_checker_registry
from kamerton_quality.decision_contracts.decision_contract_checks import (
    CONTROL_ID,
    MUTATION_IDS,
    run_control,
    run_control_observations,
    run_mutation,
    validate_supplemental_document,
)
from kamerton_quality.decision_contracts.decision_contract_spec import DECISION_IDS
from kamerton_quality.decision_contracts.decision_contracts import (
    DecisionContractError,
    load_canonical_object,
    require_evidence_files,
    validate_bound_repository,
    validate_common_schema,
    validate_decision,
)
from kamerton_quality.decision_contracts.dotnet_design import CONTROL_ID as DOTNET_LAYOUT_CONTROL_ID
from kamerton_quality.decision_contracts.dotnet_design import (
    MUTATION_ID as DOTNET_LAYOUT_MUTATION_ID,
)
from kamerton_quality.manual_core import manual_core_mutations


def _candidate_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _copy_candidate(temporary_path: Path) -> Path:
    root = temporary_path / "final"
    shutil.copytree(_candidate_root() / "spec", root / "spec")
    manual_core_mutations._copy_engine_documents(_candidate_root(), root)
    return root


def test_should_execute_schema_and_native_layout_when_control_runs() -> None:
    # Given: current decision envelopes and the actual native package inventory.
    root = _candidate_root()
    # When: the remaining control executes.
    observed = run_control_observations(root)
    # Then: schemas and real layout are checked, without copied prose controls.
    assert run_control(root) == CONTROL_ID
    assert set(observed) == {"DECISION_COMMON_SCHEMA_CONTROL", DOTNET_LAYOUT_CONTROL_ID}
    result = validate_bound_repository(root)
    assert result.candidate_count == len(DECISION_IDS)
    assert result.candidate_total_bytes > 0


@pytest.mark.parametrize(
    "change",
    (
        pytest.param("extra-field", id="extra-field"),
        pytest.param("extra-transform-field", id="extra-transform-field"),
        pytest.param("plan-row-field", id="plan-row-field"),
        pytest.param("conflict-field", id="conflict-field"),
        pytest.param("workspace-evidence", id="workspace-evidence"),
        pytest.param("missing-field", id="missing-field"),
        pytest.param("boolean-revision", id="boolean-revision"),
        pytest.param("empty-normative", id="empty-normative"),
        pytest.param("wrong-id", id="wrong-id"),
    ),
)
def test_should_reject_invalid_envelope_when_plain_schema_is_checked(change: str) -> None:
    # Given: an actual envelope with one structural violation, not a changed law.
    document = json.loads((_candidate_root() / "spec/decisions/GRAPH-001.json").read_bytes())
    if change == "extra-field":
        document["unknown_field"] = 1
    elif change == "extra-transform-field":
        document["extra_transforms"] = [{"from": "other format", "to": "this format"}]
    elif change == "plan-row-field":
        document["affected_rows"] = ["PLAN-ROW"]
    elif change == "conflict-field":
        document["conflict_ids"] = ["CONFLICT-ROW"]
    elif change == "workspace-evidence":
        document["source_evidence"][0]["path"] = "outside/unpublished.md"
    elif change == "missing-field":
        del document["title"]
    elif change == "boolean-revision":
        document["revision"] = True
    elif change == "empty-normative":
        document["normative_value"] = {}
    else:
        document["decision_id"] = "OTHER-001"
    # When: the common JSON schema is checked.
    with pytest.raises(DecisionContractError) as caught:
        validate_common_schema(document, "GRAPH-001")
    # Then: the structural defect is explicit.
    assert caught.value.rule_id == "DECISION_COMMON_SCHEMA"


def test_should_accept_dependent_surfaces_and_reject_removed_fields_when_checking_schema() -> None:
    # Given: a valid decision envelope with optional dependencies omitted or carrying only surfaces.
    document = json.loads((_candidate_root() / "spec/decisions/GRAPH-001.json").read_bytes())
    without_deps = {key: value for key, value in document.items() if key != "dependencies"}
    # When: the common schema checks valid envelopes and envelopes with removed bookkeeping keys.
    validate_common_schema(without_deps, "GRAPH-001")
    validate_common_schema(document, "GRAPH-001")
    for mutated in (
        {**without_deps, "deferred_slots": []},
        {
            **without_deps,
            "dependencies": {
                "dependent_surfaces": ["configuration"],
                "downstream_decision_ids": ["TOL-001"],
            },
        },
    ):
        with pytest.raises(DecisionContractError) as caught:
            validate_common_schema(mutated, "GRAPH-001")
        # Then: every removed bookkeeping key is refused with DECISION_COMMON_SCHEMA.
        assert caught.value.rule_id == "DECISION_COMMON_SCHEMA"


@pytest.mark.parametrize(
    ("variant", "cited_path"),
    [
        pytest.param("missing", "src/missing/evidence.py", id="missing-file"),
        pytest.param("escape", "src/../../outside.txt", id="parent-traversal"),
        pytest.param("symlink", "src/linked/evidence.py", id="symlink-escape"),
    ],
)
def test_should_refuse_evidence_when_cited_file_is_missing_or_outside_repository(
    tmp_path: Path, variant: str, cited_path: str
) -> None:
    # Given: a valid envelope whose evidence item is missing, traverses .., or crosses a symlink.
    outside = tmp_path / "workspace" / "outside.txt"
    outside.parent.mkdir()
    outside.write_text("outside\n", encoding="utf-8")
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "evidence.py").write_text("# outside\n", encoding="utf-8")
    root = tmp_path / "workspace" / "repo"
    (root / "src").mkdir(parents=True)
    if variant == "symlink":
        (root / "src/linked").symlink_to(outside_dir)
    document = json.loads((_candidate_root() / "spec/decisions/GRAPH-001.json").read_bytes())
    document["source_evidence"] = [
        {"class": "Read", "contribution": "Synthetic boundary test.", "path": cited_path}
    ]
    validate_common_schema(document, "GRAPH-001")
    # When: the bound check resolves the cited paths against the repository root.
    with pytest.raises(DecisionContractError) as caught:
        require_evidence_files(root, document, "GRAPH-001")
    # Then: missing, escaping, and symlinked evidence paths are refused by DECISION_EVIDENCE_FILE.
    assert caught.value.rule_id == "DECISION_EVIDENCE_FILE"


def test_should_leave_meaning_to_authority_when_document_values_change() -> None:
    # Given: ordinary document edits; these are not product execution or approval.
    document = json.loads((_candidate_root() / "spec/decisions/PRNG-001.json").read_bytes())
    document["normative_value"] = {"explanatory_value": "not a numerical KAT"}
    document["revision"] += 1
    document["negative_cases"] = []
    before = rfc8785.dumps(document)
    # When: only the plain envelope validator runs.
    validate_supplemental_document(document, "PRNG-001")
    # Then: there is no second hard-coded source of protected meaning.
    assert rfc8785.dumps(document) == before


@pytest.mark.parametrize(
    ("name", "payload", "expected"),
    [
        ("duplicate.json", '{"value":1,"value":2}', "DECISION_DUPLICATE_JSON_KEY"),
        ("nonfinite.json", '{"value":NaN}', "DECISION_NONFINITE_JSON"),
        ("noncanonical.json", '{"value":1}\n', "DECISION_RFC8785"),
    ],
    ids=["duplicate-key", "nonfinite", "trailing-lf"],
)
def test_should_reject_strict_json_violation_when_payload_is_invalid(
    tmp_path: Path, name: str, payload: str, expected: str
) -> None:
    # Given: a decision payload containing the selected strict-JSON violation
    path = tmp_path / name
    path.write_text(payload, encoding="utf-8")
    # When: the invalid payload is parsed and validated
    with pytest.raises(DecisionContractError) as caught:
        load_canonical_object(path)
    # Then: the strict-JSON violation is rejected
    assert caught.value.rule_id == expected


def test_should_fire_layout_mutation_when_package_path_is_removed(tmp_path: Path) -> None:
    # Given: a frozen layout decision and an isolated mutation fixture
    root = _copy_candidate(tmp_path / "control")
    fixture_root = tmp_path / "mutation"
    # When: the package-path removal mutation executes
    observed = run_mutation(root, DOTNET_LAYOUT_MUTATION_ID, fixture_root)
    # Then: the missing package path fires the expected rule
    assert observed == DOTNET_LAYOUT_MUTATION_ID


def test_should_reject_linked_file_when_strict_loader_runs(tmp_path: Path) -> None:
    # Given: a canonical regular file and an untrusted symlink to it.
    source = tmp_path / "source.json"
    source.write_bytes(b'{"value":1}')
    link = tmp_path / "link.json"
    link.symlink_to(source)
    # When: the strict loader opens the substitute.
    with pytest.raises(DecisionContractError) as caught:
        load_canonical_object(link)
    # Then: schema simplification does not admit substituted files.
    assert caught.value.rule_id == "DECISION_FILE_TYPE"


def test_should_register_only_real_layout_mutation_when_registry_is_loaded() -> None:
    # Given: the reconciled checker registry.
    registry = load_checker_registry(_candidate_root() / "spec/checker-registry.json")
    # When: the decision-checker route is inspected.
    observed = registry["decision_contracts"]
    # Then: document-only mutation IDs are absent, not relabeled as product tests.
    assert observed == MUTATION_IDS == {DOTNET_LAYOUT_MUTATION_ID}


def test_should_allow_prose_maintenance_when_decision_meaning_is_unchanged(
    tmp_path: Path,
) -> None:
    # Given: actual current graph semantics, with only its explanatory question expanded.
    original = _candidate_root() / "spec/decisions/GRAPH-001.json"
    document = json.loads(original.read_bytes())
    document["question"] += " Additional explanatory context, without changing the contract."
    path = tmp_path / "GRAPH-001.json"
    raw = rfc8785.dumps(document)
    path.write_bytes(raw)
    # When: the ordinary common schema reads the changed canonical bytes.
    assert validate_decision(path)[0] == "GRAPH-001"
    # Then: validation is read-only and prose does not require a parallel file fingerprint.
    assert path.read_bytes() == raw != original.read_bytes()
