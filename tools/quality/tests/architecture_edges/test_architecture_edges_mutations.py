"""Known-good control and seeded illegal-edge mutations of the ARCH-001 edge checker."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.architecture_edges import architecture_edges_mutations
from kamerton_quality.architecture_edges.architecture_edges_model import RULE_FORBIDDEN, RULE_IDS
from kamerton_quality.architecture_edges.architecture_edges_mutations import (
    CONTROL_ID,
    MUTATION_IDS,
    SEEDED_CASES,
    Edit,
    SeededCase,
    run_control,
    run_mutation,
    seeded_rule_ids,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_ALL_LANGUAGES = frozenset({"csharp", "rust", "python"})


def test_should_pass_the_known_good_fixture_when_the_control_runs() -> None:
    # Given: the repository's ARCH-001 matrix behind the synthetic known-good fixture
    repository = _REPOSITORY_ROOT
    # When: the registered control runs
    observed = run_control(repository)
    # Then: it reports its registered control identifier
    assert observed == CONTROL_ID


def test_should_report_exactly_its_rule_when_each_seeded_case_runs(tmp_path: Path) -> None:
    # Given: every seeded illegal edge or record defect of every rule
    cases = [(rule, case) for rule, rows in SEEDED_CASES.items() for case in rows]
    # When: each case runs on its own fresh fixture
    observed = {
        case.case_id: seeded_rule_ids(_REPOSITORY_ROOT, case, tmp_path / case.case_id)
        for _rule, case in cases
    }
    # Then: each case reports exactly its own rule at the seeded path
    assert observed == {case.case_id: (rule,) for rule, case in cases}


def test_should_seed_every_rule_in_every_expressible_language_when_the_corpus_is_read() -> None:
    # Given: the registered seeded corpus
    languages = {
        rule: frozenset(case.case_id.split("_", 1)[0] for case in cases)
        for rule, cases in SEEDED_CASES.items()
    }
    # When: its rule and language coverage is compared with the checker's rules
    uncovered = {rule for rule, seen in languages.items() if not seen >= _ALL_LANGUAGES}
    # Then: every rule is seeded, and only record-limited rules lack a language
    assert frozenset(SEEDED_CASES) == MUTATION_IDS
    assert MUTATION_IDS == RULE_IDS
    assert uncovered == {"ARCH_EDGE_ADAPTER_BOUNDARY", "ARCH_EDGE_PACKAGE_REFERENCE"}
    assert languages["ARCH_EDGE_ADAPTER_BOUNDARY"] == frozenset({"python"})
    assert languages["ARCH_EDGE_PACKAGE_REFERENCE"] == frozenset({"csharp", "rust"})


def test_should_not_reject_when_a_seeded_case_is_lawful(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the forbidden-edge mutation replaced by a lawful kernels-to-config import
    lawful = SeededCase(
        "rust_lawful_kernels_config",
        (Edit("src/rust/educational/src/kernels.rs", "prepend", "use crate::configuration::X;\n"),),
        "src/rust/educational/src/kernels.rs",
    )
    monkeypatch.setitem(architecture_edges_mutations.SEEDED_CASES, RULE_FORBIDDEN, (lawful,))
    # When: the mutation runs
    observed = run_mutation(_REPOSITORY_ROOT, RULE_FORBIDDEN, tmp_path)
    # Then: the checker's silence is reported as not rejected
    assert observed == "NOT_REJECTED"


def test_should_refuse_a_seed_edit_when_it_changes_nothing(tmp_path: Path) -> None:
    # Given: a replace edit whose text is absent from the fixture file
    inert = SeededCase(
        "rust_inert_replace",
        (Edit("src/rust/educational/src/kernels.rs", "replace", "new", "absent text"),),
        "src/rust/educational/src/kernels.rs",
    )
    # When: the seeded case is applied
    # Then: the unchanged file is refused rather than counted as a mutation
    with pytest.raises(ValueError, match="did not change"):
        seeded_rule_ids(_REPOSITORY_ROOT, inert, tmp_path / "inert")
