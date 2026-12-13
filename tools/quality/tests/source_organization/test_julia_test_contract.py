"""Focused native controls for the existing Julia behavior-test contract."""

import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest
from kamerton_quality.checker_controls import checker_registry
from kamerton_quality.gate_registry import RegistryError
from kamerton_quality.test_contracts import julia_test_contract
from kamerton_quality.test_contracts.julia_test_contract import (
    julia_test_contract_findings,
    julia_test_paths,
)
from kamerton_quality.test_contracts.mutation_spec_test_contract import (
    JULIA_TEST_CONTROL_SOURCE,
    JULIA_TEST_MUTATION_SOURCES,
)


def test_should_accept_native_testset_when_the_control_has_exact_sections(tmp_path: Path) -> None:
    # Given: a valid Julia test whose execution would fail outside Test's loaded context.
    path = tmp_path / "control.jl"
    path.write_text(JULIA_TEST_CONTROL_SOURCE, encoding="utf-8")
    # When: the native parse-only adapter examines the source.
    findings = julia_test_contract_findings((path,))
    # Then: source execution is unnecessary and all existing contract rules pass.
    assert findings == ()


@pytest.mark.parametrize(
    "rule",
    tuple(JULIA_TEST_MUTATION_SOURCES),
    ids=("name", "sections", "parameter-ids", "tolerance-reason", "duplication"),
)
def test_should_fire_existing_rule_when_a_julia_fixture_violates_it(
    tmp_path: Path, rule: str
) -> None:
    # Given: a Julia mutation paired with the existing cross-language mutation identity.
    path = tmp_path / "mutation.jl"
    path.write_text(JULIA_TEST_MUTATION_SOURCES[rule], encoding="utf-8")
    # When: native findings and the existing complete mutation entry execute.
    findings = julia_test_contract_findings((path,))
    observed = checker_registry._test_contract_mutation(rule, tmp_path, julia_active=True)
    # Then: precisely that rule fires, without a new checker denominator.
    assert findings and all(finding.endswith(f": {rule}") for finding in findings)
    assert observed == rule


@pytest.mark.parametrize(
    "source",
    (
        pytest.param('text = """# Given: forged\n# When: forged\n# Then: forged"""', id="string"),
        pytest.param("#=\n# Given: forged\n# When: forged\n# Then: forged\n=#", id="block-comment"),
    ),
)
def test_should_reject_forged_sections_when_labels_are_not_line_comments(
    tmp_path: Path, source: str
) -> None:
    # Given: source contains fake section text, but no real section labels.
    path = tmp_path / "forged.jl"
    path.write_text(
        '@testset "Should reject forged labels when their text is hidden" begin\n'
        + source
        + "\n@test true\nend\n",
        encoding="utf-8",
    )
    # When: Julia's native tokenizer distinguishes literals and block comments.
    findings = julia_test_contract_findings((path,))
    # Then: misleading source text cannot satisfy Given/When/Then.
    assert findings == (f"{path}:1: TEST_GIVEN_WHEN_THEN",)


@pytest.mark.parametrize(
    "rows",
    (
        pytest.param('(("one", 1), ("two", 2))', id="unique"),
        pytest.param('(("one", 1), ("one", 2))', id="duplicate"),
        pytest.param('(("", 1),)', id="empty"),
    ),
)
def test_should_validate_printed_row_ids_when_the_framework_uses_a_testset_loop(
    tmp_path: Path, rows: str
) -> None:
    # Given: native framework parameter rows identify each repeated fixture in the display.
    path = tmp_path / "rows.jl"
    source = JULIA_TEST_CONTROL_SOURCE.replace(
        'the control runs" begin', f'the control runs [$case_id]" for (case_id, value) in {rows}'
    )
    path.write_text(source, encoding="utf-8")
    # When: the adapter checks finite row labels without evaluating row values.
    findings = julia_test_contract_findings((path,))
    # Then: unique nonempty IDs pass and collisions/empty IDs fail the existing rule.
    expected = () if rows.startswith('(("one", 1), ("two"') else (f"{path}:1: TEST_PARAMETER_IDS",)
    assert findings == expected


def test_should_refuse_syntax_when_a_native_testset_is_incomplete(tmp_path: Path) -> None:
    # Given: a testset has no closing end.
    path = tmp_path / "malformed.jl"
    path.write_text(JULIA_TEST_CONTROL_SOURCE.rsplit("end", 1)[0], encoding="utf-8")
    # When: the actual native parser visits the file.
    findings = julia_test_contract_findings((path,))
    # Then: malformed input never yields an empty success.
    assert any("TEST_SYNTAX" in finding for finding in findings)
    assert "TEST_EMPTY: no Julia testset executed" in findings


def test_should_accept_composite_ids_when_each_displayed_tuple_is_unique(tmp_path: Path) -> None:
    # Given: repeated first-column labels with distinct displayed Boolean columns.
    path = tmp_path / "composite.jl"
    source = JULIA_TEST_CONTROL_SOURCE.replace(
        'the control runs" begin',
        'the control runs [$case_id/reset=$reset]" for (case_id, reset) in '
        '(("one", false), ("one", true))',
    )
    path.write_text(source, encoding="utf-8")
    # When: native parameter binding is matched to the complete interpolated display.
    findings = julia_test_contract_findings((path,))
    # Then: distinct composed identities are not mistaken for duplicate first columns.
    assert findings == ()


def test_should_keep_nested_sections_local_when_native_testsets_are_nested(tmp_path: Path) -> None:
    # Given: a correctly labeled wrapper and an independently labeled qualified child.
    path = tmp_path / "nested.jl"
    child = JULIA_TEST_CONTROL_SOURCE.replace("@testset", "Test.@testset")
    source = JULIA_TEST_CONTROL_SOURCE.replace("    @test observed_name == value_name", child)
    path.write_text(source, encoding="utf-8")
    # When: native nesting masks child labels from the outer test's direct body.
    findings = julia_test_contract_findings((path,))
    # Then: real framework nesting passes without double-counting section comments.
    assert findings == ()


def test_should_require_complete_census_when_a_source_file_has_no_testset(tmp_path: Path) -> None:
    # Given: native test support remains part of the file census rather than being excluded.
    root = tmp_path / "test"
    root.mkdir()
    path = root / "support.jl"
    path.write_text("value = 1\n", encoding="utf-8")
    # When: all selected files parse but none contain a testset.
    paths = julia_test_paths((path, tmp_path / "source.jl"))
    findings = julia_test_contract_findings(paths)
    # Then: the census retains support source and the empty comparison refuses.
    assert paths == (path,)
    assert findings == ("TEST_EMPTY: no Julia testset executed",)


def test_should_require_native_parser_when_the_registered_runtime_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a selected native test exists but the pinned parser is unavailable.
    path = tmp_path / "control.jl"
    path.write_text(JULIA_TEST_CONTROL_SOURCE, encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(
        julia_test_contract, "__file__", str(tmp_path / "tools/quality/src/pkg/sub/adapter.py")
    )
    # When: the adapter reaches its actual parser requirement.
    # Then: it refuses rather than skipping the admitted-language gate.
    with pytest.raises(RegistryError, match="unavailable"):
        julia_test_contract_findings((path,))


def test_should_preserve_inactive_languages_when_julia_is_not_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: installed non-Julia mutation calls have no Julia activation.
    parser = Mock(side_effect=AssertionError("inactive Julia must not launch"))
    monkeypatch.setattr(checker_registry, "julia_mutation_fired", parser)
    # When: an existing mutation executes without registering Julia.
    observed = checker_registry._test_contract_mutation("TEST_NAME", tmp_path)
    # Then: no new native runtime dependency is introduced for other engines.
    assert observed == "TEST_NAME"
    parser.assert_not_called()
