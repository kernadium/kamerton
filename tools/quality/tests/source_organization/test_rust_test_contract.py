"""Behavior tests for the idiomatic Rust test-contract adapter."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.source_audit import source_audit_rust_lexical as rust_lexical
from kamerton_quality.test_contracts import rust_test_contract
from kamerton_quality.test_contracts.mutation_spec_test_contract import RUST_TEST_CONTROL_SOURCE
from kamerton_quality.test_contracts.rust_test_contract import (
    rust_test_contract_findings,
    rust_test_paths,
)


def test_should_accept_behavior_contract_when_rust_control_is_idiomatic(tmp_path: Path) -> None:
    # Given: an inline when-module containing a should-test with no C#-style when suffix
    path = tmp_path / "control.rs"
    path.write_text(
        RUST_TEST_CONTROL_SOURCE.replace(
            "should_preserve_value_when_control_runs", "should_preserve_control_value"
        ),
        encoding="utf-8",
    )

    # When: the Rust test-contract adapter scans the control
    findings = rust_test_contract_findings((path,))

    # Then: the idiomatic Rust behavior test produces no contract findings
    assert findings == ()


def test_should_fire_name_rule_when_external_test_module_has_generic_name(
    tmp_path: Path,
) -> None:
    # Given: an external Rust behavior-test module hidden behind a generic cfg(test) declaration
    owner = tmp_path / "lib.rs"
    test_path = tmp_path / "tests.rs"
    owner.write_text("#[cfg(test)]\nmod tests;\n", encoding="utf-8")
    test_path.write_text(
        RUST_TEST_CONTROL_SOURCE.split("{", maxsplit=1)[1].rsplit("}", maxsplit=1)[0],
        encoding="utf-8",
    )

    # When: test-path discovery links the external module and the contract checks its owner
    paths = rust_test_paths((owner, test_path))
    findings = rust_test_contract_findings(paths)

    # Then: the generic owner cannot evade the existing test-name identity
    assert paths == (owner, test_path)
    assert findings == (f"{owner}:2: TEST_NAME",)


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param(
            RUST_TEST_CONTROL_SOURCE.replace("mod when_one_control_value_is_observed", "mod tests"),
            id="module",
        ),
        pytest.param(
            RUST_TEST_CONTROL_SOURCE.replace("should_preserve_value_when_control_runs", "bad_name"),
            id="function",
        ),
    ),
)
def test_should_fire_name_rule_when_rust_module_or_test_name_is_not_behavioral(
    tmp_path: Path, mutation: str
) -> None:
    # Given: a Rust behavior test with either a generic module or function name
    path = tmp_path / "bad_name.rs"
    path.write_text(mutation, encoding="utf-8")

    # When: Rust module and test-function names are checked
    findings = rust_test_contract_findings((path,))

    # Then: exactly one existing test-name identity reports the malformed name
    assert len(findings) == 1
    assert findings[0].endswith(": TEST_NAME")


@pytest.mark.parametrize(
    "case_attributes",
    (
        pytest.param("#[case(1)]", id="missing-id"),
        pytest.param("#[case::same(1)]\n    #[case::same(2)]", id="duplicate-id"),
    ),
)
def test_should_fire_parameter_rule_when_rust_case_id_is_missing_or_repeated(
    tmp_path: Path, case_attributes: str
) -> None:
    # Given: an rstest row set whose explicit case identity is absent or duplicated
    path = tmp_path / "parameter.rs"
    path.write_text(
        "#[cfg(test)]\n"
        "mod when_one_parameter_row_is_observed {\n"
        "    use rstest::rstest;\n\n"
        "    #[rstest]\n"
        f"    {case_attributes}\n"
        "    fn should_preserve_value_when_parameter_row_runs(#[case] value_name: usize) {\n"
        "        // Given: one explicit parameter row\n"
        "        let expected_name = value_name;\n"
        "        // When: the row value is observed\n"
        "        let observed_name = value_name;\n"
        "        // Then: the exact row value is retained\n"
        "        assert_eq!(observed_name, expected_name);\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )

    # When: rstest case attributes are checked without imposing xUnit syntax
    findings = rust_test_contract_findings((path,))

    # Then: only the shared explicit parameter-identity law rejects the row set
    assert len(findings) == 1
    assert findings[0].endswith(": TEST_PARAMETER_IDS")


def test_should_accept_parameter_ids_when_rust_cases_have_unique_names(tmp_path: Path) -> None:
    # Given: an rstest function with two unique identifier-bearing case attributes
    path = tmp_path / "parameter.rs"
    path.write_text(
        "#[cfg(test)]\n"
        "mod when_parameter_rows_are_observed {\n"
        "    use rstest::rstest;\n\n"
        "    #[rstest]\n"
        "    #[case::first(1)]\n"
        "    #[case::second(2)]\n"
        "    fn should_preserve_value_when_parameter_row_runs(#[case] value_name: usize) {\n"
        "        // Given: one explicitly named parameter row\n"
        "        let expected_name = value_name;\n"
        "        // When: the row value is observed\n"
        "        let observed_name = value_name;\n"
        "        // Then: the exact row value is retained\n"
        "        assert_eq!(observed_name, expected_name);\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )

    # When: the Rust parameter-ID law checks the named cases
    findings = rust_test_contract_findings((path,))

    # Then: idiomatic unique case names satisfy the language-neutral identity law
    assert findings == ()


@pytest.mark.parametrize(
    ("replacement", "rule_id"),
    (
        pytest.param("// Given: ...", "TEST_GIVEN_WHEN_THEN", id="bare-section"),
        pytest.param(
            "assert!((observed_name - value_name).abs() < 0.1);",
            "TEST_TOLERANCE_REASON",
            id="unreasoned-tolerance",
        ),
    ),
)
def test_should_fire_contract_rule_when_rust_section_or_tolerance_is_unqualified(
    tmp_path: Path, replacement: str, rule_id: str
) -> None:
    # Given: one Rust behavior test with a bare section or unexplained tolerance
    source = (
        RUST_TEST_CONTROL_SOURCE.replace("// Given: one exact control value", replacement)
        if rule_id == "TEST_GIVEN_WHEN_THEN"
        else RUST_TEST_CONTROL_SOURCE.replace("assert_eq!(observed_name, value_name);", replacement)
    )
    path = tmp_path / "mutation.rs"
    path.write_text(source, encoding="utf-8")

    # When: the common behavior-test laws are applied to Rust syntax
    findings = rust_test_contract_findings((path,))

    # Then: exactly the selected existing contract identity fires
    assert len(findings) == 1
    assert findings[0].endswith(f": {rule_id}")


def test_should_fire_duplication_rule_when_rust_test_shapes_only_change_literals(
    tmp_path: Path,
) -> None:
    # Given: two Rust tests differing only in names, labels, and literal constants
    source = RUST_TEST_CONTROL_SOURCE.replace(
        "    }\n}",
        "    }\n\n"
        "    #[test]\n"
        "    fn should_preserve_value_when_second_control_runs() {\n"
        "        // Given: a second exact control value\n"
        "        let value_name = 2;\n"
        "        // When: the second value is observed\n"
        "        let observed_name = value_name;\n"
        "        // Then: the second exact value is retained\n"
        "        assert_eq!(observed_name, value_name);\n"
        "    }\n}",
    )
    path = tmp_path / "duplicate.rs"
    path.write_text(source, encoding="utf-8")

    # When: stable Rust test-body shapes are compared within the module file
    findings = rust_test_contract_findings((path,))

    # Then: the existing duplication identity reports the second structural clone
    assert len(findings) == 1
    assert findings[0].endswith(": TEST_DUPLICATION")


def test_should_ignore_contract_like_text_when_rust_literals_are_scanned(tmp_path: Path) -> None:
    # Given: a valid Rust test containing section and tolerance spellings only in literals
    source = RUST_TEST_CONTROL_SOURCE.replace(
        "let value_name = 1;",
        'let text_name = "// Given: fake .abs()";\n        let value_name = text_name.len();',
    )
    path = tmp_path / "literal.rs"
    path.write_text(source, encoding="utf-8")

    # When: the Rust adapter masks non-code before extracting test laws
    findings = rust_test_contract_findings((path,))

    # Then: literal text cannot forge sections or trigger tolerance findings
    assert findings == ()


def test_should_select_only_collected_files_when_rust_test_paths_are_resolved(
    tmp_path: Path,
) -> None:
    # Given: one Rust behavior-test file and one production-only source file
    test_path = tmp_path / "behavior.rs"
    source_path = tmp_path / "production.rs"
    test_path.write_text(RUST_TEST_CONTROL_SOURCE, encoding="utf-8")
    source_path.write_text("fn readable_name() {}\n", encoding="utf-8")

    # When: Rust test-file discovery examines both regular sources
    paths = rust_test_paths((source_path, test_path))

    # Then: only the source containing a collected test function is returned
    assert paths == (test_path,)


def test_should_mask_rust_file_once_per_file_when_resolving_test_paths_and_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a Rust file with many functions and test attributes and a call-counting mask wrapper
    helpers = "\n".join(f"fn helper_{index}() -> usize {{ {index} }}" for index in range(30))
    tests = "\n".join(
        f"    #[test]\n"
        f"    fn should_handle_case_{index}() {{\n"
        f"        // Given: input {index}\n"
        f"        let value = helper_{index}();\n"
        f"        // When: inspected\n"
        f"        let observed = value + {index};\n"
        f"        // Then: expected\n"
        f"        assert_eq!(observed, {index * 2});\n"
        f"    }}"
        for index in range(10)
    )
    source = f"{helpers}\n#[cfg(test)]\nmod when_many_items_exist {{\n{tests}\n}}\n"
    path = tmp_path / "many_items.rs"
    path.write_text(source, encoding="utf-8")
    whole_file_calls: list[bool] = []
    original_mask = rust_lexical.mask_rust_non_code

    def counted_mask(
        text: str, *, preserve_comments: bool = False, preserve_literals: bool = False
    ) -> str:
        if text == source:
            whole_file_calls.append(preserve_literals)
        return original_mask(
            text, preserve_comments=preserve_comments, preserve_literals=preserve_literals
        )

    monkeypatch.setattr(rust_lexical, "mask_rust_non_code", counted_mask)
    monkeypatch.setattr(rust_test_contract, "mask_rust_non_code", counted_mask)

    # When: test discovery and contract checking scan the multi-function file
    selected = rust_test_paths((path,))
    discovery_calls = len(whole_file_calls)
    whole_file_calls.clear()
    findings = rust_test_contract_findings(selected)
    contract_calls = len(whole_file_calls)

    # Then: each pass masks the whole file at most twice instead of scaling with item count
    max_whole_file_masks = 2
    assert selected == (path,)
    assert findings == ()
    assert discovery_calls <= max_whole_file_masks
    assert contract_calls <= max_whole_file_masks


def test_should_match_uncached_rust_lexical_helpers_when_precomputed_state_is_passed() -> None:
    # Given: a Rust file with stacked attributes, doc attributes, raw strings, and multiple spans
    source = (
        "use std::fmt;\n"
        '#[doc = "module documentation"]\n'
        'const DECOY: &str = r#"#[test]\nfn fake_test() {}"#;\n'
        "#[inline]\n"
        "fn helper() -> usize { 1 }\n"
        "#[cfg(test)]\n"
        "mod when_precomputed_state_is_reused {\n"
        "    #[rstest]\n"
        "    #[case::alpha(1)]\n"
        "    #[case::beta(2)]\n"
        "    fn should_match_uncached_output(#[case] value: usize) {\n"
        "        assert!(value > 0);\n"
        "    }\n"
        "}\n"
    )
    masked = rust_lexical.mask_rust_non_code(source)
    attributes = rust_lexical.rust_attributes(source, masked=masked)
    spans = rust_lexical.rust_source_spans(masked)

    # When: precomputed mask and attributes are passed into the Rust lexical helpers
    # Then: every helper returns bit-for-bit identical output to the uncached single-arg calls
    assert attributes == rust_lexical.rust_attributes(source)
    assert rust_lexical.rust_import_ranges(
        source, masked=masked
    ) == rust_lexical.rust_import_ranges(source)
    assert rust_lexical.rust_code_line_numbers(
        source, masked=masked, attributes=attributes
    ) == rust_lexical.rust_code_line_numbers(source)
    assert spans
    for span in spans:
        assert rust_lexical.attributes_before(
            source, span.start_offset, masked=masked, attributes=attributes
        ) == rust_lexical.attributes_before(source, span.start_offset)
