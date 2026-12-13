"""C++ controls for the existing behavior-test audit, including combined-label refusal."""

from pathlib import Path

import pytest
from kamerton_quality.source_ownership.source_ownership import CPP_TEST_ROOTS
from kamerton_quality.test_contracts.cpp_test_contract import (
    ToleranceAnnotation,
    cpp_test_contract_findings,
    cpp_test_paths,
    cpp_tolerance_annotations,
    mask_cpp_non_code,
    run_test_contract_probe,
)
from kamerton_quality.test_contracts.mutation_spec_test_contract import (
    CPP_TEST_CONTROL_SOURCE,
    CPP_TEST_MUTATION_SOURCES,
)


@pytest.mark.parametrize(
    "mutation_id",
    (
        pytest.param("TEST_NAME", id="name"),
        pytest.param("TEST_GIVEN_WHEN_THEN", id="separate-phases"),
        pytest.param("TEST_PARAMETER_IDS", id="case-identity"),
        pytest.param("TEST_DUPLICATION", id="duplicate-shape"),
        pytest.param("TEST_TOLERANCE_REASON", id="tolerance-reason"),
    ),
)
def test_should_fire_each_existing_rule_when_cpp_test_source_mutates(
    tmp_path: Path, mutation_id: str
) -> None:
    # Given: the exact adjacent C++ source fixture for one existing test-contract identity
    source = CPP_TEST_MUTATION_SOURCES[mutation_id]
    # When: the same adapter used by the registered test audit checks the mutation
    fired = run_test_contract_probe(mutation_id, tmp_path, source)
    # Then: that rule fires without an unrelated finding masking its identity
    assert fired


@pytest.mark.parametrize(
    "source",
    (
        pytest.param(CPP_TEST_CONTROL_SOURCE, id="separate-comments"),
        pytest.param(
            CPP_TEST_CONTROL_SOURCE.replace("expected_value = 1", "expected_value = 0x1'000")
            .replace("// Given: one exact control value", 'GIVEN("one exact control value") {}')
            .replace("// When: the control value is observed", 'WHEN("the control is observed") {}')
            .replace(
                "// Then: the value is preserved exactly", 'THEN("the value is preserved") {}'
            ),
            id="native-doctest-and-digit-separator",
        ),
    ),
)
def test_should_accept_phase_forms_when_cpp_sections_are_separate(
    tmp_path: Path, source: str
) -> None:
    # Given: one named behavior with native doctest or separate meaningful comment phases
    path = tmp_path / "control.cpp"
    path.write_text(source, encoding="utf-8")
    # When: the existing behavior-test rules are applied through the C++ adapter
    findings = cpp_test_contract_findings((path,))
    # Then: valid native forms and numeric digit separators do not fabricate findings
    assert findings == ()


def test_should_ignore_fake_labels_when_cpp_strings_contain_phase_text(tmp_path: Path) -> None:
    # Given: a test whose raw string advertises phase markers but whose body has no sections
    path = tmp_path / "fake.cpp"
    path.write_text(
        'TEST_CASE("Should reject fake sections when labels are literal data") {\n'
        'const char *payload = R"tag(\n// Given: fake\n// When: fake\n// Then: fake\n)tag";\n'
        "CHECK(payload != nullptr);\n}\n",
        encoding="utf-8",
    )
    # When: the lexer masks raw strings without dropping real executable identifiers
    findings = cpp_test_contract_findings((path,))
    # Then: literal data cannot satisfy the registered separate-section identity
    assert len(findings) == 1
    assert findings[0].endswith(": TEST_GIVEN_WHEN_THEN")
    assert "CHECK" in mask_cpp_non_code(path.read_text(encoding="utf-8"))


def test_should_select_family_tests_when_both_cpp_components_are_registered() -> None:
    # Given: the actual private family sources and both prospective component identities
    root = Path(__file__).resolve().parents[4]
    # When: the existing audit selects the complete two-engine test profile
    paths = cpp_test_paths(root, ("cpp_hip", "cpp_kokkos"))
    # Then: both engines and shared tests are audited without invoking a backend
    assert any("/hip/tests/" in str(path) for path in paths)
    assert any("/kokkos/tests/" in str(path) for path in paths)
    assert any("/contracts/tests/" in str(path) for path in paths)
    assert cpp_test_paths(root, ()) == ()


def test_should_audit_adjacent_suffix_when_an_engine_test_name_is_invalid(
    tmp_path: Path, adjacent_cpp_suffix: str
) -> None:
    # Given: every admitted test root and a malformed name in one additional C/C++ suffix.
    for root in CPP_TEST_ROOTS:
        (tmp_path / root).mkdir(parents=True, exist_ok=True)
    source = tmp_path / f"src/cpp/hip/tests/adjacent{adjacent_cpp_suffix}"
    source.write_text(CPP_TEST_CONTROL_SOURCE.replace("Should ", "Invalid ", 1))
    # When: production test enumeration feeds the actual behavior-contract audit.
    selected = cpp_test_paths(tmp_path, ("cpp_hip",))
    findings = cpp_test_contract_findings(selected)
    # Then: the source is selected and its name-rule negative fires.
    assert source in selected
    assert len(findings) == 1 and findings[0].endswith(": TEST_NAME")


def test_should_accept_and_list_tolerance_when_adjacent_reason_explains_cause_and_bound(
    tmp_path: Path,
) -> None:
    # Given: a non-stored-answer C++ test with single-line and two-line // Tolerance: comments
    # immediately preceding std::abs assertions, including a wrapped call.
    path = tmp_path / "inspection_tests.cpp"
    path.write_text(
        'TEST_CASE("Should bound diagnostic correlation when FMA shifts one bit") {\n'
        "  // Given: a reference correlation score\n"
        "  constexpr double reference = 0.5;\n"
        "  // When: the score is compared with its absolute budget\n"
        "  const auto matches_reference = [](double score) {\n"
        "    // Tolerance: Fusing a multiply and add can shift the last bit.\n"
        "    // This score lies in [0, 1]; its absolute error budget is 1e-12.\n"
        "    return std::abs(score - reference) <= 1e-12;\n"
        "  };\n"
        "  // Then: the justified wrapped check passes and lists its reason\n"
        "  // Tolerance: Host rounding shifts one mantissa bit; 1e-12 bounds [0, 1].\n"
        "  CHECK(\n"
        "      std::abs(reference - 0.5) <= 1e-12);\n"
        "  CHECK(matches_reference(0.5));\n"
        "}\n",
        encoding="utf-8",
    )
    # When: the C++ test contract and tolerance annotation lister inspect the file.
    findings = cpp_test_contract_findings((path,))
    annotations = cpp_tolerance_annotations((path,))
    # Then: no finding fires and every // Tolerance: block is listed with its exact line.
    assert findings == ()
    assert annotations == (
        ToleranceAnnotation(
            path,
            6,
            "Fusing a multiply and add can shift the last bit. "
            "This score lies in [0, 1]; its absolute error budget is 1e-12.",
        ),
        ToleranceAnnotation(
            path,
            11,
            "Host rounding shifts one mantissa bit; 1e-12 bounds [0, 1].",
        ),
    )
    assert annotations[0].render(tmp_path) == (
        "inspection_tests.cpp:6: Tolerance: Fusing a multiply and add can shift the last bit. "
        "This score lies in [0, 1]; its absolute error budget is 1e-12."
    )


@pytest.mark.parametrize(
    "reason",
    (
        pytest.param("Host rounding shifts one bit; 0.5 bounds the score.", id="decimal"),
        pytest.param("Accumulation error stays <= 16 across lanes.", id="integer-limit"),
        pytest.param("Host rounding differs by at most 2 ulp.", id="ulp-limit"),
    ),
)
def test_should_accept_freestanding_numeric_bounds_when_tolerance_reason_is_checked(
    tmp_path: Path, reason: str
) -> None:
    # Given: a non-stored-answer C++ test whose // Tolerance: states a free-standing bound.
    path = tmp_path / "valid_bounds_tests.cpp"
    path.write_text(
        CPP_TEST_CONTROL_SOURCE.replace(
            "  CHECK(observed_value == expected_value);\n",
            f"  // Tolerance: {reason}\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
        ),
        encoding="utf-8",
    )
    # When: the C++ test-contract checker audits the test.
    findings = cpp_test_contract_findings((path,))
    # Then: free-standing numeric magnitudes satisfy the bound check.
    assert findings == ()


@pytest.mark.parametrize(
    "snippet",
    (
        pytest.param(
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="bare-tolerance-without-comment",
        ),
        pytest.param(
            "  // Tolerance:\n  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="empty-tolerance-comment",
        ),
        pytest.param(
            "  // Tolerance: TODO close enough for 1e-12\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="placeholder-tolerance-comment",
        ),
        pytest.param(
            "  // Tolerance: FMA contraction shifts the last mantissa bit\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="missing-numeric-bound-size",
        ),
        pytest.param(
            "  // Tolerance: FP32 rounding differs here\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="bare-fp32-dtype-token-not-a-bound",
        ),
        pytest.param(
            "  // Tolerance: BF16 storage differs here\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="bare-bf16-dtype-token-not-a-bound",
        ),
        pytest.param(
            "  // Tolerance: FP64 accumulation differs here\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="bare-fp64-dtype-token-not-a-bound",
        ),
        pytest.param(
            "  // Tolerance: Q8 quantization differs here\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="bare-q8-dtype-token-not-a-bound",
        ),
        pytest.param(
            "  // Tolerance: 32-bit rounding differs here\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="bit-width-token-not-a-bound",
        ),
        pytest.param(
            "  // Tolerance: 1e-12\n  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="missing-cause-words",
        ),
        pytest.param(
            "  // Tolerance: 11 22 33 44\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="digits-only-not-prose",
        ),
        pytest.param(
            "  // Tolerance: FMA shifts one bit; 1e-12 bounds [0, 1].\n\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="blank-line-separates-comment",
        ),
        pytest.param(
            "  // Tolerance: FMA shifts one bit; 1e-12 bounds [0, 1].\n"
            "  const int gap = observed_value;\n"
            "  CHECK(std::abs(gap - expected_value) <= 1e-12);\n",
            id="comment-on-different-statement",
        ),
        pytest.param(
            "  // Tolerance: FMA shifts one bit; 1e-12 bounds [0, 1].\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="second-tolerance-without-comment",
        ),
        pytest.param(
            '  const char *fake = "\\n// Tolerance: FMA shifts one bit; 1e-12 bounds [0, 1].\\n";\n'
            "  (void)fake;\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="string-literal-cannot-spoof-comment",
        ),
        pytest.param(
            "  /* Tolerance: FMA shifts one bit; 1e-12 bounds [0, 1]. */\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="block-comment-not-accepted",
        ),
        pytest.param(
            "  /*\n"
            "  // Tolerance: FMA shifts one bit; 1e-12 bounds [0, 1]. */\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="slash-inside-block-comment-not-accepted",
        ),
        pytest.param(
            "  const char *prefix =\n"
            '      "prefix" // Tolerance: FMA shifts one bit; 1e-12 bounds [0, 1].\n'
            "  ; (void)prefix;\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="inline-comment-after-string-literal",
        ),
        pytest.param(
            "  const char *prefix =\n"
            '      "prefix" // Tolerance: FMA shifts one bit; 1e-12 bounds [0, 1].\n'
            "  ; CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="inline-string-comment-before-semicolon-check",
        ),
        pytest.param(
            "  // Tolerance: FMA shifts one bit; 1e-12 bounds [0, 1].\n"
            "#if 0\n"
            "  unrelated_call()\n"
            "#endif\n"
            "  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
            id="preprocessor-if-separates-comment",
        ),
        pytest.param(
            "  // Tolerance: FMA shifts one bit; 1e-12 bounds [0, 1].\n"
            "#define LOCAL_EPS 1e-12\n"
            "  CHECK(std::abs(observed_value - expected_value) <= LOCAL_EPS);\n",
            id="preprocessor-define-separates-comment",
        ),
    ),
)
def test_should_refuse_tolerance_when_reason_is_missing_stale_or_non_substantive(
    tmp_path: Path, snippet: str
) -> None:
    # Given: a C++ test containing an approximate comparison with a defective or absent reason.
    path = tmp_path / "invalid_tolerance_tests.cpp"
    path.write_text(
        CPP_TEST_CONTROL_SOURCE.replace("  CHECK(observed_value == expected_value);\n", snippet),
        encoding="utf-8",
    )
    # When: the C++ test-contract checker audits the file.
    findings = cpp_test_contract_findings((path,))
    # Then: TEST_TOLERANCE_REASON fires without passing the defective comment.
    assert len(findings) == 1 and findings[0].endswith(": TEST_TOLERANCE_REASON")


@pytest.mark.parametrize(
    ("relative_path", "extra_header", "reason"),
    (
        pytest.param(
            "selftest/route_tests.cpp",
            "",
            "FMA shifts one bit; 1e-12 bounds [0, 1].",
            id="selftest-folder",
        ),
        pytest.param(
            "golden_matrix_tests.cpp",
            "",
            "FMA shifts one bit; 1e-12 bounds [0, 1].",
            id="golden-filename",
        ),
        pytest.param(
            "numeric_tests.cpp",
            '#include "kamerton/artifacts/selftest_fixture.hpp"\n',
            "FMA shifts one bit; 1e-12 bounds [0, 1].",
            id="selftest-fixture-include",
        ),
        pytest.param(
            "numeric_tests.cpp",
            '#include "../../../test/common_selftest_test_support.hpp"\n',
            "FMA shifts one bit; 1e-12 bounds [0, 1].",
            id="prefixed-selftest-support-include",
        ),
        pytest.param(
            "numeric_tests.cpp",
            '#include "../../../test/current_golden_test_support.hpp"\n',
            "FMA shifts one bit; 1e-12 bounds [0, 1].",
            id="current-golden-support-include",
        ),
        pytest.param(
            "numeric_tests.cpp",
            '#include "kamerton/runner/selftest.hpp"\n',
            "FMA shifts one bit; 1e-12 bounds [0, 1].",
            id="runner-selftest-header-include",
        ),
        pytest.param(
            "numeric_tests.cpp",
            'const char *asset = "spec/assets/tensorpack/sample.bin";\n',
            "FMA shifts one bit; 1e-12 bounds [0, 1].",
            id="spec-assets-fixture-literal",
        ),
        pytest.param(
            "numeric_tests.cpp",
            'const char *root = "docs/evidence/goldens/v1";\n',
            "FMA shifts one bit; 1e-12 bounds [0, 1].",
            id="goldens-root-literal",
        ),
        pytest.param(
            "numeric_tests.cpp",
            "",
            "FMA shifts the stored answer by 1e-12 on [0, 1].",
            id="reason-names-stored-answer",
        ),
    ),
)
def test_should_refuse_tolerance_comment_when_test_judges_stored_answers(
    tmp_path: Path, relative_path: str, extra_header: str, reason: str
) -> None:
    # Given: a stored-answer C++ test that attempts to justify std::abs via // Tolerance:.
    path = tmp_path / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    body = CPP_TEST_CONTROL_SOURCE.replace(
        "  CHECK(observed_value == expected_value);\n",
        f"  // Tolerance: {reason}\n  CHECK(std::abs(observed_value - expected_value) <= 1e-12);\n",
    )
    path.write_text(extra_header + body, encoding="utf-8")
    # When: the C++ test-contract checker audits the stored-answer test.
    findings = cpp_test_contract_findings((path,))
    # Then: Limit 1 fails closed with TEST_TOLERANCE_REASON even when the comment is well-formed.
    assert len(findings) == 1 and findings[0].endswith(": TEST_TOLERANCE_REASON")


@pytest.mark.parametrize(
    "relative_path",
    (
        pytest.param("src/cpp/kokkos/tests/runner/dispatch_tests.cpp", id="dispatch-tests"),
        pytest.param(
            "src/cpp/kokkos/tests/diagnostics/engine_snapshot_tests.cpp", id="engine-snapshot"
        ),
        pytest.param(
            "src/cpp/hip/tests/configuration/configuration_oracle_tests.cpp", id="config-oracle"
        ),
        pytest.param(
            "src/cpp/hip/tests/configuration/initialization_record_tests.cpp", id="init-record"
        ),
        pytest.param(
            "src/cpp/kokkos/tests/runner/private_capability_tests.cpp", id="private-capability"
        ),
        pytest.param(
            "src/cpp/kokkos/tests/runner/resident_capability_tests.cpp", id="resident-capability"
        ),
        pytest.param(
            "src/cpp/test/shared_protocol_command_tests.cpp", id="shared-protocol-command"
        ),
    ),
)
def test_should_refuse_injected_tolerance_when_real_stored_answer_cpp_tests_are_audited(
    tmp_path: Path, relative_path: str
) -> None:
    # Given: a real repository stored-answer/selftest/golden C++ test with an appended valid
    # // Tolerance: comment and std::abs assertion.
    root = Path(__file__).resolve().parents[4]
    copied = tmp_path / relative_path
    copied.parent.mkdir(parents=True, exist_ok=True)
    injected = (
        '\nTEST_CASE("Should refuse tolerance injection when stored answers are loaded") {\n'
        "  // Given: a local reference value\n"
        "  const double expected = 1.0;\n"
        "  // When: the value is compared\n"
        "  // Then: Limit 1 still rejects // Tolerance:\n"
        "  // Tolerance: FMA contraction shifts one bit; 1e-12 bounds [0, 1].\n"
        "  CHECK(std::abs(expected - 1.0) <= 1e-12);\n"
        "}\n"
    )
    copied.write_text(
        (root / relative_path).read_text(encoding="utf-8") + injected, encoding="utf-8"
    )
    # When: the C++ test-contract checker audits the copied real stored-answer test file.
    findings = cpp_test_contract_findings((copied,))
    # Then: Limit 1 fails closed with TEST_TOLERANCE_REASON on every real stored-answer test.
    assert any(item.endswith(": TEST_TOLERANCE_REASON") for item in findings)
