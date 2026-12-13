"""Source payloads for the five test-contract mutation probes."""

from pathlib import Path

from ..gate_registry import RegistryError
from ..source_audit.source_audit_lexical import (
    csharp_test_contract_findings,
    python_test_contract_findings,
)
from .cpp_test_contract import cpp_test_contract_findings
from .rust_test_contract import rust_test_contract_findings

JULIA_TEST_CONTROL_SOURCE = """@testset "Should preserve value when the control runs" begin
    # Given: one exact control value
    value_name = 1
    # When: the value is observed
    observed_name = value_name
    # Then: the exact control value is preserved
    @test observed_name == value_name
end
"""
JULIA_TEST_MUTATION_SOURCES = {
    "TEST_NAME": JULIA_TEST_CONTROL_SOURCE.replace(
        "Should preserve value when the control runs", "bad name"
    ),
    "TEST_GIVEN_WHEN_THEN": JULIA_TEST_CONTROL_SOURCE.replace(
        "Given: one exact control value", "Given: ..."
    ),
    "TEST_PARAMETER_IDS": JULIA_TEST_CONTROL_SOURCE.replace(
        "begin\n", "for row_value in (1, 2)\n", 1
    ),
    "TEST_TOLERANCE_REASON": JULIA_TEST_CONTROL_SOURCE.replace(
        "observed_name == value_name", "isapprox(observed_name, value_name; atol=0.1)"
    ),
    "TEST_DUPLICATION": JULIA_TEST_CONTROL_SOURCE
    + JULIA_TEST_CONTROL_SOURCE.replace("the control runs", "the second control runs").replace(
        "value_name = 1", "value_name = 2"
    ),
}

TEST_MUTATION_SOURCES = {
    "TEST_NAME": "def test_bad_name():\n    # Given: a starting value\n    value = 1\n"
    "    # When: the value is incremented\n    value += 1\n"
    "    # Then: the incremented value is truthy\n    assert value\n",
    "TEST_GIVEN_WHEN_THEN": "def test_should_fail_when_labels_are_strings():\n"
    "    # Given: ...\n    labels = '# Given # When # Then'\n"
    "    # When: ---\n    observed = labels\n"
    "    # Then: ???\n    assert observed\n",
    "TEST_PARAMETER_IDS": "import pytest\n"
    "@pytest.mark.parametrize('value', [pytest.param(1)])\n"
    "def test_should_pass_when_value_exists(value):\n    # Given: one parameter row\n"
    "    observed = value\n    # When: the row is evaluated\n    result = observed\n"
    "    # Then: the row value is truthy\n    assert result\n",
    "TEST_TOLERANCE_REASON": "import pytest\n"
    "def test_should_fail_when_tolerance_has_no_reason():\n"
    "    # Given: one floating-point value\n    value = 1.0\n"
    "    # When: an approximate expectation is created\n    result = pytest.approx(value)\n"
    "    # Then: the value is compared without a tolerance reason\n    assert value == result\n",
    "TEST_DUPLICATION": "def test_should_pass_when_first_constant():\n"
    "    # Given: the first constant\n    value = 1\n"
    "    # When: the constant is observed\n    result = value\n"
    "    # Then: the first result is truthy\n    assert result\n\n"
    "def test_should_pass_when_second_constant():\n"
    "    # Given: the second constant\n    value = 2\n"
    "    # When: the constant is observed\n    result = value\n"
    "    # Then: the second result is truthy\n    assert result\n",
}


def require_clean_test_contract_controls(temporary_path: Path) -> None:
    """Check the existing language fixture payloads before running their mutations."""

    test_control = temporary_path / "test_control.py"
    test_control.write_text(
        "def test_should_pass_when_control_is_valid():\n"
        "    # Given: one control value\n    value = 1\n"
        "    # When: the control value is observed\n    observed = value\n"
        "    # Then: the observed value matches the control\n    assert observed == value\n",
        encoding="utf-8",
    )
    if python_test_contract_findings((test_control,)):
        raise RegistryError("test-contract clean control failed")
    csharp_control = temporary_path / "ControlTests.cs"
    csharp_control.write_text(CSHARP_TEST_CONTROL_SOURCE, encoding="utf-8")
    if csharp_test_contract_findings((csharp_control,)):
        raise RegistryError("C# test-contract clean control failed")
    rust_control = temporary_path / "control.rs"
    rust_control.write_text(RUST_TEST_CONTROL_SOURCE, encoding="utf-8")
    if rust_test_contract_findings((rust_control,)):
        raise RegistryError("Rust test-contract clean control failed")
    cpp_control = temporary_path / "control.cpp"
    cpp_control.write_text(CPP_TEST_CONTROL_SOURCE, encoding="utf-8")
    if cpp_test_contract_findings((cpp_control,)):
        raise RegistryError("C++ test-contract clean control failed")


CSHARP_TEST_CONTROL_SOURCE = """using Xunit;
internal sealed class ControlTests
{
    [Theory]
    [InlineData(1, Label = "one")]
    public void ShouldPreserveValueWhenRowRuns(int value)
    {
        // Given: a labeled value row
        int expected = 1;
        // When: the row value is observed
        int observed = value;
        // Then: the row value matches the expectation
        Assert.Equal(expected, observed);
    }
}
"""

CSHARP_TEST_MUTATION_SOURCES = {
    "TEST_GIVEN_WHEN_THEN": CSHARP_TEST_CONTROL_SOURCE.replace(": a labeled value row", ": ...")
    .replace(": the row value is observed", ": ---")
    .replace(": the row value matches the expectation", ": ???"),
    "TEST_PARAMETER_IDS": CSHARP_TEST_CONTROL_SOURCE.replace(', Label = "one"', ""),
}

RUST_TEST_CONTROL_SOURCE = """#[cfg(test)]
mod when_one_control_value_is_observed {
    #[test]
    fn should_preserve_value_when_control_runs() {
        // Given: one exact control value
        let value_name = 1;
        // When: the value is observed
        let observed_name = value_name;
        // Then: the exact value is retained
        assert_eq!(observed_name, value_name);
    }
}
"""

RUST_TEST_MUTATION_SOURCES = {
    "TEST_NAME": RUST_TEST_CONTROL_SOURCE.replace(
        "should_preserve_value_when_control_runs", "bad_name"
    ),
    "TEST_GIVEN_WHEN_THEN": RUST_TEST_CONTROL_SOURCE.replace(
        "Given: one exact control value", "Given: ..."
    )
    .replace("When: the value is observed", "When: ---")
    .replace("Then: the exact value is retained", "Then: ???"),
    "TEST_PARAMETER_IDS": """#[cfg(test)]
mod when_one_parameter_row_is_observed {
    use rstest::rstest;

    #[rstest]
    #[case(1)]
    fn should_preserve_value_when_parameter_row_runs(#[case] value_name: usize) {
        // Given: one parameter row
        let expected_name = 1;
        // When: the row value is observed
        let observed_name = value_name;
        // Then: the row retains its exact value
        assert_eq!(observed_name, expected_name);
    }
}
""",
    "TEST_TOLERANCE_REASON": RUST_TEST_CONTROL_SOURCE.replace(
        "assert_eq!(observed_name, value_name);",
        "assert!((observed_name - value_name).abs() < 0.1);",
    ),
    "TEST_DUPLICATION": RUST_TEST_CONTROL_SOURCE.replace(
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
    ),
}

CPP_TEST_CONTROL_SOURCE = """TEST_CASE("Should preserve a value when the control is evaluated") {
  // Given: one exact control value
  const int expected_value = 1;
  // When: the control value is observed
  const int observed_value = expected_value;
  // Then: the value is preserved exactly
  CHECK(observed_value == expected_value);
}
"""

CPP_TEST_MUTATION_SOURCES = {
    "TEST_NAME": CPP_TEST_CONTROL_SOURCE.replace(
        "Should preserve a value when the control is evaluated", "bad name"
    ),
    "TEST_GIVEN_WHEN_THEN": CPP_TEST_CONTROL_SOURCE.replace(
        "// When: the control value is observed", "// When/Then: the control is checked"
    ).replace("  // Then: the value is preserved exactly\n", ""),
    "TEST_PARAMETER_IDS": CPP_TEST_CONTROL_SOURCE.replace(
        "const int expected_value = 1;", "const int expected_value = GENERATE(1, 2);"
    ),
    "TEST_TOLERANCE_REASON": CPP_TEST_CONTROL_SOURCE.replace(
        "CHECK(observed_value == expected_value);", "CHECK(observed_value == doctest::Approx(1.0));"
    ),
    "TEST_DUPLICATION": CPP_TEST_CONTROL_SOURCE
    + CPP_TEST_CONTROL_SOURCE.replace(
        "the control is evaluated", "a second control is evaluated"
    ).replace("expected_value = 1", "expected_value = 2"),
}

__all__ = [
    "CPP_TEST_CONTROL_SOURCE",
    "CPP_TEST_MUTATION_SOURCES",
    "CSHARP_TEST_CONTROL_SOURCE",
    "CSHARP_TEST_MUTATION_SOURCES",
    "JULIA_TEST_CONTROL_SOURCE",
    "JULIA_TEST_MUTATION_SOURCES",
    "RUST_TEST_CONTROL_SOURCE",
    "RUST_TEST_MUTATION_SOURCES",
    "TEST_MUTATION_SOURCES",
]
