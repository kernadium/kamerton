"""Behavior tests for C++ [[maybe_unused]] and per-instance NOLINT(misc-unused-*) rules."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.checker_controls.checker_registry import collect_integrity_findings
from kamerton_quality.gate_registry import (
    SourceBudgets,
    load_json_object,
    validate_quality_registry,
)
from kamerton_quality.source_audit.source_audit_cpp import (
    audit_cpp_file,
    cpp_admitted_suppressions,
)

_ROOT = Path(__file__).resolve().parents[5]
_BUDGETS = SourceBudgets(450, 80, 300, 10)


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        pytest.param(
            "[[maybe_unused]] int reserved = 0; // ABI slot placeholder\n",
            ["sample.cpp:1: [[maybe_unused]]: ABI slot placeholder"],
            id="same-line-maybe-unused",
        ),
        pytest.param(
            "// Callback signature is fixed by interface.\n"
            "void hook([[maybe_unused]] int tag) {}\n",
            ["sample.cpp:2: [[maybe_unused]]: Callback signature is fixed by interface."],
            id="preceding-line-maybe-unused",
        ),
        pytest.param(
            "void hook(int tag) {} // NOLINT(misc-unused-parameters) -- C ABI callback\n",
            ["sample.cpp:1: NOLINT(misc-unused-parameters): C ABI callback"],
            id="same-line-nolint-unused-param",
        ),
        pytest.param(
            "// Kept for template ADL lookup.\n"
            "// NOLINTNEXTLINE(misc-unused-using-decls)\n"
            "using std::swap;\n",
            ["sample.cpp:2: NOLINT(misc-unused-using-decls): Kept for template ADL lookup."],
            id="nolintnextline-unused-using",
        ),
    ),
)
def test_should_admit_and_list_reasoned_cpp_unused_suppression_when_scoped(
    tmp_path: Path, source: str, expected: list[str]
) -> None:
    # Given: a C++ source file with one reasoned per-instance unused-code suppression.
    source_file = tmp_path / "sample.cpp"
    source_file.write_text(source, encoding="utf-8")

    # When: the C++ source audit and admitted-suppression scanner inspect the file.
    findings = audit_cpp_file(source_file, _BUDGETS)
    listed = cpp_admitted_suppressions((source_file,))

    # Then: zero findings fire and the suppression is explicitly listed.
    assert findings == []
    assert [item.render(tmp_path) for item in listed] == expected


@pytest.mark.parametrize(
    "source",
    (
        pytest.param("[[maybe_unused]] int unreasoned = 0;\n", id="unreasoned-maybe-unused"),
        pytest.param("[[maybe_unused]] int blank = 0; // ---\n", id="punctuation-maybe-unused"),
        pytest.param("void hook(int tag) {} // NOLINT\n", id="blanket-nolint"),
        pytest.param(
            "void hook(int tag) {} // NOLINT(misc-unused-parameters)\n",
            id="unreasoned-nolint-unused",
        ),
        pytest.param(
            "// Reason; Owner: CPP\n"
            "// NOLINTBEGIN(misc-unused-parameters)\n"
            "void hook(int tag) {}\n"
            "// NOLINTEND(misc-unused-parameters)\n",
            id="nolintbegin-unused-forbidden",
        ),
        pytest.param(
            '#pragma clang diagnostic ignored "-Wunused-parameter"\n',
            id="pragma-ignored-forbidden",
        ),
    ),
)
def test_should_reject_unapproved_cpp_unused_suppression_when_audited(
    tmp_path: Path, source: str
) -> None:
    # Given: a C++ file with an unreasoned, blanket, block-scoped, or pragma suppression.
    source_file = tmp_path / "forbidden.cpp"
    source_file.write_text(source, encoding="utf-8")

    # When: the C++ source audit runs on the file.
    findings = audit_cpp_file(source_file, _BUDGETS)

    # Then: SOURCE_SUPPRESSION_FORBIDDEN fires and nothing is listed as admitted.
    assert any(item.rule_id == "SOURCE_SUPPRESSION_FORBIDDEN" for item in findings)
    assert cpp_admitted_suppressions((source_file,)) == ()


def test_should_list_admitted_suppressions_when_registered_cpp_audit_runs() -> None:
    # Given: the live registered C++ components including tensor_conversion.cpp's [[maybe_unused]].
    components = validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)
    decision = load_json_object(_ROOT / "spec/decisions/COV-001.json")

    # When: integrity findings run on the registered C++ components.
    integrity = collect_integrity_findings(_ROOT, components, (), decision, frozenset({"cpp"}))

    # Then: zero C++ source findings fire and the reasoned [[maybe_unused]] is explicitly listed.
    assert integrity.source == ()
    assert (
        "CPP_ADMITTED_SUPPRESSION: src/cpp/dtypes/source/tensor_conversion.cpp:32: "
        "[[maybe_unused]]: Callback signature is fixed by for_each_logical_index; "
        "visitor reads logical_indices only."
    ) in integrity.suppressions
