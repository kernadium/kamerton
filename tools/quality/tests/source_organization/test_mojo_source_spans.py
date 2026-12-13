"""Firing Mojo span controls, including real retained source observations."""

from pathlib import Path

import pytest
from kamerton_quality.gate_registry import APPROVED_BUDGETS, SourceBudgets
from kamerton_quality.source_audit.mojo_source_audit import audit_mojo_file
from kamerton_quality.source_audit.mojo_source_spans import MojoSpanError, mojo_source_spans

_ROOT = Path(__file__).resolve().parents[4]


def test_should_count_generic_suites_when_literals_and_attributes_are_present() -> None:
    # Given: multiline Mojo generics, a static method and non-code branch tokens.
    source = """struct Container[Element: Copyable](Copyable):
    @staticmethod
    def select[
        Result: Copyable,
    ](value: Result) -> Result:
        # if for while except: not a branch
        var literal = "if for while except"
        if True:
            return value
        return value
"""
    # When: physical spans and Python-equivalent branch nodes are counted.
    spans = mojo_source_spans(source)
    # Then: the generic header and decorator do not masquerade as declarations.
    assert [
        (row.kind, row.name, row.line_number, row.line_count, row.complexity) for row in spans
    ] == [("class", "Container", 1, 10, 0), ("function", "select", 3, 8, 2)]


def test_should_exclude_nested_body_when_enclosing_complexity_is_counted() -> None:
    # Given: a nested function/type with branches and one outer conditional.
    source = """def outer() raises:
    def inner():
        if True:
            pass
    struct Inner:
        def action(self):
            while False:
                pass
    if False:
        pass
"""
    # When: each declaration is counted independently.
    spans = mojo_source_spans(source)
    # Then: nested control flow is not charged twice to the outer function.
    assert [(row.name, row.complexity) for row in spans] == [
        ("outer", 2),
        ("inner", 2),
        ("Inner", 0),
        ("action", 2),
    ]


@pytest.mark.parametrize(
    "source",
    [
        "def malformed[() raises:\n    pass\n",
        "def missing():\n",
        'def broken():\n    var text = "unterminated\n',
        "fn ():\n    pass\n",
    ],
    ids=["malformed-generic", "missing-body", "unterminated-string", "missing-name"],
)
def test_should_refuse_unknown_span_when_structural_input_is_invalid(source: str) -> None:
    # Given: an input whose physical declaration boundaries cannot be established.
    # When: the parser is asked to produce spans.
    # Then: it raises instead of returning a clean empty census.
    with pytest.raises(MojoSpanError):
        mojo_source_spans(source)


@pytest.mark.parametrize(
    ("source", "budgets", "rule"),
    [
        ("def readable():\n    pass\n", SourceBudgets(1, 80, 300, 10), "SOURCE_MODULE_SIZE"),
        ("def readable():\n    pass\n", SourceBudgets(450, 1, 300, 10), "SOURCE_FUNCTION_SIZE"),
        (
            "struct Readable:\n    var value: Int\n",
            SourceBudgets(450, 80, 1, 10),
            "SOURCE_CLASS_SIZE",
        ),
        (
            "def readable():\n    if True:\n        pass\n",
            SourceBudgets(450, 80, 300, 1),
            "SOURCE_COMPLEXITY",
        ),
        (
            "def readable(x: Int):\n    pass\n",
            APPROVED_BUDGETS,
            "SOURCE_SINGLE_CHARACTER_IDENTIFIER",
        ),
        (
            "def readable():\n    # noqa\n    pass\n",
            APPROVED_BUDGETS,
            "SOURCE_SUPPRESSION_FORBIDDEN",
        ),
    ],
    ids=["module-size", "function-size", "class-size", "complexity", "short-name", "suppression"],
)
def test_should_fire_existing_rule_when_each_budget_is_exceeded(
    tmp_path: Path,
    source: str,
    budgets: SourceBudgets,
    rule: str,
) -> None:
    # Given: one seeded violation of an unchanged existing source law.
    path = tmp_path / "control.mojo"
    path.write_text(source)
    # When: the Mojo follower applies those budgets.
    found = audit_mojo_file(path, budgets)
    # Then: the specific existing rule fires.
    assert rule in {row.rule_id for row in found}


def test_should_keep_borrowed_gpu_member_when_owned_short_name_is_rejected(tmp_path: Path) -> None:
    # Given: an unrenamable vendor member next to an authored short parameter.
    path = tmp_path / "control.mojo"
    path.write_text("def readable(x: Int):\n    var batch_index = block_idx.x\n")
    # When: readable identifiers are audited.
    found = audit_mojo_file(path, APPROVED_BUDGETS)
    # Then: only the authored binding is reported, not the max.gpu ABI member.
    assert [(row.line_number, row.message) for row in found] == [(1, "x")]


@pytest.mark.parametrize(
    ("relative", "name", "start", "count", "complexity"),
    [
        ("configuration/parameter_shapes.mojo", "_expected_descriptor_contract", 233, 10, 4),
        ("diagnostics/completed_reset_types.mojo", "identifier", 39, 8, 3),
    ],
    ids=["descriptor-contract", "completed-reset-identifier"],
)
def test_should_match_manual_source_count_when_real_flagged_function_is_parsed(
    relative: str,
    name: str,
    start: int,
    count: int,
    complexity: int,
) -> None:
    # Given: actual source inspected line by line, including the bounded lookup refactor.
    source = (_ROOT / "src/mojo/kamerton_mojo" / relative).read_text()
    # When: the parser counts the named actual function.
    span = next(row for row in mojo_source_spans(source) if row.name == name)
    # Then: independent physical endpoints and branch counts agree exactly.
    assert (span.line_number, span.line_count, span.complexity) == (start, count, complexity)
