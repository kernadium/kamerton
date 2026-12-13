"""C transport span and suppression negatives under unchanged source budgets."""

from pathlib import Path

import pytest
from kamerton_quality.gate_registry import APPROVED_BUDGETS, SourceBudgets
from kamerton_quality.source_audit.mojo_c_source_audit import audit_mojo_c_file
from kamerton_quality.source_audit.mojo_source_audit import audit_mojo_family


def test_should_ignore_literals_when_c_branches_are_counted(tmp_path: Path) -> None:
    # Given: a small C transport with control-flow words only in non-code text.
    path = tmp_path / "control.c"
    path.write_text(
        'int readable(void) {\n  /* if while for */\n  const char *name = "if";\n  return 0;\n}\n'
    )
    # When: the lexical source follower counts its real body.
    findings = audit_mojo_c_file(path, APPROVED_BUDGETS)
    # Then: comments/literals add no branch or short-identifier finding.
    assert findings == []


@pytest.mark.parametrize(
    ("source", "budgets", "rule"),
    [
        ("int readable(void) { return 0; }\n", SourceBudgets(1, 80, 300, 10), None),
        (
            "int readable(void) {\n  return 0;\n}\n",
            SourceBudgets(1, 80, 300, 10),
            "SOURCE_MODULE_SIZE",
        ),
        (
            "int readable(void) {\n  return 0;\n}\n",
            SourceBudgets(450, 1, 300, 10),
            "SOURCE_FUNCTION_SIZE",
        ),
        (
            "extern int readable(void) {\n  return 0;\n}\n",
            SourceBudgets(450, 1, 300, 10),
            "SOURCE_FUNCTION_SIZE",
        ),
        (
            "int readable(void) {\n  if (1) return 0;\n  return 1;\n}\n",
            SourceBudgets(450, 80, 300, 1),
            "SOURCE_COMPLEXITY",
        ),
        (
            "int readable(int condition) { return condition ? 0 : 1; }\n",
            SourceBudgets(450, 80, 300, 1),
            "SOURCE_COMPLEXITY",
        ),
        (
            "int readable(int x) { return 0; }\n",
            APPROVED_BUDGETS,
            "SOURCE_SINGLE_CHARACTER_IDENTIFIER",
        ),
        (
            "// NOLINT\nint readable(void) { return 0; }\n",
            APPROVED_BUDGETS,
            "SOURCE_SUPPRESSION_FORBIDDEN",
        ),
        ("int readable(void) {\n", APPROVED_BUDGETS, "SOURCE_C_SYNTAX"),
    ],
    ids=[
        "module-boundary",
        "module-size",
        "function-size",
        "extern-function-size",
        "branch-complexity",
        "ternary-complexity",
        "short-identifier",
        "suppression",
        "syntax",
    ],
)
def test_should_fire_source_rule_when_c_control_exceeds_its_budget(
    tmp_path: Path,
    source: str,
    budgets: SourceBudgets,
    rule: str | None,
) -> None:
    # Given: one explicit C source mutation or boundary positive control.
    path = tmp_path / "control.c"
    path.write_text(source)
    # When: the existing source law is applied through its C follower.
    findings = audit_mojo_c_file(path, budgets)
    # Then: the named rule fires, or the exact boundary remains clean.
    if rule is None:
        assert findings == []
    else:
        assert rule in {finding.rule_id for finding in findings}


@pytest.mark.parametrize(
    ("source", "budgets", "rule"),
    [
        ("typedef struct {\n  int value;\n} Capture;\n", APPROVED_BUDGETS, None),
        ("extern void *capture(int ordinal);\n", APPROVED_BUDGETS, None),
        (
            "typedef struct {\n  int value;\n} Capture;\n",
            SourceBudgets(450, 80, 2, 10),
            "SOURCE_CLASS_SIZE",
        ),
        ("typedef struct {\n  int value;\n", APPROVED_BUDGETS, "SOURCE_C_SYNTAX"),
        ("typedef struct { int value; } Capture\n", APPROVED_BUDGETS, "SOURCE_C_SYNTAX"),
        ("#include <stdint.h>\n", APPROVED_BUDGETS, "SOURCE_C_SYNTAX"),
        ("extern int capture(int x);\n", APPROVED_BUDGETS, "SOURCE_SINGLE_CHARACTER_IDENTIFIER"),
        (
            "extern int capture(int ordinal);\n",
            SourceBudgets(0, 80, 300, 10),
            "SOURCE_MODULE_SIZE",
        ),
    ],
    ids=[
        "struct",
        "prototype",
        "class-size",
        "unterminated-struct",
        "missing-semicolon",
        "forbidden-include",
        "short-prototype-identifier",
        "module-size",
    ],
)
def test_should_count_owned_header_when_transport_declarations_replace_c_includes(
    tmp_path: Path, source: str, budgets: SourceBudgets, rule: str | None
) -> None:
    # Given: a real private declaration header, not an exempt implementation include.
    path = tmp_path / "src/mojo/native/transport.h"
    path.parent.mkdir(parents=True)
    path.write_text(source)
    # When: the existing C span follower applies unchanged module/type/name laws.
    findings = audit_mojo_c_file(path, budgets)
    assert audit_mojo_family(tmp_path, budgets, True) == tuple(findings)
    # Then: the present linkage decision cannot hide oversized or malformed types.
    if rule is None:
        assert findings == []
    else:
        assert rule in {finding.rule_id for finding in findings}
