"""Complete local exceptions, incomplete refusals and unchanged negative controls."""

import subprocess
from pathlib import Path

import pytest
from kamerton_quality.source_audit import source_budget_controls
from kamerton_quality.source_audit.source_audit import SourceFinding, audit_python_file
from kamerton_quality.source_audit.source_audit_cpp import audit_cpp_file
from kamerton_quality.source_audit.source_budget_controls import budget_fixture
from kamerton_quality.source_audit.source_exceptions import (
    apply_source_exceptions,
    hash_comments,
    read_source_exceptions,
)

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable
from tools.quality.tests.source_organization.source_budget_test_support import (
    BUDGETS,
    component,
    marker,
)


@pytest.mark.parametrize(
    ("comment", "preserved", "admitted"),
    (
        pytest.param(
            marker(
                "SOURCE_FUNCTION_SIZE,SOURCE_COMPLEXITY",
                "// NOLINTNEXTLINE(readability-function-size)",
            ),
            True,
            True,
            id="exact-native-pair",
        ),
        pytest.param(
            marker("SOURCE_COMPLEXITY", "// NOLINTNEXTLINE(readability-function-size)"),
            True,
            True,
            id="native-branch-count-only",
        ),
        pytest.param(marker("SOURCE_FUNCTION_SIZE", "//"), True, True, id="plain-code-line-size"),
        pytest.param(marker("SOURCE_COMPLEXITY", "//"), False, False, id="plain-complexity"),
        pytest.param(marker("SOURCE_MODULE_SIZE", "//"), True, True, id="first-line-file-scope"),
        pytest.param(
            "// Ordinary prose remains wrapped and checked even when it discusses "
            "source-exception policies and native function-size comments at length.",
            False,
            True,
            id="ordinary-long-comment",
        ),
        pytest.param(
            marker("SOURCE_FUNCTION_SIZE", "// NOLINTNEXTLINE(readability-function-size)"),
            False,
            False,
            id="incomplete-native-pair",
        ),
        pytest.param(
            marker("SOURCE_FUNCTION_SIZE,SOURCE_COMPLEXITY", "// NOLINTNEXTLINE(*)"),
            False,
            False,
            id="blanket-native-suppression",
        ),
    ),
)
def test_should_preserve_only_complete_exceptions_when_actual_cpp_formatter_runs(
    tmp_path: Path, comment: str, preserved: bool, admitted: bool
) -> None:
    # Given: the ordinary file-discovered config and deliberately unformatted surrounding code.
    root = Path(__file__).resolve().parents[4]
    source = comment + "\nint readable(){return 1;}\n"
    arguments = (
        str(fixture_executable("clang-format")),
        f"--assume-filename={root / 'src/cpp/fixture.cpp'}",
    )
    # When: the actual registered formatting tool formats this local exception or near neighbor.
    formatted = subprocess.run(
        arguments, input=source, capture_output=True, text=True, check=True, timeout=30
    ).stdout
    path = tmp_path / "formatted.cpp"
    path.write_text(formatted)
    original_check = subprocess.run(
        (*arguments, "--dry-run", "--Werror"),
        input=source,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    # Then: exact metadata survives, ordinary code stays enforced, and strict scope is unchanged.
    assert (comment in formatted.splitlines()) is preserved
    assert "int readable() { return 1; }" in formatted
    assert original_check.returncode != 0
    assert bool(audit_cpp_file(path, BUDGETS)) is not admitted


@pytest.mark.parametrize(
    "language",
    (
        pytest.param("csharp", id="csharp"),
        pytest.param("rust", id="rust"),
        pytest.param("julia", id="julia"),
        pytest.param("mojo", id="mojo"),
        pytest.param("c", id="c"),
    ),
)
@pytest.mark.parametrize(
    "rule",
    (
        pytest.param("SOURCE_MODULE_SIZE", id="file"),
        pytest.param("SOURCE_FUNCTION_SIZE", id="function"),
        pytest.param("SOURCE_CLASS_SIZE", id="class"),
        pytest.param("SOURCE_COMPLEXITY", id="complexity"),
    ),
)
def test_should_admit_local_exception_when_existing_language_adapter_measures_ceiling(
    tmp_path: Path, language: str, rule: str
) -> None:
    # Given: The same firing fixture and exact local fields through every production adapter.
    suffix, audit = source_budget_controls._AUDITS[language]
    path = tmp_path / f"local{suffix}"
    prefix = "#" if language in {"julia", "mojo"} else "//"
    source = budget_fixture(language, rule, BUDGETS)
    path.write_text(source)
    assert any(finding.rule_id == rule for finding in audit(path, BUDGETS))
    path.write_text(marker(rule, prefix) + "\n" + source)
    # When: The existing adapter supplies its comments and measured declaration spans.
    findings = audit(path, BUDGETS)
    # Then: That exact ceiling is admitted, with no second per-language exception rule.
    assert findings == []


@pytest.mark.parametrize(
    "rule",
    (
        pytest.param("SOURCE_MODULE_SIZE", id="file"),
        pytest.param("SOURCE_FUNCTION_SIZE", id="function"),
        pytest.param("SOURCE_CLASS_SIZE", id="class"),
        pytest.param("SOURCE_COMPLEXITY", id="complexity"),
    ),
)
def test_should_admit_exception_when_every_python_ceiling_has_complete_local_metadata(
    tmp_path: Path, rule: str
) -> None:
    # Given: The actual firing fixture, with a declaration-local or first-line marker.
    source = budget_fixture("python", rule, BUDGETS)
    if rule == "SOURCE_COMPLEXITY":
        first, _, rest = source.partition("\n")
        source = first + "  " + marker(rule, "# noqa: C901  #") + "\n" + rest
    else:
        source = marker(rule) + "\n" + source
    path = tmp_path / "exception.py"
    path.write_text(source)
    # When: The unchanged measurement runs before the single exception reader.
    findings = audit_python_file(path, BUDGETS)
    # Then: Only the explicitly named ceiling is removed, without a calendar dependency.
    assert findings == []


@pytest.mark.parametrize(
    "metadata",
    (
        pytest.param("rules=SOURCE_FUNCTION_SIZE; owner=team", id="missing-reason"),
        pytest.param("rules=SOURCE_FUNCTION_SIZE; reason=needed; owner=", id="empty-owner"),
        pytest.param("rules=SOURCE_FUNCTION_SIZE; reason=; owner=team", id="empty-reason"),
        pytest.param("rules=UNKNOWN; reason=needed; owner=team", id="unknown-rule"),
        pytest.param(
            "rules=SOURCE_FUNCTION_SIZE; reason=needed; owner=team; expiry=2020", id="extra-field"
        ),
        pytest.param(
            "rules=SOURCE_FUNCTION_SIZE,SOURCE_FUNCTION_SIZE; reason=needed; owner=team",
            id="duplicate-rule",
        ),
    ),
)
def test_should_refuse_metadata_when_local_exception_is_incomplete(
    tmp_path: Path, metadata: str
) -> None:
    # Given: A near-neighbor marker beside a valid small function.
    path = tmp_path / "incomplete.py"
    path.write_text(f"# source-exception: {metadata}\ndef readable():\n    return 1\n")
    # When: The production Python audit reads the marker, even below the size ceiling.
    findings = audit_python_file(path, BUDGETS)
    # Then: Missing or ambiguous approval metadata fails the exact suppression rule.
    assert any(finding.rule_id == "SOURCE_SUPPRESSION_FORBIDDEN" for finding in findings)


@pytest.mark.parametrize(
    "prefix",
    (pytest.param("#", id="hash"), pytest.param("//", id="slash"), pytest.param("/*", id="block")),
)
def test_should_share_reader_when_language_comment_syntax_changes(
    tmp_path: Path, prefix: str
) -> None:
    # Given: Identical existing declaration spans and a complete marker in each syntax.
    comment = marker("SOURCE_CLASS_SIZE", prefix) + (" */" if prefix == "/*" else "")
    finding = SourceFinding(tmp_path / "source", 2, "SOURCE_CLASS_SIZE", "oversized")
    # When: Every adapter supplies comments and spans to the one exception reader.
    retained = apply_source_exceptions(finding.path, [finding], ((1, comment),), (("class", 2),))
    # Then: The same complete metadata admits precisely the same class finding.
    assert retained == []


@pytest.mark.parametrize(
    "comments",
    (
        pytest.param(((1, marker("SOURCE_FUNCTION_SIZE")),), id="wrong-kind"),
        pytest.param(((4, marker("SOURCE_CLASS_SIZE")),), id="nonadjacent"),
        pytest.param(
            ((1, marker("SOURCE_CLASS_SIZE")), (1, marker("SOURCE_CLASS_SIZE"))),
            id="duplicate-site",
        ),
        pytest.param(((2, marker("SOURCE_MODULE_SIZE")),), id="not-file-header"),
    ),
)
def test_should_refuse_scope_when_metadata_does_not_bind_one_declaration(
    comments: tuple[tuple[int, str], ...],
) -> None:
    # Given: Complete fields but a crossed, detached or duplicate scope.
    declarations = (("class", 2),)
    # When: The shared reader binds local scope.
    _records, invalid = read_source_exceptions(comments, declarations)
    # Then: Metadata cannot grant an unrelated file/declaration allowance.
    assert invalid


def test_should_preserve_other_findings_when_one_budget_is_excepted(tmp_path: Path) -> None:
    # Given: One function's allowed size and a distinct complexity/neighbor failure.
    path = tmp_path / "source"
    findings = [
        SourceFinding(path, line, rule, "fixture")
        for line, rule in (
            (2, "SOURCE_FUNCTION_SIZE"),
            (2, "SOURCE_COMPLEXITY"),
            (4, "SOURCE_FUNCTION_SIZE"),
        )
    ]
    # When: A complete size-only marker binds the first function.
    retained = apply_source_exceptions(
        path, findings, ((1, marker("SOURCE_FUNCTION_SIZE")),), (("function", 2), ("function", 4))
    )
    # Then: Neither a different ceiling nor a neighboring occurrence is hidden.
    assert [(finding.line_number, finding.rule_id) for finding in retained] == [
        (2, "SOURCE_COMPLEXITY"),
        (4, "SOURCE_FUNCTION_SIZE"),
    ]


def test_should_keep_negative_control_when_marked_type_ignore_is_used(tmp_path: Path) -> None:
    # Given: The existing scoped negative-control grammar in a test leaf.
    path = tmp_path / "tests/control.py"
    path.parent.mkdir()
    path.write_text(
        "readable = 1  # type: ignore[arg-type] # negative control: invalid typed input\n"
    )
    # When: The unchanged suppression guard runs alongside the new reader.
    findings = audit_python_file(path, BUDGETS)
    # Then: Existing deliberate test controls remain lawful and are not counted as exceptions.
    assert findings == []
    assert read_source_exceptions(hash_comments(path.read_text()), ())[0] == ()


def test_should_count_once_when_two_rules_share_one_native_cpp_site(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpp_suffix: str
) -> None:
    # Given: One paired native site shared by both C++ components.
    path = tmp_path / f"tools/test-harness/probes/hardware_limits/common/adjacent{cpp_suffix}"
    path.parent.mkdir(parents=True)
    path.write_text(
        marker(
            "SOURCE_FUNCTION_SIZE,SOURCE_COMPLEXITY", "// NOLINTNEXTLINE(readability-function-size)"
        )
        + "\nint readable() { return 1; }\n"
    )
    monkeypatch.setattr(source_budget_controls, "cpp_source_paths", lambda *_args: (path,))
    # When: The existing integrity-report projection counts exception sites per component.
    counts = source_budget_controls.component_exception_counts(
        tmp_path, (component("cpp_hip", "cpp"), component("cpp_kokkos", "cpp"))
    )
    # Then: Each consumer reports one shared site, not two independent evidence votes.
    for name in ("cpp_hip", "cpp_kokkos"):
        result = counts[name]
        assert isinstance(result, dict)
        assert result["count"] == 1
