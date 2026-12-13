"""Behavior tests for the deterministic Rust source-audit adapter."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets
from kamerton_quality.source_audit.source_audit_rust import (
    admitted_rust_suppressions,
    audit_registered_rust,
    audit_rust_file,
    rust_source_paths,
)
from kamerton_quality.source_audit.source_audit_rust_lexical import (
    mask_rust_non_code,
    rust_source_spans,
)

_BUDGETS = SourceBudgets(450, 80, 300, 10)
_RUST_SUPPRESSION_MESSAGE = (
    "Rust allows, coverage-off attributes, conditional suppressions, and "
    "unapproved expectations are forbidden"
)


@pytest.mark.parametrize(
    ("preserve_comments", "preserve_literals"),
    [
        pytest.param(False, False, id="mask-both"),
        pytest.param(True, False, id="keep-comments"),
        pytest.param(False, True, id="keep-literals"),
        pytest.param(True, True, id="keep-both"),
    ],
)
def test_should_preserve_masking_modes_when_candidate_tokens_neighbor_unicode_and_lifetimes(
    preserve_comments: bool, preserve_literals: bool
) -> None:
    # Given: code/lifetimes/labels, every supported prefix, and nested or unclosed tokens.
    code = (
        "fn sample<'life>(value: &'life str) { 'label: loop { break 'label; } \u03b1🦀 / ratio;\r\n"
    )
    samples = [
        [
            ("code", code),
            ("comment", '/* outer " /* nested 🦀 */ tail */'),
            ("code", " let values = ("),
            ("literal", 'r##"raw /* quoted */\n🦀"##'),
            ("literal", 'br#"bytes // raw"#'),
            ("literal", 'cr###"C raw\r\ntext"###'),
            ("literal", 'b"byte\\x41"'),
            ("literal", 'c"C\\0string"'),
            ("literal", "'🦀'"),
            ("literal", r"'\u{1F980}'"),
            ("literal", r"b'\x41'"),
            ("literal", r"'\''"),
            ("code", "); }\n"),
            ("comment", "// comment\r"),
        ]
    ]
    samples.extend(
        [("code", code), (kind, tail)]
        for kind, tail in (
            ("comment", "/* unclosed /* nested */\n🦀"),
            ("literal", 'r##"unclosed\n🦀'),
            ("literal", 'br#"unclosed\r\n🦀'),
            ("literal", 'cr#"unclosed\n🦀'),
            ("literal", '"unclosed\\\n🦀'),
            ("code", "'lifetime 'label: b'open c'open r'open\n"),
        )
    )
    # When: the same lexical interpreter applies each public preservation mode.
    for parts in samples:
        source = "".join(text for _kind, text in parts)
        observed = mask_rust_non_code(
            source, preserve_comments=preserve_comments, preserve_literals=preserve_literals
        )
        # Then: only selected non-code is masked; every offset and physical newline remains.
        expected = "".join(
            text
            if kind == "code" or (preserve_comments if kind == "comment" else preserve_literals)
            else "".join(character if character in "\r\n" else " " for character in text)
            for kind, text in parts
        )
        assert observed == expected and len(observed) == len(source)


def test_should_preserve_offsets_when_rust_comments_and_literals_are_masked() -> None:
    # Given: Rust source with a lifetime, nested comment, raw literal, and one real branch
    source = (
        "fn readable<'value>(value: &str) {\n"
        "    /* outer { if false {} /* nested */ } */\n"
        '    let text = r##"{ if false {} }"##;\n'
        "    let borrowed: &'value str = value;\n"
        "    if !borrowed.is_empty() { let _ = text; }\n"
        "}\n"
    )

    # When: non-code is masked and declaration spans are derived
    masked = mask_rust_non_code(source)
    spans = rust_source_spans(masked)

    # Then: offsets remain stable and only executable control flow contributes complexity
    assert len(masked) == len(source)
    assert masked.count("\n") == source.count("\n")
    assert [(span.name, span.line_count, span.complexity) for span in spans] == [("readable", 6, 2)]


@pytest.mark.parametrize(
    ("source", "rule_id"),
    (
        pytest.param("const VALUE: usize = 1;\n" * 451, "SOURCE_MODULE_SIZE", id="module"),
        pytest.param(
            "fn oversized() {\n" + "    let value_name = 1;\n" * 79 + "}\n",
            "SOURCE_FUNCTION_SIZE",
            id="function",
        ),
        pytest.param(
            "struct Example;\nimpl Example {\n"
            "    fn oversized() {\n" + "        let value_name = 1;\n" * 79 + "    }\n}\n",
            "SOURCE_FUNCTION_SIZE",
            id="method",
        ),
        pytest.param(
            "struct Oversized {\n" + "    value_name: usize,\n" * 299 + "}\n",
            "SOURCE_CLASS_SIZE",
            id="struct",
        ),
        pytest.param(
            "trait Oversized {\n" + "    type ValueName;\n" * 299 + "}\n",
            "SOURCE_CLASS_SIZE",
            id="trait",
        ),
        pytest.param(
            "struct Example;\nimpl Example {\n"
            + "    const VALUE_NAME: usize = 1;\n" * 299
            + "}\n",
            "SOURCE_CLASS_SIZE",
            id="impl",
        ),
        pytest.param(
            "fn complex_case(values: &[usize]) {\n"
            + "".join(f"    if values.contains(&{number}) {{}}\n" for number in range(10))
            + "}\n",
            "SOURCE_COMPLEXITY",
            id="complexity",
        ),
    ),
)
def test_should_fire_existing_budget_rule_when_rust_span_exceeds_limit(
    tmp_path: Path, source: str, rule_id: str
) -> None:
    # Given: one Rust source exceeding exactly one established source budget
    path = tmp_path / "mutation.rs"
    path.write_text(source, encoding="utf-8")

    # When: the Rust adapter applies the shared source budgets
    findings = audit_rust_file(path, _BUDGETS)

    # Then: the existing cross-language budget identity fires
    assert {finding.rule_id for finding in findings} == {rule_id}


@pytest.mark.parametrize(
    "attribute",
    (
        pytest.param("#[allow(dead_code)]", id="allow"),
        pytest.param("#[allow(unreachable_pub)]", id="allow-unreachable-pub"),
        pytest.param('#[allow(dead_code, reason = "still forbidden")]', id="allow-with-reason"),
        pytest.param("#[coverage(off)]", id="coverage-off"),
        pytest.param("#[no_coverage]", id="no-coverage-attr"),
        pytest.param("#[cfg_attr(test, allow(dead_code))]", id="conditional-allow"),
        pytest.param(
            '#[cfg_attr(test, expect(clippy::cast_sign_loss, reason = "conditional"))]',
            id="conditional-expect",
        ),
        pytest.param(
            '#[cfg_attr(test, expect(dead_code, reason = "conditional"))]',
            id="conditional-dead-code-expect",
        ),
        pytest.param(
            '#[expect(clippy::needless_return, reason = "not enumerated")]',
            id="unknown-expectation",
        ),
        pytest.param(
            '#[expect(unused_variables, reason = "disallowed rustc lint")]',
            id="disallowed-rustc-expectation",
        ),
        pytest.param(
            '#[expect(dead_code, unreachable_pub, reason = "multiple lints")]',
            id="multi-lint-expectation",
        ),
        pytest.param(
            '#![expect(clippy::cast_sign_loss, reason = "crate-wide scope is too broad")]',
            id="inner-expectation",
        ),
        pytest.param(
            '#![expect(dead_code, reason = "crate-wide dead_code is forbidden")]',
            id="inner-dead-code-expectation",
        ),
        pytest.param(
            '#![expect(unreachable_pub, reason = "crate-wide unreachable_pub is forbidden")]',
            id="inner-unreachable-pub-expectation",
        ),
        pytest.param("#[expect(clippy::cast_sign_loss)]", id="reasonless-expectation"),
        pytest.param("#[expect(dead_code)]", id="reasonless-dead-code"),
        pytest.param("#[expect(unreachable_pub)]", id="reasonless-unreachable-pub"),
        pytest.param('#[expect(dead_code, reason = "")]', id="empty-dead-code-reason"),
        pytest.param('#[expect(dead_code, reason = "   ")]', id="whitespace-dead-code-reason"),
        pytest.param('#[expect(dead_code, reason = "---")]', id="punctuation-only-reason"),
    ),
)
def test_should_fire_suppression_rule_when_rust_attribute_is_not_admitted(
    tmp_path: Path, attribute: str
) -> None:
    # Given: Rust source with one forbidden lint or coverage suppression attribute
    path = tmp_path / "suppressed.rs"
    path.write_text(f"{attribute}\nfn readable_name() {{}}\n", encoding="utf-8")

    # When: the Rust source adapter inspects attributes lexically
    findings = audit_rust_file(path, _BUDGETS)
    listed = admitted_rust_suppressions(path)

    # Then: only the established suppression identity rejects the attribute at line 1
    assert [(finding.line_number, finding.rule_id, finding.message) for finding in findings] == [
        (1, "SOURCE_SUPPRESSION_FORBIDDEN", _RUST_SUPPRESSION_MESSAGE)
    ]
    assert listed == ()


def test_should_reject_allow_attribute_when_placed_inside_rust_macro_rules_body(
    tmp_path: Path,
) -> None:
    # Given: a macro_rules! definition emitting a forbidden #[allow(dead_code)] attribute.
    path = tmp_path / "macro_allow.rs"
    path.write_text(
        "macro_rules! make_unused {\n"
        "    () => {\n"
        "        #[allow(dead_code)]\n"
        "        fn generated_helper() {}\n"
        "    };\n"
        "}\n",
        encoding="utf-8",
    )
    # When: the Rust source audit scans attributes including macro_rules! bodies.
    findings = audit_rust_file(path, _BUDGETS)
    # Then: the planted allow attribute inside the macro body is refused at its exact line.
    assert [(finding.line_number, finding.rule_id, finding.message) for finding in findings] == [
        (3, "SOURCE_SUPPRESSION_FORBIDDEN", _RUST_SUPPRESSION_MESSAGE)
    ]
    assert admitted_rust_suppressions(path) == ()


@pytest.mark.parametrize(
    ("lint", "expected_listed"),
    (
        pytest.param("clippy::cast_possible_truncation", False, id="truncation"),
        pytest.param("clippy::cast_precision_loss", False, id="precision"),
        pytest.param("clippy::cast_sign_loss", False, id="sign"),
        pytest.param("dead_code", True, id="dead-code"),
        pytest.param("unreachable_pub", True, id="unreachable-pub"),
    ),
)
def test_should_accept_narrow_expectation_when_lint_and_reason_are_explicit(
    tmp_path: Path, lint: str, expected_listed: bool
) -> None:
    # Given: one directly attached expectation from the current closed lint set
    path = tmp_path / "expected.rs"
    path.write_text(
        f'#[expect({lint}, reason = "retained for checked diagnostic contract")]\n'
        "fn readable_name(value_name: u64) -> u32 { value_name as u32 }\n",
        encoding="utf-8",
    )

    # When: the lexical adapter validates and lists the qualified expectation form
    findings = audit_rust_file(path, _BUDGETS)
    listed = admitted_rust_suppressions(path)

    # Then: the source audit admits it and lists every unused-code expectation explicitly
    assert findings == []
    assert [item.render(tmp_path) for item in listed] == (
        [f"expected.rs:1: {lint}: retained for checked diagnostic contract"]
        if expected_listed
        else []
    )


@pytest.mark.parametrize(
    "forbidden_argument",
    (
        pytest.param("--cap-lints=allow", id="cap-lints"),
        pytest.param("-A", id="separate-allow"),
        pytest.param("-Awarnings", id="joined-allow"),
        pytest.param("-Aclippy::all", id="qualified-joined-allow"),
        pytest.param("RUSTFLAGS=-Adead_code", id="environment-allow"),
    ),
)
def test_should_fire_suppression_rule_when_registered_rust_gate_allows_lint(
    tmp_path: Path, forbidden_argument: str
) -> None:
    # Given: a registered Rust component whose literal lint command weakens diagnostics
    (tmp_path / "src/rust").mkdir(parents=True)
    (tmp_path / "spec").mkdir()
    (tmp_path / "spec/quality-gates.json").write_text("{}", encoding="utf-8")
    component = QualityComponent(
        "rust_educational",
        "compiled",
        Path("src/rust"),
        {"lint": (("cargo", "clippy", forbidden_argument),)},
        _BUDGETS,
    )

    # When: the registered Rust source adapter inspects literal gate arguments
    audit = audit_registered_rust(tmp_path, (component,))

    # Then: command-line lint caps and allow flags reuse the suppression identity
    assert [
        (finding.line_number, finding.rule_id, finding.message) for finding in audit.findings
    ] == [
        (
            1,
            "SOURCE_SUPPRESSION_FORBIDDEN",
            "Rust gate 'lint' contains a lint-cap or allow flag",
        )
    ]


def test_should_return_unique_regular_rust_files_when_roots_overlap(tmp_path: Path) -> None:
    # Given: overlapping roots containing one regular Rust file and one source symlink
    source_root = tmp_path / "source"
    source_root.mkdir()
    source = source_root / "module.rs"
    source.write_text("fn readable_name() {}\n", encoding="utf-8")
    (source_root / "linked.rs").symlink_to(source)

    # When: Rust source discovery scans both overlapping roots
    paths = rust_source_paths((source_root, source_root))

    # Then: only the unique regular Rust source is returned
    assert paths == (source,)


def test_should_fire_suppression_rule_when_cargo_configuration_caps_lints(
    tmp_path: Path,
) -> None:
    # Given: a Rust component and Cargo configuration that caps compiler diagnostics
    (tmp_path / "src/rust").mkdir(parents=True)
    cargo = tmp_path / ".cargo"
    cargo.mkdir()
    (cargo / "config.toml").write_text('rustflags = ["--cap-lints", "allow"]\n', encoding="utf-8")
    component = QualityComponent(
        "rust_educational",
        "compiled",
        Path("src/rust"),
        {"lint": (("cargo", "clippy", "-Dwarnings"),)},
        _BUDGETS,
    )

    # When: registered Rust source controls include Cargo configuration
    audit = audit_registered_rust(tmp_path, (component,))

    # Then: the existing suppression identity rejects the lint cap
    assert [
        (finding.line_number, finding.rule_id, finding.message) for finding in audit.findings
    ] == [
        (
            1,
            "SOURCE_SUPPRESSION_FORBIDDEN",
            "Rust configuration contains a lint-cap or allow flag",
        )
    ]
