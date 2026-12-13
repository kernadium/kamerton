"""Token identity rules for trailing commas before closing brackets in C#."""

from __future__ import annotations

import pytest
from kamerton_quality.duplication_rules.token_identity import token_identity


@pytest.mark.parametrize(
    ("language", "first", "second", "same"),
    [
        pytest.param("cs", "Call(a, b,);", "Call(a, b);", True, id="argument-list-paren"),
        pytest.param(
            "cs", "var xs = new[] { 1, 2, };", "var xs = new[] { 1, 2 };", True, id="brace"
        ),
        pytest.param("cs", "int[] xs = { 1, 2, };", "int[] xs = { 1, 2 };", True, id="initializer"),
        pytest.param("cs", "Make<A, B,>();", "Make<A, B>();", True, id="angle-bracket"),
        pytest.param(
            "cs", "var item = xs[1, 2,];", "var item = xs[1, 2];", True, id="square-bracket"
        ),
        pytest.param("cs", "int[,] grid;", "int[] grid;", False, id="rank-two-array"),
        pytest.param("cs", "int[,,] grid;", "int[,] grid;", False, id="rank-three-array"),
        pytest.param(
            "cs", "Type t = typeof(Map<,>);", "Type t = typeof(Map<>);", False, id="unbound-pair"
        ),
        pytest.param("cs", "Call(a,, b);", "Call(a, b);", False, id="comma-after-comma"),
        pytest.param("cs", "Call(a, b);", "Call(a b);", False, id="comma-before-a-name"),
        pytest.param(
            "cs", "Call(a, /* end */);", "Call(a);", False, id="comment-before-the-bracket"
        ),
        pytest.param(
            "cs",
            "int[/* x */,] grid;",
            "int[/* x */] grid;",
            False,
            id="comment-after-the-opening-bracket",
        ),
        pytest.param(
            "cs",
            "Type t = typeof(Map<,,>);",
            "Type t = typeof(Map<,>);",
            False,
            id="unbound-triple",
        ),
        pytest.param("cs", "var pair = (a, b,);", "var pair = (a, b);", True, id="tuple-literal"),
        pytest.param("cs", "enum Kind { A, B, }", "enum Kind { A, B }", True, id="enum-body"),
        pytest.param(
            "python", "call(a, b,)", "call(a, b)", False, id="other-language-keeps-commas"
        ),
    ],
)
def test_should_ignore_a_comma_only_when_it_stands_before_a_closing_bracket_in_csharp(
    language: str, first: str, second: str, same: bool
) -> None:
    # Given: two excerpts that differ by one comma
    assert first != second
    # When: their token identities are compared
    equal = token_identity(language, first) == token_identity(language, second)
    # Then: a trailing comma is ignored in C#, while a comma after an opening bracket or another
    # comma, a comma before anything else and every comma in another language still count
    assert equal is same
