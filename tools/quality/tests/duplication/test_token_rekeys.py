"""The re-key proof by token sequence: a reformat or a move keeps a clone, real growth does not."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from kamerton_quality.duplication_rules.duplication_comparison import (
    comparison_analysis,
    token_rekeys,
)
from kamerton_quality.duplication_rules.duplication_reports import CloneSite, occurrence_entries
from kamerton_quality.duplication_rules.token_identity import (
    comment_only_lines,
    edge_extended_span,
    site_excerpt,
    token_identity,
    token_sequence,
)

_BEFORE = """class Holder
{
    int Sum(int first, int second) { return Add(first, second, "a  b"); } // keep
}
"""
_REFORMATTED = """class Holder
{
    int Sum(
        int first,
        int second
    )
    {
        return Add(first, second, "a  b");
    } // keep
}
"""
_COMMENTED_BEFORE = """class Holder
{
    // Adds the two values and the label, which the
    // caller reads back.
    int Sum(int first, int second) { return Add(first, second, "a  b"); }
}
"""
_COMMENTED_REWRAPPED = """class Holder
{
    // Adds the two values and the label,
    // which the caller reads back.
    int Sum(
        int first,
        int second
    )
    {
        return Add(first, second, "a  b");
    }
}
"""
_NEW_COPY = """class Scaler
{
    int Twice(int value) { return Scale(value, 2, "twice"); } // new
}
"""
_REFORMATTED_TWICE = """class Holder
{
    int Sum(
        int first,
        int second
    )
    {
        return Add(first, second, "a  b");
    } // keep
    int Sum(
        int first,
        int second
    )
    {
        return Add(first, second, "a  b");
    } // keep
}
"""


_EDGE_BEFORE = """class Holder
{
    /// <summary>Adds the two values and the label.</summary>
    [Pure]
    int Sum(int first, int second) { return Add(first, second, "a  b"); }
}
"""
_EDGE_REWRAPPED = """class Holder
{
    /// <summary>
    /// Adds the two values and the label.
    /// </summary>
    [Pure]
    int Sum(int first, int second) { return Add(first, second, "a  b"); }
}
"""


def _rows_at(
    root: Path, sources: dict[str, tuple[str, int, int]], *more: tuple[str, int, int]
) -> tuple[dict[str, Any], ...]:
    """Clone rows over given line spans of files written under root; `more` adds further
    detections (path, start, end) in files already written, as a detector's second group."""
    sites = []
    for relative, (text, start, end) in sources.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        sites.append(CloneSite(relative, start, end))
    groups = (frozenset(sites), *(frozenset({CloneSite(*detection)}) for detection in more))
    return occurrence_entries(root, "cs", groups)


def _rows(root: Path, sources: dict[str, str]) -> tuple[dict[str, Any], ...]:
    """One clone row per distinct raw text, over whole files written under root."""
    sites = []
    for relative, text in sources.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        sites.append(CloneSite(relative, 3, len(text.splitlines()) - 1))
    return occurrence_entries(root, "cs", (frozenset(sites),))


@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        pytest.param("a(b, c);", "a(\n    b,\n    c\n);", True, id="line-breaks"),
        pytest.param('x = "a  b";', 'x = "a b";', False, id="string-space-counts"),
        pytest.param("x = 1; // one", "x = 1; // two", False, id="comment-text-counts"),
        pytest.param("x = 1;", "x = 1,;", False, id="added-token"),
        pytest.param('s = @"q""q";', 's = @"q""q" ;', True, id="verbatim-string"),
        pytest.param(
            "// alpha beta gamma\n// delta\nx = 1;",
            "// alpha beta\n// gamma delta\nx = 1;",
            True,
            id="rewrapped-line-comment",
        ),
        pytest.param(
            "/// <summary>Reads the\n/// value.</summary>\nint Read();",
            "/// <summary>Reads the value.</summary>\nint Read();",
            True,
            id="rewrapped-doc-comment",
        ),
        pytest.param(
            "/* alpha beta\n * gamma */\nx = 1;",
            "/* alpha\n * beta gamma */\nx = 1;",
            True,
            id="rewrapped-block-comment",
        ),
        pytest.param(
            "// alpha beta\n// gamma\nx = 1;",
            "// alpha beta\n// delta\nx = 1;",
            False,
            id="comment-word-changed",
        ),
        pytest.param(
            "/// <summary>Reads the value.</summary>\nint Read();",
            "/// <summary>\n/// Reads the value.\n/// </summary>\nint Read();",
            True,
            id="doc-comment-tags-on-their-own-lines",
        ),
        pytest.param(
            '/// <param name="first">The value.</param>\nint Read();',
            '/// <param\n/// name="first">The value.</param>\nint Read();',
            True,
            id="doc-comment-tag-broken-over-lines",
        ),
        pytest.param(
            '/// <param name="first">The value.</param>\nint Read();',
            '/// <param name="second">The value.</param>\nint Read();',
            False,
            id="doc-comment-tag-changed",
        ),
        pytest.param("// alpha\nx = 1;", "/// alpha\nx = 1;", False, id="comment-marker-kind"),
        pytest.param("// alpha\nx = 1;", "x = 1;\n// alpha", False, id="comment-moved-past-code"),
        pytest.param(
            "// alpha beta\nx = 1;", "// beta alpha\nx = 1;", False, id="comment-words-reordered"
        ),
        pytest.param(
            "// alpha beta\nx = 1;", "// alphabeta\nx = 1;", False, id="comment-words-joined"
        ),
        pytest.param(
            "// alpha alpha beta\nx = 1;",
            "// alpha beta\nx = 1;",
            False,
            id="comment-repeated-word-dropped",
        ),
        pytest.param("/** alpha */\nx = 1;", "/* alpha */\nx = 1;", False, id="doc-block-kind"),
        pytest.param("/*! alpha */\nx = 1;", "/* alpha */\nx = 1;", False, id="bang-block-kind"),
        pytest.param(
            "/* alpha */ /* beta */\nx = 1;",
            "/* alpha beta */\nx = 1;",
            False,
            id="block-comments-stay-apart",
        ),
        pytest.param(
            "/* *alpha* */\nx = 1;", "/* alpha* */\nx = 1;", False, id="first-line-asterisk-kept"
        ),
        pytest.param("// x<y\nx = 1;", "// x < y\nx = 1;", False, id="bracket-in-line-comment"),
        pytest.param("// a->b\nx = 1;", "// a- >b\nx = 1;", False, id="arrow-in-line-comment"),
        pytest.param(
            "// List<int>\nx = 1;", "// List <int>\nx = 1;", False, id="generic-in-line-comment"
        ),
        pytest.param(
            "/// a->b\nint Read();", "/// a- >b\nint Read();", False, id="lone-bracket-in-doc"
        ),
        pytest.param(
            "/** alpha */\nx = 1;", "/* * alpha */\nx = 1;", False, id="doc-block-kind-alone"
        ),
        pytest.param(
            "/*! alpha */\nx = 1;", "/* ! alpha */\nx = 1;", False, id="bang-block-kind-alone"
        ),
        pytest.param(
            "//// alpha\nx = 1;", "/// / alpha\nx = 1;", False, id="four-slashes-are-not-three"
        ),
    ],
)
def test_should_ignore_only_space_and_comment_wrapping_when_sequences_are_compared(
    first: str, second: str, same: bool
) -> None:
    # Given: two excerpts of C# source
    # When: their token identities are compared
    equal = token_identity("cs", first) == token_identity("cs", second)
    # Then: only whitespace and line breaks are ignored, also inside comments, whose words, their
    # order, their exact markers and each block comment's bounds still count; only in a "///"
    # comment is a complete tag a word of its own
    assert equal is same


@pytest.mark.parametrize(
    ("language", "first", "second"),
    [
        pytest.param("python", "## alpha\nx = 1", "# # alpha\nx = 1", id="hash-run"),
        pytest.param(
            "rust", "//! alpha\nfn f() {}", "// ! alpha\nfn f() {}", id="bang-after-slashes"
        ),
    ],
)
def test_should_keep_the_whole_marker_as_the_kind_when_a_line_comment_is_compared(
    language: str, first: str, second: str
) -> None:
    # Given: two line comments whose words are the same once the marker's last character is read
    # as a word of its own
    # When: their token identities are compared
    equal = token_identity(language, first) == token_identity(language, second)
    # Then: they differ, because each comment's kind is its whole marker as written
    assert not equal


@pytest.mark.parametrize(
    ("language", "first", "second", "same"),
    [
        pytest.param(
            "rust", "/// Vec<f32>\nfn f() {}", "/// Vec <f32>\nfn f() {}", False, id="rust-markdown"
        ),
        pytest.param(
            "rust",
            "/// alpha beta\n/// gamma\nfn f() {}",
            "/// alpha\n/// beta gamma\nfn f() {}",
            True,
            id="rust-rewrapped-doc-comment",
        ),
        pytest.param(
            "cs", "/// Vec<f32>\nint F();", "/// Vec <f32>\nint F();", True, id="csharp-xml-tag"
        ),
    ],
)
def test_should_split_a_tag_from_its_word_only_when_a_csharp_doc_comment_is_compared(
    language: str, first: str, second: str, same: bool
) -> None:
    # Given: two excerpts in one language that differ only by the space before a "<"
    # When: their token identities are compared
    equal = token_identity(language, first) == token_identity(language, second)
    # Then: only C#'s XML documentation makes a complete tag a word of its own; Rust's "///" is
    # Markdown, where a generic argument stays part of its word
    assert equal is same


def test_should_keep_literals_and_comments_whole_when_source_is_tokenized() -> None:
    # Given: a line with a string with inner spaces and a trailing comment
    # When: it is tokenized
    tokens = token_sequence("cs", 'call("a  b"); // note   ')
    # Then: the literal and the comment are single tokens, the comment without trailing space
    assert tokens == ("call", "(", '"a  b"', ")", ";", "// note")


def test_should_cut_reported_columns_when_a_site_starts_and_ends_inside_lines() -> None:
    # Given: a site from column 4 of its first line to column 3 of its last
    lines = ["int a = 1;", "int b = 2;", "int c = 3;"]
    # When: its excerpt is cut
    excerpt = site_excerpt(lines, 1, 3, (4, 3), "characters")
    # Then: only the reported span is kept
    assert excerpt == "a = 1;\nint b = 2;\nint"


@pytest.mark.parametrize(
    ("base", "current", "rekeyed"),
    [
        pytest.param(_BEFORE, {"src/Holder.cs": _REFORMATTED}, True, id="reformat-only"),
        pytest.param(_BEFORE, {"src/Moved/Holder.cs": _BEFORE}, True, id="move-only"),
        pytest.param(_BEFORE, {"src/Moved/Holder.cs": _REFORMATTED}, True, id="reformat-and-move"),
        pytest.param(
            _BEFORE,
            {"src/Holder.cs": _REFORMATTED.replace('"a  b");', '"a  b", 3);')},
            False,
            id="real-token-growth",
        ),
        pytest.param(
            _BEFORE,
            {"src/Holder.cs": _REFORMATTED, "src/Copy.cs": _REFORMATTED},
            False,
            id="new-copy",
        ),
        pytest.param(
            _COMMENTED_BEFORE,
            {"src/Holder.cs": _COMMENTED_REWRAPPED},
            True,
            id="rewrapped-comment-and-reformat",
        ),
        pytest.param(
            _COMMENTED_BEFORE,
            {"src/Holder.cs": _COMMENTED_REWRAPPED.replace("reads back", "writes back")},
            False,
            id="comment-word-changed",
        ),
        pytest.param(
            _COMMENTED_BEFORE,
            {"src/Holder.cs": _COMMENTED_REWRAPPED.replace('"a  b");', '"a  b", 3);')},
            False,
            id="code-changed-beside-rewrapped-comment",
        ),
        pytest.param(
            _COMMENTED_BEFORE,
            {"src/Holder.cs": _COMMENTED_REWRAPPED, "src/Copy.cs": _COMMENTED_REWRAPPED},
            False,
            id="new-copy-with-rewrapped-comment",
        ),
    ],
)
def test_should_rekey_only_unchanged_token_sequences_when_raw_lines_changed(
    tmp_path: Path, base: str, current: dict[str, str], rekeyed: bool
) -> None:
    # Given: one clone in the base tree, and the current tree after a change to its file
    before = _rows(tmp_path / "before", {"src/Holder.cs": base})
    actual = _rows(tmp_path / "current", current)
    # When: the re-key proof compares token sequences
    rekeys = token_rekeys(actual, before, set())
    # Then: a reformat, a rewrapped comment or a move is the same clone (a move keeps the
    # fingerprint, which names no path); a gained token, a changed comment word or a new copy is
    # left unproved
    proven = {item["current"]["fingerprint"] for item in rekeys}
    changed = {row["fingerprint"] for row in actual} - {row["fingerprint"] for row in before}
    assert (not changed - proven) is rekeyed


def test_should_count_a_second_place_as_a_new_copy_when_it_is_in_the_same_file(
    tmp_path: Path,
) -> None:
    # Given: one clone in the base tree; in the current tree its file holds the reformatted clone
    # at two places, reported as two detections
    before = _rows(tmp_path / "before", {"src/Holder.cs": _BEFORE})
    actual = _rows_at(
        tmp_path / "current",
        {"src/Holder.cs": (_REFORMATTED_TWICE, 3, 9)},
        ("src/Holder.cs", 10, 16),
    )
    # When: the re-key proof compares token sequences
    rekeys = token_rekeys(actual, before, set())
    # Then: each place is a copy, so the changed row has two copies against one and stays unproved
    changed = {row["fingerprint"] for row in actual} - {row["fingerprint"] for row in before}
    assert changed
    assert not changed & {item["current"]["fingerprint"] for item in rekeys}


def test_should_report_only_the_new_copy_when_the_comparison_sees_a_reformatted_clone(
    tmp_path: Path,
) -> None:
    # Given: a clone in two files of the base tree; in the current tree both copies are only
    # reformatted, and another method was copied into two new files. Every current line counts as
    # changed, and there are no diff hunks, so only the token-sequence proof can re-key a row.
    before = _rows(tmp_path / "before", {"src/First.cs": _BEFORE, "src/Second.cs": _BEFORE})
    current = {
        "src/First.cs": _REFORMATTED,
        "src/Second.cs": _REFORMATTED,
        "src/Third.cs": _NEW_COPY,
        "src/Fourth.cs": _NEW_COPY,
    }
    actual = _rows(tmp_path / "current", current)
    changed = {path: ((1, len(text.splitlines())),) for path, text in current.items()}
    reformatted, new_copy = (
        next(row for row in actual if "src/First.cs" in row["site_occurrences"]),
        next(row for row in actual if "src/Third.cs" in row["site_occurrences"]),
    )
    # When: the gate's own comparison analyses the two trees
    analysis = comparison_analysis(
        {"entries": actual, "scans": [], "recorded_rows": []},
        {"entries": before, "scans": []},
        changed,
        {},
    )
    # Then: the new copy is the one finding, and the reformatted clone is re-keyed by its token
    # sequence
    assert [finding.split(":")[0] for finding in analysis["findings"]] == [
        f"cs {new_copy['fingerprint']}"
    ]
    assert [
        (item["detector"], item["proof"], item["current"]["fingerprint"])
        for item in analysis["mapped_same_site_rekeys"]
    ] == [("combined", "same_token_sequence", reformatted["fingerprint"])]


@pytest.mark.parametrize(
    ("lines", "span", "extended"),
    [
        pytest.param(
            ["/// <summary>", "/// Reads.", "/// </summary>", "int Read();"],
            (3, 4, 4, 0),
            (1, 4, 0, 0),
            id="starts-inside-a-comment-block",
        ),
        pytest.param(
            ["/// <summary>Reads.</summary>", "    int Read();"],
            (2, 2, 4, 0),
            (1, 2, 0, 0),
            id="starts-below-a-comment-block",
        ),
        pytest.param(
            ["// note", "x = 1; int Read();"], (2, 2, 7, 0), (2, 2, 7, 0), id="starts-after-code"
        ),
        pytest.param(
            ["int Other();", "// note", "int Read();"],
            (3, 3, 0, 0),
            (2, 3, 0, 0),
            id="code-above-the-block-stays-out",
        ),
        pytest.param(
            ["int Read();", "// note", "// more", "int Other();"],
            (1, 1, 0, 0),
            (1, 3, 0, 0),
            id="ends-above-a-comment-block",
        ),
        pytest.param(
            ["int Other(); // note", "int Read();"],
            (2, 2, 0, 0),
            (2, 2, 0, 0),
            id="code-with-a-trailing-comment-above-stays-out",
        ),
        pytest.param(
            ["int Read(); x = 1;", "// note"], (1, 1, 0, 11), (1, 1, 0, 11), id="ends-before-code"
        ),
    ],
)
def test_should_extend_a_span_over_whole_comment_blocks_only_when_they_touch_its_edges(
    lines: list[str], span: tuple[int, int, int, int], extended: tuple[int, int, int, int]
) -> None:
    # Given: a reported span in C# source with comment lines beside or inside its edges
    comment_lines = comment_only_lines("cs", "\n".join(lines))
    # When: the span is extended at its edges
    result = edge_extended_span(comment_lines, lines, span, "characters")
    # Then: it covers each whole comment block that touches an edge, and never more code
    assert result == extended


@pytest.mark.parametrize(
    ("current", "rekeyed"),
    [
        pytest.param(
            {"src/Holder.cs": (_EDGE_REWRAPPED, 5, 7)}, True, id="span-starts-in-a-rewrapped-block"
        ),
        pytest.param(
            {"src/Holder.cs": (_EDGE_REWRAPPED.replace("the label", "a label"), 5, 7)},
            False,
            id="edge-comment-word-changed",
        ),
        pytest.param(
            {"src/Holder.cs": (_EDGE_REWRAPPED.replace('"a  b"); }', '"a  b", 3); }'), 5, 7)},
            False,
            id="code-changed",
        ),
        pytest.param(
            {"src/Holder.cs": (_EDGE_REWRAPPED, 5, 7), "src/Copy.cs": (_EDGE_REWRAPPED, 5, 7)},
            False,
            id="new-copy",
        ),
    ],
)
def test_should_rekey_an_edge_comment_rewrap_only_when_its_words_and_code_are_unchanged(
    tmp_path: Path, current: dict[str, tuple[str, int, int]], rekeyed: bool
) -> None:
    # Given: a clone whose detector span starts below a one-line doc comment in the base tree,
    # and in the current tree starts on the last line of the same comment rewrapped over three
    # lines, as reported by the clone detector on C# doc comments; in the current tree a second
    # detection of the same place starts below the comment, so both extend to the same place
    before = _rows_at(tmp_path / "before", {"src/Holder.cs": (_EDGE_BEFORE, 4, 5)})
    actual = _rows_at(tmp_path / "current", current, ("src/Holder.cs", 6, 7))
    # When: the re-key proof compares token sequences
    rekeys = token_rekeys(actual, before, set())
    # Then: the rewrapped edge block is the same clone; a changed edge-comment word, changed code
    # or a new copy is left unproved
    proven = {item["current"]["fingerprint"] for item in rekeys}
    changed = {row["fingerprint"] for row in actual} - {row["fingerprint"] for row in before}
    assert (not changed - proven) is rekeyed
