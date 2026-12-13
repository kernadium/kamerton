"""A clone's token sequence, independent of the space between tokens and of where its file lives.

A reformat or a file move changes a clone's raw lines, and so its fingerprint, without changing one
token. The re-key proof compares this identity: the same tokens in the same order. Only the
whitespace and line breaks between tokens are ignored. String and character literals are single
tokens kept exactly as written, so a change inside one is a different sequence.

Comments are compared word by word, so that rewrapping a comment, a line-break change like
whitespace in code, keeps the identity. A comment's words are its runs of non-space characters,
compared exactly and in order; only the markers at line starts and the whitespace between words
are dropped:
- consecutive line comments of one kind are one token of that kind and their words, each without
  the marker that starts its line. The kind is the whole marker, exactly as written: "//" with
  every "/" or "!" that follows it, or a run of "#", so "//", "///", "//!" and "////" are four
  kinds;
- each block comment is one token of its kind ("/*", "/**" or "/*!", each a kind of its own) and
  its words, without its opening and closing markers and without the "*" that starts each of its
  continuation lines;
- in a C# "///" comment, which the compiler reads as XML documentation, a complete tag such as
  <summary> or <param name="value"> is a word of its own, with the whitespace inside it
  normalized, so moving a tag onto its own line, which inserts whitespace beside it, changes
  nothing. A "<" or ">" that is not part of a complete tag stays inside its word. Every other
  comment's words, Rust's Markdown "///" comments included, are split at whitespace only.
Changed wording, a changed marker kind or a comment moved past code, like changed code, is a
different sequence.

In C#, a comma directly before a closing ")", "]", "}" or ">" is ignored, so that a formatter adding
or removing a trailing comma keeps the identity. A comma that follows an opening bracket or another
comma is never ignored: it carries meaning there, as in "[,]" (an array of rank two), "[,,]" and
"<,>" (an unbound generic type with two parameters).
"""

from __future__ import annotations

import hashlib
import re

# Languages whose comments start with "//" or "/*"; the others in the scan use "#".
_SLASH_COMMENTS = frozenset({"cs", "cpp", "rust"})
_HASH_COMMENTS = frozenset({"python", "julia", "mojo"})
_TOKEN = re.compile(
    r'"""[\s\S]*?"""'  # triple-quoted string, also C#'s raw string literal
    r"|'''[\s\S]*?'''"
    r'|[$@]{1,2}"(?:[^"]|"")*"'  # C# verbatim and interpolated verbatim strings
    r'|"(?:[^"\\\n]|\\.)*"'  # ordinary string literal
    r"|'(?:[^'\\\n]|\\.)*'"  # character literal (or a single-quoted string)
    r"|[A-Za-z0-9_]+"  # identifiers, keywords and numbers
    r"|\S"  # any other single character
)
_SLASH_COMMENT = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")
_HASH_COMMENT = re.compile(r"#[^\n]*")
# A line comment's kind is its whole marker; consecutive comments of one kind are joined.
_LINE_COMMENT_MARKER = re.compile(r"//[/!]*|#+")
# Block-comment kinds by their opening marker, longest first; each block comment stands alone.
_BLOCK_COMMENT_KINDS = ("/**", "/*!", "/*")
_BLOCK_COMMENT_END = "*/"
# A complete XML documentation tag, with any whitespace inside it.
_DOCUMENTATION_TAG = r"</?[A-Za-z_][^<>]*>"
# The words of a "///" comment: a complete tag, or a run of other non-space characters, inside
# which a "<" or ">" that starts no complete tag stays.
_DOCUMENTATION_WORD = re.compile(rf"{_DOCUMENTATION_TAG}|(?:(?!{_DOCUMENTATION_TAG})\S)+")
# The one comment kind that is XML documentation: C#'s "///".
_DOCUMENTATION_COMMENT = ("cs", "///")
# The words of every other comment: runs of non-space characters.
_COMMENT_WORD = re.compile(r"\S+")
# A comma before one of these closes a list and is optional; after one of the others, or after
# another comma, it is an omitted element and means something.
_CLOSING_BRACKETS = frozenset({")", "]", "}", ">"})
_COMMA_KEEPING_PREDECESSORS = frozenset({"(", "[", "{", "<", ","})


def _comment_syntax(language: str) -> re.Pattern[str] | None:
    """The comment pattern of a scanned language, or None when the scan knows no comments for it."""
    if language in _SLASH_COMMENTS:
        return _SLASH_COMMENT
    if language in _HASH_COMMENTS:
        return _HASH_COMMENT
    return None


def _tokens(language: str, text: str) -> list[tuple[str, bool]]:
    """Each token of a source excerpt, in order, and whether it is a comment."""
    tokens: list[tuple[str, bool]] = []
    comment = _comment_syntax(language)
    position = 0
    while position < len(text):
        if text[position].isspace():
            position += 1
            continue
        found = comment.match(text, position) if comment is not None else None
        is_comment = found is not None
        if found is None:
            found = _TOKEN.match(text, position)
        assert found is not None  # "\S" matches every non-space character
        tokens.append((found.group(0).rstrip(), is_comment))
        position = found.end()
    return tokens


def token_sequence(language: str, text: str) -> tuple[str, ...]:
    """The tokens of a source excerpt, in order; comments are tokens with trailing space removed."""
    return tuple(token for token, _is_comment in _tokens(language, text))


def _comment_body(comment: str) -> tuple[str, str]:
    """A comment's kind and its text without its markers: a line comment's marker, or a block
    comment's opening and closing markers and the "*" that starts each of its continuation
    lines (never one on its first line)."""
    for kind in _BLOCK_COMMENT_KINDS:
        if comment.startswith(kind) and len(comment) >= len(kind) + len(_BLOCK_COMMENT_END):
            first, *continued = comment[len(kind) : -len(_BLOCK_COMMENT_END)].split("\n")
            return kind, "\n".join((first, *(line.strip().removeprefix("*") for line in continued)))
    marker = _LINE_COMMENT_MARKER.match(comment)
    assert marker is not None  # the comment patterns start every line comment with "//" or "#"
    return marker.group(0), comment.removeprefix(marker.group(0))


def _comment_words(language: str, kind: str, text: str) -> list[str]:
    """The words of a comment's text, whatever space separates them: its runs of non-space
    characters, and in a C# "///" comment also each complete tag, its inner space normalized."""
    words = _DOCUMENTATION_WORD if (language, kind) == _DOCUMENTATION_COMMENT else _COMMENT_WORD
    return [" ".join(found.group(0).split()) for found in words.finditer(text)]


def _comparison_runs(language: str, text: str) -> list[tuple[str | None, list[str]]]:
    """The excerpt's tokens as the proof groups them: (None, [token]) for each code token or
    literal, (kind, [text, ...]) for each run of consecutive line comments of one kind, and
    (kind, [text]) for each block comment."""
    runs: list[tuple[str | None, list[str]]] = []
    for token, is_comment in _tokens(language, text):
        if not is_comment:
            runs.append((None, [token]))
            continue
        kind, body = _comment_body(token)
        if runs and runs[-1][0] == kind and kind not in _BLOCK_COMMENT_KINDS:
            runs[-1][1].append(body)
        else:
            runs.append((kind, [body]))
    return runs


def _without_trailing_commas(
    runs: list[tuple[str | None, list[str]]],
) -> list[tuple[str | None, list[str]]]:
    """The runs without each code comma that stands directly before a closing bracket and does not
    follow an opening bracket or another comma.

    "Directly" looks at the next run only: a comma before a comment stays, whatever follows the
    comment, because the comment is a token of its own that the comparison keeps (so
    `Foo(a, /* end */)` never equals `Foo(a)`). Looking back through a comment, as `code_before`
    does, only decides whether the comma follows an opening bracket."""

    def code(position: int) -> str | None:
        if 0 <= position < len(runs) and runs[position][0] is None:
            return runs[position][1][0]
        return None

    def code_before(position: int) -> str | None:
        """The code token before a position, looking through comments: `int[/* x */,]` keeps its
        comma because the bracket opens before the comment, as `int[,]` does."""
        for earlier in range(position - 1, -1, -1):
            if runs[earlier][0] is None:
                return runs[earlier][1][0]
        return None

    return [
        run
        for position, run in enumerate(runs)
        if not (
            code(position) == ","
            and code(position + 1) in _CLOSING_BRACKETS
            and code_before(position) not in _COMMA_KEEPING_PREDECESSORS
        )
    ]


def comparable_sequence(language: str, text: str) -> tuple[str, ...]:
    """The sequence the re-key proof compares: every code token and literal exactly, each run of
    consecutive line comments of one kind as one token of that kind and its words, and each block
    comment as one token of its kind and its words."""
    # A run's texts are joined first, so a tag that a rewrap broke over lines is one word.
    runs = _comparison_runs(language, text)
    if language == "cs":
        runs = _without_trailing_commas(runs)
    return tuple(
        texts[0]
        if kind is None
        else " ".join((kind, *_comment_words(language, kind, "\n".join(texts))))
        for kind, texts in runs
    )


def token_identity(language: str, text: str) -> str:
    """The SHA-256 of the language and the comparable sequence, one token per line."""
    sequence = comparable_sequence(language, text)
    return hashlib.sha256("\n".join((language, *sequence)).encode("utf-8")).hexdigest()


def comment_only_lines(language: str, text: str) -> frozenset[int]:
    """The 1-based numbers of the lines that hold a comment and no other token."""
    comment = _comment_syntax(language)
    with_comment: set[int] = set()
    with_code: set[int] = set()
    position, line = 0, 1
    while position < len(text):
        if text[position].isspace():
            line += text[position] == "\n"
            position += 1
            continue
        found = comment.match(text, position) if comment is not None else None
        covered = with_comment if found is not None else with_code
        if found is None:
            found = _TOKEN.match(text, position)
        assert found is not None  # "\S" matches every non-space character
        last = line + found.group(0).count("\n")
        covered.update(range(line, last + 1))
        line, position = last, found.end()
    return frozenset(with_comment - with_code)


def edge_extended_span(
    comment_lines: frozenset[int],
    lines: list[str],
    span: tuple[int, int, int, int],
    unit: str,
) -> tuple[int, int, int, int]:
    """A reported span (start, end, start column, end column) extended over the whole comment block
    at each edge, so that two copies whose detector spans cut a rewrapped comment block in different
    places compare the same words.

    At the start, a first line that is comment-only, or a first line with only whitespace before
    the span's column and a comment-only line above it, extends upward over the contiguous
    comment-only lines. At the end, likewise downward. Code is never added: the extension stops at
    the first line that is not comment-only.
    """
    start, end, first_column, last_column = span

    def text_of(line: str, begin: int, stop: int | None) -> str:
        if unit == "utf8_bytes":
            return line.encode("utf-8")[begin:stop].decode("utf-8", errors="replace")
        return line[begin:stop]

    if start in comment_lines or (
        not text_of(lines[start - 1], 0, first_column).strip() and start - 1 in comment_lines
    ):
        while start - 1 in comment_lines:
            start -= 1
        first_column = 0
    rest = text_of(lines[end - 1], last_column, None) if last_column else ""
    if end in comment_lines or (not rest.strip() and end + 1 in comment_lines):
        while end + 1 in comment_lines:
            end += 1
        last_column = 0
    return start, end, first_column, last_column


def site_excerpt(
    lines: list[str], start: int, end: int, columns: tuple[int, int], unit: str
) -> str:
    """The source a reported clone site covers: from its start column on its first line to its end
    column on its last (an end column of 0 means the whole last line). Columns count UTF-8 bytes
    for jscpd's "utf8_bytes" unit and characters otherwise."""
    part = lines[start - 1 : end]
    first_column, last_column = columns

    def cut(line: str, begin: int, stop: int | None) -> str:
        if unit == "utf8_bytes":
            encoded = line.encode("utf-8")
            return encoded[begin:stop].decode("utf-8", errors="replace")
        return line[begin:stop]

    stop = last_column if last_column else None
    if len(part) == 1:
        return cut(part[0], first_column, stop)
    return "\n".join((cut(part[0], first_column, None), *part[1:-1], cut(part[-1], 0, stop)))
