"""Declarations carry no logic, so a clone made of them is not reported.

A C++ clone occurrence is skipped as declaration surface when it covers at least one complete
declaration-surface item, no token of its comment-stripped span outside such items lies inside a
function body, and, with declaration-surface items and comments set aside, fewer than 75 tokens
remain, counted as the import rule counts them. Declaration-surface items, at namespace or class
scope only:
1. access specifiers `public:`, `protected:` and `private:`;
2. the head of a class, struct, union, enum or namespace up to and including its `{`, with
   template headers, attributes and base clauses, and its closing `}` or `};`;
3. enumerator lists whose enumerators are names, each optionally `= integer literal` or
   `= integer literal << integer literal`;
4. declarations without a body ending in `;`: data members and variables without an initializer or
   with an empty `{}`, function prototypes, friend declarations, `using` declarations that name a
   member or a namespace member (`using Base::name;`, `using std::swap;`) and `using namespace`
   directives. In these, `=` may appear only as `= default`, `= delete` or `= 0`, or inside a
   template parameter list, and no parameter has a default argument. An alias declaration
   (`using Name = Type;`) and a `typedef` are code;
5. accessor definitions whose whole body is `{ return path; }`, where `path` is a member name,
   optionally after `this->`, followed by any number of `.name` or `->name`;
6. constructor definitions whose body is `{}` and whose every initializer is `name(x)`, `name{x}`,
   `name()` or `name{}`, with `x` a parameter, `parameter.member`, `std::move(parameter)` or
   `std::move(parameter.member)`.

Inside a constructor definition that meets item 6 as a whole, each of its initializers is also a
complete item; inside an enumerator list that meets item 3 as a whole, each enumerator is also a
complete item.

Everything else is code. A clone group is dropped only when fewer than two other occurrences
remain.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..source_audit.source_audit_cpp import cpp_function_spans
from ..source_audit.source_audit_cpp_scopes import (
    CPP_INTEGER_LITERAL,
    CPP_RECORD_SCOPES,
    cpp_scope_header,
)
from .cpp_declaration_items import (
    RecordMembers,
    constructor_initializer_colon,
    extract_record_members,
    is_empty_destructor,
    is_member_accessor,
    is_simple_declaration,
    is_storing_constructor,
)
from .cpp_header_includes import (
    RepositoryHeaderIndex,
    conditional_ranges,
    create_header_index,
    overlaps_ranges,
)
from .duplication_reports import MIN_TOKENS, CloneSite, retain_clone_groups
from .import_blocks import VISIBLE_TOKEN, cpp_code, line_starts, site_bounds_offsets

_SYNTAX = re.compile(
    r"^[ \t]*\#(?:[^\n\\]|\\.)*(?:\\\n[^\n]*)*|\b(?:public|private|protected)\s*:(?!:)|[{};()\[\]]",
    re.MULTILINE,
)
_ENUM = re.compile(
    rf"\s*[A-Za-z_]\w*(?:\s*=\s*{CPP_INTEGER_LITERAL}(?:\s*<<\s*{CPP_INTEGER_LITERAL})?)?\s*"
)


@dataclass
class Surface:
    source: str
    code: str
    starts: tuple[int, ...]
    items: list[tuple[int, int]]
    bodies: list[tuple[int, int]]

    def record_members(self, first: int, last: int) -> None:
        """Record comma-separated member ranges from an already validated list."""
        text = self.code[first:last]
        for match in re.finditer(r"[^,]+", text):
            member = match[0].strip()
            if member:
                start = first + match.start() + len(match[0]) - len(match[0].lstrip())
                self.items.append((start, start + len(member)))

    def covers(self, site: CloneSite) -> bool:
        first, last = site_bounds_offsets(self.source, self.starts, site)
        if not any(first <= start < end <= last for start, end in self.items):
            return False
        if any(
            VISIBLE_TOKEN.search(self.code, max(first, start), min(last, end))
            for start, end in self.bodies
            if start < last and first < end
        ):
            return False
        pos, count = first, 0
        for start, end in self.items:
            if end <= first or start >= last:
                continue
            count += len(VISIBLE_TOKEN.findall(self.code, pos, max(pos, start)))
            pos = max(pos, min(last, end))
        return count + len(VISIBLE_TOKEN.findall(self.code, pos, last)) < MIN_TOKENS


def _brace_pairs(tokens: Sequence[re.Match[str]]) -> dict[int, int] | None:
    """Pair every '{' with its closing '}'; return None if any brace is unpaired."""
    openings: list[int] = []
    pairs: dict[int, int] = {}
    for index, token in enumerate(tokens):
        if token[0] == "{":
            openings.append(index)
        elif token[0] == "}":
            if not openings:
                return None
            pairs[openings.pop()] = index
    return pairs if not openings else None


def _is_plain_brace_initializer(head: str, body: str, following: str) -> bool:
    """Recognize an in-progress brace initializer that cannot be a function or lambda body."""
    if ";" in body:
        return False
    if not body.strip() and following.startswith(";") and "(" not in head:
        return True
    if following.startswith((",", "{")) and constructor_initializer_colon(head) is not None:
        return True
    return following.startswith(";") and not any(mark in head for mark in "([") and "{" not in body


def _child_scope_path(current_path: tuple[str, ...], scope_name: str) -> tuple[str, ...]:
    if not scope_name:
        return current_path
    is_global = scope_name.startswith("::")
    parts = tuple(part for part in scope_name.lstrip(":").split("::") if part)
    return parts if is_global else current_path + parts


@dataclass(frozen=True, slots=True)
class _Scope:
    class_name: str = ""
    path: tuple[str, ...] = ()
    record: RecordMembers | None = None


@dataclass(frozen=True, slots=True)
class _ScopeInventory:
    records: dict[tuple[str, ...], RecordMembers]
    namespaces: frozenset[tuple[str, ...]]
    ambiguous_records: frozenset[tuple[str, ...]]


@dataclass
class _Scanner:
    surface: Surface
    masked: str
    tokens: list[re.Match[str]]
    closing: dict[int, int]
    function_bodies: frozenset[int]
    try_bodies: tuple[tuple[int, int], ...]
    conditional_spans: tuple[tuple[int, int], ...] = ()
    records: dict[tuple[str, ...], RecordMembers] = field(default_factory=dict)
    namespaces: set[tuple[str, ...]] = field(default_factory=set)
    ambiguous_records: set[tuple[str, ...]] = field(default_factory=set)

    def _in_conditional(self, start: int, end: int) -> bool:
        return overlaps_ranges(start, end, self.conditional_spans)

    def scan(self, begin: int, end: int, start: int, scope: _Scope) -> None:
        index, nested = begin, 0
        while index < end:
            token = self.tokens[index]
            mark = token[0]
            if mark.lstrip().startswith("#"):
                start = token.end()
            elif mark in {"(", "["}:
                nested += 1
            elif mark in {")", "]"}:
                nested = max(0, nested - 1)
            elif nested and mark == "{":
                # A nested expression can contain a lambda. Never exempt its body.
                stop = self.closing[index]
                self.surface.bodies.append((token.start(), self.tokens[stop].end()))
                if stop < end:
                    index = stop
            elif not nested:
                index, start = self._item(index, start, scope)
            index += 1

    def _item(self, index: int, start: int, scope: _Scope) -> tuple[int, int]:
        token = self.tokens[index]
        prefix = self.surface.code[start : token.start()].lstrip()
        first = token.start() - len(prefix)
        head = prefix.rstrip()
        if token[0] == ";":
            if is_simple_declaration(head + ";", scope.class_name):
                self.surface.items.append((first, token.end()))
            start = token.end()
        elif token[0].endswith(":") and not head:
            self.surface.items.append(token.span())
            start = token.end()
        elif token[0] == "{":
            stop = self.closing[index]
            if self._braced_item(first, head, (index, stop), scope):
                start = self.tokens[stop].end()
            index = stop
        return index, start

    def _is_blocked_scope(self, candidate: tuple[str, ...]) -> bool:
        return candidate in self.namespaces or candidate in self.ambiguous_records

    def _register_record(self, path: tuple[str, ...], members: RecordMembers) -> None:
        if path in self.ambiguous_records:
            return
        if path in self.records:
            del self.records[path]
            self.ambiguous_records.add(path)
            return
        self.records[path] = members

    def _register_namespace(
        self, parent_path: tuple[str, ...], child_path: tuple[str, ...]
    ) -> None:
        same_prefix = child_path[: len(parent_path)] == parent_path and len(child_path) > len(
            parent_path
        )
        prefix_start = len(parent_path) + 1 if same_prefix else 1
        for length in range(prefix_start, len(child_path) + 1):
            self.namespaces.add(child_path[:length])

    def merge_inventory(self, inventory: _ScopeInventory) -> None:
        self.namespaces.update(inventory.namespaces)
        for ambiguous in inventory.ambiguous_records:
            self.records.pop(ambiguous, None)
            self.ambiguous_records.add(ambiguous)
        for path, members in inventory.records.items():
            self._register_record(path, members)

    def _resolve_record(
        self, scope_path: tuple[str, ...], is_global: bool, qualifier: tuple[str, ...]
    ) -> RecordMembers | None:
        if is_global:
            return None if self._is_blocked_scope(qualifier) else self.records.get(qualifier)
        for depth in range(len(scope_path), -1, -1):
            candidate_path = scope_path[:depth] + qualifier
            if self._is_blocked_scope(candidate_path):
                return None
            candidate = self.records.get(candidate_path)
            if candidate is not None:
                return candidate
        return None

    def _record_function(
        self, first: int, head: str, bounds: tuple[int, int], scope: _Scope
    ) -> None:
        opening, close = self.tokens[bounds[0]], self.tokens[bounds[1]]
        body = self.surface.code[opening.end() : close.start()]
        masked_head = self.masked[first : opening.start()]
        if is_member_accessor(
            head,
            body,
            current_record=scope.record,
            resolve_record=lambda is_global, qualifier: self._resolve_record(
                scope.path, is_global, qualifier
            ),
        ):
            self.surface.items.append((first, close.end()))
        elif is_storing_constructor(head, body, scope.class_name):
            self.surface.items.append((first, close.end()))
            if (colon := constructor_initializer_colon(masked_head)) is not None:
                self.surface.record_members(first + colon + 1, opening.start())
        elif not is_empty_destructor(head, body, scope.class_name):
            colon = constructor_initializer_colon(masked_head)
            body_start = first + colon if colon is not None else opening.start()
            self.surface.bodies.append((body_start, close.end()))

    def _braced_item(self, first: int, head: str, bounds: tuple[int, int], scope: _Scope) -> bool:
        """Return false for an initializer: its enclosing declaration is still in progress."""
        index, stop = bounds
        opening, close = self.tokens[index], self.tokens[stop]
        if any(
            body_start <= opening.start() < body_end for body_start, body_end in self.try_bodies
        ):
            return True
        if opening.start() in self.function_bodies:
            self._record_function(first, head, bounds, scope)
            return True
        code = self.surface.code
        body = code[opening.end() : close.start()]
        nested_scope = cpp_scope_header(head)
        following = code[close.end() :].lstrip()
        if nested_scope is not None:
            kind, scope_name = nested_scope
            self.surface.items.append((first, opening.end()))
            self._scope_contents(kind, scope_name, (index, stop), scope, first)
            end = code.index(";", close.end()) + 1 if following.startswith(";") else close.end()
            self.surface.items.append((close.start(), end))
        elif _is_plain_brace_initializer(self.masked[first : opening.start()], body, following):
            return False
        else:
            self.surface.bodies.append((opening.start(), close.end()))
        return True

    def _record_scope(
        self,
        scope_name: str,
        child_path: tuple[str, ...],
        bounds: tuple[int, int],
        head_start: int,
    ) -> _Scope:
        index, stop = bounds
        opening, close = self.tokens[index], self.tokens[stop]
        is_conditional = self._in_conditional(head_start, opening.end()) or self._in_conditional(
            close.start(), close.end()
        )
        members = self._collect_record_members(index + 1, stop, opening.end())
        if scope_name and not is_conditional:
            self._register_record(child_path, members)
        simple_name = scope_name.rsplit("::", maxsplit=1)[-1] if scope_name else ""
        return _Scope(simple_name, child_path, None if is_conditional else members)

    def _scope_contents(
        self,
        kind: str,
        scope_name: str,
        bounds: tuple[int, int],
        parent: _Scope,
        head_start: int,
    ) -> None:
        index, stop = bounds
        begin, end = self.tokens[index].end(), self.tokens[stop].start()
        if kind == "enum":
            enumerators = self.surface.code[begin:end].strip().rstrip(",").split(",")
            if all(_ENUM.fullmatch(item) for item in enumerators):
                self.surface.items.append((begin, end))
                self.surface.record_members(begin, end)
            return
        child_path = _child_scope_path(parent.path, scope_name)
        if kind in CPP_RECORD_SCOPES:
            child_scope = self._record_scope(scope_name, child_path, bounds, head_start)
        else:
            if scope_name:
                self._register_namespace(parent.path, child_path)
            child_scope = _Scope("", child_path, None)
        self.scan(index + 1, stop, begin, child_scope)

    def _collect_record_members(self, begin: int, end: int, start: int) -> RecordMembers:
        collected = _MemberSets()
        index, nested = begin, 0
        after_type_brace = False
        while index < end:
            token = self.tokens[index]
            mark = token[0]
            if mark.lstrip().startswith("#"):
                start = token.end()
                after_type_brace = False
            elif mark in {"(", "["}:
                nested += 1
            elif mark in {")", "]"}:
                nested = max(0, nested - 1)
            elif nested and mark == "{":
                stop = self.closing[index]
                if stop < end:
                    index = stop
            elif not nested:
                index, start, after_type_brace = self._collect_member_token(
                    index, start, after_type_brace, collected
                )
            index += 1
        return RecordMembers(frozenset(collected.fields), frozenset(collected.static_fields))

    def _collect_member_token(
        self,
        index: int,
        start: int,
        after_type_brace: bool,
        collected: _MemberSets,
    ) -> tuple[int, int, bool]:
        token = self.tokens[index]
        head = self.surface.code[start : token.start()].strip()
        if token[0] == ";":
            if not self._in_conditional(start, token.end()):
                collected.add(head, require_type=not after_type_brace)
            return index, token.end(), False
        if token[0].endswith(":") and not head:
            return index, token.end(), False
        if token[0] != "{":
            return index, start, after_type_brace
        stop = self.closing[index]
        if self.tokens[index].start() in self.function_bodies:
            return stop, self.tokens[stop].end(), False
        return self._collect_member_brace((index, stop), start, after_type_brace, collected)

    def _collect_member_brace(
        self,
        bounds: tuple[int, int],
        start: int,
        after_type_brace: bool,
        collected: _MemberSets,
    ) -> tuple[int, int, bool]:
        index, stop = bounds
        opening, close = self.tokens[index], self.tokens[stop]
        head = self.surface.code[start : opening.start()].strip()
        body = self.surface.code[opening.end() : close.start()]
        following = self.surface.code[close.end() :].lstrip()
        nested_scope = cpp_scope_header(head)
        if nested_scope is not None:
            kind, nested_name = nested_scope
            if (
                kind in CPP_RECORD_SCOPES
                and not nested_name
                and following.startswith(";")
                and not self._in_conditional(start, opening.end())
            ):
                collected.merge(self._collect_record_members(index + 1, stop, opening.end()))
            return stop, close.end(), kind in CPP_RECORD_SCOPES and not following.startswith(";")
        if _is_plain_brace_initializer(self.masked[start : opening.start()], body, following):
            return stop, start, after_type_brace
        if "=" in head and not self._in_conditional(start, close.end()):
            collected.add(head, require_type=not after_type_brace)
        return stop, close.end(), False


@dataclass
class _MemberSets:
    fields: set[str] = field(default_factory=set)
    static_fields: set[str] = field(default_factory=set)

    def add(self, statement: str, *, require_type: bool) -> None:
        is_static, names = extract_record_members(statement, require_type=require_type)
        self.fields.update(names)
        if is_static:
            self.static_fields.update(names)

    def merge(self, members: RecordMembers) -> None:
        self.fields.update(members.fields)
        self.static_fields.update(members.static_fields)


def _build_scanner(
    source: str, *, allow_include_guard: bool = True
) -> tuple[Surface, _Scanner | None]:
    code, masked = cpp_code(source)
    starts = line_starts(source)
    tokens = list(_SYNTAX.finditer(masked))
    closing = _brace_pairs(tokens)
    spans, unclosed = cpp_function_spans(masked)
    if closing is None or unclosed:
        return Surface(source, code, starts, [], [(0, len(code))]), None
    function_bodies = frozenset(span.body_start for span in spans if masked[span.body_start] == "{")
    try_bodies = tuple(
        (span.body_start, span.body_end) for span in spans if masked[span.body_start] != "{"
    )
    surface = Surface(source, code, starts, [], list(try_bodies))
    conditional_spans = conditional_ranges(code, masked, allow_include_guard=allow_include_guard)
    scanner = _Scanner(
        surface, masked, tokens, closing, function_bodies, try_bodies, conditional_spans
    )
    return surface, scanner


def _header_inventory(
    header_path: Path, cache: dict[Path, _ScopeInventory | None]
) -> _ScopeInventory | None:
    if header_path in cache:
        return cache[header_path]
    try:
        header_source = header_path.read_text(encoding="utf-8")
    except OSError, UnicodeDecodeError:
        cache[header_path] = None
        return None
    _, scanner = _build_scanner(header_source)
    if scanner is None:
        cache[header_path] = None
        return None
    scanner.scan(0, len(scanner.tokens), 0, _Scope())
    inventory = _ScopeInventory(
        dict(scanner.records),
        frozenset(scanner.namespaces),
        frozenset(scanner.ambiguous_records),
    )
    cache[header_path] = inventory
    return inventory


def _seed_included_headers(
    scanner: _Scanner,
    *,
    source_path: Path | None,
    repository_root: Path | None,
    header_index: RepositoryHeaderIndex | None,
    header_cache: dict[Path, _ScopeInventory | None],
) -> None:
    if repository_root is None:
        return
    index = header_index or create_header_index(repository_root)
    if index is None:
        return
    header_paths = index.resolved_header_paths(
        repository_root, source_path, scanner.surface.code, scanner.masked
    )
    for header_path in header_paths:
        inventory = _header_inventory(header_path, header_cache)
        if inventory is not None:
            scanner.merge_inventory(inventory)


def _declaration_surface(
    source: str,
    *,
    source_path: Path | None = None,
    repository_root: Path | None = None,
    header_index: RepositoryHeaderIndex | None = None,
    header_cache: dict[Path, _ScopeInventory | None] | None = None,
) -> Surface:
    surface, scanner = _build_scanner(source)
    if scanner is None:
        return surface
    _seed_included_headers(
        scanner,
        source_path=source_path,
        repository_root=repository_root,
        header_index=header_index,
        header_cache={} if header_cache is None else header_cache,
    )
    scanner.scan(0, len(scanner.tokens), 0, _Scope())
    return surface


def declaration_surface(
    source: str,
    source_path: Path | None = None,
    repository_root: Path | None = None,
) -> Surface:
    return _declaration_surface(source, source_path=source_path, repository_root=repository_root)


def declaration_groups(
    root: Path, groups: Sequence[frozenset[CloneSite]]
) -> tuple[frozenset[CloneSite], ...]:
    sites = {site for group in groups for site in group}
    header_index = create_header_index(root)
    header_cache: dict[Path, _ScopeInventory | None] = {}
    layouts = {
        path: _declaration_surface(
            (root / path).read_text(encoding="utf-8"),
            source_path=root / path,
            repository_root=root,
            header_index=header_index,
            header_cache=header_cache,
        )
        for path in {site.path for site in sites}
    }
    hidden = {site for site in sites if layouts[site.path].covers(site)}
    return retain_clone_groups(groups, hidden)
