"""Safe, unambiguous repository resolution for quoted C++ #include directives."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

_DIRECTIVE_SPAN = re.compile(r"^[ \t]*#(?:\\\r?\n|[^\r\n])*", re.MULTILINE)
_DIRECTIVE_NAME = re.compile(r"^[ \t]*#[ \t]*([A-Za-z_]\w*)\b")
_IFNDEF_GUARD = re.compile(r"^[ \t]*#[ \t]*ifndef[ \t]+([A-Za-z_]\w*)[ \t]*$")
_QUOTED_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"\r\n]+)"[ \t]*$')
_LINE_CONTINUATION = re.compile(r"\\\r?\n")
_CONDITIONAL_OPENERS = frozenset({"if", "ifdef", "ifndef"})
_CONDITIONAL_BRANCHES = frozenset({"else", "elif", "elifdef", "elifndef"})
_MIN_GUARD_DIRECTIVES = 3
_SKIP_ROOT_PREFIXES = frozenset({"build", "vendor", "src/cpp/test/vendor", "docs/evidence"})
_SKIP_ANYWHERE = frozenset({"__pycache__", "node_modules"})


@dataclass(frozen=True, slots=True)
class _Directive:
    name: str
    start: int
    end: int
    text: str


def _directives(code: str, masked: str) -> tuple[_Directive, ...]:
    found: list[_Directive] = []
    for match in _DIRECTIVE_SPAN.finditer(masked):
        joined = _LINE_CONTINUATION.sub("", code[match.start() : match.end()])
        name_match = _DIRECTIVE_NAME.match(joined)
        if name_match is not None:
            found.append(_Directive(name_match.group(1), match.start(), match.end(), joined))
    return tuple(found)


def _guard_macro_name(code: str, directives: tuple[_Directive, ...]) -> str | None:
    if len(directives) < _MIN_GUARD_DIRECTIVES:
        return None
    first, second = directives[0], directives[1]
    guard_match = _IFNDEF_GUARD.fullmatch(first.text)
    if guard_match is None or code[: first.start].strip() or code[first.end : second.start].strip():
        return None
    guard = guard_match.group(1)
    define_pattern = rf"[ \t]*#[ \t]*define[ \t]+{re.escape(guard)}(?:[ \t]+1)?[ \t]*"
    return guard if re.fullmatch(define_pattern, second.text) else None


def _has_whole_file_include_guard(code: str, directives: tuple[_Directive, ...]) -> bool:
    if _guard_macro_name(code, directives) is None:
        return False
    depth = 1
    last_index = len(directives) - 1
    for index, directive in enumerate(directives[1:], start=1):
        if directive.name in _CONDITIONAL_OPENERS:
            depth += 1
        elif directive.name in _CONDITIONAL_BRANCHES and depth <= 1:
            return False
        elif directive.name == "endif":
            depth -= 1
            if depth == 0:
                return index == last_index and not code[directive.end :].strip()
    return False


def _collect_conditional_ranges(
    directives: tuple[_Directive, ...], base_depth: int, length: int
) -> tuple[tuple[int, int], ...]:
    ranges: list[tuple[int, int]] = []
    depth = 0
    block_start = -1
    for directive in directives:
        if directive.name in _CONDITIONAL_OPENERS:
            depth += 1
            if depth == base_depth + 1:
                block_start = directive.start
        elif directive.name in _CONDITIONAL_BRANCHES:
            if depth <= base_depth:
                return ((0, length),)
        elif directive.name == "endif":
            if depth == 0:
                return ((0, length),)
            if depth == base_depth + 1:
                ranges.append((block_start, directive.end))
            depth -= 1
    return ((0, length),) if depth != 0 else tuple(ranges)


def _conditional_ranges_for_directives(
    code: str, directives: tuple[_Directive, ...], *, allow_include_guard: bool
) -> tuple[tuple[int, int], ...]:
    if not directives:
        return ()
    guarded = allow_include_guard and _has_whole_file_include_guard(code, directives)
    return _collect_conditional_ranges(directives, 1 if guarded else 0, len(code))


def conditional_ranges(
    code: str, masked: str, *, allow_include_guard: bool = False
) -> tuple[tuple[int, int], ...]:
    """Return non-active conditional preprocessor character intervals; fail closed on imbalance."""
    return _conditional_ranges_for_directives(
        code, _directives(code, masked), allow_include_guard=allow_include_guard
    )


def overlaps_ranges(start: int, end: int, ranges: tuple[tuple[int, int], ...]) -> bool:
    """Whether half-open interval [start, end) overlaps any interval in ranges."""
    return any(start < range_end and range_start < end for range_start, range_end in ranges)


def quoted_includes(code: str, masked: str, *, allow_include_guard: bool = True) -> tuple[str, ...]:
    """Extract targets from active quoted #include directives outside conditional blocks."""
    directives = _directives(code, masked)
    blocked = _conditional_ranges_for_directives(
        code, directives, allow_include_guard=allow_include_guard
    )
    targets: list[str] = []
    for directive in directives:
        if directive.name != "include" or overlaps_ranges(directive.start, directive.end, blocked):
            continue
        quoted = _QUOTED_INCLUDE.fullmatch(directive.text)
        if quoted is not None:
            targets.append(quoted.group(1))
    return tuple(targets)


def _is_valid_target(target: str) -> bool:
    return bool(target) and "\0" not in target and "\\" not in target and not target.startswith("/")


def _normalize_relative(base_parts: tuple[str, ...], target: str) -> tuple[str, ...] | None:
    if not _is_valid_target(target):
        return None
    parts = list(base_parts)
    for segment in target.split("/"):
        if segment in {"", "."}:
            continue
        if segment == "..":
            if not parts:
                return None
            parts.pop()
        else:
            parts.append(segment)
    return tuple(parts) if parts else None


def _has_symlink_component(root: Path, relative_parts: tuple[str, ...]) -> bool:
    current = root
    for part in relative_parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _verified_regular_file(root: Path, candidate: Path) -> Path | None:
    if candidate.is_symlink() or not candidate.is_file():
        return None
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return None
    return resolved if resolved == candidate and resolved.is_relative_to(root) else None


def _check_regular_path(root: Path, relative_parts: tuple[str, ...]) -> tuple[str, Path | None]:
    current = root
    last_index = len(relative_parts) - 1
    for index, part in enumerate(relative_parts):
        current = current / part
        if current.is_symlink():
            return "unsafe", None
        if not current.exists():
            return "missing", None
        if index < last_index and not current.is_dir():
            return "unsafe", None
    verified = _verified_regular_file(root, current)
    return ("ok", verified) if verified is not None else ("unsafe", None)


def _skip_directory(name: str, relative_parts: tuple[str, ...]) -> bool:
    return (
        name.startswith(".")
        or name in _SKIP_ANYWHERE
        or "/".join(relative_parts) in _SKIP_ROOT_PREFIXES
    )


def _collect_entries(
    directory: Path,
    prefix: tuple[str, ...],
    by_name: dict[str, list[tuple[tuple[str, ...], bool]]],
) -> None:
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return
    for entry in entries:
        relative_parts = (*prefix, entry.name)
        if entry.is_symlink():
            by_name.setdefault(entry.name, []).append((relative_parts, False))
        elif entry.is_dir(follow_symlinks=False):
            if not _skip_directory(entry.name, relative_parts):
                _collect_entries(Path(entry.path), relative_parts, by_name)
        elif entry.is_file(follow_symlinks=False):
            by_name.setdefault(entry.name, []).append((relative_parts, True))


@dataclass
class RepositoryHeaderIndex:
    """Lazy index of regular repository files for unambiguous quoted-include resolution."""

    root: Path
    _by_name: dict[str, tuple[tuple[tuple[str, ...], bool], ...]] | None = field(
        default=None, init=False, repr=False
    )

    def relative_source_parts(
        self, repository_root: Path, source_path: Path
    ) -> tuple[str, ...] | None:
        """Return safe normalized path segments inside root, or None if outside or symlinked."""
        relative = self._relative_to_root(repository_root, source_path)
        if relative is None:
            return None
        parts = _normalize_relative((), relative.as_posix())
        return None if parts is None or _has_symlink_component(self.root, parts) else parts

    def _relative_to_root(self, repository_root: Path, source_path: Path) -> Path | None:
        if not source_path.is_absolute():
            return source_path
        if source_path.is_relative_to(self.root):
            return source_path.relative_to(self.root)
        if source_path.is_relative_to(repository_root):
            return source_path.relative_to(repository_root)
        return None

    def regular_file(self, relative_parts: tuple[str, ...]) -> Path | None:
        """Return canonical path when relative_parts is a non-symlink regular file under root."""
        status, resolved = _check_regular_path(self.root, relative_parts)
        return resolved if status == "ok" else None

    def resolve_quoted_include(
        self, target: str, source_dir_parts: tuple[str, ...] | None
    ) -> Path | None:
        """Resolve one quoted include to exactly one regular file under root, or None."""
        if not _is_valid_target(target):
            return None
        has_parent = ".." in target.split("/")
        if source_dir_parts is not None:
            status, local_path = self._resolve_local_include(source_dir_parts, target)
            if status == "ok":
                return local_path
            if status == "unsafe" or has_parent:
                return None
        if has_parent:
            return None
        target_parts = _normalize_relative((), target)
        return None if target_parts is None else self._unique_suffix_match(target_parts)

    def resolved_header_paths(
        self,
        repository_root: Path,
        source_path: Path | None,
        code: str,
        masked: str,
    ) -> tuple[Path, ...]:
        """Resolve unconditional quoted includes to deduplicated regular files inside root."""
        targets = quoted_includes(code, masked)
        if not targets:
            return ()
        valid_source, source_dir_parts, self_path = self._source_context(
            repository_root, source_path
        )
        if not valid_source:
            return ()
        resolved: list[Path] = []
        seen: set[Path] = set()
        for target in targets:
            header_path = self.resolve_quoted_include(target, source_dir_parts)
            if header_path is None or header_path == self_path or header_path in seen:
                continue
            seen.add(header_path)
            resolved.append(header_path)
        return tuple(resolved)

    def _source_context(
        self, repository_root: Path, source_path: Path | None
    ) -> tuple[bool, tuple[str, ...] | None, Path | None]:
        if source_path is None:
            return True, None, None
        source_parts = self.relative_source_parts(repository_root, source_path)
        if source_parts is None:
            return False, None, None
        return True, source_parts[:-1], self.regular_file(source_parts)

    def _resolve_local_include(
        self, source_dir_parts: tuple[str, ...], target: str
    ) -> tuple[str, Path | None]:
        local_parts = _normalize_relative(source_dir_parts, target)
        if local_parts is None:
            return "unsafe", None
        return _check_regular_path(self.root, local_parts)

    def _unique_suffix_match(self, target_parts: tuple[str, ...]) -> Path | None:
        by_name = self._ensure_index()
        candidates = by_name.get(target_parts[-1], ())
        suffix_length = len(target_parts)
        matches = [entry for entry in candidates if entry[0][-suffix_length:] == target_parts]
        if len(matches) != 1 or not matches[0][1]:
            return None
        return self.regular_file(matches[0][0])

    def _ensure_index(self) -> dict[str, tuple[tuple[tuple[str, ...], bool], ...]]:
        if self._by_name is None:
            collected: dict[str, list[tuple[tuple[str, ...], bool]]] = {}
            _collect_entries(self.root, (), collected)
            self._by_name = {name: tuple(entries) for name, entries in collected.items()}
        return self._by_name


def create_header_index(repository_root: Path) -> RepositoryHeaderIndex | None:
    """Create a lazy header index for an existing directory, or None if unavailable."""
    try:
        if not repository_root.exists() or not repository_root.is_dir():
            return None
        resolved = repository_root.resolve(strict=True)
    except OSError:
        return None
    return RepositoryHeaderIndex(resolved)
