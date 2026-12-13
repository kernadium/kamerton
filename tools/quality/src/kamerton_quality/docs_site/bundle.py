"""ES module sources bundled at build time into classic scripts, and data inlined as scripts.

Module scripts and fetch are refused for pages opened from disk, so the built site uses neither:
each page loads classic files only. A bundle turns every module into a function in one registry:
``import {a} from './x.mjs'`` becomes a registry lookup and ``export`` an assignment. Only the
forms the sources use are accepted; anything else (dynamic import, import.meta, a bare package
name, an indented import, an export of several declarators, a named import its module does not
export, or an import cycle) stops the build with the module and, where there is one, the line.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

_IMPORT = re.compile(
    r"^import\s+(?:\{([^}]*)\}|\*\s+as\s+(\w+)|(\w+))\s+from\s+"
    r"(['\"])(\.{1,2}/[\w./-]+\.m?js)\4;[ \t]*$",
    re.MULTILINE,
)
_EXPORT_DECLARATION = re.compile(
    r"^export\s+(default\s+)?((?:(?:async\s+)?function\*?|class)\s+(\w+)|(?:const|let)\s+(\w+))",
    re.MULTILINE,
)
_EXPORT_LIST = re.compile(r"^export\s*\{([^}]*)\};?[ \t]*$", re.MULTILINE)
_EXPORT_DEFAULT_NAME = re.compile(r"^export\s+default\s+(\w+);[ \t]*$", re.MULTILINE)
_REFUSED = re.compile(
    r"\bimport\s*\(|\bimport\.meta\b|^\s+(?:import|export)\s|^import\s|^export\s", re.MULTILINE
)
_FETCH = re.compile(r"\bfetch\s*\(")
_RUNTIME = """const __modules = new Map(), __cache = new Map();
function __define(key, factory) { __modules.set(key, factory); }
function __import(key) {
  if (__cache.has(key)) return __cache.get(key);
  const factory = __modules.get(key);
  if (!factory) throw new Error("bundle: module " + key + " is missing");
  const exports = {};
  __cache.set(key, exports);
  factory(exports);
  return exports;
}
"""


class BundleError(ValueError):
    """A module uses a form the bundler does not translate, or a bundle would fetch."""


def _names(listing: str) -> list[tuple[str, str]]:
    pairs = []
    for part in (piece.strip() for piece in listing.split(",") if piece.strip()):
        name, _, alias = part.partition(" as ")
        pairs.append((name.strip(), (alias or name).strip()))
    return pairs


def _resolve(module: str, target: str) -> str:
    parts: list[str] = []
    for part in (*PurePosixPath(module).parent.parts, *PurePosixPath(target).parts):
        if part == "..":
            if not parts:
                raise BundleError(f"{module}: import leaves the asset folder: {target}")
            parts.pop()
        elif part != ".":
            parts.append(part)
    return "/".join(parts)


def _line(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


_OPENERS, _CLOSERS, _QUOTES = "([{", ")]}", "'\"`"


def _skip_quoted(text: str, index: int) -> int:
    """The index just after the string literal that starts at ``index``."""
    quote, index = text[index], index + 1
    while index < len(text) and text[index] != quote:
        index += 2 if text[index] == "\\" else 1
    return index + 1


def _skip_comment(text: str, index: int) -> int:
    """The index just after a line or block comment that starts at ``index``."""
    if text.startswith("//", index):
        newline = text.find("\n", index + 2)
        return len(text) if newline < 0 else newline
    if text.startswith("/*", index):
        closing = text.find("*/", index + 2)
        return len(text) if closing < 0 else closing + 2
    return index


def _declares_several(text: str, start: int) -> bool:
    """Whether the declaration from ``start`` has a second declarator before it ends."""
    depth, index = 0, start
    while index < len(text):
        after_comment = _skip_comment(text, index)
        if after_comment != index:
            index = after_comment
            continue
        character = text[index]
        if character in _QUOTES:
            index = _skip_quoted(text, index)
            continue
        if depth == 0 and character in ";\n":
            return False
        if depth == 0 and character == ",":
            return True
        depth += (character in _OPENERS) - (character in _CLOSERS)
        index += 1
    return False


@dataclass(frozen=True)
class Module:
    """One translated module: its body, what it imports from whom, and what it exports."""

    body: str
    imports: tuple[tuple[str, tuple[str, ...]], ...]
    exports: frozenset[str]

    @property
    def dependencies(self) -> tuple[str, ...]:
        return tuple(target for target, _ in self.imports)


def transform(key: str, text: str) -> Module:
    """One module as a registry function body, with its imports and exports."""
    imports: list[tuple[str, tuple[str, ...]]] = []
    exports: list[tuple[str, str]] = []

    def importer(match: re.Match[str]) -> str:
        named, namespace, default, _quote, target = match.groups()
        dependency = _resolve(key, target)
        lookup = f"__import({json.dumps(dependency)})"
        if namespace:
            imports.append((dependency, ()))
            return f"const {namespace} = {lookup};"
        if default:
            imports.append((dependency, ("default",)))
            return f"const {default} = {lookup}.default;"
        pairs = _names(named)
        imports.append((dependency, tuple(name for name, _ in pairs)))
        fields = ", ".join(f"{name}: {alias}" if name != alias else name for name, alias in pairs)
        return f"const {{ {fields} }} = {lookup};"

    def declaration(match: re.Match[str]) -> str:
        default, body, single_name, variable_name = match.groups()
        name = single_name or variable_name
        if variable_name and _declares_several(match.string, match.end()):
            raise BundleError(
                f"{key}:{_line(match.string, match.start())}: an export declares several names"
            )
        exports.append(("default" if default else name, name))
        return body

    def listing(match: re.Match[str]) -> str:
        exports.extend((alias, name) for name, alias in _names(match.group(1)))
        return ""

    body = _IMPORT.sub(importer, text)
    body = _EXPORT_DECLARATION.sub(declaration, body)
    body = _EXPORT_LIST.sub(listing, body)

    def default_name(match: re.Match[str]) -> str:
        exports.append(("default", match.group(1)))
        return ""

    body = _EXPORT_DEFAULT_NAME.sub(default_name, body)
    left = _REFUSED.search(body)
    if left is not None:
        raise BundleError(
            f"{key}:{_line(body, left.start())}: module form is not bundled: "
            + left.group(0).strip()
        )
    assignments = "".join(f"__exports[{json.dumps(alias)}] = {name};" for alias, name in exports)
    return Module(
        body + "\n" + assignments, tuple(imports), frozenset(alias for alias, _ in exports)
    )


def _check_links(modules: Mapping[str, Module]) -> None:
    """Every named import is exported by its module, and no module imports itself back."""
    for key, module in modules.items():
        for target, names in module.imports:
            missing = sorted(set(names) - modules[target].exports)
            if missing:
                raise BundleError(f"{key}: {target} does not export {', '.join(missing)}")
    finished: set[str] = set()

    def visit(key: str, path: tuple[str, ...]) -> None:
        if key in path:
            raise BundleError("import cycle: " + " -> ".join((*path[path.index(key) :], key)))
        if key in finished:
            return
        for target in modules[key].dependencies:
            visit(target, (*path, key))
        finished.add(key)

    for key in modules:
        visit(key, ())


def bundle(sources: Mapping[str, str], entries: Iterable[str], tail: str) -> str:
    """A classic script holding every module reachable from ``entries``, then ``tail``."""
    order: list[str] = []
    translated: dict[str, Module] = {}
    pending = list(entries)
    while pending:
        key = pending.pop(0)
        if key in translated:
            continue
        if key not in sources:
            raise BundleError("bundle names a module that does not exist: " + key)
        translated[key] = transform(key, sources[key])
        order.append(key)
        pending.extend(translated[key].dependencies)
    _check_links(translated)
    modules = "\n".join(
        f"__define({json.dumps(key)}, function (__exports) {{\n{translated[key].body}\n}});"
        for key in order
    )
    script = f'(function () {{\n"use strict";\n{_RUNTIME}{modules}\n{tail}\n}})();\n'
    if _FETCH.search(script):
        raise BundleError("a bundled script would fetch at run time: " + ", ".join(order))
    return script


def data_script(name: str, value: object) -> str:
    """A classic script that registers one data document under its name."""
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return f"window.KAMERTON.data[{json.dumps(name)}] = {payload};\n"


def checksum_name(stem: str, payload: bytes, suffix: str) -> str:
    return f"{stem}.{hashlib.sha256(payload).hexdigest()[:16]}{suffix}"
