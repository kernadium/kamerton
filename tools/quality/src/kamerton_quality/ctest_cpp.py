"""Find compiled C++ test files reached by registered, unfiltered CTest commands.

Known gaps not used in the tree today: C++ test cases guarded by preprocessor ``#if``
blocks, CTest entries that always skip at run time without ``DISABLED``, and test source
files compiled into static libraries rather than directly linked into the test executable.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Sequence
from pathlib import Path

from .ctest_scripts import ctest_test_dir, enabled_ctest_commands
from .gate_registry import RegistryError

_CPP_SOURCE_SUFFIXES = (".cpp", ".cc", ".cxx", ".hip")
_CPP_TEST_NAME = re.compile(r"(^|/)[^/]*_tests?\.(?:cpp|cc|cxx|hip)$")
_CPP_TEST_DEFINITION = re.compile(
    r"\b(TEST_CASE|TEST_CASE_TEMPLATE|TEST_CASE_FIXTURE|SCENARIO|TEST|TEST_F|TEST_P)\s*\("
)
_CPP_MAIN = re.compile(r"\bint\s+main\s*\(")
_CPP_TOKEN = re.compile(
    r'R"([^()\s\\]{0,16})\(.*?\)\1"|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/',
    re.DOTALL,
)
_CPP_STRING = re.compile(r'"(?:\\.|[^"\\])*"')
_CPP_DEFINE_PREFIX = re.compile(r"^[ \t]*#[ \t]*define[ \t]+$")
_NINJA_LINE_CONTINUATION = re.compile(r"\$\r?\n[ \t]*")
_NINJA_COLON = re.compile(r"(?<!\$):\s+")
_NINJA_TOKEN = re.compile(r"(?:\$.|[^\s])+")
_MAKE_DEPEND_BLOCK = re.compile(
    r"set\s*\(\s*CMAKE_DEPENDS_DEPENDENCY_FILES\b(.*?)\)",
    re.DOTALL,
)
_MAKE_DEPEND_QUOTED = re.compile(r'"((?:\\.|[^"\\])*)"')
_DOCTEST_WILDCARDS = ("*", "?", ",")


def _spaces_preserving_newlines(text: str) -> str:
    return "".join("\n" if char == "\n" else " " for char in text)


def _strip_cpp_comments(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith("//"):
            return ""
        if token.startswith("/*"):
            return _spaces_preserving_newlines(token)
        return token

    return _CPP_TOKEN.sub(_replace, text)


def _mask_cpp_literals(code: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith(("/",)):
            return token
        return _spaces_preserving_newlines(token)

    return _CPP_TOKEN.sub(_replace, code)


def _is_macro_definition_name(code: str, offset: int) -> bool:
    line_start = code.rfind("\n", 0, offset) + 1
    return _CPP_DEFINE_PREFIX.match(code[line_start:offset]) is not None


def _is_cpp_test(root: Path, name: str) -> bool:
    if not name.endswith(_CPP_SOURCE_SUFFIXES):
        return False
    if _CPP_TEST_NAME.search(name):
        return True
    code = _strip_cpp_comments((root / name).read_text(encoding="utf-8", errors="ignore"))
    masked = _mask_cpp_literals(code)
    if any(
        not _is_macro_definition_name(masked, match.start())
        for match in _CPP_TEST_DEFINITION.finditer(masked)
    ):
        return True
    return "/tests/" in name and _CPP_MAIN.search(masked) is not None


def _unescape_ninja(token: str) -> str:
    return token.replace("$ ", " ").replace("$:", ":").replace("$$", "$")


def _parse_ninja_edges(build_ninja: Path) -> dict[str, tuple[str, list[str]]]:
    text = _NINJA_LINE_CONTINUATION.sub(
        "", build_ninja.read_text(encoding="utf-8", errors="ignore")
    )
    edges: dict[str, tuple[str, list[str]]] = {}
    for line in text.splitlines():
        if not line.startswith("build "):
            continue
        rest = line.removeprefix("build ")
        separator = _NINJA_COLON.search(rest)
        if separator is None:
            continue
        tokens = _NINJA_TOKEN.findall(rest[separator.end() :])
        if not tokens:
            continue
        rule = tokens[0]
        inputs = _explicit_ninja_inputs(tokens[1:])
        for output in _NINJA_TOKEN.findall(rest[: separator.start()]):
            if output == "|":
                break
            edges[_unescape_ninja(output)] = (rule, inputs)
    return edges


def _explicit_ninja_inputs(tokens: Sequence[str]) -> list[str]:
    inputs: list[str] = []
    for token in tokens:
        if token in ("|", "||"):
            break
        inputs.append(_unescape_ninja(token))
    return inputs


def _ninja_sources_for_output(
    test_dir: Path, edges: dict[str, tuple[str, list[str]]], output: str
) -> set[Path]:
    seen: set[str] = set()
    stack = [output]
    sources: set[Path] = set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        candidate = Path(node)
        resolved = (
            candidate.resolve() if candidate.is_absolute() else (test_dir / candidate).resolve()
        )
        if resolved.suffix in _CPP_SOURCE_SUFFIXES and resolved.is_file():
            sources.add(resolved)
            continue
        edge = edges.get(node)
        if edge is not None:
            stack.extend(edge[1])
    return sources


def _ninja_executable_sources(test_dir: Path) -> dict[str, set[Path]]:
    edges = _parse_ninja_edges(test_dir / "build.ninja")
    return {
        output: _ninja_sources_for_output(test_dir, edges, output)
        for output, (rule, _) in edges.items()
        if "LINKER" in rule
    }


def _makefile_executable_sources(test_dir: Path) -> dict[str, set[Path]]:
    targets: dict[str, set[Path]] = {}
    for depend_info in test_dir.rglob("DependInfo.cmake"):
        if depend_info.parent.suffix != ".dir":
            continue
        block = _MAKE_DEPEND_BLOCK.search(depend_info.read_text(encoding="utf-8", errors="ignore"))
        if block is None:
            continue
        values = _MAKE_DEPEND_QUOTED.findall(block.group(1))
        sources: set[Path] = set()
        executable: str | None = None
        for index in range(0, len(values) - 1, 4):
            source_entry = values[index]
            output_entry = values[index + 1]
            if source_entry:
                resolved = Path(source_entry).resolve()
                if resolved.suffix in _CPP_SOURCE_SUFFIXES and resolved.is_file():
                    sources.add(resolved)
            elif output_entry:
                executable = output_entry
        if executable is not None:
            targets[executable] = sources
    return targets


def _executable_sources(test_dir: Path) -> dict[str, set[Path]]:
    if (test_dir / "build.ninja").is_file():
        return _ninja_executable_sources(test_dir)
    if (test_dir / "CMakeFiles").is_dir():
        return _makefile_executable_sources(test_dir)
    raise RegistryError(f"Cannot trace CMake build graph in {test_dir}")


def _extract_doctest_cases(path: Path) -> set[str] | None:
    code = _strip_cpp_comments(path.read_text(encoding="utf-8", errors="ignore"))
    masked = _mask_cpp_literals(code)
    cases: set[str] = set()
    for match in _CPP_TEST_DEFINITION.finditer(masked):
        if _is_macro_definition_name(masked, match.start()):
            continue
        if match.group(1) != "TEST_CASE":
            return None
        case_name = _read_concatenated_string_literal(code, match.end())
        if not case_name:
            return None
        cases.add(case_name)
    return cases or None


def _read_concatenated_string_literal(code: str, offset: int) -> str | None:
    parts: list[str] = []
    cursor = offset
    length = len(code)
    while cursor < length:
        while cursor < length and code[cursor].isspace():
            cursor += 1
        string_match = _CPP_STRING.match(code, cursor)
        if string_match is None:
            break
        raw_literal = string_match.group(0)[1:-1]
        parts.append(re.sub(r"\\(.)", r"\1", raw_literal))
        cursor = string_match.end()
    while cursor < length and code[cursor].isspace():
        cursor += 1
    if not parts or cursor >= length or code[cursor] != ")":
        return None
    return "".join(parts)


def _exact_doctest_case(arguments: Sequence[str]) -> str | None:
    if len(arguments) != 1:
        return None
    argument = arguments[0]
    if not argument.startswith("--test-case="):
        return None
    case_name = argument.removeprefix("--test-case=")
    if not case_name or any(token in case_name for token in _DOCTEST_WILDCARDS):
        return None
    return case_name


def _trace_ctest_directory(
    root: Path,
    command: Sequence[str],
    reached: set[str],
    filtered_cases: dict[tuple[Path, str], tuple[set[str], set[str]]],
) -> None:
    test_dir_text = ctest_test_dir(command)
    test_dir = (root / test_dir_text).resolve()
    listing = subprocess.run(
        [command[0], "--test-dir", test_dir_text, "--output-on-failure", "--show-only=json-v1"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    exe_sources = _executable_sources(test_dir)
    for test_name, argv in enabled_ctest_commands(listing.stdout, str(test_dir)):
        if not argv:
            raise RegistryError(f"CTest entry has no command (unbuilt executable?): {test_name}")
        executable = Path(argv[0])
        if executable.name == "cmake" and "-P" in argv:
            continue
        if not executable.is_absolute() or not executable.is_relative_to(test_dir):
            continue
        rel_exe = executable.relative_to(test_dir).as_posix()
        sources = exe_sources.get(rel_exe)
        if sources is None:
            raise RegistryError(f"Cannot map CTest executable to CMake sources: {rel_exe}")
        repo_sources = {
            source.relative_to(root).as_posix() for source in sources if source.is_relative_to(root)
        }
        if len(argv) == 1:
            reached |= repo_sources
            continue
        case_name = _exact_doctest_case(argv[1:])
        if case_name is not None:
            key = (test_dir, rel_exe)
            existing_sources, existing_cases = filtered_cases.setdefault(key, (repo_sources, set()))
            existing_sources |= repo_sources
            existing_cases.add(case_name)


def unrun_cpp(root: Path, files: Sequence[str], commands: Sequence[Sequence[str]]) -> list[str]:
    """Return tracked C++ test files not reached by registered, enabled CTest entries."""
    resolved_root = root.resolve()
    test_files = [name for name in files if _is_cpp_test(resolved_root, name)]
    ctest_commands = [
        command for command in commands if command and Path(command[0]).name == "ctest"
    ]
    if not test_files and not ctest_commands:
        return []
    reached: set[str] = set()
    filtered_cases: dict[tuple[Path, str], tuple[set[str], set[str]]] = {}
    for command in ctest_commands:
        _trace_ctest_directory(resolved_root, command, reached, filtered_cases)
    for repo_sources, selected_cases in filtered_cases.values():
        for source in repo_sources:
            defined = _extract_doctest_cases(resolved_root / source)
            if defined is not None and defined <= selected_cases:
                reached.add(source)
    return sorted(name for name in test_files if name not in reached)
