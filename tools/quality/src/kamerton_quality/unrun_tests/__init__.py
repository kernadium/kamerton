"""Every test file is run by a registered test row, or is on a short, reasoned exceptions list.

A test file is found by its language's naming rule. It counts as run only when a registered
*test* row of `spec/quality-gates.json` reaches it; the build, lint, typecheck and coverage rows
do not count. Whatever the tracer cannot trace counts as NOT run: a failed trace is a finding of
its own. The check belongs to the release run, because it reads the whole repository and runs
pytest's collection, CTest's test listing and Cargo metadata.

Limits that are not closed (they count as run): a collected Python file whose tests all skip at
run time; a Rust file with ``#[ignore]`` tests, a Cargo target declaring ``required-features`` or
``harness = false``, or a Rust file reached by an unfiltered ``cargo test`` row that runs at least
one active test function while also holding a ``#[cfg(...)]`` test gated for another feature set;
C++ test cases inside preprocessor ``#if``, CTest entries that always skip at run time without
``DISABLED``, or C++ test sources compiled into static libraries; a Julia file included inside a
branch the registered row does not take; a make target reached through an untaken shell
conditional inside a recipe; a pytest row registered with ``-q`` or ``-v`` (node ids then disappear
and every file of the row is reported, which fails closed).
"""

from __future__ import annotations

import argparse
import posixpath
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from xml.etree import ElementTree

from ..coverage_execution.coverage_environment_hosts import selected_test_executable
from ..ctest_cpp import unrun_cpp
from ..ctest_scripts import unrun_scripts
from ..gate_registry import RegistryError, is_dotnet_test, load_json_object
from ..rust_tests import unrun_rust
from .make_targets import MakeTraceResult, build_target_runs_file, trace_make_targets

EXCEPTIONS_PATH = "spec/unrun-test-exceptions.json"
_SCHEMA = "unrun-test-exceptions-v1"
_REQUIRED_EXCEPTION_KEYS = frozenset({"path", "reason"})
_ALLOWED_EXCEPTION_KEYS = frozenset({"path", "reason", "build_target"})
_PYTHON_TEST_NAME = re.compile(r"(^|/)(test_[^/]*|[^/]*_test)\.py$")
_PYTHON_TEST_DEFINITION = re.compile(
    r"^(?:async +)?def +(?:test_|should_)|^class +(?:Test|When)", re.MULTILINE
)
_EXCLUDED_ROOTS = ("vendor/",)
# Only an include whose whole argument is string literals, alone or in `joinpath`, can be traced.
_INCLUDE = re.compile(
    r'\binclude\(\s*(?:"([^"]+)"|joinpath\(\s*(?:@__DIR__\s*,\s*)?((?:"[^"]+"\s*,\s*)*"[^"]+")\s*\))\s*\)'
)
_JULIA_BLOCK_COMMENT = re.compile(r"#=.*?=#", re.DOTALL)
_JULIA_LINE_COMMENT = re.compile(r"#.*")
_DOTNET_TEST_ATTRIBUTE = re.compile(
    r"\[(Fact|Theory|Test|TestMethod|TestCase)\b|using (Xunit|NUnit)"
)
_MOJO_ENTRY = re.compile(r"^(def|fn) main\(", re.MULTILINE)
_C_ENTRY = re.compile(r"^int +main\(", re.MULTILINE)
_UNITTEST_RULE = re.compile(r"unittest discover[^\n]*?-s (\S+) -p (\S+)")
_DOTNET_UNTRACEABLE_OPTIONS = ("--settings", "--test-adapter-path")
_DOTNET_SINGLE_TRAIT_FILTER = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(!?=)([A-Za-z0-9_.-]+)$")

Collector = Callable[[Path, Sequence[str]], set[str]]


def _tracked(root: Path) -> list[str]:
    listing = subprocess.run(
        [selected_test_executable(root, "git"), "-C", str(root), "ls-files", "-z"],
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    return [name for name in listing.split("\0") if name and not name.startswith(_EXCLUDED_ROOTS)]


@dataclass(frozen=True, slots=True)
class _ExceptionEntry:
    path: str
    reason: str
    build_target: str | None = None


def _gate_commands(root: Path, gate_name: str) -> list[list[str]]:
    document = load_json_object(root / "spec/quality-gates.json")
    commands: list[list[str]] = []
    for component in cast(list[dict[str, Any]], document["components"]):
        commands.extend(list(command) for command in component["gates"].get(gate_name, []))
    return commands


def _standalone_gate_commands(root: Path, gate_name: str) -> list[list[str]]:
    document = load_json_object(root / "spec/quality-gates.json")
    commands: list[list[str]] = []
    for component in cast(list[dict[str, Any]], document["components"]):
        development = component.get("development")
        if isinstance(development, Mapping):
            standalone = development.get("standalone_cpu_gates")
            if isinstance(standalone, Mapping):
                commands.extend(list(command) for command in standalone.get(gate_name, []))
    return commands


def _test_commands(root: Path) -> list[list[str]]:
    return _gate_commands(root, "test") + _standalone_gate_commands(root, "test")


def _read(root: Path, name: str) -> str:
    return (root / name).read_text(encoding="utf-8", errors="ignore")


def collect_pytest(root: Path, command: Sequence[str]) -> set[str]:
    """Files with at least one test the registered pytest command collects (no test runs)."""
    argv = [*command, "--collect-only", "-q", "-p", "no:cacheprovider", "--rootdir", str(root)]
    result = subprocess.run(argv, cwd=root, capture_output=True, text=True, check=False)
    if result.returncode:
        detail = (result.stdout + result.stderr).strip().splitlines()[-3:]
        raise RegistryError(
            f"pytest collection failed ({result.returncode}): {command[-1]} {detail}"
        )
    return {line.split("::")[0] for line in result.stdout.splitlines() if "::" in line}


def _is_python_test(root: Path, name: str) -> bool:
    if not name.endswith(".py"):
        return False
    if _PYTHON_TEST_NAME.search(name):
        return True
    in_tests_folder = f"/{name}".find("/tests/") >= 0
    return in_tests_folder and _PYTHON_TEST_DEFINITION.search(_read(root, name)) is not None


def _unrun_python(
    root: Path,
    files: list[str],
    commands: list[list[str]],
    collect: Collector,
    make_trace: MakeTraceResult,
) -> list[str]:
    run: set[str] = set()
    for command in commands:
        if "pytest" in command:
            run |= collect(root, command)
    tests = [name for name in files if _is_python_test(root, name)]
    # Python tests that a registered make row runs through unittest discovery or explicit pytest.
    for folder, pattern in _UNITTEST_RULE.findall(make_trace.text):
        run |= {name for name in tests if name.startswith(folder + "/") and name.endswith(pattern)}
    run |= make_trace.pytest_files
    return [name for name in tests if name not in run]


def _project_chain(root: Path, project: str) -> list[str]:
    """The project file and every Directory.Build.* file above it, which can remove files."""
    chain = [project]
    folder = posixpath.dirname(project)
    while True:
        for name in ("Directory.Build.props", "Directory.Build.targets"):
            candidate = posixpath.join(folder, name) if folder else name
            if (root / candidate).is_file():
                chain.append(candidate)
        if not folder:
            return chain
        folder = posixpath.dirname(folder)


def _project_links(root: Path, project: str) -> set[str] | None:
    """Files a test project compiles in from outside its folder, or None if it cannot be traced."""
    links: set[str] = set()
    for name in _project_chain(root, project):
        try:
            document = ElementTree.fromstring(_read(root, name))
        except ElementTree.ParseError:
            return None
        for element in document.iter():
            tag = element.tag.rpartition("}")[2]
            if tag == "EnableDefaultCompileItems" or (
                tag == "Compile" and "Remove" in element.attrib
            ):
                return None
            if tag == "Compile" and name == project and "Include" in element.attrib:
                pattern = posixpath.normpath(
                    posixpath.join(posixpath.dirname(project), element.attrib["Include"])
                )
                found = [path.relative_to(root).as_posix() for path in root.glob(pattern)]
                links.update(found or [pattern])
    return links


def _dotnet_trait_filter(
    command: Sequence[str],
) -> tuple[bool, tuple[str, str, bool] | None]:
    """Classify dotnet --filter usage as (traceable, (trait, value, is_positive) | None)."""
    filters: list[str] = []
    index = 0
    while index < len(command):
        part = command[index]
        if part == "--filter":
            if index + 1 >= len(command):
                return False, None
            filters.append(command[index + 1])
            index += 2
            continue
        if part.startswith("--filter="):
            filters.append(part.split("=", 1)[1])
        index += 1
    if not filters:
        return True, None
    matched = _DOTNET_SINGLE_TRAIT_FILTER.fullmatch(filters[0]) if len(filters) == 1 else None
    if matched is None:
        return False, None
    return True, (matched.group(1), matched.group(3), matched.group(2) == "=")


def _covered_dotnet_projects(commands: Sequence[Sequence[str]]) -> set[str]:
    positive_filters: set[tuple[str, str, str]] = set()
    negative_filters: set[tuple[str, str, str]] = set()
    covered: set[str] = set()
    for command in commands:
        if not is_dotnet_test(command) or any(
            part.split("=")[0] in _DOTNET_UNTRACEABLE_OPTIONS for part in command
        ):
            continue
        traceable, trait_filter = _dotnet_trait_filter(command)
        if not traceable:
            continue
        projects = [part for part in command if part.endswith(".csproj")]
        if trait_filter is None:
            covered.update(projects)
            continue
        key, value, is_positive = trait_filter
        target = positive_filters if is_positive else negative_filters
        target.update((project, key, value) for project in projects)
    covered.update(project for project, _, _ in positive_filters & negative_filters)
    return covered


def _unrun_dotnet(root: Path, files: list[str], commands: list[list[str]]) -> list[str]:
    reached: set[str] = set()
    folders: list[str] = []
    for project in sorted(_covered_dotnet_projects(commands)):
        links = _project_links(root, project)
        if links is not None:
            folders.append(posixpath.dirname(project))
            reached |= links
    unrun = []
    for name in files:
        if not name.endswith(".cs") or not _DOTNET_TEST_ATTRIBUTE.search(_read(root, name)):
            continue
        if name not in reached and not any(name.startswith(folder + "/") for folder in folders):
            unrun.append(name)
    return unrun


def _julia_includes(text: str) -> list[list[str]]:
    code = _JULIA_LINE_COMMENT.sub("", _JULIA_BLOCK_COMMENT.sub("", text))
    return [
        [single] if single else re.findall(r'"([^"]+)"', joined)
        for single, joined in _INCLUDE.findall(code)
    ]


def _unrun_julia(root: Path, files: list[str], commands: list[list[str]]) -> list[str]:
    tests = [name for name in files if name.endswith(".jl") and "/test/" in name]
    stack = [part for command in commands for part in command if part.endswith(".jl")]
    reached: set[str] = set()
    while stack:
        name = posixpath.normpath(stack.pop())
        if name in reached or not (root / name).is_file():
            continue
        reached.add(name)
        # An include that is not made only of literal paths cannot be traced and is not followed.
        stack += [
            posixpath.join(posixpath.dirname(name), *parts)
            for parts in _julia_includes(_read(root, name))
            if parts
        ]
    return [name for name in tests if name not in reached]


def _unrun_node(files: list[str], commands: list[list[str]]) -> list[str]:
    node_rows = [
        command
        for command in commands
        if "--test" in command and any(posixpath.basename(name) == "node" for name in command)
    ]
    run = {part for command in node_rows for part in command}
    return [name for name in files if name.endswith(".test.mjs") and name not in run]


def unrun_mojo(root: Path, files: list[str], make_trace: MakeTraceResult) -> list[str]:
    """Mojo and Mojo-owned C test files not reached by traced Make test rows."""
    unrun = []
    for name in files:
        if not name.startswith("src/mojo/tests/"):
            continue
        entry = _MOJO_ENTRY if name.endswith(".mojo") else _C_ENTRY if name.endswith(".c") else None
        if entry is not None and entry.search(_read(root, name)) and name not in make_trace.text:
            unrun.append(name)
    return unrun


def _exceptions(root: Path) -> dict[str, _ExceptionEntry]:
    document = load_json_object(root / EXCEPTIONS_PATH)
    rows = document.get("exceptions")
    if document.get("schema") != _SCHEMA or not isinstance(rows, list):
        raise RegistryError(f"{EXCEPTIONS_PATH} is not a {_SCHEMA} document")
    result: dict[str, _ExceptionEntry] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise RegistryError(f"{EXCEPTIONS_PATH} has a malformed or repeated row")
        keys = set(row)
        if (
            not _REQUIRED_EXCEPTION_KEYS.issubset(keys)
            or not keys.issubset(_ALLOWED_EXCEPTION_KEYS)
            or not all(isinstance(row[key], str) and row[key] for key in row)
            or row["path"] in result
        ):
            raise RegistryError(f"{EXCEPTIONS_PATH} has a malformed or repeated row")
        result[row["path"]] = _ExceptionEntry(
            path=row["path"],
            reason=row["reason"],
            build_target=row.get("build_target"),
        )
    return result


def _verify_build_target_exceptions(
    root: Path, exceptions: Mapping[str, _ExceptionEntry]
) -> list[str]:
    targets = [entry for entry in exceptions.values() if entry.build_target is not None]
    if not targets:
        return []
    try:
        build_trace = trace_make_targets(root, _gate_commands(root, "build"))
    except (RegistryError, OSError, ValueError, subprocess.SubprocessError) as error:
        return [f"UNRUN_TRACE_FAILED build: {error}"]
    findings: list[str] = []
    for entry in sorted(targets, key=lambda item: item.path):
        assert entry.build_target is not None
        problem = build_target_runs_file(build_trace, entry.build_target, entry.path)
        if problem is not None:
            findings.append(f"UNRUN_EXCEPTION_UNVERIFIED {entry.path}: {problem}")
    return findings


def find_findings(root: Path, collect: Collector = collect_pytest) -> list[str]:
    """One line per test file no registered test row runs, per failed trace or stale exception."""
    files = _tracked(root)
    commands = _test_commands(root)
    cached_make: list[MakeTraceResult | BaseException] = []

    def make_trace() -> MakeTraceResult:
        if not cached_make:
            try:
                cached_make.append(trace_make_targets(root, commands))
            except (RegistryError, OSError, ValueError, subprocess.SubprocessError) as error:
                cached_make.append(error)
        result = cached_make[0]
        if isinstance(result, BaseException):
            raise result
        return result

    tracers: dict[str, Callable[[], list[str]]] = {}

    def python() -> list[str]:
        return _unrun_python(root, files, commands, collect, make_trace())

    tracers["python"] = python
    tracers["dotnet"] = lambda: _unrun_dotnet(root, files, commands)
    tracers["julia"] = lambda: _unrun_julia(root, files, commands)
    tracers["node"] = lambda: _unrun_node(files, commands)
    tracers["cpp_scripts"] = lambda: unrun_scripts(root, files, commands)
    tracers["cpp"] = lambda: unrun_cpp(root, files, commands)
    tracers["rust"] = lambda: unrun_rust(root, files, commands)
    tracers["mojo"] = lambda: unrun_mojo(root, files, make_trace())
    unrun: set[str] = set()
    failures = []
    for language, trace in tracers.items():
        try:
            unrun |= set(trace())
        except (RegistryError, OSError, ValueError, subprocess.SubprocessError) as error:
            failures.append(f"UNRUN_TRACE_FAILED {language}: {error}")
    exceptions = _exceptions(root)
    findings = [f"UNRUN_TEST_FILE {name}" for name in sorted(unrun) if name not in exceptions]
    if not failures:  # a stale entry cannot be judged while a trace is missing
        findings += [
            f"UNRUN_EXCEPTION_STALE {name}: the file is gone or a registered check runs it"
            for name in sorted(exceptions)
            if name not in unrun
        ]
    findings += _verify_build_target_exceptions(root, exceptions)
    findings += failures
    return findings


def main(argv: Sequence[str] | None = None, collect: Collector = collect_pytest) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    root = parser.parse_args(argv).repository_root.resolve()
    findings = find_findings(root, collect)
    for line in findings:
        print(line, file=sys.stderr)
    return int(bool(findings))


__all__ = [
    "EXCEPTIONS_PATH",
    "collect_pytest",
    "find_findings",
    "main",
    "unrun_mojo",
]
