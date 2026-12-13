"""Trace Makefile test targets using GNU make's dry-run evaluator (`make -B -n -r -R`)."""

from __future__ import annotations

import os
import posixpath
import re
import shlex
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from kamerton_build.rocm_environment import DEFAULT_ROCM_ROOT

from ..coverage_execution.coverage_environment_hosts import selected_test_executable
from ..gate_registry import RegistryError

_REPOSITORY_ROOT = Path(__file__).resolve().parents[5]
_MAKE_SENTINEL = "__KAMERTON_MAKE__"
_MAKE_PLAN_TIMEOUT_SECONDS = 30.0
_TRACE_HEADER = re.compile(r"^[^:\n]+:\d+: update target '([^']+)' due to:")
_FOR_LOOP = re.compile(
    r"\bfor\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+(.*?);\s*do\b(.*?)\bdone\b",
    re.DOTALL,
)
_SHELL_SPLIT = re.compile(r"(?:&&|\|\||;|\n|\{|\}|(?<![<>&])&(?!&|>))")
_REDIR_TOKEN = re.compile(r"^(?:\d*(?:>>?|<>|<&|>&|<)|&>>?)(.*)$")
_ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_MAKE_VALUE_FLAGS = frozenset({"-I", "-j", "--jobs", "-l", "-o", "-W"})
_MAKE_DIRECTORY_FLAGS = frozenset({"-C", "--directory"})
_MAKE_FILE_FLAGS = frozenset({"-f", "--file", "--makefile"})
_PYTEST_VALUE_FLAGS = frozenset({"-c", "-o", "--basetemp", "--rootdir", "-p", "--tb", "--maxfail"})
_PYTEST_FILTER_FLAGS = frozenset({"-k", "-m", "--ignore", "--ignore-glob", "--deselect"})
_DYNAMIC_CHARS = frozenset("$`*?[]")


@dataclass(frozen=True, slots=True)
class MakeTraceResult:
    """Expanded recipes, reached target recipes, and explicit pytest files from Make tracing."""

    text: str
    pytest_files: frozenset[str]
    target_recipes: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _MakeInvocation:
    makefile: str | None
    overrides: tuple[str, ...]
    targets: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _MakeContext:
    root: Path
    make_bin: str
    true_bin: str
    makefile: str


def _tool_executable(root: Path, configured: str) -> str:
    if posixpath.sep in configured:
        return configured
    if (found := shutil.which(configured)) is not None:
        return found
    git_dir = Path(selected_test_executable(root, "git", fallback_root=_REPOSITORY_ROOT)).parent
    for directory in (git_dir, Path("/usr/bin"), Path("/bin")):
        candidate = directory / configured
        if candidate.is_file():
            return candidate.as_posix()
    raise RegistryError(f"required executable not found: {configured}")


def _has_dynamic(value: str) -> bool:
    return any(char in _DYNAMIC_CHARS for char in value)


def _strip_redirections(tokens: Sequence[str]) -> list[str]:
    cleaned: list[str] = []
    index = 0
    while index < len(tokens):
        matched = _REDIR_TOKEN.match(tokens[index])
        if matched is not None:
            index += 1 if matched.group(1) else 2
            continue
        cleaned.append(tokens[index])
        index += 1
    return cleaned


def _join_recipe_lines(stdout: str) -> list[str]:
    joined: list[str] = []
    buffer = ""
    for line in stdout.splitlines():
        stripped = line.rstrip()
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
            continue
        combined = (buffer + line).strip()
        buffer = ""
        if combined and not combined.startswith("#"):
            joined.append(combined)
    if buffer.strip():
        joined.append(buffer.strip())
    return joined


def _resolve_target(token: str, context: str, bindings: Mapping[str, list[str]]) -> list[str]:
    for var_name, values in bindings.items():
        if token in (f"${var_name}", f"${{{var_name}}}"):
            return list(values)
    if _has_dynamic(token):
        raise RegistryError(f"dynamic make target in {context}: {token}")
    return [token]


def _consume_file_flag(
    args: Sequence[str], index: int, context: str, current: str | None
) -> tuple[str, int]:
    token = args[index]
    flag, has_eq, inline = token.partition("=")
    if flag in _MAKE_FILE_FLAGS:
        if has_eq:
            candidate, step = inline, 1
        elif index + 1 < len(args):
            candidate, step = args[index + 1], 2
        else:
            raise RegistryError(f"make invocation missing -f argument in {context}")
    else:
        candidate, step = token[2:], 1
    if _has_dynamic(candidate):
        raise RegistryError(f"dynamic makefile path in {context}: {candidate}")
    if current is not None and posixpath.normpath(candidate) != posixpath.normpath(current):
        raise RegistryError(f"multiple makefiles in {context}: {current}, {candidate}")
    return candidate, step


def _parse_make_args(
    args: Sequence[str], context: str, bindings: Mapping[str, list[str]] | None = None
) -> _MakeInvocation:
    makefile: str | None = None
    overrides: list[str] = []
    targets: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        flag, has_eq, _ = token.partition("=")
        if flag in _MAKE_DIRECTORY_FLAGS or (token.startswith("-C") and token != "-C"):
            raise RegistryError(f"make invocation changes directory in {context}: {token}")
        if flag in _MAKE_FILE_FLAGS or (token.startswith("-f") and token != "-f"):
            makefile, step = _consume_file_flag(args, index, context, makefile)
            index += step
        elif flag in _MAKE_VALUE_FLAGS:
            if not has_eq and index + 1 >= len(args):
                raise RegistryError(f"make invocation missing value for {token} in {context}")
            index += 1 if has_eq else 2
        elif token.startswith("-"):
            index += 1
        elif _ENV_ASSIGN.match(token):
            if _has_dynamic(token):
                raise RegistryError(f"dynamic make variable override in {context}: {token}")
            overrides.append(token)
            index += 1
        else:
            targets.extend(_resolve_target(token, context, bindings or {}))
            index += 1
    if not targets:
        raise RegistryError(f"make invocation without explicit targets in {context}: {list(args)}")
    return _MakeInvocation(makefile, tuple(overrides), tuple(targets))


def _segment_invocations(
    text: str, makefile: str, bindings: Mapping[str, list[str]]
) -> list[tuple[tuple[str, ...], str]]:
    found: list[tuple[tuple[str, ...], str]] = []
    for segment in _SHELL_SPLIT.split(text):
        if _MAKE_SENTINEL not in segment:
            continue
        try:
            tokens = _strip_redirections(shlex.split(segment))
        except ValueError as error:
            raise RegistryError(
                f"cannot parse recursive make invocation in {makefile}: {segment}"
            ) from error
        index = 0
        while index < len(tokens) and (
            tokens[index] in {"", "if", "then", "else", "elif", "do"}
            or _ENV_ASSIGN.match(tokens[index])
        ):
            index += 1
        if index >= len(tokens) or tokens[index] != _MAKE_SENTINEL:
            raise RegistryError(f"untraceable recursive make invocation in {makefile}: {segment}")
        inv = _parse_make_args(tokens[index + 1 :], makefile, bindings)
        effective = inv.makefile if inv.makefile is not None else "Makefile"
        if posixpath.normpath(effective) != posixpath.normpath(makefile):
            raise RegistryError(
                f"recursive make targets another makefile from {makefile}: {effective}"
            )
        found.extend((inv.overrides, target) for target in inv.targets)
    return found


def _recursive_invocations(
    recipe_lines: Sequence[str], makefile: str
) -> list[tuple[tuple[str, ...], str]]:
    found: list[tuple[tuple[str, ...], str]] = []
    for line in recipe_lines:
        if _MAKE_SENTINEL not in line:
            continue
        remainder = line
        for match in _FOR_LOOP.finditer(line):
            var_name, raw_words, body = match.groups()
            if _MAKE_SENTINEL not in body:
                remainder = remainder.replace(match.group(0), " ")
                continue
            try:
                words = shlex.split(raw_words)
            except ValueError as error:
                raise RegistryError(
                    f"cannot parse for-loop target list in {makefile}: {raw_words.strip()}"
                ) from error
            if any(_has_dynamic(word) for word in words):
                raise RegistryError(
                    f"dynamic for-loop target list in {makefile}: {raw_words.strip()}"
                )
            found.extend(_segment_invocations(body, makefile, {var_name: words}))
            remainder = remainder.replace(match.group(0), " ")
        found.extend(_segment_invocations(remainder, makefile, {}))
    return found


def _pytest_files_in_recipe(recipe_lines: Sequence[str], makefile: str) -> set[str]:
    found: set[str] = set()
    for line in recipe_lines:
        if "pytest" not in line:
            continue
        for segment in _SHELL_SPLIT.split(line):
            if "pytest" not in segment:
                continue
            try:
                tokens = shlex.split(segment)
            except ValueError as error:
                raise RegistryError(
                    f"cannot parse pytest invocation in {makefile}: {segment}"
                ) from error
            found |= _extract_pytest_files(tokens)
    return found


def _extract_pytest_files(tokens: Sequence[str]) -> set[str]:
    try:
        pytest_index = tokens.index("pytest")
    except ValueError:
        return set()
    if pytest_index == 0 or tokens[pytest_index - 1] != "-m":
        return set()
    args = tokens[pytest_index + 1 :]
    files: set[str] = set()
    index = 0
    while index < len(args):
        token = args[index]
        flag = token.split("=", 1)[0]
        if flag in _PYTEST_FILTER_FLAGS:
            return set()
        if flag in _PYTEST_VALUE_FLAGS:
            index += 1 if "=" in token else 2
        elif token.startswith("-"):
            index += 1
        else:
            if token.endswith(".py") and not _has_dynamic(token):
                files.add(posixpath.normpath(token))
            index += 1
    return files


def _parse_trace_output(stdout: str) -> tuple[list[str], dict[str, list[str]]]:
    current_target: str | None = None
    sections: list[tuple[str | None, list[str]]] = []
    for line in stdout.splitlines():
        if (match := _TRACE_HEADER.match(line)) is not None:
            current_target = match.group(1)
            sections.append((current_target, []))
            continue
        if not sections:
            sections.append((current_target, []))
        sections[-1][1].append(line)
    all_lines: list[str] = []
    target_lines: dict[str, list[str]] = {}
    for target, raw_lines in sections:
        joined = _join_recipe_lines("\n".join(raw_lines))
        all_lines.extend(joined)
        if target is not None:
            target_lines.setdefault(target, []).extend(joined)
    return all_lines, target_lines


def _run_make_plan(ctx: _MakeContext, overrides: Sequence[str], targets: Sequence[str]) -> str:
    if not (ctx.root / ctx.makefile).is_file():
        raise RegistryError(f"Makefile not found: {ctx.makefile}")
    argv = [
        ctx.make_bin,
        "-B",
        "-n",
        "-r",
        "-R",
        "--no-print-directory",
        "--trace",
        f"SHELL={ctx.true_bin}",
        "-f",
        ctx.makefile,
        "-f",
        "-",
        f"MAKE={_MAKE_SENTINEL}",
        *overrides,
        *targets,
    ]
    env = (
        {**os.environ, "ROCM_PATH": str(DEFAULT_ROCM_ROOT)}
        if not os.environ.get("ROCM_PATH") and DEFAULT_ROCM_ROOT.is_dir()
        else None
    )
    try:
        result = subprocess.run(
            argv,
            cwd=ctx.root,
            env=env,
            input=f"override SHELL := {ctx.true_bin}\n",
            capture_output=True,
            text=True,
            timeout=_MAKE_PLAN_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RegistryError(f"GNU make target inspection timed out for {ctx.makefile}") from error
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()[-3:]
        raise RegistryError(f"GNU make target inspection failed for {ctx.makefile}: {detail}")
    return result.stdout


def _trace_makefile(
    ctx: _MakeContext, invocation: _MakeInvocation
) -> tuple[str, set[str], dict[str, list[str]]]:
    seen: set[tuple[tuple[str, ...], str]] = set()
    pending: dict[tuple[str, ...], list[str]] = {invocation.overrides: list(invocation.targets)}
    pieces: list[str] = []
    pytest_files: set[str] = set()
    target_recipes: dict[str, list[str]] = {}
    while pending:
        overrides, raw_batch = pending.popitem()
        batch = [target for target in dict.fromkeys(raw_batch) if (overrides, target) not in seen]
        if not batch:
            continue
        seen.update((overrides, target) for target in batch)
        lines, traced_targets = _parse_trace_output(_run_make_plan(ctx, overrides, batch))
        pieces.extend(lines)
        for target_name, recipe_lines in traced_targets.items():
            target_recipes.setdefault(target_name, []).extend(recipe_lines)
        pytest_files |= _pytest_files_in_recipe(lines, ctx.makefile)
        for sub_overrides, sub_target in _recursive_invocations(lines, ctx.makefile):
            merged = overrides + sub_overrides
            if (merged, sub_target) not in seen:
                pending.setdefault(merged, []).append(sub_target)
    return "\n".join(pieces), pytest_files, target_recipes


def _compiled_output_path(line: str) -> str | None:
    try:
        tokens = shlex.split(line)
    except ValueError:
        return None
    for index, token in enumerate(tokens):
        if token == "-o" and index + 1 < len(tokens):
            return tokens[index + 1]
    return None


def build_target_runs_file(
    build_trace: MakeTraceResult, build_target: str, file_path: str
) -> str | None:
    """Return None when build_target is reached and compiles/runs file_path, else a reason."""
    recipes = build_trace.target_recipes.get(build_target)
    if recipes is None:
        return f"build target '{build_target}' is not reached by any registered build gate"
    matching = [line for line in recipes if file_path in line]
    if not matching:
        return f"build target '{build_target}' does not reference {file_path}"
    outputs = [out for line in matching if (out := _compiled_output_path(line)) is not None]
    if not outputs:
        return None
    other_lines = [line for line in build_trace.text.splitlines() if line not in matching]
    for output in outputs:
        if not any(output in line for line in other_lines):
            return (
                f"build target '{build_target}' builds '{output}' without executing it "
                "in any registered build gate"
            )
    return None


def trace_make_targets(root: Path, commands: Sequence[Sequence[str]]) -> MakeTraceResult:
    """Trace all registered make commands using GNU make's dry-run evaluator."""
    pieces: list[str] = []
    pytest_files: set[str] = set()
    target_recipes: dict[str, list[str]] = {}
    true_bin: str | None = None
    for command in commands:
        if not command or posixpath.basename(command[0]) != "make":
            continue
        invocation = _parse_make_args(command[1:], " ".join(command))
        make_bin = _tool_executable(root, command[0])
        if true_bin is None:
            true_bin = _tool_executable(root, "true")
        ctx = _MakeContext(root, make_bin, true_bin, invocation.makefile or "Makefile")
        traced_text, traced_pytest, traced_targets = _trace_makefile(ctx, invocation)
        pieces.append(traced_text)
        pytest_files |= traced_pytest
        for target_name, recipe_lines in traced_targets.items():
            target_recipes.setdefault(target_name, []).extend(recipe_lines)
    frozen_targets = {name: tuple(lines) for name, lines in target_recipes.items()}
    return MakeTraceResult("\n".join(pieces), frozenset(pytest_files), frozen_targets)
