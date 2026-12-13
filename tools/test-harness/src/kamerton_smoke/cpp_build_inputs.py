"""Native CMake invocation custody, canonical input paths and retained build bytes."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
import zlib
from collections import Counter
from collections.abc import Callable, Sequence
from functools import wraps
from pathlib import Path
from typing import cast

from .source_inputs import SourceInputError

_MAXIMUM_RETAINED_OUTPUT_BYTES = 1 << 20


def native_input_errors[**CallParameters, CallResult](
    operation: Callable[CallParameters, CallResult],
) -> Callable[CallParameters, CallResult]:
    """Give malformed external compiler evidence one native source-error contract."""

    @wraps(operation)
    def checked(*arguments: CallParameters.args, **keywords: CallParameters.kwargs) -> CallResult:
        try:
            return operation(*arguments, **keywords)
        except SourceInputError:
            raise
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            StopIteration,
            subprocess.SubprocessError,
        ) as error:
            raise SourceInputError(
                f"native compiler evidence could not be read: {error}"
            ) from error

    return checked


def string_list(value: object) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise SourceInputError("native compiler input strings are malformed")
    return cast(list[str], value)


def object_value(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise SourceInputError("native compiler evidence object is malformed")
    return cast(dict[str, object], value)


def text_value(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise SourceInputError("native compiler evidence text is missing")
    return value


def require_digest(value: object) -> None:
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise SourceInputError("native compiler evidence digest is malformed")


def require_identity(value: object) -> None:
    identity = object_value(value)
    size = identity.get("byte_count")
    if set(identity) != {"byte_count", "sha256"} or type(size) is not int or size < 0:
        raise SourceInputError("native compiler evidence identity is malformed")
    require_digest(identity["sha256"])


def command_arguments(row: dict[str, object], *, ninja_escaped: bool = False) -> list[str]:
    if "arguments" in row:
        return string_list(row["arguments"])
    command = text_value(row.get("command"))
    if ninja_escaped:
        # CMake's Ninja-generator command field retains its literal-dollar
        # escaping. Native Ninja compdb has expanded it; arguments vectors are literal.
        command = command.replace("$$", "$")
    words: list[str] = []
    cursor = 0
    # Only literal shell words are emitted by supported CMake compile recipes.
    # Expansions are refused; escaped dollars follow the real POSIX argv rules.
    pattern = r"""(?:[^\s"'\\$`]|\\[\s\S]|'[^']*'|"(?:[^"\\$`]|\\[\s\S])*")+"""
    for match in re.finditer(pattern, command):
        if command[cursor : match.start()].strip():
            raise SourceInputError("native compile command has unresolved shell expansion")
        words.append(_literal_shell_word(match[0]))
        cursor = match.end()
    if command[cursor:].strip() or not words:
        raise SourceInputError("native compile command has malformed quoting")
    return words


def _literal_shell_word(word: str) -> str:
    result: list[str] = []
    pattern = r""" '([^']*)'|"((?:[^"\\]|\\[\s\S])*)"|\\([\s\S])|([^"'\\]+)""".lstrip()
    for match in re.finditer(pattern, word):
        single, double, escaped, plain = match.groups()
        if single is not None:
            result.append(single)
        elif double is not None:
            result.append(re.sub(r'\\(["\\$`])', r"\1", double.replace("\\\n", "")))
        else:
            result.append(plain if plain is not None else "" if escaped == "\n" else escaped)
    return "".join(result)


def verify_compile_database(receipt: dict[str, object], units: list[object]) -> None:
    document = text_value(receipt["compile_commands"])
    if hashlib.sha256(document.encode()).hexdigest() != receipt["compile_commands_sha256"]:
        raise SourceInputError("original native compile command digest differs")
    rows: object = json.loads(document)
    if not isinstance(rows, list) or len(rows) != len(units):
        raise SourceInputError("native compile database translation-unit denominator differs")
    recipe = object_value(receipt["build_recipe"])
    native: object = json.loads(text_value(receipt["ninja_compile_commands"]))
    if not isinstance(native, list) or _compile_recipe_set(
        rows, ninja_escaped=True, record=recipe
    ) != _compile_recipe_set(native, record=recipe):
        raise SourceInputError(
            "native compile database differs from configured Ninja compiler recipes"
        )
    for raw, value in zip(rows, units, strict=True):
        row, unit = object_value(raw), object_value(value)
        directory = canonical_path(Path(text_value(row.get("directory"))), recipe)
        source = canonical_path(
            Path(text_value(row["directory"])) / text_value(row.get("file")), recipe
        )
        if (
            unit["arguments"] != command_arguments(row, ninja_escaped=True)
            or unit["directory"] != str(directory)
            or source != Path(text_value(recipe["repository"])) / text_value(unit["source"])
        ):
            raise SourceInputError(
                "native translation unit differs from the original compile database"
            )


def _compile_recipe_set(
    rows: list[object], *, ninja_escaped: bool = False, record: dict[str, object] | None = None
) -> Counter[tuple[str, str, tuple[str, ...]]]:
    result: Counter[tuple[str, str, tuple[str, ...]]] = Counter()
    for value in rows:
        row = object_value(value)
        arguments = command_arguments(row, ninja_escaped=ninja_escaped)
        selected: list[str] = []
        cursor = 0
        while cursor < len(arguments):
            if arguments[cursor] in {"-MF", "-MT", "-MQ"}:
                if cursor + 1 == len(arguments):
                    raise SourceInputError("native Ninja dependency option lacks a value")
                cursor += 2
                continue
            if arguments[cursor] not in {"-MD", "-MMD", "-MP"}:
                selected.append(_canonical_argument(arguments[cursor], record or {}))
            cursor += 1
        directory = str(canonical_path(Path(text_value(row["directory"])), record or {}))
        source = str(canonical_path(Path(directory) / text_value(row["file"]), record or {}))
        if "output" in row:
            output = canonical_path(Path(directory) / text_value(row["output"]), record or {})
            if (
                arguments.count("-o") != 1
                or arguments[-1] == "-o"
                or output
                != canonical_path(
                    Path(directory) / arguments[arguments.index("-o") + 1], record or {}
                )
            ):
                raise SourceInputError(
                    "native compile database output differs from its compiler argv"
                )
        result[(directory, source, tuple(selected))] += 1
    return result


def _canonical_argument(value: str, record: dict[str, object]) -> str:
    for prefix in ("@", "-I", "-iquote", "-isystem", ""):
        if value.startswith(prefix) and Path(value.removeprefix(prefix)).is_absolute():
            return prefix + str(canonical_path(Path(value.removeprefix(prefix)), record))
    return value


def native_compile_database(build: Path) -> str:
    rules = [
        rule
        for rule in ninja_inputs(build, "rules").splitlines()
        if rule.startswith(("CXX_COMPILER__", "HIP_COMPILER__"))
    ]
    if not rules:
        raise SourceInputError("native Ninja compiler recipe denominator is empty")
    return ninja_inputs(build, "compdb", "-x", *rules)


@native_input_errors
def regular_bytes(path: Path) -> bytes:
    absolute = Path(os.path.normpath(path.absolute()))
    if absolute.resolve(strict=True) != absolute:
        raise SourceInputError("native build input traverses a symlink or aliased parent")
    descriptor = os.open(absolute, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise SourceInputError("native build input is not a regular file")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            return stream.read()
    finally:
        os.close(descriptor)


def atomic_bytes(path: Path, payload: bytes) -> None:
    """Publish complete bytes by same-directory rename, never truncate Ninja outputs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.resolve(strict=True) != path.parent.absolute():
        raise SourceInputError("native output parent traverses a symlink or alias")
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=path.name + ".") as directory:
        temporary = Path(directory) / "complete"
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)


def canonical_path(path: Path, record: dict[str, object]) -> Path:
    """Map only configuration-observed root aliases; replay never follows today's links."""
    absolute = Path(os.path.normpath(path.absolute()))
    values = record.get("aliases", [])
    if not isinstance(values, list):
        raise SourceInputError("native configuration aliases are malformed")
    aliases: list[tuple[Path, Path]] = []
    for value in values:
        row = object_value(value)
        if set(row) != {"spelling", "canonical"}:
            raise SourceInputError("native configuration alias fields differ")
        spelling, target = Path(text_value(row["spelling"])), Path(text_value(row["canonical"]))
        if not spelling.is_absolute() or not target.is_absolute():
            raise SourceInputError("native configuration aliases must be absolute")
        aliases.append((spelling, target))
    for spelling, target in sorted(aliases, key=lambda pair: len(pair[0].parts), reverse=True):
        if absolute.is_relative_to(spelling):
            return target / absolute.relative_to(spelling)
    return absolute


@native_input_errors
def project_path(
    repository: Path, build: Path, path: Path, record: dict[str, object] | None = None
) -> str | None:
    absolute = canonical_path(path, record or {})
    resolved = absolute.resolve(strict=True)
    project = repository.resolve(strict=True)
    generated = build.resolve(strict=True)
    if any(value.is_relative_to(project) for value in (absolute, resolved)):
        if absolute != resolved or not resolved.is_file():
            raise SourceInputError("compiler source dependency traverses a symlink or alias")
        if _holds_source_inputs(resolved, project, generated):
            return resolved.relative_to(project).as_posix()
    return None


def _holds_source_inputs(value: Path, repository: Path, build: Path) -> bool:
    """Outside the build tree and outside the repository's own Git directory.

    A standard clone keeps its Git directory at <repository>/.git, where the producer's Git HEAD
    and index configure dependencies resolve; Git never tracks a path inside it, so it holds no
    source input. A linked worktree's Git directory lies outside the repository already.
    """
    return not value.is_relative_to(build) and not value.is_relative_to(repository / ".git")


def recorded_project_paths(
    repository: str, build: str, paths: Sequence[Path], *, record: dict[str, object] | None = None
) -> list[str]:
    """Replay original canonical spellings without querying today's original filesystem."""
    root, generated = Path(repository), Path(build)
    return sorted(
        {
            value.relative_to(root).as_posix()
            for path in paths
            if (value := canonical_path(path, record or {})).is_relative_to(root)
            and _holds_source_inputs(value, root, generated)
        }
    )


def retain_text(payload: str) -> dict[str, object]:
    raw = payload.encode("utf-8")
    if len(raw) > _MAXIMUM_RETAINED_OUTPUT_BYTES:
        raise SourceInputError("native dependency output exceeds the retained text bound")
    return {
        "byte_count": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "zlib_base64": base64.b64encode(zlib.compress(raw)).decode("ascii"),
    }


def retained_text(value: object) -> str:
    if not isinstance(value, dict) or set(value) != {"byte_count", "sha256", "zlib_base64"}:
        raise SourceInputError("retained compiler output fields differ")
    size, encoded = value["byte_count"], value["zlib_base64"]
    if (
        type(size) is not int
        or not 0 <= size <= _MAXIMUM_RETAINED_OUTPUT_BYTES
        or not isinstance(encoded, str)
    ):
        raise SourceInputError("retained compiler output identity is malformed")
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(base64.b64decode(encoded, validate=True), size + 1)
        if len(raw) != size or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise SourceInputError("retained compiler output extent differs")
        if hashlib.sha256(raw).hexdigest() != value["sha256"]:
            raise SourceInputError("retained compiler output digest differs")
        return raw.decode("utf-8")
    except SourceInputError:
        raise
    except (ValueError, zlib.error, UnicodeError) as error:
        raise SourceInputError("retained compiler output encoding is malformed") from error


@native_input_errors
def configured_make_program(build: Path) -> Path:
    cache = regular_bytes(build / "CMakeCache.txt").decode("utf-8")
    programs = [
        line.partition("=")[2]
        for line in cache.splitlines()
        if line.startswith("CMAKE_MAKE_PROGRAM:FILEPATH=")
    ]
    if len(programs) != 1 or not Path(programs[0]).is_absolute():
        raise SourceInputError("configured native build tool is absent or ambiguous")
    return Path(programs[0])


@native_input_errors
def ninja_inputs(build: Path, *arguments: str) -> str:
    result = subprocess.run(
        (str(configured_make_program(build)), "-C", str(build), "-t", *arguments),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode or result.stderr:
        raise SourceInputError(f"configured native build query failed: {result.stderr}")
    return result.stdout
