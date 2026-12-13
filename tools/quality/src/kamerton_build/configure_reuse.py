"""Reuse a C++ build tree's configuration unless one of its configure inputs changed.

Every registered C++ configure row runs `cmake --fresh`, which throws the whole cache away and
makes Ninja recompile every object. A fresh configure is needed only when something it reads
changed, so the front door records a digest of those inputs next to the build tree after each
fresh configure, and skips the next one only when the tree is complete and the digest is equal.
Nothing here relaxes what a fresh configure proves: reuse never runs CMake, so the tree's
configure record (argv with --fresh, cache, process custody) stays the one that the fresh
configure wrote, and a tree whose digest differs or is missing is configured fresh as before.

Not in the digest: the GPU that `src/cpp/configuration/cmake/gpu_target.cmake` detects with
`amdgpu-arch` when no GPU target is named. That is machine state outside the files and tools the
digest covers. It applies only to a configure without an explicit target, and a machine keeps its
GPU between builds. After the machine's GPU changes, name the target with the engine's override
option or delete the build folder, so the next build configures fresh.
Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from .rocm_environment import DEFAULT_ROCM_ROOT

RECORD = "kamerton-configure-reuse.json"
# Files the configure step and the harness's evidence need before a tree can be reused.
REQUIRED = (
    "CMakeCache.txt",
    "build.ninja",
    "compiler-configure-inputs.json",
    "compiler-cache-inputs.txt",
)
CACHE_INPUTS = "compiler-cache-inputs.txt"
_CMAKE_SOURCES = ("CMakeLists.txt", "CMakePresets.json", "*.cmake", "*.in")
_CHUNK = 1 << 20
_FIELDS = 3
_TOOL_TYPES = frozenset({"FILEPATH", "PROGRAM"})
_PACKAGE_DIRECTORY_SUFFIX = "_DIR"
_MAX_PACKAGE_FILES = 512


class PackageTooLargeError(ValueError):
    """A package-configuration folder holds more files than the digest hashes."""


# CMake adds these entries to a cache after the project's configure (a regeneration shows them):
# the cache editor's command and the configure progress. The same set as the harness's
# kamerton_smoke.cpp_configure_inputs._CACHE_METADATA, which a test keeps equal.
CACHE_METADATA = frozenset(
    {
        "CMAKE_CACHE_MAJOR_VERSION",
        "CMAKE_CACHE_MINOR_VERSION",
        "CMAKE_CACHE_PATCH_VERSION",
        "CMAKE_CACHEFILE_DIR",
        "CMAKE_EDIT_COMMAND",
        "CMAKE_NUMBER_OF_MAKEFILES",
    }
)


def configure_roots(root: Path, argv: Sequence[str]) -> tuple[Path, Path] | None:
    """The source and build folders of one `cmake --fresh -S SOURCE -B BUILD` registered row."""
    if not argv or argv[0] != "cmake" or "--fresh" not in argv:
        return None
    words = list(argv)
    if words.count("-S") != 1 or words.count("-B") != 1:
        return None
    indexes = (words.index("-S") + 1, words.index("-B") + 1)
    if max(indexes) >= len(words):
        return None
    return root / words[indexes[0]], root / words[indexes[1]]


def _file_digest(path: Path) -> dict[str, object]:
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
            count += len(chunk)
    return {"bytes": count, "sha256": digest.hexdigest()}


def _cache_entries(build: Path) -> list[tuple[str, str, str]]:
    entries = []
    for line in (build / CACHE_INPUTS).read_text(encoding="ascii").splitlines():
        fields = line.split(":")
        if len(fields) != _FIELDS:
            raise ValueError("malformed compiler-cache-inputs line")
        name, kind, value = (bytes.fromhex(field).decode("utf-8") for field in fields)
        entries.append((name, kind, value))
    return sorted(entry for entry in entries if entry[0] not in CACHE_METADATA)


def _tool_files(root: Path, build: Path) -> dict[str, object]:
    """Bytes of every program and file the cache names outside this checkout, and the contents of
    every cached package-configuration folder (Kokkos_DIR and the like), by resolved path."""
    inside = (root.resolve(), build.resolve())
    found: dict[str, object] = {}
    for name, kind, value in _cache_entries(build):
        path = Path(value)
        if not path.is_absolute() or not path.exists():
            continue
        resolved = path.resolve()
        if any(resolved.is_relative_to(folder) for folder in inside):
            continue
        if kind in _TOOL_TYPES and resolved.is_file():
            found[f"{name}={resolved}"] = _file_digest(resolved)
        elif name.endswith(_PACKAGE_DIRECTORY_SUFFIX) and resolved.is_dir():
            files = sorted(item for item in resolved.iterdir() if item.is_file())
            if len(files) > _MAX_PACKAGE_FILES:
                raise PackageTooLargeError(f"package folder too large to fingerprint: {resolved}")
            found[f"{name}={resolved}"] = {item.name: _file_digest(item) for item in files}
    return found


def _sdk_version_files(env: Mapping[str, str]) -> dict[str, object]:
    sdk = Path(env.get("ROCM_PATH") or DEFAULT_ROCM_ROOT).resolve()
    found: dict[str, object] = {"root": str(sdk)}
    for relative in (".info/version", "lib/llvm/bin/clang++", "lib/llvm/bin/clang-tidy"):
        path = (sdk / relative).resolve()
        if path.is_file():
            found[relative] = {"resolved": str(path), **_file_digest(path)}
    return found


def _cmake_files(root: Path, source: Path) -> dict[str, object]:
    """Every CMake-language file and preset under the C++ sources, and the names of all other files
    there (a CMake GLOB sees names, so a new or removed source file is a changed input)."""
    cpp = root / "src/cpp"
    contents: dict[str, object] = {}
    names: list[str] = []
    folders = {cpp, source.resolve()}
    for folder in folders:
        for current, directories, files in os.walk(folder):
            directories.sort()
            for file in sorted(files):
                path = Path(current) / file
                relative = path.relative_to(
                    root.resolve() if path.is_relative_to(root.resolve()) else root
                )
                names.append(str(relative))
                if any(path.match(pattern) for pattern in _CMAKE_SOURCES):
                    contents[str(relative)] = _file_digest(path)
    return {
        "contents": contents,
        "names_sha256": hashlib.sha256("\n".join(sorted(set(names))).encode()).hexdigest(),
    }


def _cmake_program(env: Mapping[str, str]) -> dict[str, object]:
    found = shutil.which("cmake", path=env.get("PATH"))
    if found is None:
        return {"absent": True}
    resolved = Path(found).resolve()
    return {"path": str(resolved), **_file_digest(resolved)}


def input_record(root: Path, argv: Sequence[str], env: Mapping[str, str]) -> dict[str, object]:
    """Everything a fresh configure of this row reads, as plain data, with its digest."""
    roots = configure_roots(root, argv)
    if roots is None:
        raise ValueError("not a registered fresh configure row")
    source, build = roots
    parts: dict[str, object] = {
        "argv": list(argv),
        "environment": dict(sorted(env.items())),
        "cmake": _cmake_program(env),
        "sdk": _sdk_version_files(env),
        "cache": hashlib.sha256(json.dumps(_cache_entries(build)).encode()).hexdigest(),
        "tools": _tool_files(root, build),
        "cmake_files": _cmake_files(root, source),
    }
    text = json.dumps(parts, sort_keys=True)
    return {"digest": hashlib.sha256(text.encode()).hexdigest(), "parts": parts}


def _build_folder_or_refusal(root: Path, argv: Sequence[str]) -> Path | str:
    """The row's build folder, or why it cannot be reused at all: not a registered row, or files
    the harness needs are missing."""
    roots = configure_roots(root, argv)
    if roots is None:
        return "not a registered fresh configure row"
    for name in REQUIRED:
        if not (roots[1] / name).is_file():
            return f"{name} is missing"
    return roots[1]


def reuse_refusal(root: Path, argv: Sequence[str], env: Mapping[str, str]) -> str | None:
    """None when the row's tree may be reused as it is; otherwise why it is configured fresh."""
    build = _build_folder_or_refusal(root, argv)
    if isinstance(build, str):
        return build
    record = build / RECORD
    try:
        current = input_record(root, argv, env)
        recorded = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else None
    except PackageTooLargeError as error:
        return str(error)
    except (OSError, ValueError, KeyError) as error:
        return f"configure inputs unreadable ({error})"
    if recorded is None:
        return f"{RECORD} is missing"
    if recorded.get("digest") != current["digest"]:
        return "a configure input changed"
    return None


def record_fresh_configure(root: Path, argv: Sequence[str], env: Mapping[str, str]) -> None:
    """After a successful fresh configure: remember its inputs. A failed one leaves none."""
    roots = configure_roots(root, argv)
    if roots is None:
        return
    build = roots[1]
    target = build / RECORD
    temporary = build / (RECORD + ".tmp")
    try:
        record = input_record(root, argv, env)
    except PackageTooLargeError:
        return  # no record: the next build says why and configures fresh again
    temporary.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
    temporary.replace(target)


def forget(root: Path, argv: Sequence[str]) -> None:
    """Before a fresh configure: drop the old record so an interrupted configure is never reused."""
    roots = configure_roots(root, argv)
    if roots is not None:
        (roots[1] / RECORD).unlink(missing_ok=True)


def check_gate_reuse(
    root: Path, argv: Sequence[str], env: Mapping[str, str], log_stem: Path
) -> tuple[bool, bool]:
    """Return (reused, is_fresh_configure) and log the reuse or refusal reason for one build row."""
    if configure_roots(root, argv) is None:
        return False, False
    refusal = reuse_refusal(root, argv, env)
    if refusal is None:
        build = argv[list(argv).index("-B") + 1]
        message = f"configuration reused: no input of {build} changed since its fresh configure\n"
        print(message, end="", file=sys.stderr)
        log_stem.with_name(f"{log_stem.name}.stdout.log").write_text(message, encoding="utf-8")
        return True, True
    print(f"fresh configure: {refusal}", file=sys.stderr)
    return False, True


def record_if_ready(root: Path, argv: Sequence[str], env: Mapping[str, str]) -> None:
    """Record configure inputs after a passing fresh configure when all required files exist."""
    if isinstance(_build_folder_or_refusal(root, argv), Path):
        record_fresh_configure(root, argv, env)


def invoke_with_forget(
    root: Path, argv: Sequence[str], fresh: bool, invoke: Callable[[], int]
) -> int:
    """Drop any stale reuse record before launching a fresh configure command."""
    if fresh:
        forget(root, argv)
    return invoke()
