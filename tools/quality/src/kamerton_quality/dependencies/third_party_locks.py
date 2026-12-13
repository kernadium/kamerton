"""The third-party packages the repository's lock files pin, per package ecosystem.

Every native family locks its dependencies: Cargo, NuGet, Julia, npm and Python each in its own
format, and setup downloads a few tool archives by a checksum lock. This module reads those files
exactly as committed and lists every pinned package once, with whether a project names it
directly or it only arrives through another package. A committed file that looks like a lock is
either read or listed in ``NOT_READ`` with its reason; anything else is refused, so no lock can
drop out of the inventory unnoticed.
"""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast
from urllib.parse import unquote

from ..coverage_execution.coverage_environment_hosts import selected_test_executable
from .dependency_evidence import DependencyInventoryError

DIRECT = "direct"
TRANSITIVE = "transitive"
STANDARD_LIBRARY = "standard library"

CARGO_LOCKS = ("src/rust/Cargo.lock", "src/rust/wasm/Cargo.lock")
NUGET_LOCK_GLOB = "src/dotnet/*/packages.lock.json"
JULIA_MANIFEST_GLOB = "src/julia/**/Manifest.toml"
NPM_LOCK_GLOB = "requirements/**/package-lock.json"
PYTHON_LOCK_GLOBS = ("requirements/*.lock.txt", "src/python/**/*.lock.txt")
# The standard Python lock format (PEP 751): pylock.toml, or pylock.<name>.toml.
PYLOCK_GLOBS = ("pylock.toml", "pylock.*.toml")
TOOL_LOCK_GLOB = "requirements/**/*.lock.json"
MOJO_MAKEFILE = "src/mojo/Makefile"
READ_LOCKS = (
    *CARGO_LOCKS,
    NUGET_LOCK_GLOB,
    JULIA_MANIFEST_GLOB,
    NPM_LOCK_GLOB,
    *PYTHON_LOCK_GLOBS,
    *PYLOCK_GLOBS,
    TOOL_LOCK_GLOB,
)
# Committed files that look like locks but pin nothing setup downloads, with the reason the
# document states for each.
NOT_READ = (
    (
        "requirements/python_triton-rocm-wheel-build.txt",
        "a recipe, not a lock: it builds the `rocm` wheel that "
        "python_triton-rocm-runtime.lock.txt pins, and setup never downloads its inputs",
    ),
    (
        "requirements/python_triton-rocm-wheel-sources.txt",
        "download URL list for the wheels already pinned in "
        "python_triton-rocm-runtime.lock.txt and quality.lock.txt; it pins no extra packages",
    ),
    (
        "vendor/*/Cargo.lock",
        "a vendored crate's own lock; Cargo builds the crate from src/rust/Cargo.lock, which pins "
        "its dependencies",
    ),
    ("tools/quality/tests/fixtures/**", "test inputs, not dependencies"),
)

_LOCK_FILE_NAMES = frozenset(
    {
        "Cargo.lock",
        "Gemfile.lock",
        "Manifest.toml",
        "Pipfile.lock",
        "composer.lock",
        "go.sum",
        "package-lock.json",
        "packages.lock.json",
        "pixi.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "pylock.toml",
        "uv.lock",
        "yarn.lock",
    }
)
_PYTHON_NAME = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
_PYTHON_PIN = re.compile(rf"({_PYTHON_NAME})==([A-Za-z0-9][A-Za-z0-9.+!_-]*)")
_PYTHON_URL_PIN = re.compile(rf"({_PYTHON_NAME})\s*@\s*(https://\S+)")
_HASH_OPTION = re.compile(r"--hash=sha256:[0-9a-f]{64}")
# Options that change how pip installs, never which packages; any other option (such as "-r",
# which reads another file) is refused.
_INSTALL_OPTIONS = frozenset({"--only-binary=:all:", "--require-hashes", "--no-index"})
_COMMENT = re.compile(r"(?:^|\s)#.*$")
# Wheel file names: distribution, version, optional build tag, Python, ABI and platform tags.
_WHEEL_PARTS = (5, 6)
_MOJO_VERSION = re.compile(r"^EXPECTED_MOJO_VERSION := Mojo ([0-9][^\s]*)", re.MULTILINE)
_MAX_VERSION = re.compile(r"^EXPECTED_MAX_VERSION := ([0-9][^\s]*)", re.MULTILINE)


@dataclass(frozen=True, slots=True, order=True)
class LockedPackage:
    """One pinned third-party package and the lock files that pin it."""

    ecosystem: str
    name: str
    version: str
    relation: str
    lock_files: tuple[str, ...]


def locked_packages(root: Path) -> tuple[LockedPackage, ...]:
    """Every third-party package pinned in the repository, merged per ecosystem, name and version.

    A package that is direct in any lock file counts as direct. Refuses when a committed file
    that looks like a lock is neither read nor listed in ``NOT_READ``.
    """
    unread = unread_locks(committed_files(root))
    if unread:
        raise DependencyInventoryError(
            f"TPI001 lock files neither read nor listed as out of scope: {list(unread)}. Why: a "
            "lock left out silently drops its packages from the inventory. Fix: read it, or add "
            "it to NOT_READ with the reason the document states."
        )
    found: list[LockedPackage] = []
    found.extend(cargo_packages(root))
    found.extend(nuget_packages(root))
    found.extend(julia_packages(root))
    found.extend(npm_packages(root))
    found.extend(python_packages(root))
    found.extend(pylock_packages(root))
    found.extend(tool_archives(root))
    found.extend(mojo_packages(root))
    return merge_packages(found)


def committed_files(root: Path) -> tuple[str, ...]:
    """The paths git tracks in the checkout, relative to its root."""
    result = subprocess.run(
        [selected_test_executable(root, "git"), "-C", str(root), "ls-files", "-z"],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise DependencyInventoryError(f"TPI001 cannot list the committed files of {root}")
    return tuple(path for path in result.stdout.decode("utf-8").split("\0") if path)


def unread_locks(paths: Iterable[str]) -> tuple[str, ...]:
    """The lock-like paths that no reader reads and ``NOT_READ`` does not list."""
    patterns = (*READ_LOCKS, *(pattern for pattern, _reason in NOT_READ))
    return tuple(
        sorted(
            path
            for path in paths
            if _looks_like_lock(path)
            and not any(PurePosixPath(path).full_match(pattern) for pattern in patterns)
        )
    )


def _looks_like_lock(path: str) -> bool:
    name = PurePosixPath(path).name
    return (
        name in _LOCK_FILE_NAMES
        or name.endswith((".lock", ".lock.txt", ".lock.json"))
        or (name.startswith("pylock.") and name.endswith(".toml"))
        or (name.endswith(".txt") and ("requirements" in name or path.startswith("requirements/")))
    )


def merge_packages(packages: Iterable[LockedPackage]) -> tuple[LockedPackage, ...]:
    """One row per ecosystem, name and version, keeping the strongest relation and every lock."""
    merged: dict[tuple[str, str, str], LockedPackage] = {}
    for package in packages:
        key = (package.ecosystem, package.name, package.version)
        earlier = merged.get(key)
        if earlier is None:
            merged[key] = package
            continue
        merged[key] = LockedPackage(
            package.ecosystem,
            package.name,
            package.version,
            _stronger(earlier.relation, package.relation),
            tuple(sorted({*earlier.lock_files, *package.lock_files})),
        )
    return tuple(sorted(merged.values()))


def cargo_packages(root: Path) -> list[LockedPackage]:
    """Crates from a registry or Git source; workspace members (no source) are the project."""
    found: list[LockedPackage] = []
    for relative in CARGO_LOCKS:
        packages = _toml_list(root / relative, "package")
        members = [entry for entry in packages if "source" not in entry]
        direct = {
            _cargo_dependency_name(item)
            for member in members
            for item in cast(list[object], member.get("dependencies", []))
        }
        found.extend(
            LockedPackage(
                "cargo",
                _text(entry, "name", relative),
                _text(entry, "version", relative),
                DIRECT if entry["name"] in direct else TRANSITIVE,
                (relative,),
            )
            for entry in packages
            if "source" in entry
        )
    return found


def nuget_packages(root: Path) -> list[LockedPackage]:
    """Resolved NuGet packages of every .NET project lock; project references are the project."""
    found: list[LockedPackage] = []
    for path in sorted(root.glob(NUGET_LOCK_GLOB)):
        relative = path.relative_to(root).as_posix()
        document = _json_object(path)
        frameworks = _mapping(document.get("dependencies"), relative)
        for framework in frameworks.values():
            for name, entry in _mapping(framework, relative).items():
                details = _mapping(entry, f"{relative} {name}")
                kind = details.get("type")
                if kind == "Project":
                    continue
                relation = DIRECT if kind == "Direct" else TRANSITIVE
                found.append(
                    LockedPackage(
                        "nuget", name, _text(details, "resolved", relative), relation, (relative,)
                    )
                )
    return found


def julia_packages(root: Path) -> list[LockedPackage]:
    """Julia packages of every committed manifest; packages without a tree hash ship with Julia."""
    found: list[LockedPackage] = []
    for path in sorted(root.glob(JULIA_MANIFEST_GLOB)):
        relative = path.relative_to(root).as_posix()
        with path.open("rb") as stream:
            manifest = tomllib.load(stream)
        project_path = path.with_name("Project.toml")
        direct: set[str] = set()
        if project_path.is_file():
            with project_path.open("rb") as stream:
                direct = set(_mapping(tomllib.load(stream).get("deps", {}), project_path.name))
        for name, entries in _mapping(manifest.get("deps", {}), relative).items():
            for entry in cast(list[Mapping[str, object]], entries):
                if "path" in entry:
                    continue
                if "git-tree-sha1" in entry:
                    relation = DIRECT if name in direct else TRANSITIVE
                else:
                    relation = STANDARD_LIBRARY
                version = entry.get("version")
                found.append(
                    LockedPackage(
                        "julia",
                        name,
                        version if isinstance(version, str) else "bundled",
                        relation,
                        (relative,),
                    )
                )
    return found


def npm_packages(root: Path) -> list[LockedPackage]:
    """npm packages of every committed lock (format 2 or 3); the root entry is the project."""
    found: list[LockedPackage] = []
    for path in sorted(root.glob(NPM_LOCK_GLOB)):
        relative = path.relative_to(root).as_posix()
        packages = _mapping(_json_object(path).get("packages"), relative)
        project = _mapping(packages.get("", {}), relative)
        direct = {
            *_mapping(project.get("dependencies", {}), relative),
            *_mapping(project.get("devDependencies", {}), relative),
        }
        for location, entry in packages.items():
            if not location:
                continue
            name = location.rsplit("node_modules/", 1)[-1]
            details = _mapping(entry, f"{relative} {location}")
            relation = (
                DIRECT if name in direct and location == f"node_modules/{name}" else TRANSITIVE
            )
            found.append(
                LockedPackage(
                    "npm", name, _text(details, "version", relative), relation, (relative,)
                )
            )
    return found


def python_packages(root: Path) -> list[LockedPackage]:
    """Python wheels pinned with hashes in the requirement locks.

    The locks name every installed distribution without recording which ones a project asked
    for, so each is listed as pinned directly by its lock file. A pin is ``name==version`` or
    ``name @ <wheel address>``, whose version is read from the wheel's file name; any other
    requirement line is refused.
    """
    found: list[LockedPackage] = []
    paths = sorted({path for pattern in PYTHON_LOCK_GLOBS for path in root.glob(pattern)})
    for path in paths:
        relative = path.relative_to(root).as_posix()
        for line in _requirement_lines(path.read_text(encoding="utf-8")):
            pin = python_pin(line, relative)
            if pin is not None:
                name, version = pin
                found.append(
                    LockedPackage(
                        "python", _normalized_python_name(name), version, DIRECT, (relative,)
                    )
                )
    return found


def pylock_packages(root: Path) -> list[LockedPackage]:
    """Python packages pinned in the standard lock format (PEP 751) at the repository root.

    Like the requirement locks, the format lists every installed distribution without recording
    which ones a project asked for, so each is listed as pinned directly by its lock file. An
    entry without a plain name and version is refused.
    """
    found: list[LockedPackage] = []
    paths = sorted({path for pattern in PYLOCK_GLOBS for path in root.glob(pattern)})
    for path in paths:
        relative = path.relative_to(root).as_posix()
        entries = tomllib.loads(path.read_text(encoding="utf-8")).get("packages")
        if not isinstance(entries, list) or not entries:
            raise DependencyInventoryError(f"TPI001 {relative}: no [[packages]] entries")
        for entry in entries:
            name = entry.get("name") if isinstance(entry, dict) else None
            version = entry.get("version") if isinstance(entry, dict) else None
            if not isinstance(name, str) or not isinstance(version, str) or not name or not version:
                raise DependencyInventoryError(
                    f"TPI001 {relative}: a package entry without a name and a version: {entry!r}"
                )
            found.append(
                LockedPackage("python", _normalized_python_name(name), version, DIRECT, (relative,))
            )
    return found


def python_pin(line: str, label: str) -> tuple[str, str] | None:
    """The name and version one requirement line pins; ``None`` for a line of install options."""
    tokens = line.split()
    options = [token for token in tokens if token.startswith("--")]
    requirement = " ".join(token for token in tokens if not token.startswith("--"))
    if not requirement:
        unknown = [option for option in options if option not in _INSTALL_OPTIONS]
        if unknown:
            raise DependencyInventoryError(f"TPI001 {label}: unknown pip options {unknown}")
        return None
    if not all(_HASH_OPTION.fullmatch(option) for option in options):
        raise DependencyInventoryError(f"TPI001 {label}: a pin carries a non-hash option: {line}")
    pinned = _PYTHON_PIN.fullmatch(requirement)
    if pinned is not None:
        return pinned[1], pinned[2]
    addressed = _PYTHON_URL_PIN.fullmatch(requirement)
    if addressed is not None:
        return addressed[1], _wheel_version(addressed[2], addressed[1], label)
    raise DependencyInventoryError(
        f"TPI001 {label}: {requirement!r} is neither name==version nor name @ <wheel address>"
    )


def _requirement_lines(text: str) -> list[str]:
    """Logical requirement lines: continuations joined, comments and blank lines dropped."""
    lines = (_COMMENT.sub("", line).strip() for line in text.replace("\\\n", " ").splitlines())
    return [line for line in lines if line]


def _wheel_version(address: str, name: str, label: str) -> str:
    """The version in a wheel's file name, which must name the same distribution."""
    file_name = unquote(address.rsplit("/", 1)[-1])
    parts = file_name.removesuffix(".whl").split("-")
    if (
        not file_name.endswith(".whl")
        or len(parts) not in _WHEEL_PARTS
        or _normalized_python_name(parts[0]) != _normalized_python_name(name)
    ):
        raise DependencyInventoryError(f"TPI001 {label}: {address} is not a wheel of {name}")
    return parts[1]


def tool_archives(root: Path) -> list[LockedPackage]:
    """Tool archives setup downloads by a checksum lock, named by the lock file's name."""
    found: list[LockedPackage] = []
    for path in sorted(root.glob(TOOL_LOCK_GLOB)):
        relative = path.relative_to(root).as_posix()
        name = path.name.removesuffix(".lock.json")
        version = _text(_json_object(path), "version", relative)
        found.append(LockedPackage("tool", name, version, DIRECT, (relative,)))
    return found


def mojo_packages(root: Path) -> list[LockedPackage]:
    """The Mojo compiler and MAX packages the Mojo build requires, by their pinned versions."""
    text = (root / MOJO_MAKEFILE).read_text(encoding="utf-8")
    pins = {"mojo": _MOJO_VERSION.search(text), "max": _MAX_VERSION.search(text)}
    missing = [name for name, match in pins.items() if match is None]
    if missing:
        raise DependencyInventoryError(f"TPI001 {MOJO_MAKEFILE} pins no version for {missing}")
    return [
        LockedPackage("python", name, cast(re.Match[str], match)[1], DIRECT, (MOJO_MAKEFILE,))
        for name, match in pins.items()
    ]


def _stronger(first: str, second: str) -> str:
    order = (STANDARD_LIBRARY, TRANSITIVE, DIRECT)
    return max(first, second, key=order.index)


def _cargo_dependency_name(item: object) -> str:
    if not isinstance(item, str) or not item:
        raise DependencyInventoryError("TPI001 Cargo dependency entry is not a name")
    return item.split(" ", 1)[0]


def _normalized_python_name(name: str) -> str:
    """The PEP 503 normalized name, so locks spelling one package differently merge."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _toml_list(path: Path, key: str) -> list[Mapping[str, object]]:
    with path.open("rb") as stream:
        value = tomllib.load(stream).get(key, [])
    if not isinstance(value, list):
        raise DependencyInventoryError(f"TPI001 {path.name} {key} is not a list")
    return cast(list[Mapping[str, object]], value)


def _json_object(path: Path) -> Mapping[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    return _mapping(value, path.name)


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise DependencyInventoryError(f"TPI001 {label} is not an object")
    return cast(Mapping[str, object], value)


def _text(entry: Mapping[str, object], key: str, label: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value:
        raise DependencyInventoryError(f"TPI001 {label} entry lacks {key}")
    return value
