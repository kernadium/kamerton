"""Create tool installs once in one shared place outside every work folder.

Python environments, the duplication tools and the Julia package depot are created from their
lock files in a shared-tools folder, <kind>/<digest>/. An install is
created once under an exclusive lock, verified, and only then marked complete by its record; a
complete folder is never modified. Changed lock inputs give a new digest and so a new folder,
so concurrent work folders never collide. A work folder reaches each install only through a
locator symlink at the path its registered commands already name, for example `.venv`.
Standard library only: the front door uses this before any project environment exists.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib
import json
import os
import re
import shutil
import tomllib
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

# The checkout whose tools are running; its locators name the installs these tools use.
CHECKOUT_ROOT = Path(__file__).resolve().parents[4]
RECORD_NAME = "kamerton-shared-tool.json"
_SCHEMA = "kamerton.shared-tool/v1"
_RECORD_FIELDS = frozenset({"schema", "kind", "lock_inputs", "host_inputs", "digest"})
# Derived: a folder is named by the first 32 hex digits (128 bits) of its SHA-256 digest, and the
# record inside keeps the full digest, which readers compare exactly. The shorter name keeps
# console-script shebangs within the 127 bytes pip still writes as a plain shebang line.
_NAME_DIGITS = 32
QUALITY_ENVIRONMENT = ".venv"
QUALITY_LOCK = "requirements/quality.lock.txt"
JULIA_SHARED_DEPOT = "build/julia/shared-depot"
# Disable automatic Pkg precompilation during shared-depot setup so route-local build depots
# own precompilation and GPU preferences never leak into CPU Reactant caches.
JULIA_SHARED_DEPOT_PRECOMPILE_AUTO = "0"
JULIA_WORK_DEPOT = "build/julia/depot"
# Reactant_jll fixes its library build (CPU-only or ROCm) when it is precompiled, from
# REACTANT_GPU at that moment, and a later process with another REACTANT_GPU reuses that cache
# unchanged. So the graphics-card Reactant route compiles into its own work depot; the shared
# package and artifact depot stays one.
JULIA_ROCM_WORK_DEPOT = "build/julia/depot-rocm"
JULIA_ROCM_DEPOT_SETTING = "KAMERTON_JULIA_ROCM_DEPOT_PATH"
JULIA_REACTANT_ROUTES = ("cpu", "rocm")
JULIA_REACTANT_PROJECT = "src/julia/Kamerton/environments/reactant"
JULIA_CPU_ARTIFACT_HELPER = "src/julia/Kamerton/deps/reactant_cpu_artifact.jl"
_JULIA_QUALITY_SCRIPT = "src/julia/Kamerton/quality.jl"


class SharedToolError(RuntimeError):
    """A shared install or its work-folder locator is absent, incomplete or for other inputs."""


def _canonical(document: Mapping[str, object]) -> bytes:
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True, slots=True)
class Install:
    """One install's identity: its kind, the lock inputs it reads, the host facts it bakes in."""

    kind: str
    lock_inputs: Mapping[str, str]
    host_inputs: Mapping[str, str]

    def record(self) -> dict[str, object]:
        identity = {
            "schema": _SCHEMA,
            "kind": self.kind,
            "lock_inputs": dict(self.lock_inputs),
            "host_inputs": dict(self.host_inputs),
        }
        return {**identity, "digest": hashlib.sha256(_canonical(identity)).hexdigest()}

    def folder(self) -> Path:
        return SHARED_TOOLS_ROOT / self.kind / str(self.record()["digest"])[:_NAME_DIGITS]


def _regular_lock_bytes(root: Path, relative: str) -> bytes:
    path = root / relative
    if path.is_symlink() or not path.is_file():
        raise SharedToolError(f"lock input must be a regular file: {relative}")
    return path.read_bytes()


def file_digest(root: Path, relative: str) -> str:
    return hashlib.sha256(_regular_lock_bytes(root, relative)).hexdigest()


def torch_direct_url(root: Path) -> str:
    """The pinned Torch wheel's direct URL with its hash, from pylock.toml's torch row."""
    rows = tomllib.loads((root / "pylock.toml").read_text()).get("packages", [])
    package = next((row for row in rows if row.get("name") == "torch"), None)
    if package is None:
        raise SharedToolError("pylock.toml has no torch package row to pin the Torch wheel")
    return str(package["url"] + "#sha256=" + package["sha256"])


def python_lock_inputs(
    root: Path, *locks: str, installer_requirement: str | None = None
) -> dict[str, str]:
    """Bind consumed locks and either quality's Torch wheel or standalone's installer record."""
    if installer_requirement is not None and QUALITY_LOCK in locks:
        raise SharedToolError("standalone installer must not overlay the quality lock")
    package_input = (
        {"quality installer pip": hashlib.sha256(installer_requirement.encode()).hexdigest()}
        if installer_requirement is not None
        else {"pylock.toml torch": torch_direct_url(root)}
    )
    return {
        ".python-version": (root / ".python-version").read_text().strip(),
        **package_input,
        **{lock: file_digest(root, lock) for lock in locks},
    }


def julia_projects(root: Path) -> tuple[str, ...]:
    """Every Julia project the registered gates name; one depot holds all their packages."""
    document = json.loads((root / "spec/quality-gates.json").read_text())
    return tuple(
        sorted(
            {
                argument.removeprefix("--project=")
                for row in document["components"]
                if row.get("development", {}).get("family") == "julia"
                for commands in row["gates"].values()
                for command in commands
                for argument in command
                if argument.startswith("--project=")
            }
        )
    )


_TOML_TABLE_HEADER = re.compile(r"^\s*\[(?P<header>[^\[\]]+)\]\s*(?:#.*)?$")
_TOML_ARRAY_HEADER = re.compile(r"^\s*\[\[.+?\]\]\s*(?:#.*)?$")


def _is_syntax_table_header(line: str) -> bool:
    matched = _TOML_TABLE_HEADER.match(line)
    if matched is None:
        return False
    header = matched.group("header").strip()
    return header == "syntax" or header.startswith("syntax.")


def _is_toml_header(line: str) -> bool:
    return _TOML_TABLE_HEADER.match(line) is not None or _TOML_ARRAY_HEADER.match(line) is not None


def _syntax_section_bounds(lines: list[str], start: int) -> tuple[int, int, int]:
    section_end = start + 1
    while section_end < len(lines) and not _is_toml_header(lines[section_end]):
        section_end += 1
    block_start = start
    while block_start > 0 and lines[block_start - 1].lstrip().startswith("#"):
        block_start -= 1
    block_end = section_end
    if section_end == len(lines):
        while block_start > 0 and not lines[block_start - 1].strip():
            block_start -= 1
    else:
        trailing = section_end
        while trailing > start + 1 and lines[trailing - 1].lstrip().startswith("#"):
            trailing -= 1
        if trailing < section_end and trailing > start + 1 and not lines[trailing - 1].strip():
            block_end = trailing
    return block_start, block_end, section_end


def _julia_project_digest(root: Path, relative: str) -> str:
    """Hash a Julia Project.toml ignoring its parser-only [syntax] table."""
    raw = _regular_lock_bytes(root, relative)
    try:
        text = raw.decode("utf-8")
        parsed = tomllib.loads(text)
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise SharedToolError(f"invalid Julia project TOML: {relative}") from error
    if "syntax" not in parsed:
        return hashlib.sha256(raw).hexdigest()
    lines = text.splitlines(keepends=True)
    remove: set[int] = set()
    index = 0
    while index < len(lines):
        if _is_syntax_table_header(lines[index]):
            block_start, block_end, index = _syntax_section_bounds(lines, index)
            remove.update(range(block_start, block_end))
        else:
            index += 1
    stripped = "".join(line for offset, line in enumerate(lines) if offset not in remove)
    expected = {key: value for key, value in parsed.items() if key != "syntax"}
    syntax_refusal = f"write syntax as one [syntax] table in Julia project file: {relative}"
    try:
        reparsed = tomllib.loads(stripped)
    except tomllib.TOMLDecodeError as error:
        raise SharedToolError(syntax_refusal) from error
    if reparsed != expected:
        raise SharedToolError(syntax_refusal)
    return hashlib.sha256(stripped.encode("utf-8")).hexdigest()


def julia_lock_inputs(root: Path) -> dict[str, str]:
    """Bind the projects, preferences, precompile policy and Reactant's extra CPU library."""
    inputs: dict[str, str] = {"JULIA_PKG_PRECOMPILE_AUTO": JULIA_SHARED_DEPOT_PRECOMPILE_AUTO}
    for project in julia_projects(root):
        if project == JULIA_REACTANT_PROJECT:
            inputs[JULIA_CPU_ARTIFACT_HELPER] = file_digest(root, JULIA_CPU_ARTIFACT_HELPER)
        for name in ("Project.toml", "Manifest.toml", "LocalPreferences.toml"):
            relative = f"{project}/{name}"
            if name == "Project.toml":
                inputs[relative] = _julia_project_digest(root, relative)
            elif name != "LocalPreferences.toml" or (root / relative).exists():
                inputs[relative] = file_digest(root, relative)
    return inputs


@contextmanager
def _exclusive(path: Path) -> Iterator[None]:
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def _read_record(folder: Path) -> dict[str, object] | None:
    path = folder / RECORD_NAME
    if folder.is_symlink() or not folder.is_dir() or path.is_symlink() or not path.is_file():
        return None
    try:
        document = json.loads(path.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return document if isinstance(document, dict) else None


def _write_record(folder: Path, record: Mapping[str, object]) -> None:
    partial = folder / f"{RECORD_NAME}.partial"
    with partial.open("xb") as stream:
        stream.write(_canonical(record))
        stream.flush()
        os.fsync(stream.fileno())
    partial.replace(folder / RECORD_NAME)
    directory = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _discard_unrecorded(folder: Path) -> None:
    """A folder without a record was never complete, so no reader can have used it."""
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        raise SharedToolError(f"shared install path is not a folder: {folder}")
    if (folder / RECORD_NAME).exists():
        raise SharedToolError(f"{folder} holds a different complete install; it is never changed")
    if folder.exists():
        shutil.rmtree(folder)


def ensure(
    install: Install, create: Callable[[Path], None], verify: Callable[[Path], None]
) -> Path:
    """Return the complete folder for these inputs, creating and verifying it once if absent."""
    folder = install.folder()
    folder.parent.mkdir(parents=True, exist_ok=True)
    with _exclusive(folder.with_name(f"{folder.name}.lock")):
        if _read_record(folder) != install.record():
            _discard_unrecorded(folder)
            folder.mkdir()
            create(folder)
            verify(folder)
            _write_record(folder, install.record())
            return folder
    verify(folder)
    return folder


def _work_folder(root: Path, relative: str, *, create: bool) -> Path:
    """A folder inside the work folder whose every part is a real folder, never a symlink."""
    path = root
    for part in Path(relative).parts:
        path /= part
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise SharedToolError(f"must be a real folder in the work folder: {path}")
        if create:
            path.mkdir(exist_ok=True)
    return path


def _locator_path(root: Path, locator: str, *, create_parents: bool) -> Path:
    relative = Path(locator)
    return _work_folder(root, str(relative.parent), create=create_parents) / relative.name


def check_locator(root: Path, locator: str) -> None:
    """Refuse an install inside the work folder or a redirected parent before setup starts."""
    path = _locator_path(root, locator, create_parents=False)
    if path.exists() and not path.is_symlink():
        raise SharedToolError(
            f"{locator} is an install inside the work folder; move it aside and run the "
            f"bootstrap again: installs live in {SHARED_TOOLS_ROOT}"
        )


def locator_present(root: Path, locator: str) -> bool:
    """Whether anything sits at the locator path, after refusing a redirected parent."""
    path = _locator_path(root, locator, create_parents=False)
    return path.is_symlink() or path.exists()


def link(root: Path, locator: str, folder: Path) -> Path:
    """Point the work folder's locator at a complete install; never replace an install."""
    check_locator(root, locator)
    path = _locator_path(root, locator, create_parents=True)
    if not path.is_symlink():
        path.symlink_to(folder, target_is_directory=True)
    elif path.readlink() != folder:
        replacement = path.with_name(f"{path.name}.locator-{os.getpid()}")
        replacement.symlink_to(folder, target_is_directory=True)
        replacement.replace(path)
    return path


def _record_digest(folder: Path, record: Mapping[str, object], kind: str) -> str | None:
    """The install's digest when its record is complete, of this kind and named by its digest."""
    identity = {name: value for name, value in record.items() if name != "digest"}
    digest = hashlib.sha256(_canonical(identity)).hexdigest()
    complete = (
        set(record) == _RECORD_FIELDS
        and record["schema"] == _SCHEMA
        and record["kind"] == kind
        and record["digest"] == digest
        and folder.name == digest[:_NAME_DIGITS]
    )
    return digest if complete else None


def locate(root: Path, locator: str, kind: str, lock_inputs: Mapping[str, str]) -> Path:
    """Return the locator after proving it names a complete install of these lock inputs."""
    path = _locator_path(root, locator, create_parents=False)
    if not path.is_symlink():
        raise SharedToolError(f"{locator} is not a shared-tools locator; run the bootstrap")
    folder = path.readlink()
    record = _read_record(folder)
    if record is None or folder.parent != SHARED_TOOLS_ROOT / kind:
        raise SharedToolError(f"{locator} does not name a complete {kind} install: {folder}")
    if _record_digest(folder, record, kind) is None:
        raise SharedToolError(f"{folder} record does not match its folder")
    if record["lock_inputs"] != dict(lock_inputs):
        raise SharedToolError(f"{locator} names an install of other lock files; run the bootstrap")
    return path


def install_digest(path: Path) -> str | None:
    """The full digest of the complete shared install a locator link names, or None.

    A work folder's input census binds a locator by the exact immutable install it names,
    instead of reading through the link. Any other link, a link to an
    incomplete install, or a record that does not match its folder gives None.
    """
    if not path.is_symlink():
        return None
    folder = path.readlink()
    if not folder.is_absolute() or folder.parent.parent != SHARED_TOOLS_ROOT:
        return None
    record = _read_record(folder)
    if record is None:
        return None
    return _record_digest(folder, record, folder.parent.name)


def julia_work_depot(root: Path) -> Path:
    """Julia writes logs, scratch spaces and compiled caches only to this first depot."""
    return _work_folder(root, JULIA_WORK_DEPOT, create=True)


def julia_depot_path(root: Path, *, reactant_route: str = "cpu") -> str:
    """One route's writable compile depot first, then the read-only shared package depot.

    Each process sees exactly one Reactant flavour: the graphics-card route's compile depot
    or the CPU one, never both.
    """
    if reactant_route not in JULIA_REACTANT_ROUTES:
        raise SharedToolError(f"unknown Reactant route: {reactant_route}")
    shared = locate(root, JULIA_SHARED_DEPOT, "julia-depot", julia_lock_inputs(root))
    work = (
        _work_folder(root, JULIA_ROCM_WORK_DEPOT, create=True)
        if reactant_route == "rocm"
        else julia_work_depot(root)
    )
    return f"{work}{os.pathsep}{shared.readlink()}"


def julia_row_inputs(root: Path, argv: Sequence[str]) -> dict[str, str]:
    """A registered Julia gate row's depots. Registered Reactant ROCm rows load the graphics-card
    route's compile depot; all other rows load the CPU route's depot, and the Julia build
    row also names the graphics-card route's depots for its second precompile."""
    depot = (
        julia_depot_path(root, reactant_route="rocm")
        if "KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND=rocm" in argv
        else julia_depot_path(root)
    )
    inputs = {"JULIA_DEPOT_PATH": depot}
    script = argv.index(_JULIA_QUALITY_SCRIPT) if _JULIA_QUALITY_SCRIPT in argv else None
    if script is not None and tuple(argv[script + 1 :]) == ("build",):
        inputs[JULIA_ROCM_DEPOT_SETTING] = julia_depot_path(root, reactant_route="rocm")
    return inputs


def julia_child_environment(root: Path) -> dict[str, str]:
    """The caller's environment with the work folder's depots instead of any inherited ones."""
    return {**os.environ, "JULIA_DEPOT_PATH": julia_depot_path(root)}


def _existing_tools_root(root: Path) -> Path | None:
    """Keep a complete current-lock install reusable when the checkout moves between machines."""
    locator = root / QUALITY_ENVIRONMENT
    if not locator.is_symlink():
        return None
    folder = locator.readlink()
    if not folder.is_absolute() or folder.parent.name != "python-quality":
        return None
    record = _read_record(folder)
    if record is None:
        return None
    try:
        inputs = python_lock_inputs(root, QUALITY_LOCK)
    except (OSError, SharedToolError, tomllib.TOMLDecodeError):
        return None
    if _record_digest(folder, record, "python-quality") is None or record["lock_inputs"] != inputs:
        return None
    return folder.parent.parent


def _shared_tools_root(root: Path, environment: Mapping[str, str]) -> Path:
    """An explicit root wins; otherwise reuse current authenticated tools or the user's cache."""
    configured = environment.get("KAMERTON_SHARED_TOOLS_ROOT")
    existing = None if configured is not None else _existing_tools_root(root)
    cache = Path(environment.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    selected = Path(configured) if configured is not None else existing or cache / "kamerton/tools"
    if not selected.is_absolute() or selected.resolve().is_relative_to(root.resolve()):
        raise SharedToolError("shared tools root must be absolute and outside the checkout")
    return selected.resolve()


def git_executable(root: Path) -> str:
    """Use PATH git, or the staged test-tools locator when PATH is closed."""
    hosts = importlib.import_module(
        "kamerton_quality.coverage_execution.coverage_environment_hosts"
    )
    return str(hosts.selected_test_executable(root, "git", fallback_root=CHECKOUT_ROOT))


SHARED_TOOLS_ROOT = _shared_tools_root(CHECKOUT_ROOT, os.environ)


__all__ = [
    "CHECKOUT_ROOT",
    "JULIA_CPU_ARTIFACT_HELPER",
    "JULIA_REACTANT_PROJECT",
    "JULIA_REACTANT_ROUTES",
    "JULIA_ROCM_DEPOT_SETTING",
    "JULIA_ROCM_WORK_DEPOT",
    "JULIA_SHARED_DEPOT",
    "JULIA_SHARED_DEPOT_PRECOMPILE_AUTO",
    "JULIA_WORK_DEPOT",
    "QUALITY_ENVIRONMENT",
    "QUALITY_LOCK",
    "RECORD_NAME",
    "SHARED_TOOLS_ROOT",
    "Install",
    "SharedToolError",
    "check_locator",
    "ensure",
    "file_digest",
    "git_executable",
    "install_digest",
    "julia_child_environment",
    "julia_depot_path",
    "julia_lock_inputs",
    "julia_projects",
    "julia_row_inputs",
    "julia_work_depot",
    "link",
    "locate",
    "locator_present",
    "python_lock_inputs",
    "torch_direct_url",
]
