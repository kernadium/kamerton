"""Create the exact CPython 3.14 quality environment from the hash lock.

Environments are created once in the shared tools place and reached from the work folder
through a locator (see kamerton_build.shared_tools).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

_SOURCE_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_SOURCE_ROOT / "tools/quality/src"))

_lock_versions = importlib.import_module("kamerton_build.locks").versions
_registry = importlib.import_module("kamerton_build.registry")
if TYPE_CHECKING:
    from kamerton_build import shared_tools
else:
    shared_tools = importlib.import_module("kamerton_build.shared_tools")

EXPECTED_DISTRIBUTION_COUNT = 39
_REQUIREMENT = re.compile(
    r"^([a-z0-9-]+)==([^\s]+) \\\n+    --hash=sha256:[0-9a-f]{64}$", re.MULTILINE
)
_PINNED_PIP = re.compile(r"pip==(\S+) \\\n+    --hash=sha256:([0-9a-f]{64})\n")
# The standalone Triton runtime installs only from this declared folder, never an index (one of
# its locked archives is built locally); the folder also holds the quality lock's pip wheel.
_TRITON_PACKAGES = "build/setup/python_triton/packages"


# Contract: .python-version names CPython major.minor; the patch in use is recorded, not enforced.
_PYTHON_PIN_PARTS = 2
# Contract: the runtime probe prints [implementation, [major, minor, micro]].
_RUNTIME_PROBE_FIELDS = 2


def _expected_python(root: Path) -> tuple[int, ...]:
    parts = (root / ".python-version").read_text().strip().split(".")
    if len(parts) != _PYTHON_PIN_PARTS or not all(
        part.isascii() and part.isdecimal() for part in parts
    ):
        raise RuntimeError(".python-version must name the CPython minor version only, such as 3.14")
    return tuple(int(value) for value in parts)


def _engine_runtime_locks(root: Path) -> dict[str, str]:
    """Read the selected checkout only when SDK admission is actually requested."""
    try:
        return {
            row["component_id"]: row["development"]["runtime_lock"]
            for row in _registry.Registry.load(root).select("python", None)
            if row["development"]["runtime_lock"] is not None
        }
    except _registry.BuildError as error:
        raise RuntimeError(f"SDK selection requires a valid component registry: {error}") from error


def _environment() -> dict[str, str]:
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("PIP_") and name not in {"PYTHONPATH", "PYTHONHOME"}
    }
    environment.update(
        {
            "PIP_CONFIG_FILE": os.devnull,
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PIP_NO_INPUT": "1",
            "PYTHONNOUSERSITE": "1",
        }
    )
    return environment


def _run(command: tuple[str, ...], repository_root: Path) -> None:
    result = subprocess.run(
        command,
        cwd=repository_root,
        env=_environment(),
        check=False,
        shell=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"bootstrap command exited {result.returncode}: {command!r}")


def _probe(command: tuple[str, ...], repository_root: Path) -> str:
    result = subprocess.run(
        command,
        cwd=repository_root,
        env=_environment(),
        check=False,
        capture_output=True,
        text=True,
        shell=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"bootstrap probe exited {result.returncode}: {command!r}")
    return result.stdout


def locked_versions(lock_path: Path) -> Mapping[str, str]:
    serialized = lock_path.read_text(encoding="utf-8")
    matches = _REQUIREMENT.findall(serialized)
    residue = _REQUIREMENT.sub("", serialized)
    residue = "\n".join(
        line for line in residue.splitlines() if line.strip() and not line.startswith("#")
    )
    if residue or len(matches) != EXPECTED_DISTRIBUTION_COUNT:
        raise RuntimeError(
            f"quality lock is not the exact {EXPECTED_DISTRIBUTION_COUNT}-distribution denominator"
        )
    return {name.replace("_", "-").lower(): version for name, version in matches}


def _verify_runtime(python: Path, repository_root: Path) -> None:
    code = (
        "import json,platform,sys;"
        "print(json.dumps([platform.python_implementation(),list(sys.version_info[:3])]))"
    )
    observed = json.loads(_probe((str(python), "-I", "-c", code), repository_root))
    expected = list(_expected_python(repository_root))
    if (
        not isinstance(observed, list)
        or len(observed) != _RUNTIME_PROBE_FIELDS
        or observed[0] != "CPython"
        or not isinstance(observed[1], list)
        or observed[1][: len(expected)] != expected
    ):
        raise RuntimeError(f"stale virtual environment runtime: {observed!r}")


def _verify_inventory(python: Path, repository_root: Path, expected: Mapping[str, str]) -> None:
    output = _probe(
        (str(python), "-I", "-m", "pip", "list", "--local", "--format=json"),
        repository_root,
    )
    raw_inventory = json.loads(output)
    if not isinstance(raw_inventory, list):
        raise RuntimeError("pip inventory is not an array")
    observed: dict[str, str] = {}
    for raw_item in raw_inventory:
        if not isinstance(raw_item, dict):
            raise RuntimeError("pip inventory entry is not an object")
        item = cast(Mapping[str, object], raw_item)
        name, version = item.get("name"), item.get("version")
        if not isinstance(name, str) or not isinstance(version, str):
            raise RuntimeError("pip inventory identity is malformed")
        normalized = re.sub(r"[-_.]+", "-", name).lower()
        if normalized in observed:
            raise RuntimeError(f"duplicate installed distribution: {normalized}")
        observed[normalized] = version
    if observed != expected:
        raise RuntimeError("installed distribution inventory differs from exact lock")


def engine_locked_versions(lock_path: Path, engine_id: str) -> Mapping[str, str]:
    """Read the authoritative native hash lock; installed inventory is checked separately."""
    del engine_id
    try:
        return cast(Mapping[str, str], _lock_versions(lock_path))
    except _registry.BuildError as error:
        raise RuntimeError(f"engine SDK lock is invalid: {error}") from error


def _git_host() -> Path:
    selected = shutil.which("git")
    if selected is None:
        raise RuntimeError("engine source authentication requires the existing Git host")
    host = Path(selected).resolve(strict=True)
    if not host.is_file() or not os.access(host, os.X_OK):
        raise RuntimeError("engine Git host must be an executable regular file")
    return host


def _stage_engine_git(directory: Path) -> None:
    """Locate only the existing Git host in the otherwise closed SDK command path."""
    destination = directory / "bin/git"
    if not destination.is_symlink() and not destination.exists():
        destination.symlink_to(_git_host())
    _check_engine_git(directory)


def _check_engine_git(directory: Path) -> None:
    """Read-only, so reuse never changes a complete install: the locator names the host."""
    host = _git_host()
    destination = directory / "bin/git"
    if not destination.is_symlink():
        raise RuntimeError("engine Git locator is not the selected symlink")
    if destination.resolve(strict=True) != host:
        raise RuntimeError("engine Git locator differs from the selected host")


@dataclass(frozen=True, slots=True)
class _EngineComposition:
    """One selected package closure shared by installation and read-only authentication."""

    locks: tuple[str, ...]
    versions: Mapping[str, str]
    installer_requirement: str | None = None
    # The declared offline package folder in the work folder; None installs from setup's index.
    packages: str | None = None

    def inputs(self, root: Path) -> dict[str, str]:
        return shared_tools.python_lock_inputs(
            root, *self.locks, installer_requirement=self.installer_requirement
        )


def _installer_requirement(root: Path, quality_versions: Mapping[str, str]) -> str:
    """Derive the exact hash-checked pip input, never another maintained installer pin."""
    matches = [
        row
        for row in _REQUIREMENT.finditer((root / shared_tools.QUALITY_LOCK).read_text())
        if row[1] == "pip"
    ]
    if len(matches) != 1 or matches[0][2] != quality_versions.get("pip"):
        raise RuntimeError("standalone installer must have one exact quality pip requirement")
    return matches[0][0] + "\n"


def _engine_composition(
    root: Path, engine_id: str, quality_versions: Mapping[str, str]
) -> _EngineComposition:
    """Only the exact complete Triton lock is standalone; other SDKs retain their merge."""
    relative_lock = _engine_runtime_locks(root)[engine_id]
    sdk_versions = engine_locked_versions(root / relative_lock, engine_id)
    if engine_id == "python_triton":
        if relative_lock != "requirements/python_triton-rocm-runtime.lock.txt" or (
            "pip" in sdk_versions
        ):
            raise RuntimeError("standalone Triton lock must not replace its installer or source")
        installer = _installer_requirement(root, quality_versions)
        versions = {**sdk_versions, "pip": quality_versions["pip"]}
        return _EngineComposition((relative_lock,), versions, installer, _TRITON_PACKAGES)
    if any(
        name in quality_versions and quality_versions[name] != version
        for name, version in sdk_versions.items()
    ):
        raise RuntimeError("engine SDK and quality locks disagree")
    return _EngineComposition(
        (shared_tools.QUALITY_LOCK, relative_lock), {**quality_versions, **sdk_versions}
    )


def _engine_versions(
    root: Path, engine_id: str, quality_versions: Mapping[str, str]
) -> dict[str, str]:
    """The same exact locked inventory for setup and read-only use."""
    return dict(_engine_composition(root, engine_id, quality_versions).versions)


def _runtime_locator(engine_id: str) -> str:
    return f"build/quality/{engine_id}/runtime"


def _base_python() -> str:
    """Every created environment points at this interpreter; moving it needs a new install."""
    return str(Path(sys.executable).resolve())


def _offline_source(packages: Path, installer_requirement: str | None) -> tuple[str, ...]:
    """Pip's only source is the declared folder, which must hold exactly the locked pip wheel."""
    pinned = _PINNED_PIP.fullmatch(installer_requirement or "")
    if pinned is None:
        raise RuntimeError("an offline install needs one exact hash-pinned pip requirement")
    version, expected = pinned.groups()
    wheels = sorted(packages.glob(f"pip-{version}-*.whl")) if packages.is_dir() else []
    if len(wheels) != 1:
        message = f"{packages} must hold exactly one pip {version} wheel; found {len(wheels)}"
        raise RuntimeError(message)
    observed = hashlib.sha256(wheels[0].read_bytes()).hexdigest()
    if observed != expected:
        raise RuntimeError(f"{wheels[0]} has sha256 {observed}, not the locked {expected}")
    return ("--no-index", "--disable-pip-version-check", f"--find-links={packages}")


def _create_environment(
    folder: Path,
    root: Path,
    locks: tuple[str, ...],
    installer_requirement: str | None = None,
    packages: str | None = None,
) -> None:
    """Install every selected distribution, including standalone pip, through hash checking."""
    source = () if packages is None else _offline_source(root / packages, installer_requirement)
    _run((sys.executable, "-m", "venv", str(folder)), root)
    python = folder / "bin/python"
    _verify_runtime(python, root)
    command = (
        str(python),
        "-m",
        "pip",
        "install",
        "--only-binary=:all:",
        "--require-hashes",
        "--no-deps",
        "--no-cache-dir",
        "--force-reinstall",
        *source,
        *(argument for lock in locks for argument in ("-r", str(root / lock))),
        *((shared_tools.torch_direct_url(root),) if installer_requirement is None else ()),
    )
    if installer_requirement is None:
        _run(command, root)
        return
    with tempfile.TemporaryDirectory(prefix=".installer-", dir=folder) as staging:
        requirement = Path(staging) / "pip-requirement.txt"
        requirement.write_text(installer_requirement, encoding="utf-8")
        _run((*command, "-r", str(requirement)), root)


def _verify_environment(python: Path, root: Path, expected: Mapping[str, str]) -> None:
    """Read-only after install and on every reuse: dependencies, runtime and exact inventory."""
    _run((str(python), "-m", "pip", "check"), root)
    _verify_runtime(python, root)
    _verify_inventory(python, root, expected)


def _bootstrap_engine(root: Path, engine_id: str, quality_versions: Mapping[str, str]) -> None:
    composition = _engine_composition(root, engine_id, quality_versions)
    locator = _runtime_locator(engine_id)
    shared_tools.check_locator(root, locator)

    def create(folder: Path) -> None:
        if composition.packages is not None:
            preparer = importlib.import_module("kamerton_build.triton_wheel.rocm_wheel")
            preparer.prepare_packages(
                root, root / composition.packages, root / composition.locks[0]
            )
        _create_environment(
            folder, root, composition.locks, composition.installer_requirement, composition.packages
        )
        _stage_engine_git(folder)

    def verify(folder: Path) -> None:
        _verify_environment(folder / "bin/python", root, composition.versions)
        _check_engine_git(folder)

    install = shared_tools.Install(
        "python-runtime",
        composition.inputs(root),
        {"python": _base_python(), "git": str(_git_host())},
    )
    shared_tools.link(root, locator, shared_tools.ensure(install, create, verify))


def _bootstrap_python_engines(
    root: Path, quality_versions: Mapping[str, str], selected: tuple[str, ...] | None = None
) -> None:
    """Prepare separate exact SDK hosts; never add SDK distributions to quality's venv."""
    registry = root / "spec/engines.json"
    if not registry.exists():
        return
    if registry.is_symlink() or not registry.is_file():
        raise RuntimeError("engine registry must be a regular file")
    document = json.loads(registry.read_bytes())
    registered = {row["engine_id"] for row in document["engines"]}
    runtimes = _engine_runtime_locks(root)
    if selected is not None:
        unknown = set(selected) - set(runtimes)
        if unknown:
            raise RuntimeError(
                f"selected SDK setup is unavailable: {sorted(unknown)}; "
                "restore the engine's native hash-locked runtime before checking"
            )
        registered &= set(selected)
    for engine_id in runtimes:
        if engine_id in registered:
            _bootstrap_engine(root, engine_id, quality_versions)


def require_engine_runtime(root: Path, engine_id: str) -> Path:
    """Authenticate an already-installed locked SDK host without setup or writes."""
    if engine_id not in _engine_runtime_locks(root):
        raise KeyError(engine_id)
    quality_versions = locked_versions(root / shared_tools.QUALITY_LOCK)
    composition = _engine_composition(root, engine_id, quality_versions)
    if not shared_tools.locator_present(root, _runtime_locator(engine_id)):
        raise RuntimeError("selected engine SDK runtime is absent")
    directory = shared_tools.locate(
        root,
        _runtime_locator(engine_id),
        "python-runtime",
        composition.inputs(root),
    )
    python = directory / "bin/python"
    if not python.is_file():
        raise RuntimeError("selected engine SDK runtime is absent")
    _verify_runtime(python, root)
    _verify_inventory(python, root, composition.versions)
    if composition.installer_requirement is not None:
        _check_engine_git(directory)
    return python


def bootstrap(repository_root: Path, *, engines: tuple[str, ...] | None = None) -> None:
    root = repository_root.resolve()
    if engines is not None and set(engines) - set(_engine_runtime_locks(root)):
        raise RuntimeError("unknown selected SDK; choose a registered native runtime lock")
    expected_python = _expected_python(root)
    if sys.version_info[:2] != expected_python:
        raise RuntimeError(
            f"CPython {'.'.join(map(str, expected_python))} required; "
            f"found {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        )
    lock_path = root / shared_tools.QUALITY_LOCK
    if not lock_path.is_file():
        raise RuntimeError(f"quality lock is missing: {lock_path}")
    shared_tools.check_locator(root, shared_tools.QUALITY_ENVIRONMENT)
    expected_inventory = locked_versions(lock_path)
    install = shared_tools.Install(
        "python-quality",
        shared_tools.python_lock_inputs(root, shared_tools.QUALITY_LOCK),
        {"python": _base_python()},
    )
    folder = shared_tools.ensure(
        install,
        lambda created: _create_environment(created, root, (shared_tools.QUALITY_LOCK,)),
        lambda existing: _verify_environment(existing / "bin/python", root, expected_inventory),
    )
    python = shared_tools.link(root, shared_tools.QUALITY_ENVIRONMENT, folder) / "bin/python"
    _bootstrap_python_engines(root, expected_inventory, engines)
    _run(
        (
            str(python),
            str(root / "tools/quality/src/kamerton_quality/duplication_rules/duplication_tools.py"),
            "--repository-root",
            str(root),
        ),
        root,
    )
    _run(
        (
            str(python),
            str(root / "tools/quality/src/kamerton_quality/docs_site/node_tools.py"),
            "--repository-root",
            str(root),
        ),
        root,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--quality-only", action="store_true")
    parser.add_argument("--engine", action="append")
    arguments = parser.parse_args(argv)
    try:
        if arguments.quality_only or arguments.engine:
            bootstrap(arguments.repository_root, engines=tuple(arguments.engine or ()))
        else:
            bootstrap(arguments.repository_root)
    except (OSError, RuntimeError) as error:
        print(f"bootstrap failed: {error}", file=sys.stderr)
        return 1
    print("quality bootstrap passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["bootstrap", "locked_versions", "main"]
