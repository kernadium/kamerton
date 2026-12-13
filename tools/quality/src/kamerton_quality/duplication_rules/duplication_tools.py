"""Digest-locked CPD/npm tools; no container mutation or scanner fallback.

The tools are installed once in the shared tools place and reached from the work folder
through the TOOLS_ROOT locator (see kamerton_build.shared_tools).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if importlib.util.find_spec("kamerton_build") is None:
    # The quality bootstrap runs this file as a script; the shared-place helper sits beside it.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if TYPE_CHECKING:
    from kamerton_build import shared_tools, strict_json
else:
    shared_tools = importlib.import_module("kamerton_build.shared_tools")
    strict_json = importlib.import_module("kamerton_build.strict_json")

PMD_VERSION = "7.30.0"
JSCPD_VERSION = "5.4.3"
TOOLS_ROOT = "build/quality/duplication-tools"
_SHA256_HEX_LENGTH = 64
_NPM_LOCK_VERSION = 3


@dataclass(frozen=True, slots=True)
class DuplicationTools:
    cpd: tuple[str, ...]
    jscpd: Path


def _object(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"tool lock is not a regular file: {path}")
    try:
        value = strict_json.loads_unique_json(path.read_bytes().decode("utf-8"))
    except strict_json.DuplicateJsonKeyError as error:
        raise RuntimeError(f"duplicate tool-lock field: {error}") from error
    except (UnicodeError, strict_json.StrictJsonError) as error:
        raise RuntimeError(f"invalid tool lock {path}: {error}") from error
    if not isinstance(value, dict):
        raise RuntimeError("tool lock must be an object")
    return value


def _directory(root: Path, relative: str) -> Path:
    path = root
    for part in Path(relative).parts:
        path /= part
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise RuntimeError(f"unsafe tool directory: {path}")
        path.mkdir(exist_ok=True)
    return path


def _run(argv: tuple[str, ...], root: Path) -> None:
    result = subprocess.run(argv, cwd=root, check=False, shell=False)
    if result.returncode:
        raise RuntimeError(f"duplication tool setup exited {result.returncode}")


def _pmd_lock(root: Path) -> dict[str, Any]:
    lock = _object(root / "requirements/duplication-tools/pmd.lock.json")
    expected = {"version", "filename", "url", "sha256", "byte_count", "source", "retrieved_utc"}
    if (
        set(lock) != expected
        or lock["version"] != PMD_VERSION
        or lock["filename"] != f"pmd-dist-{PMD_VERSION}-bin.zip"
        or lock["url"]
        != (
            f"https://github.com/pmd/pmd/releases/download/pmd_releases/{PMD_VERSION}/"
            f"pmd-dist-{PMD_VERSION}-bin.zip"
        )
        or not isinstance(lock["sha256"], str)
        or len(lock["sha256"]) != _SHA256_HEX_LENGTH
        or set(lock["sha256"]) - set("0123456789abcdef")
        or type(lock["byte_count"]) is not int
        or lock["byte_count"] <= 0
    ):
        raise RuntimeError("PMD tool lock differs")
    return lock


def _verify_archive(path: Path, lock: dict[str, Any]) -> None:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("PMD archive is not a regular file")
    payload = path.read_bytes()
    if len(payload) != lock["byte_count"] or hashlib.sha256(payload).hexdigest() != lock["sha256"]:
        raise RuntimeError("PMD archive digest or byte count differs")


def _install_pmd(root: Path, destination: Path) -> None:
    lock = _pmd_lock(root)
    archive = destination / lock["filename"]
    if not archive.exists():
        with (
            urllib.request.urlopen(lock["url"], timeout=120) as response,
            archive.open("xb") as output,
        ):
            shutil.copyfileobj(response, output)
    _verify_archive(archive, lock)
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            relative = Path(item.filename)
            mode = item.external_attr >> 16
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or not relative.parts
                or relative.parts[0] != f"pmd-bin-{PMD_VERSION}"
                or stat.S_ISLNK(mode)
            ):
                raise RuntimeError("PMD archive member escapes its pinned distribution")
            path = destination / relative
            if item.is_dir():
                _directory(destination, item.filename.rstrip("/"))
                continue
            _directory(destination, str(relative.parent))
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise RuntimeError("PMD distribution contains an unsafe destination")
            path.write_bytes(bundle.read(item))
            path.chmod(0o755 if mode & 0o111 else 0o644)


def _install_jscpd(root: Path, destination: Path) -> None:
    source = root / "requirements/duplication-tools"
    package = _object(source / "package.json")
    lock = _object(source / "package-lock.json")
    if (
        package.get("dependencies") != {"jscpd": JSCPD_VERSION}
        or lock.get("lockfileVersion") != _NPM_LOCK_VERSION
        or lock.get("packages", {}).get("", {}).get("dependencies") != {"jscpd": JSCPD_VERSION}
    ):
        raise RuntimeError("jscpd package lock differs")
    packages = lock["packages"]
    for name, record in packages.items():
        if not name:
            continue
        if (
            not name.startswith("node_modules/jscpd")
            or record.get("version") != JSCPD_VERSION
            or not str(record.get("resolved", "")).startswith("https://registry.npmjs.org/")
            or not str(record.get("integrity", "")).startswith("sha512-")
            or record.get("hasInstallScript")
        ):
            raise RuntimeError("jscpd locked dependency is not digest-pinned")
    for filename in ("package.json", "package-lock.json"):
        target = destination / filename
        if target.is_symlink():
            raise RuntimeError("unsafe npm tool manifest")
        shutil.copyfile(source / filename, target)
    npm = shutil.which("npm")
    if npm is None:
        raise RuntimeError(
            "npm is unavailable; install npm in the container or toolchain environment"
        )
    _run(
        (
            npm,
            "ci",
            "--prefix",
            str(destination),
            "--ignore-scripts",
            "--no-audit",
            "--no-fund",
            "--no-update-notifier",
        ),
        root,
    )


def _java_host(destination: Path) -> Path:
    receipt = _object(destination / "java-host.json")
    if (
        set(receipt) != {"schema", "java_executable", "byte_count", "sha256"}
        or receipt["schema"] != "duplication-java-host/v1"
    ):
        raise RuntimeError("duplication Java locator schema differs")
    value = receipt["java_executable"]
    host = Path(value) if isinstance(value, str) else Path()
    if (
        not host.is_absolute()
        or host.is_symlink()
        or not host.is_file()
        or host.resolve(strict=True) != host
        or not os.access(host, os.X_OK)
    ):
        raise RuntimeError("duplication Java locator is not a resolved executable")
    payload = host.read_bytes()
    if (
        type(receipt["byte_count"]) is not int
        or len(payload) != receipt["byte_count"]
        or hashlib.sha256(payload).hexdigest() != receipt["sha256"]
    ):
        raise RuntimeError("duplication Java host digest or byte count differs")
    return host


def _pmd_command(destination: Path, java: Path) -> tuple[str, ...]:
    """The official CLI through only archive-authenticated distribution jars, no shell/PATH."""
    jars = []
    with zipfile.ZipFile(destination / f"pmd-dist-{PMD_VERSION}-bin.zip") as bundle:
        for item in bundle.infolist():
            if not item.filename.startswith(
                f"pmd-bin-{PMD_VERSION}/lib/"
            ) or not item.filename.endswith(".jar"):
                continue
            path = destination / item.filename
            if path.is_symlink() or not path.is_file() or path.resolve(strict=True) != path:
                raise RuntimeError("pinned PMD jar is not a regular canonical file")
            if path.read_bytes() != bundle.read(item):
                raise RuntimeError("pinned PMD jar bytes differ from authenticated archive")
            jars.append(str(path))
    if not jars:
        raise RuntimeError("pinned PMD distribution has no CLI jars")
    return str(java), "-cp", os.pathsep.join(sorted(jars)), "net.sourceforge.pmd.cli.PmdCli"


def _lock_inputs(root: Path) -> dict[str, str]:
    return {
        f"requirements/duplication-tools/{name}": shared_tools.file_digest(
            root, f"requirements/duplication-tools/{name}"
        )
        for name in ("package-lock.json", "package.json", "pmd.lock.json")
    }


def selected_tools(root: Path) -> DuplicationTools:
    """The installed tools behind the work folder's authenticated shared-tools locator."""
    locator = shared_tools.locate(root, TOOLS_ROOT, "duplication-tools", _lock_inputs(root))
    return _verified_tools(root, locator.resolve(strict=True))


def _verified_tools(root: Path, destination: Path) -> DuplicationTools:
    jscpd = destination / "npm/node_modules/jscpd-linux-x64-gnu/bin/jscpd"
    _verify_archive(destination / f"pmd-dist-{PMD_VERSION}-bin.zip", _pmd_lock(root))
    cpd = _pmd_command(destination, _java_host(destination))
    if jscpd.is_symlink() or not jscpd.is_file() or not os.access(jscpd, os.X_OK):
        raise RuntimeError(f"pinned duplication executable is unavailable: {jscpd}")
    for command, version in (
        (cpd, f"PMD {PMD_VERSION}"),
        ((str(jscpd),), f"jscpd {JSCPD_VERSION}"),
    ):
        observed = subprocess.run(
            (*command, "--version"),
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            shell=False,
            timeout=30,
        )
        if observed.stderr:
            sys.stderr.write(observed.stderr)
        version_matches = (
            any(line.startswith(version + " (") for line in observed.stdout.splitlines())
            if command == cpd
            else observed.stdout.strip() == version
        )
        if observed.returncode or not version_matches:
            raise RuntimeError(f"pinned duplication tool version differs: {command[0]}")
    return DuplicationTools(cpd, jscpd)


def bootstrap_tools(root: Path) -> None:
    if shutil.which("java") is None or shutil.which("node") is None:
        raise RuntimeError(
            "Java/Node is unavailable; install Java and Node in the container environment"
        )
    shared_tools.check_locator(root, TOOLS_ROOT)
    java = Path(shutil.which("java") or "").resolve(strict=True)
    payload = java.read_bytes()
    receipt = {
        "schema": "duplication-java-host/v1",
        "java_executable": str(java),
        "byte_count": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }

    def create(destination: Path) -> None:
        _install_pmd(root, destination)
        _install_jscpd(root, _directory(destination, "npm"))
        (destination / "java-host.json").write_text(json.dumps(receipt), encoding="utf-8")

    def verify(destination: Path) -> None:
        _verified_tools(root, destination)

    install = shared_tools.Install(
        "duplication-tools", _lock_inputs(root), {"java": f"{java}#sha256={receipt['sha256']}"}
    )
    shared_tools.link(root, TOOLS_ROOT, shared_tools.ensure(install, create, verify))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        bootstrap_tools(arguments.repository_root.resolve(strict=True))
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as error:
        print(f"duplication tool bootstrap failed: {error}", file=sys.stderr)
        return 1
    print("digest-locked duplication tools ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
