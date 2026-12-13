"""Digest-locked Node packages for the documentation build; no fallback when they are missing.

The packages in requirements/docs-site (code highlighting, formulas, figures, fonts) are installed
once in the shared tools place by setup and reached from the work folder through the TOOLS_ROOT
locator (see kamerton_build.shared_tools). The build only reads them; it never installs, so a
missing or different install stops the build with the command that fixes it.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if importlib.util.find_spec("kamerton_build") is None:
    # The quality bootstrap runs this file as a script; the shared-place helper sits beside it.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if TYPE_CHECKING:
    from kamerton_build import shared_tools
else:
    shared_tools = importlib.import_module("kamerton_build.shared_tools")

TOOLS_ROOT = "build/quality/docs-site-tools"
LOCK_FOLDER = "requirements/docs-site"
_KIND = "docs-site-tools"
_NPM_LOCK_VERSION = 3
_REGISTRY = "https://registry.npmjs.org/"
_SETUP_HINT = "run ./kamerton setup (or the quality bootstrap) to install the documentation tools"
# npm switches that keep an install quiet and local: no audit or funding calls, no update check.
_NPM_QUIET = ("--ignore-scripts", "--no-audit", "--no-fund", "--no-update-notifier")


class DocumentationToolError(RuntimeError):
    """The pinned documentation packages are absent, different or not digest-locked."""


def _read_object(path: Path) -> dict[str, object]:
    if path.is_symlink() or not path.is_file():
        raise DocumentationToolError(f"documentation tool lock is not a regular file: {path}")
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise DocumentationToolError(f"documentation tool lock is not an object: {path}")
    return value


def direct_packages(root: Path) -> dict[str, str]:
    """The packages the documentation names directly, with their exact versions."""
    package = _read_object(root / LOCK_FOLDER / "package.json")
    dependencies = package.get("dependencies")
    if not isinstance(dependencies, dict) or not dependencies:
        raise DocumentationToolError("requirements/docs-site/package.json names no packages")
    pins = {str(name): str(version) for name, version in dependencies.items()}
    if any(not version[:1].isdigit() for version in pins.values()):
        raise DocumentationToolError("documentation packages must be pinned to exact versions")
    return pins


def check_lock(root: Path) -> None:
    """Refuse a lock that is not exact, digest-pinned and free of install scripts."""
    pins = direct_packages(root)
    lock = _read_object(root / LOCK_FOLDER / "package-lock.json")
    packages = lock.get("packages")
    if lock.get("lockfileVersion") != _NPM_LOCK_VERSION or not isinstance(packages, dict):
        raise DocumentationToolError("documentation package lock has an unknown format")
    top = packages.get("")
    if not isinstance(top, dict) or top.get("dependencies") != pins:
        raise DocumentationToolError("documentation package lock differs from package.json")
    for name, record in packages.items():
        if not name:
            continue
        if (
            not isinstance(record, dict)
            or not str(record.get("resolved", "")).startswith(_REGISTRY)
            or not str(record.get("integrity", "")).startswith("sha512-")
            or record.get("hasInstallScript")
        ):
            raise DocumentationToolError(f"documentation package is not digest-pinned: {name}")


def _lock_inputs(root: Path) -> dict[str, str]:
    return {
        f"{LOCK_FOLDER}/{name}": shared_tools.file_digest(root, f"{LOCK_FOLDER}/{name}")
        for name in ("package-lock.json", "package.json")
    }


def _verify(root: Path, destination: Path) -> None:
    for name, version in direct_packages(root).items():
        manifest = destination / "node_modules" / name / "package.json"
        if _read_object(manifest).get("version") != version:
            raise DocumentationToolError(f"installed {name} is not the pinned {version}")


def node_modules(root: Path) -> Path:
    """The verified node_modules folder of the current lock, or a clear stop."""
    try:
        locator = shared_tools.locate(root, TOOLS_ROOT, _KIND, _lock_inputs(root))
    except shared_tools.SharedToolError as error:
        raise DocumentationToolError(f"{error}; {_SETUP_HINT}") from error
    destination = locator.resolve(strict=True)
    _verify(root, destination)
    return destination / "node_modules"


def _bootstrap_node() -> str:
    node = shutil.which("node")
    if node is None:
        raise DocumentationToolError("node is not on PATH; the documentation build needs it")
    return node


def _install(root: Path, destination: Path) -> None:
    check_lock(root)
    for name in ("package.json", "package-lock.json"):
        shutil.copyfile(root / LOCK_FOLDER / name, destination / name)
    npm = shutil.which("npm")
    if npm is None:
        raise DocumentationToolError("npm is unavailable; a toolchain change needs approval")
    subprocess.run(
        (npm, "ci", "--prefix", str(destination), *_NPM_QUIET),
        cwd=root,
        check=True,
        shell=False,
        timeout=600,
    )


def bootstrap_tools(root: Path) -> None:
    shared_tools.check_locator(root, TOOLS_ROOT)
    install = shared_tools.Install(_KIND, _lock_inputs(root), {"node": _bootstrap_node()})
    folder = shared_tools.ensure(
        install,
        lambda destination: _install(root, destination),
        lambda destination: _verify(root, destination),
    )
    shared_tools.link(root, TOOLS_ROOT, folder)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        bootstrap_tools(arguments.repository_root.resolve(strict=True))
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"documentation tool bootstrap failed: {error}", file=sys.stderr)
        return 1
    print("digest-locked documentation tools ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
