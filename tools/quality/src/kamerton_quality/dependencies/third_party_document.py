"""The generated third-party dependency document: every pinned package with its declared licence.

``write_third_party_document`` regenerates the document from the lock files and the package files
setup fetched; ``check_third_party_document`` regenerates it in memory and refuses any difference,
so the committed document cannot drift from the locks.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from kamerton_build.process_environment import DOTNET_PACKAGES

from .dependency_evidence import DependencyInventoryError
from .third_party_licences import REVIEW, DeclaredLicence, PackageCaches, declared_licence
from .third_party_locks import (
    NOT_READ,
    NPM_LOCK_GLOB,
    LockedPackage,
    committed_files,
    locked_packages,
)

DOCUMENT = "tools/quality/third-party-dependencies.md"
_ECOSYSTEM_TITLES = {
    "cargo": "Rust crates (Cargo)",
    "julia": "Julia packages",
    "npm": "npm packages",
    "nuget": ".NET packages (NuGet)",
    "python": "Python packages",
    "tool": "Tool archives",
}
_HEADER = """# Third-party dependencies (generated)

Generated from the lock files by `kamerton_quality third-party-inventory`; do not edit by hand.

These packages are downloaded by `./kamerton setup` from their own sources; the repository does
not redistribute them. Code that the repository does include from other projects is listed in
[THIRD-PARTY-LICENSES](../../THIRD-PARTY-LICENSES), and the notices their licences require are in
[NOTICE](../../NOTICE).

Each licence below is the one the package declares in its own metadata: Cargo.toml for crates, the
nuspec for .NET packages, the lock entry for npm, the wheel's METADATA for Python. Julia packages
and tool archives declare none, so their licence is read from their licence file, and only a file
that is exactly one standard licence text is named. A row marked "review" has no such
declaration, or names several licences, and is checked by hand.

Read: every Cargo.lock, .NET packages.lock.json and Julia Manifest.toml under src/, the npm and
tool-archive locks and every *.lock.txt under requirements/, every *.lock.txt under src/python/,
the standard Python lock pylock.toml at the root, and the Mojo and MAX versions in
src/mojo/Makefile. Committed files that look like locks but are not read:
"""


def discover_caches(root: Path, environment: Mapping[str, str]) -> PackageCaches:
    """The package folders setup fills on this machine, in a fixed search order."""
    home = Path(environment.get("HOME", "~")).expanduser()
    cargo_home = Path(environment.get("CARGO_HOME", home / ".cargo"))
    tools_root = Path(
        environment.get(
            "KAMERTON_SHARED_TOOLS_ROOT",
            Path(environment.get("XDG_CACHE_HOME", home / ".cache")) / "kamerton" / "tools",
        )
    )
    nuget = [root / DOTNET_PACKAGES, home / ".nuget/packages"]
    if "NUGET_PACKAGES" in environment:
        nuget.insert(0, Path(environment["NUGET_PACKAGES"]))
    python = sorted(tools_root.glob("python-*/*/lib/python3*/site-packages"))
    mojo = shutil.which("mojo", path=environment.get("PATH"))
    if mojo is not None:
        python.extend(
            sorted(Path(os.path.realpath(mojo)).parents[1].glob("lib/python3*/site-packages"))
        )
    return PackageCaches(
        cargo_registry_sources=tuple(sorted((cargo_home / "registry/src").glob("*"))),
        nuget_packages=tuple(nuget),
        julia_package_folders=tuple(sorted(tools_root.glob("julia-depot/*/packages"))),
        python_site_packages=tuple(python),
        npm_lock_licences=npm_lock_licences(root),
        tool_folders=tuple(sorted(path for path in tools_root.glob("*/*") if path.is_dir())),
    )


def npm_lock_licences(root: Path) -> dict[tuple[str, str], str]:
    """The ``license`` field each npm lock entry records, by package name and version."""
    licences: dict[tuple[str, str], str] = {}
    for path in sorted(root.glob(NPM_LOCK_GLOB)):
        packages = json.loads(path.read_text(encoding="utf-8")).get("packages", {})
        for location, entry in packages.items():
            licence = entry.get("license")
            if location and isinstance(licence, str):
                name = location.rsplit("node_modules/", 1)[-1]
                licences[(name, entry.get("version", ""))] = licence
    return licences


def render_third_party_document(
    packages: tuple[LockedPackage, ...],
    licences: Mapping[LockedPackage, DeclaredLicence],
    committed_paths: tuple[str, ...],
) -> str:
    """The Markdown document: counts per licence, the review list, then one table per ecosystem."""
    counted = Counter(licences[package].licence for package in packages)
    lines = [_HEADER.rstrip("\n")]
    not_read = tuple(
        (pattern, reason)
        for pattern, reason in NOT_READ
        if any(PurePosixPath(path).full_match(pattern) for path in committed_paths)
    )
    lines.extend(f"- `{pattern}`: {reason}." for pattern, reason in not_read)
    lines.extend(["", "## Licences", "", "| Licence | Packages |", "|---|---|"])
    lines.extend(f"| {licence} | {count} |" for licence, count in sorted(counted.items()))
    review = [package for package in packages if licences[package].licence == REVIEW]
    lines.extend(["", f"## To review by hand ({len(review)})", ""])
    lines.extend(
        f"- {package.ecosystem} `{package.name}` {package.version}: {licences[package].evidence}"
        for package in review
    )
    for ecosystem, title in sorted(_ECOSYSTEM_TITLES.items(), key=lambda item: item[1]):
        rows = [package for package in packages if package.ecosystem == ecosystem]
        if not rows:
            continue
        lines.extend(
            [
                "",
                f"## {title} ({len(rows)})",
                "",
                "| Package | Version | Relation | Licence | Read from |",
            ]
        )
        lines.append("|---|---|---|---|---|")
        lines.extend(
            f"| `{package.name}` | {package.version} | {package.relation} | "
            f"{licences[package].licence} | {licences[package].evidence} |"
            for package in rows
        )
    return "\n".join(lines) + "\n"


def generate_third_party_document(root: Path, environment: Mapping[str, str]) -> str:
    """Regenerate the document from the repository's locks and this machine's package caches."""
    caches = discover_caches(root, environment)
    packages = locked_packages(root)
    licences = {package: declared_licence(package, caches) for package in packages}
    return render_third_party_document(packages, licences, committed_files(root))


def write_third_party_document(root: Path, environment: Mapping[str, str]) -> Path:
    """Write the regenerated document and return its path."""
    path = root / DOCUMENT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(generate_third_party_document(root, environment), encoding="utf-8")
    return path


def check_third_party_document(root: Path, environment: Mapping[str, str]) -> None:
    """Refuse when the committed document differs from a fresh regeneration."""
    path = root / DOCUMENT
    expected = generate_third_party_document(root, environment)
    if not path.is_file() or path.read_text(encoding="utf-8") != expected:
        raise DependencyInventoryError(
            f"TPI002 {DOCUMENT} differs from the lock files and package caches. Why: the "
            "document must state the licences of exactly the pinned packages. Fix: run setup for "
            "every family, then `kamerton_quality third-party-inventory --repository-root .` "
            "and review the difference."
        )


def register_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add ``third-party-inventory``: write the document, or with ``--check`` compare it."""
    command = commands.add_parser(
        "third-party-inventory", help="write or check the third-party dependency document"
    )
    command.add_argument("--repository-root", type=Path, required=True)
    command.add_argument("--check", action="store_true", help="compare; never write")
    command.set_defaults(handler=_run_third_party_inventory)


def _run_third_party_inventory(arguments: argparse.Namespace) -> int:
    root = Path(arguments.repository_root).resolve()
    if arguments.check:
        check_third_party_document(root, os.environ)
        print(f"{DOCUMENT} matches the lock files")
    else:
        write_third_party_document(root, os.environ)
        print(f"wrote {DOCUMENT}")
    return 0
