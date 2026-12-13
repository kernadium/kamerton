"""Each pinned third-party package's declared licence, read from the package files setup fetched.

The licence comes from the package's own metadata: Cargo.toml for crates, the nuspec for NuGet,
the lock entry for npm, the wheel's METADATA for Python. Julia packages and tool archives declare
none, so their licence file is matched against the standard texts, and only a file that is
exactly one of them is named. Anything else is reported for review; no licence is ever guessed.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from email.parser import HeaderParser
from pathlib import Path
from xml.etree import ElementTree

from .third_party_locks import STANDARD_LIBRARY, LockedPackage

REVIEW = "review"
_NUSPEC_NAMESPACE = re.compile(r"^\{[^}]*\}")
_LICENCE_FILE = re.compile(r"(?i)^(?:licen[cs]e|copying)(?:\.(?:md|txt))?$")
_CLASSIFIER = "License :: OSI Approved :: "
# A longer License field is usually the whole licence text, which names no identifier.
_SHORT_LICENCE_FIELD = 63
# Many Julia packages quote the licence in Markdown, with "> " before every line.
_MARKDOWN_QUOTE = re.compile(r"^[ \t]*>[ \t]?", re.MULTILINE)
# One sentence that only the standard text of each licence contains.
_APACHE_2 = ("Apache License", "Version 2.0")
# The grant and the notice condition: without the condition the text is MIT-0, not MIT.
_MIT = (
    "Permission is hereby granted, free of charge, to any person obtaining a copy",
    "The above copyright notice and this permission notice shall be included",
)
_BSD = "Redistribution and use in source and binary forms"
_BSD_NO_ENDORSEMENT = "Neither the name of"
# Words that a standard Apache-2.0, MIT, BSD-2-Clause or BSD-3-Clause text does not contain, but a
# look-alike does: Boost's "or organization", the advertising and acknowledgement clauses of
# BSD-4-Clause and its relatives, LLVM's exceptions, copyleft licences, endorsement clauses
# worded otherwise than BSD-3-Clause's.
_FOREIGN_MARKS = (
    "or organization",
    "Boost Software License",
    "advertising",
    "acknowledg",
    "LLVM Exception",
    "GNU",
    "Mozilla Public License",
    "Creative Commons",
    "endorse",
)


@dataclass(frozen=True, slots=True)
class PackageCaches:
    """Where setup leaves each ecosystem's downloaded packages."""

    cargo_registry_sources: tuple[Path, ...] = ()
    nuget_packages: tuple[Path, ...] = ()
    julia_package_folders: tuple[Path, ...] = ()
    python_site_packages: tuple[Path, ...] = ()
    npm_lock_licences: Mapping[tuple[str, str], str] | None = None
    tool_folders: tuple[Path, ...] = ()


@dataclass(frozen=True, slots=True)
class DeclaredLicence:
    """A package's licence as its own files state it, and where that statement was read."""

    licence: str
    evidence: str


def declared_licence(package: LockedPackage, caches: PackageCaches) -> DeclaredLicence:
    """The licence the package itself declares, or a review entry saying what was missing."""
    if package.relation == STANDARD_LIBRARY:
        return _standard_library_licence(package)
    reader = {
        "cargo": _cargo_licence,
        "nuget": _nuget_licence,
        "julia": _julia_licence,
        "npm": _npm_licence,
        "python": _python_licence,
        "tool": _tool_licence,
    }.get(package.ecosystem)
    if reader is None:
        return DeclaredLicence(REVIEW, f"no reader for {package.ecosystem}")
    return reader(package, caches)


def _standard_library_licence(package: LockedPackage) -> DeclaredLicence:
    """Julia's own standard library is MIT; its binary libraries keep their own licences."""
    if package.name.endswith("_jll"):
        return DeclaredLicence(
            "as distributed with Julia", "bundled library; Julia's third-party notices apply"
        )
    return DeclaredLicence("MIT", "part of Julia")


def _cargo_licence(package: LockedPackage, caches: PackageCaches) -> DeclaredLicence:
    for sources in caches.cargo_registry_sources:
        manifest = sources / f"{package.name}-{package.version}" / "Cargo.toml"
        if manifest.is_file():
            with manifest.open("rb") as stream:
                details = tomllib.load(stream).get("package", {})
            licence = details.get("license")
            if isinstance(licence, str) and licence.strip():
                return DeclaredLicence(licence.strip(), "Cargo.toml license")
            licence_file = details.get("license-file")
            if isinstance(licence_file, str):
                return _licence_file_text(manifest.parent / licence_file)
            return DeclaredLicence(REVIEW, "Cargo.toml declares no licence")
    return DeclaredLicence(REVIEW, "crate not in the Cargo registry cache")


def _nuget_licence(package: LockedPackage, caches: PackageCaches) -> DeclaredLicence:
    lowered = package.name.lower()
    for folder in caches.nuget_packages:
        nuspec = folder / lowered / package.version.lower() / f"{lowered}.nuspec"
        if nuspec.is_file():
            metadata = _nuspec_metadata(nuspec)
            licence = metadata.get("license")
            if licence is not None and licence[1] == "expression":
                return DeclaredLicence(licence[0], "nuspec license expression")
            return DeclaredLicence(REVIEW, "nuspec has no license expression")
    return DeclaredLicence(REVIEW, "package not in the NuGet cache")


def _nuspec_metadata(nuspec: Path) -> dict[str, tuple[str, str]]:
    """Each metadata element's text and ``type`` attribute, without the XML namespace."""
    found: dict[str, tuple[str, str]] = {}
    for element in ElementTree.parse(nuspec).getroot().iter():
        name = _NUSPEC_NAMESPACE.sub("", element.tag)
        if name in {"license", "licenseUrl"} and element.text:
            found[name] = (element.text.strip(), element.get("type", ""))
    return found


def _julia_licence(package: LockedPackage, caches: PackageCaches) -> DeclaredLicence:
    for packages in caches.julia_package_folders:
        for installed in sorted((packages / package.name).glob("*")):
            if _julia_version(installed) != package.version:
                continue
            found = _folder_licence(installed, "package")
            if found.licence == REVIEW or not package.name.endswith("_jll"):
                return found
            suffix = " (binary wrapper: the bundled library's own licence also applies)"
            return DeclaredLicence(found.licence, found.evidence + suffix)
    return DeclaredLicence(REVIEW, "package not in the Julia depot")


def _tool_licence(package: LockedPackage, caches: PackageCaches) -> DeclaredLicence:
    """A downloaded tool archive's licence file, from the folder setup unpacked it into."""
    for tools in caches.tool_folders:
        for unpacked in sorted(tools.glob(f"{package.name}-*{package.version}")):
            if unpacked.is_dir():
                return _folder_licence(unpacked, "archive")
    return DeclaredLicence(REVIEW, "archive not unpacked in a known tools folder")


def _folder_licence(folder: Path, kind: str) -> DeclaredLicence:
    """The standard licence a folder's licence file holds, or a review entry saying why not."""
    texts = [path for path in sorted(folder.iterdir()) if _LICENCE_FILE.match(path.name)]
    if not texts:
        return DeclaredLicence(REVIEW, f"{kind} has no licence file")
    licence = standard_licence(texts[0].read_text(encoding="utf-8", errors="replace"))
    if licence is None:
        return DeclaredLicence(REVIEW, f"{texts[0].name} is not exactly one standard licence text")
    return DeclaredLicence(licence, f"{texts[0].name} text")


def _julia_version(installed: Path) -> str | None:
    project = installed / "Project.toml"
    if not project.is_file():
        return None
    with project.open("rb") as stream:
        version = tomllib.load(stream).get("version")
    return version if isinstance(version, str) else None


def _licence_file_text(path: Path) -> DeclaredLicence:
    """A licence named only by its file: the standard text it holds, or a review entry."""
    if not path.is_file():
        return DeclaredLicence(REVIEW, f"named licence file {path.name} is missing")
    licence = standard_licence(path.read_text(encoding="utf-8", errors="replace"))
    if licence is None:
        return DeclaredLicence(REVIEW, f"{path.name} is not exactly one standard licence text")
    return DeclaredLicence(licence, f"{path.name} text")


def standard_licence(text: str) -> str | None:
    """The SPDX identifier of a text that is exactly one standard licence, else ``None``.

    Each licence is recognised by a sentence only its standard text contains. A text that matches
    more than one licence (several licences in one file, or a choice between them) or that carries
    a mark of another licence is not named: it goes to review. Markdown quote marks at the start
    of lines are not part of the text.
    """
    words = " ".join(_MARKDOWN_QUOTE.sub("", text).split())
    matched = []
    if all(part in words for part in _APACHE_2):
        matched.append("Apache-2.0")
    if all(part in words for part in _MIT):
        matched.append("MIT")
    if _BSD in words:
        matched.append("BSD-3-Clause" if _BSD_NO_ENDORSEMENT in words else "BSD-2-Clause")
    foreign = [mark for mark in _FOREIGN_MARKS if mark in words]
    if matched == ["BSD-3-Clause"]:
        # Its third clause is the one endorsement clause a standard text may hold.
        foreign = [mark for mark in foreign if mark != "endorse"]
    if len(matched) != 1 or foreign:
        return None
    return matched[0]


def _npm_licence(package: LockedPackage, caches: PackageCaches) -> DeclaredLicence:
    licences = caches.npm_lock_licences or {}
    licence = licences.get((package.name, package.version))
    if licence:
        return DeclaredLicence(licence, "package-lock.json license")
    return DeclaredLicence(REVIEW, "lock entry declares no licence")


def _python_licence(package: LockedPackage, caches: PackageCaches) -> DeclaredLicence:
    for metadata in _dist_info_metadata(package, caches.python_site_packages):
        headers = HeaderParser().parsestr(metadata.read_text(encoding="utf-8", errors="replace"))
        expression = headers.get("License-Expression")
        if expression:
            return DeclaredLicence(expression.strip(), "wheel License-Expression")
        classifiers = [
            value.removeprefix(_CLASSIFIER)
            for value in headers.get_all("Classifier", [])
            if value.startswith(_CLASSIFIER)
        ]
        # Several licence classifiers usually offer a choice, which only a person can state.
        if len(classifiers) > 1:
            return DeclaredLicence(REVIEW, f"wheel names several licences: {sorted(classifiers)}")
        if classifiers:
            return DeclaredLicence(classifiers[0], "wheel licence classifier")
        licence = headers.get("License")
        if licence and len(licence) <= _SHORT_LICENCE_FIELD and "\n" not in licence:
            return DeclaredLicence(licence.strip(), "wheel License field")
        return DeclaredLicence(REVIEW, "wheel METADATA declares no short licence")
    return DeclaredLicence(REVIEW, "wheel not installed in a known environment")


def _dist_info_metadata(package: LockedPackage, folders: Iterable[Path]) -> list[Path]:
    wanted = (package.name, package.version)
    found: list[Path] = []
    for folder in folders:
        for dist_info in sorted(folder.glob("*.dist-info")):
            name, _separator, version = dist_info.name.removesuffix(".dist-info").rpartition("-")
            if (re.sub(r"[-_.]+", "-", name).lower(), version) == wanted:
                found.append(dist_info / "METADATA")
    return [path for path in found if path.is_file()]
