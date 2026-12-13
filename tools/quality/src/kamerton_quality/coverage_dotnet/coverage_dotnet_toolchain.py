"""Coverlet package and restore-graph identity verification for .NET coverage."""

from __future__ import annotations

import hashlib
import io
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from kamerton_build.strict_json import StrictJsonError, loads_unique_json

COVERLET_MSBUILD_VERSION = "10.1.1"
_COVERLET_ARTIFACT = "coverlet.msbuild.10.1.1.nupkg"
_COVERLET_BYTE_COUNT = 4_623_269
_COVERLET_SHA256 = "008c1c0d55a02b24c631afa6b9ad17286b1eba3347a4559841c2c2d6cc95b126"
_COVERLET_CONTENT_HASH = (
    "Lg2JYiBqHyVuCOO75Wqv3IW9Vr5YVmZ3/T0LYZpHzsG4I2CvHS5znRe8YvXokx3uJDv9bKjc44ypPEqDOR+hPA=="
)


class CoverletToolchainError(ValueError):
    """Raised when the restored Coverlet identity differs from the frozen toolchain."""


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise CoverletToolchainError(f"{label} must be an object")
    return cast(Mapping[str, object], value)


def _tool_json(path: Path, label: str) -> Mapping[str, object]:
    if path.is_symlink() or not path.is_file():
        raise CoverletToolchainError(f"missing regular {label}")
    try:
        document = loads_unique_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, StrictJsonError) as error:
        raise CoverletToolchainError(f"invalid {label}") from error
    return _mapping(document, label)


def _locked_coverlet_hash(repository_root: Path) -> str:
    lock = _tool_json(
        repository_root / "src/dotnet/Kamerton.Educational.Tests/packages.lock.json",
        "test package lock",
    )
    dependencies = _mapping(lock.get("dependencies"), "locked target frameworks")
    records = []
    for raw_target in dependencies.values():
        target = _mapping(raw_target, "locked target framework")
        if "coverlet.msbuild" in target:
            records.append(_mapping(target["coverlet.msbuild"], "locked Coverlet"))
    if len(records) != 1:
        raise CoverletToolchainError("locked Coverlet denominator differs")
    record = records[0]
    valid = (
        record.get("type") == "Direct"
        and record.get("requested") == f"[{COVERLET_MSBUILD_VERSION}, )"
        and record.get("resolved") == COVERLET_MSBUILD_VERSION
        and isinstance(record.get("contentHash"), str)
    )
    if not valid:
        raise CoverletToolchainError("locked Coverlet identity differs")
    return cast(str, record["contentHash"])


def _restored_coverlet(repository_root: Path, locked_hash: str) -> tuple[bytes, Path]:
    assets = _tool_json(
        repository_root / "build/dotnet/obj/Kamerton.Educational.Tests/project.assets.json",
        "test project assets",
    )
    libraries = _mapping(assets.get("libraries"), "restored libraries")
    key = f"coverlet.msbuild/{COVERLET_MSBUILD_VERSION}"
    if key not in libraries:
        raise CoverletToolchainError("restored Coverlet version differs")
    resolved = _mapping(libraries[key], "restored Coverlet")
    if (
        resolved.get("path") != key
        or resolved.get("type") != "package"
        or resolved.get("sha512") != locked_hash
    ):
        raise CoverletToolchainError("restored Coverlet lock identity differs")
    folders = _mapping(assets.get("packageFolders"), "NuGet package folders")
    candidates = [
        Path(folder) / "coverlet.msbuild" / COVERLET_MSBUILD_VERSION / _COVERLET_ARTIFACT
        for folder in folders
        if isinstance(folder, str)
    ]
    regular = [path for path in candidates if path.is_file() and not path.is_symlink()]
    if len(regular) != 1:
        raise CoverletToolchainError("restored Coverlet artifact denominator differs")
    return regular[0].read_bytes(), regular[0].parent


def _verify_extracted_coverlet(artifact: bytes, package_root: Path) -> None:
    prefixes = ("build/net10.0/", "buildMultiTargeting/", "tasks/net10.0/")
    try:
        with zipfile.ZipFile(io.BytesIO(artifact)) as archive:
            expected = {
                name: archive.read(name)
                for name in archive.namelist()
                if name.startswith(prefixes) and not name.endswith("/")
            }
    except (OSError, zipfile.BadZipFile, KeyError) as error:
        raise CoverletToolchainError("the stamped Coverlet nupkg is invalid") from error
    observed: dict[str, bytes] = {}
    for prefix in prefixes:
        root = package_root / prefix
        if root.is_symlink() or not root.is_dir():
            raise CoverletToolchainError("the extracted Coverlet tool root is invalid")
        for path in root.rglob("*"):
            if path.is_symlink() or (path.exists() and not path.is_file() and not path.is_dir()):
                raise CoverletToolchainError("the extracted Coverlet tool is not regular")
            if path.is_file():
                observed[path.relative_to(package_root).as_posix()] = path.read_bytes()
    if not expected or observed != expected:
        raise CoverletToolchainError("the extracted Coverlet tool identity differs")


def verify_coverlet_toolchain(repository_root: Path) -> str:
    """Authenticate the central pin, restored graph, archive, and extracted package bytes."""

    props_path = repository_root / "Directory.Packages.props"
    if props_path.is_symlink() or not props_path.is_file():
        raise CoverletToolchainError("central package pin is absent")
    try:
        props = ET.fromstring(props_path.read_bytes())
    except (OSError, ET.ParseError) as error:
        raise CoverletToolchainError("central package pin is invalid") from error
    pins = [
        item.get("Version")
        for item in props.iter()
        if item.tag.rsplit("}", 1)[-1] == "PackageVersion"
        and item.get("Include") == "coverlet.msbuild"
    ]
    if pins != [COVERLET_MSBUILD_VERSION]:
        raise CoverletToolchainError("central Coverlet version differs")
    locked_hash = _locked_coverlet_hash(repository_root)
    artifact, package_root = _restored_coverlet(repository_root, locked_hash)
    if (
        locked_hash != _COVERLET_CONTENT_HASH
        or len(artifact) != _COVERLET_BYTE_COUNT
        or hashlib.sha256(artifact).hexdigest() != _COVERLET_SHA256
    ):
        raise CoverletToolchainError("restored Coverlet artifact identity differs")
    _verify_extracted_coverlet(artifact, package_root)
    return COVERLET_MSBUILD_VERSION


__all__ = [
    "COVERLET_MSBUILD_VERSION",
    "CoverletToolchainError",
    "verify_coverlet_toolchain",
]
