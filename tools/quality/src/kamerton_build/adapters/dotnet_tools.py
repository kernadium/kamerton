"""The repository's local .NET tools, restored only from their reviewed packages.

The tool manifest (.config/dotnet-tools.json) names each tool's version; the dependency list
(spec/dependency-obligations.json, "dotnet_tools") records each reviewed package's size and
SHA-256. Setup reads the manifest's packages from the offline folder of the shared-tools root,
refuses any whose bytes differ from the record, and copies exactly the checked bytes into the work
folder's feed. NuGet then restores from that feed alone: its configuration clears every other
source. Afterwards the restored package and its extracted tool files must equal those bytes.
Standard library only, like the rest of the front door.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from ..process_environment import DOTNET_CLI_HOME, DOTNET_PACKAGES
from ..registry import BuildError, read_json

MANIFEST = ".config/dotnet-tools.json"
DEPENDENCY_LIST = "spec/dependency-obligations.json"
# The reviewed packages, downloaded once into this folder of the shared-tools root.
OFFLINE_FOLDER = "nuget-csharpier"
FEED = "build/setup/dotnet/tool-feed"
FEED_CONFIG = "build/setup/dotnet/tool-feed.config"
# Single repository-local NUGET_PACKAGES shared by setup, ordinary commands, and COV-001 coverage.
PACKAGES = DOTNET_PACKAGES
TOOL_RESOLVER_CACHE = f"{DOTNET_CLI_HOME}/.dotnet/toolResolverCache"
TOOL_RESTORE = ("dotnet", "tool", "restore", "--configfile", FEED_CONFIG)
RECORD_FIELDS = frozenset(
    {
        "artifact",
        "byte_count",
        "name",
        "obligations",
        "package_url",
        "redistributed",
        "review_status",
        "scope",
        "sha256",
        "source_url",
        "spdx",
        "version",
    }
)
_HEX = frozenset("0123456789abcdef")
_SHA256_DIGITS = 64
_DOWNLOAD_TIMEOUT_SECONDS = 120
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
# The feed path is relative to this file's folder, build/setup/dotnet.
_FEED_CONFIG_TEXT = """<?xml version="1.0" encoding="utf-8"?>
<configuration>
  <packageSources>
    <clear />
    <add key="reviewed-tool-packages" value="tool-feed" />
  </packageSources>
</configuration>
"""


@dataclass(frozen=True, slots=True)
class ToolPackage:
    """One reviewed NuGet tool package: its identity, size and SHA-256."""

    name: str
    version: str
    byte_count: int
    sha256: str

    @property
    def artifact(self) -> str:
        return f"{self.name}.{self.version}.nupkg"

    @property
    def package_url(self) -> str:
        return f"https://api.nuget.org/v3-flatcontainer/{self.name}/{self.version}/{self.artifact}"


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise BuildError(f"{label} must be an object", 1)
    return value


def _json_file(path: Path, label: str) -> Mapping[str, object]:
    if path.is_symlink() or not path.is_file():
        raise BuildError(f"{label} must be a regular file: {path}", 1)
    try:
        document = read_json(path)
    except BuildError as error:
        raise BuildError(f"{label} is not strict JSON (one value per key): {path}", 1) from error
    return _object(document, label)


def _text(record: Mapping[str, object], field: str, label: str) -> str:
    value = record[field]
    if not isinstance(value, str) or not value:
        raise BuildError(f"{label}.{field} must be a nonempty string", 1)
    return value


def _package(value: object, index: int) -> ToolPackage:
    label = f"dotnet_tools[{index}]"
    record = _object(value, label)
    if set(record) != RECORD_FIELDS:
        raise BuildError(f"{label} fields differ", 1)
    byte_count = record["byte_count"]
    if not isinstance(byte_count, int) or isinstance(byte_count, bool) or byte_count <= 0:
        raise BuildError(f"{label}.byte_count must be a positive integer", 1)
    package = ToolPackage(
        _text(record, "name", label),
        _text(record, "version", label),
        byte_count,
        _text(record, "sha256", label),
    )
    if len(package.sha256) != _SHA256_DIGITS or not set(package.sha256) <= _HEX:
        raise BuildError(f"{label}.sha256 must be 64 lowercase hex digits", 1)
    if package.name != package.name.lower():
        raise BuildError(f"{label}.name must be NuGet's lowercase package id", 1)
    if (record["artifact"], record["package_url"]) != (package.artifact, package.package_url):
        raise BuildError(f"{label} artifact or package_url differs from its name and version", 1)
    return package


def reviewed_packages(value: object) -> tuple[ToolPackage, ...]:
    """The dependency list's reviewed tool packages, sorted and unique by name and version."""
    if not isinstance(value, list) or not value:
        raise BuildError("dotnet_tools must be a nonempty array", 1)
    packages = tuple(_package(item, index) for index, item in enumerate(value))
    keys = [(package.name, package.version) for package in packages]
    if keys != sorted(set(keys)):
        raise BuildError("dotnet_tools must be sorted and unique by name and version", 1)
    return packages


def manifest_packages(root: Path, reviewed: tuple[ToolPackage, ...]) -> tuple[ToolPackage, ...]:
    """The reviewed package of every tool the manifest pins; a tool without one is refused."""
    tools = _object(_json_file(root / MANIFEST, "the tool manifest").get("tools"), "tools")
    by_key = {(package.name, package.version): package for package in reviewed}
    selected = []
    for name, raw in tools.items():
        version = _object(raw, f"tools.{name}").get("version")
        package = by_key.get((name, version)) if isinstance(version, str) else None
        if package is None:
            raise BuildError(
                f"{MANIFEST} pins {name} {version}, which has no reviewed package in "
                f"{DEPENDENCY_LIST} (dotnet_tools)",
                1,
            )
        selected.append(package)
    if not selected:
        raise BuildError(f"{MANIFEST} names no tool", 1)
    return tuple(selected)


def pinned_packages(root: Path) -> tuple[ToolPackage, ...]:
    """The reviewed packages that setup restores: those the manifest pins."""
    document = _json_file(root / DEPENDENCY_LIST, "the dependency list")
    return manifest_packages(root, reviewed_packages(document.get("dotnet_tools")))


def _require_reviewed_bytes(
    payload: bytes, package: ToolPackage, source_label: Path | str, repair: str
) -> None:
    digest = hashlib.sha256(payload).hexdigest()
    if (len(payload), digest) != (package.byte_count, package.sha256):
        raise BuildError(
            f"{source_label} differs from the reviewed {package.artifact}: {len(payload)} bytes, "
            f"SHA-256 {digest}; {DEPENDENCY_LIST} records {package.byte_count} bytes, SHA-256 "
            f"{package.sha256}. Setup refuses it; {repair}",
            1,
        )


def _download_package(package: ToolPackage, destination: Path, repair: str) -> bytes:
    parent = destination.parent
    if parent.is_symlink():
        raise BuildError(f"{parent} must not be a symbolic link", 1)
    parent.mkdir(parents=True, exist_ok=True)
    chunks: list[bytes] = []
    total = 0
    limit = package.byte_count + 1
    try:
        with urllib.request.urlopen(
            package.package_url, timeout=_DOWNLOAD_TIMEOUT_SECONDS
        ) as reply:
            while total < limit:
                chunk = reply.read(min(_DOWNLOAD_CHUNK_BYTES, limit - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
    except (urllib.error.URLError, OSError, TimeoutError) as error:
        raise BuildError(
            f"failed to download {package.artifact} from {package.package_url}: {error}; {repair}",
            1,
        ) from error
    payload = b"".join(chunks)
    _require_reviewed_bytes(
        payload, package, f"downloaded package from {package.package_url}", repair
    )
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{package.artifact}.", suffix=".tmp", dir=parent
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
        temp_path.replace(destination)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    return payload


def _offline_payload(shared_tools_root: Path, package: ToolPackage) -> bytes:
    path = shared_tools_root / OFFLINE_FOLDER / package.artifact
    repair = (
        f"put the reviewed package there: {package.package_url} ({package.byte_count} bytes, "
        f"SHA-256 {package.sha256}). Setup restores .NET tools from that folder only."
    )
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise BuildError(f"{package.artifact} is not a regular file in {path.parent}; {repair}", 1)
    if not path.exists():
        return _download_package(package, path, repair)
    payload = path.read_bytes()
    _require_reviewed_bytes(payload, package, str(path), repair)
    return payload


def inspect_offline_packages(
    root: Path, shared_tools_root: Path
) -> tuple[dict[str, str], list[str]]:
    """Read-only doctor check for pinned .NET tool packages; never touches the network."""
    try:
        packages = pinned_packages(root)
    except BuildError as error:
        return {}, [str(error)]
    statuses: dict[str, str] = {}
    errors: list[str] = []
    for package in packages:
        path = shared_tools_root / OFFLINE_FOLDER / package.artifact
        if path.is_symlink() or (path.exists() and not path.is_file()):
            statuses[package.artifact] = "invalid"
            errors.append(f"{package.artifact} is not a regular file in {path.parent}")
        elif not path.exists():
            statuses[package.artifact] = f"missing_will_download_in_setup ({package.package_url})"
        else:
            try:
                _require_reviewed_bytes(
                    path.read_bytes(),
                    package,
                    path,
                    f"remove the corrupt file so setup can download {package.package_url}.",
                )
            except BuildError as error:
                statuses[package.artifact] = "corrupt"
                errors.append(str(error))
            else:
                statuses[package.artifact] = path.as_posix()
    return statuses, errors


def _stage_feed(root: Path, payloads: Mapping[ToolPackage, bytes]) -> None:
    """The work folder's feed holds exactly the checked bytes; setup owns and rewrites it."""
    feed = root / FEED
    if feed.is_symlink():
        raise BuildError(f"{FEED} must not be a symbolic link", 1)
    if feed.is_dir():
        shutil.rmtree(feed)
    elif feed.exists():
        feed.unlink()
    feed.mkdir(parents=True)
    for package, payload in payloads.items():
        (feed / package.artifact).write_bytes(payload)
    (root / FEED_CONFIG).write_text(_FEED_CONFIG_TEXT, encoding="utf-8")


def _tool_members(payload: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        return {
            name: archive.read(name)
            for name in archive.namelist()
            if name.startswith("tools/") and not name.endswith("/")
        }


def _extracted_files(package_folder: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    tools = package_folder / "tools"
    if tools.is_symlink() or not tools.is_dir():
        return files
    for path in sorted(tools.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise BuildError(f"{path} is not a regular file or folder", 1)
        if path.is_file():
            files[path.relative_to(package_folder).as_posix()] = path.read_bytes()
    return files


def _verify_restored(root: Path, package: ToolPackage, payload: bytes) -> None:
    folder = root / PACKAGES / package.name / package.version
    restored = folder / package.artifact
    repair = f"delete {folder} and run setup again."
    if restored.is_symlink() or not restored.is_file():
        raise BuildError(f"setup restored no regular {package.artifact} in {folder}", 1)
    _require_reviewed_bytes(restored.read_bytes(), package, restored, repair)
    if _extracted_files(folder) != _tool_members(payload):
        raise BuildError(
            f"the tool files in {folder / 'tools'} differ from the reviewed "
            f"{package.artifact}; {repair}",
            1,
        )


def _remove_cached_entries(version_dir: Path, names: frozenset[str]) -> None:
    if version_dir.is_symlink():
        raise BuildError(f"{version_dir} must not be a symbolic link", 1)
    if not version_dir.is_dir():
        return
    for entry in sorted(version_dir.iterdir()):
        if entry.name.lower() not in names:
            continue
        if entry.is_symlink() or not entry.is_file():
            raise BuildError(f"{entry} must be a regular file", 1)
        entry.unlink()


def _clear_tool_resolver_cache(root: Path, packages: Iterable[ToolPackage]) -> None:
    """Clear cached tool-resolver entries for pinned tools so restore binds to PACKAGES."""
    cache_root = root / TOOL_RESOLVER_CACHE
    for ancestor in (root / DOTNET_CLI_HOME, root / DOTNET_CLI_HOME / ".dotnet", cache_root):
        if ancestor.is_symlink():
            raise BuildError(f"{ancestor} must not be a symbolic link", 1)
    if not cache_root.exists():
        return
    if not cache_root.is_dir():
        raise BuildError(f"{TOOL_RESOLVER_CACHE} must be a folder", 1)
    names = frozenset(package.name for package in packages)
    for version_dir in sorted(cache_root.iterdir()):
        _remove_cached_entries(version_dir, names)


def restore_local_tools(
    root: Path, shared_tools_root: Path, run: Callable[[list[str]], int]
) -> set[tuple[str, ...]]:
    """Check each pinned package, restore from the checked copies alone, check the result."""
    payloads = {
        package: _offline_payload(shared_tools_root, package) for package in pinned_packages(root)
    }
    _stage_feed(root, payloads)
    _clear_tool_resolver_cache(root, payloads)
    code = run(list(TOOL_RESTORE))
    if code:
        raise BuildError(f"Setup command failed ({code}); repair the named native cache/tool.", 1)
    for package, payload in payloads.items():
        _verify_restored(root, package, payload)
    return {TOOL_RESTORE}
