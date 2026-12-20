"""Setup restores the local .NET tools (CSharpier) only from their reviewed packages."""

from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.error
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest
from kamerton_build.adapters import dotnet_tools
from kamerton_build.registry import BuildError

_ROOT = Path(__file__).resolve().parents[4]
_ARTIFACT = "csharpier.1.4.0.nupkg"
_MEMBERS = {
    "CSharpier.nuspec": b"<package />",
    "tools/net10.0/any/CSharpier.dll": b"tool code",
    "tools/net10.0/any/CSharpier.deps.json": b"{}",
}


def _package_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, payload in _MEMBERS.items():
            archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), payload)
    return buffer.getvalue()


def _record(payload: bytes) -> dict[str, object]:
    package = dotnet_tools.ToolPackage(
        "csharpier", "1.4.0", len(payload), hashlib.sha256(payload).hexdigest()
    )
    return {
        "artifact": package.artifact,
        "byte_count": package.byte_count,
        "name": package.name,
        "obligations": {
            "notice": "retain_upstream_license_and_copyright_if_redistributed",
            "patent": "no_express_patent_grant_recorded",
            "source_offer": "not_required",
            "trademark": "no_trademark_license_inferred",
        },
        "package_url": package.package_url,
        "redistributed": False,
        "review_status": "reviewed_exact_artifact_not_redistributed",
        "scope": "quality",
        "sha256": package.sha256,
        "source_url": "https://github.com/belav/csharpier",
        "spdx": "MIT",
        "version": package.version,
    }


def _repository(tmp_path: Path, payload: bytes, *, pinned: str = "1.4.0") -> tuple[Path, Path]:
    """A checkout whose manifest pins CSharpier, and a shared-tools root holding the package."""
    root = tmp_path / "checkout"
    shared = tmp_path / "shared-tools"
    (root / ".config").mkdir(parents=True)
    (root / "spec").mkdir()
    tool = {"version": pinned, "commands": ["csharpier"], "rollForward": False}
    manifest = {"version": 1, "isRoot": True, "tools": {"csharpier": tool}}
    (root / dotnet_tools.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    dependency_list = {"dotnet_tools": [_record(payload)]}
    (root / dotnet_tools.DEPENDENCY_LIST).write_text(json.dumps(dependency_list), encoding="utf-8")
    (shared / dotnet_tools.OFFLINE_FOLDER).mkdir(parents=True)
    (shared / dotnet_tools.OFFLINE_FOLDER / _ARTIFACT).write_bytes(payload)
    return root, shared


class _NuGet:
    """Stands in for `dotnet tool restore`: extracts the feed's package into the package folder."""

    def __init__(self, root: Path, tamper: Callable[[Path], None] | None = None) -> None:
        self.root = root
        self.tamper = tamper
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> int:
        self.calls.append(argv)
        payload = (self.root / dotnet_tools.FEED / _ARTIFACT).read_bytes()
        folder = self.root / dotnet_tools.PACKAGES / "csharpier" / "1.4.0"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / _ARTIFACT).write_bytes(payload)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            archive.extractall(folder)
        if self.tamper is not None:
            self.tamper(folder)
        return 0


def _change_restored_package(folder: Path) -> None:
    (folder / _ARTIFACT).write_bytes((folder / _ARTIFACT).read_bytes() + b"\0")


def _change_tool_file(folder: Path) -> None:
    (folder / "tools/net10.0/any/CSharpier.dll").write_bytes(b"other code")


def _add_tool_file(folder: Path) -> None:
    (folder / "tools/net10.0/any/Extra.dll").write_bytes(b"extra")


def test_should_restore_from_the_checked_copy_alone_when_the_package_matches_its_record(
    tmp_path: Path,
) -> None:
    # Given: an offline package whose size and SHA-256 match its dependency-list record
    payload = _package_bytes()
    root, shared = _repository(tmp_path, payload)
    nuget = _NuGet(root)
    # When: setup restores the local tools
    commands = dotnet_tools.restore_local_tools(root, shared, nuget)
    # Then: NuGet ran once, its only source being the feed that holds exactly the checked bytes
    config = (root / dotnet_tools.FEED_CONFIG).read_text(encoding="utf-8")
    feed = root / dotnet_tools.FEED
    assert nuget.calls == [list(dotnet_tools.TOOL_RESTORE)]
    assert commands == {dotnet_tools.TOOL_RESTORE}
    assert "<clear />" in config
    assert config.count("<add ") == 1
    assert 'value="tool-feed"' in config
    assert [path.name for path in feed.iterdir()] == [_ARTIFACT]
    assert (feed / _ARTIFACT).read_bytes() == payload


@pytest.mark.parametrize(
    "offset",
    [
        pytest.param(0, id="first-byte"),
        pytest.param(100, id="inner-byte"),
        pytest.param(-1, id="last-byte"),
    ],
)
def test_should_refuse_before_restoring_when_one_package_byte_changes(
    tmp_path: Path, offset: int
) -> None:
    # Given: the offline package with one byte changed after its review
    root, shared = _repository(tmp_path, _package_bytes())
    offline = shared / dotnet_tools.OFFLINE_FOLDER / _ARTIFACT
    changed = bytearray(offline.read_bytes())
    changed[offset] ^= 0x01
    offline.write_bytes(bytes(changed))
    nuget = _NuGet(root)

    # When: setup restores the local tools
    def operation() -> object:
        return dotnet_tools.restore_local_tools(root, shared, nuget)

    # Then: setup refuses the package before NuGet runs or the feed is written
    with pytest.raises(BuildError, match=re.escape(f"differs from the reviewed {_ARTIFACT}")):
        operation()
    assert nuget.calls == []
    assert not (root / dotnet_tools.FEED).exists()


def test_should_name_the_reviewed_package_when_the_offline_folder_lacks_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an offline folder without the pinned package and no network reachability
    root, shared = _repository(tmp_path, _package_bytes())
    (shared / dotnet_tools.OFFLINE_FOLDER / _ARTIFACT).unlink()
    nuget = _NuGet(root)

    def offline_error(url: str, *, timeout: int) -> object:
        del url, timeout
        raise urllib.error.URLError("offline test")

    monkeypatch.setattr("urllib.request.urlopen", offline_error)

    # When: setup restores the local tools
    def operation() -> object:
        return dotnet_tools.restore_local_tools(root, shared, nuget)

    # Then: setup refuses before NuGet runs and says which exact package to put there
    url = re.escape("https://api.nuget.org/v3-flatcontainer/csharpier/1.4.0/csharpier.1.4.0.nupkg")
    with pytest.raises(BuildError, match=rf"{url} \([0-9]+ bytes, SHA-256 [0-9a-f]{{64}}\)"):
        operation()
    assert nuget.calls == []


def test_should_download_and_verify_package_when_offline_folder_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an empty offline folder and a verified upstream response returning exact bytes
    payload = _package_bytes()
    root, shared = _repository(tmp_path, payload)
    cached = shared / dotnet_tools.OFFLINE_FOLDER / _ARTIFACT
    cached.unlink()
    nuget = _NuGet(root)
    fetched_urls: list[str] = []

    class _Reply(io.BytesIO):
        def __enter__(self) -> _Reply:
            return self

        def __exit__(self, *_args: object) -> None:
            self.close()

    def fake_urlopen(url: str, *, timeout: int) -> _Reply:
        assert timeout > 0
        fetched_urls.append(url)
        return _Reply(payload)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    # When: setup restores the local tools twice (first cold, second cached)
    dotnet_tools.restore_local_tools(root, shared, nuget)
    assert cached.is_file() and cached.read_bytes() == payload

    def forbidden_urlopen(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("cached package must not hit the network")

    monkeypatch.setattr("urllib.request.urlopen", forbidden_urlopen)
    dotnet_tools.restore_local_tools(root, shared, nuget)
    # Then: the cold run downloads once and publishes atomically; the second restore never downloads
    assert len(fetched_urls) == 1
    assert nuget.calls == [list(dotnet_tools.TOOL_RESTORE), list(dotnet_tools.TOOL_RESTORE)]


@pytest.mark.parametrize(
    "tamper_kind",
    [
        pytest.param("wrong-size", id="downloaded-wrong-size"),
        pytest.param("wrong-hash", id="downloaded-wrong-sha256"),
    ],
)
def test_should_refuse_and_leave_no_cached_file_when_downloaded_package_mismatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper_kind: str
) -> None:
    # Given: an empty offline folder and an upstream response with wrong size or wrong digest
    payload = _package_bytes()
    root, shared = _repository(tmp_path, payload)
    cached = shared / dotnet_tools.OFFLINE_FOLDER / _ARTIFACT
    cached.unlink()
    bad_bytes = (
        payload + b"extra" if tamper_kind == "wrong-size" else bytes([payload[0] ^ 1]) + payload[1:]
    )

    class _Reply(io.BytesIO):
        def __enter__(self) -> _Reply:
            return self

        def __exit__(self, *_args: object) -> None:
            self.close()

    monkeypatch.setattr(
        "urllib.request.urlopen", lambda _url, _timeout=None, **_kw: _Reply(bad_bytes)
    )
    nuget = _NuGet(root)
    # When: setup attempts to download and restore the local tool
    # Then: setup refuses before writing to the cache or feed or running NuGet
    with pytest.raises(BuildError, match=re.escape(f"differs from the reviewed {_ARTIFACT}")):
        dotnet_tools.restore_local_tools(root, shared, nuget)
    assert not cached.exists()
    assert not (root / dotnet_tools.FEED).exists()
    assert nuget.calls == []


def test_should_refuse_a_pinned_version_when_it_has_no_reviewed_package(tmp_path: Path) -> None:
    # Given: a tool manifest that pins a CSharpier version the dependency list does not record
    root, shared = _repository(tmp_path, _package_bytes(), pinned="1.5.0")
    nuget = _NuGet(root)

    # When: setup restores the local tools
    def operation() -> object:
        return dotnet_tools.restore_local_tools(root, shared, nuget)

    # Then: setup refuses before NuGet runs
    refusal = "pins csharpier 1.5.0, which has no reviewed package"
    with pytest.raises(BuildError, match=re.escape(refusal)):
        operation()
    assert nuget.calls == []


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        pytest.param(_change_restored_package, "differs from the reviewed", id="package"),
        pytest.param(_change_tool_file, "tool files .* differ", id="changed-tool-file"),
        pytest.param(_add_tool_file, "tool files .* differ", id="extra-tool-file"),
    ],
)
def test_should_refuse_the_restored_tool_when_it_differs_from_the_checked_package(
    tmp_path: Path, tamper: Callable[[Path], None], message: str
) -> None:
    # Given: a restore that leaves other bytes in the package folder than the checked package's
    root, shared = _repository(tmp_path, _package_bytes())
    nuget = _NuGet(root, tamper)

    # When: setup restores the local tools
    def operation() -> object:
        return dotnet_tools.restore_local_tools(root, shared, nuget)

    # Then: setup refuses after the restore and says to delete the package folder
    with pytest.raises(BuildError, match=message) as refused:
        operation()
    assert "delete " in str(refused.value)
    assert len(nuget.calls) == 1


def test_should_record_all_reviewed_csharpier_packages_when_the_repository_is_read() -> None:
    # Given: the repository's dependency list and tool manifest
    document = json.loads((_ROOT / dotnet_tools.DEPENDENCY_LIST).read_text(encoding="utf-8"))
    # When: the reviewed packages and the manifest's pins are read
    reviewed = dotnet_tools.reviewed_packages(document["dotnet_tools"])
    pinned = dotnet_tools.pinned_packages(_ROOT)
    # Then: the pinned CSharpier package is recorded by size/SHA-256 and setup restores 1.4.2
    assert [(package.version, package.byte_count, package.sha256) for package in reviewed] == [
        ("1.4.2", 13_562_903, "a14a8c6b7f3ccf6362e10dc4d6904855d470a11550e43fb7cfd5a9435aa8a6cd"),
    ]
    assert [package.version for package in pinned] == ["1.4.2"]
