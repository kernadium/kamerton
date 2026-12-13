"""A work folder's input census binds a shared-tools locator by the install it names."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_build import shared_tools
from kamerton_quality.development import development_selection as selection
from kamerton_quality.gate_registry import QualityComponent, RegistryError, SourceBudgets

from tools.quality.tests.shared_tools.shared_tools_support import (
    install_fixture,
    use_fixture_shared_root,
)

_COMPONENTS = (
    QualityComponent(
        "quality_tools", "interpreted", Path("tools/quality"), {}, SourceBudgets(450, 80, 300, 10)
    ),
)
_OWNERS = frozenset({"quality_tools"})
_IDENTITY = selection.RuntimeIdentity("sha256:" + "1" * 64, {"python": "host"}, "kernel", "gpu")


def _work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A work folder with one consumed source file and a census that also lists `.venv`."""
    root = tmp_path / "work"
    (root / "tools/quality").mkdir(parents=True)
    (root / "tools/quality/check.py").write_text("print('check')\n")
    use_fixture_shared_root(monkeypatch, root)
    monkeypatch.setattr(selection, "_git", lambda *_args: ("tools/quality/check.py",))
    monkeypatch.setattr(selection, "_untracked", lambda _root: (".venv",))
    return root


def _install(root: Path, version: bytes) -> str:
    install = shared_tools.Install("python-quality", {"lock": version.decode()}, {})
    install_fixture(root, ".venv", install, {"bin/python": version})
    return str(install.record()["digest"])


def test_should_bind_the_named_install_when_an_input_is_a_shared_tools_locator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: `.venv` is a locator to one complete install in the shared place.
    root = _work(tmp_path, monkeypatch)
    digest = _install(root, b"first")
    # When: the census hashes the consumed inputs, then the locator moves to another install.
    before = selection.component_input_digests(root, _COMPONENTS, _OWNERS, _IDENTITY)
    (root / ".venv").unlink()
    other = _install(root, b"second")
    after = selection.component_input_digests(root, _COMPONENTS, _OWNERS, _IDENTITY)
    # Then: the locator is bound by the install it names, and another install changes the digest.
    assert shared_tools.install_digest(root / ".venv") == other != digest
    assert before[".venv"] != after[".venv"]
    assert before["tools/quality/check.py"] == after["tools/quality/check.py"]


@pytest.mark.parametrize(
    "target",
    (
        pytest.param("outside", id="link-outside-the-shared-place"),
        pytest.param("unrecorded", id="incomplete-install-without-its-record"),
        pytest.param("renamed", id="install-folder-not-named-by-its-digest"),
    ),
)
def test_should_refuse_the_census_when_a_link_names_no_complete_shared_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    # Given: `.venv` is a link that does not name a complete, correctly named install.
    root = _work(tmp_path, monkeypatch)
    _install(root, b"first")
    folder = (root / ".venv").readlink()
    (root / ".venv").unlink()
    if target == "outside":
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        (root / ".venv").symlink_to(elsewhere, target_is_directory=True)
    elif target == "unrecorded":
        (folder / shared_tools.RECORD_NAME).unlink()
        (root / ".venv").symlink_to(folder, target_is_directory=True)
    else:
        renamed = folder.with_name("0" * 32)
        folder.rename(renamed)
        (root / ".venv").symlink_to(renamed, target_is_directory=True)
    # When: the census hashes the consumed inputs.
    # Then: the link is refused as before; only a complete shared install is accepted.
    assert shared_tools.install_digest(root / ".venv") is None
    with pytest.raises(RegistryError, match=r"component input is not a regular file: \.venv$"):
        selection.component_input_digests(root, _COMPONENTS, _OWNERS, _IDENTITY)
