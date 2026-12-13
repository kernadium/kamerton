"""Complete fixture installs in a test-owned shared tools place, reached through locators."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path

import pytest
from kamerton_build import shared_tools

ROOT = Path(__file__).resolve().parents[4]
TRITON_LOCK = "requirements/python_triton-rocm-runtime.lock.txt"


def use_fixture_git_lookup(monkeypatch: pytest.MonkeyPatch, host: Path) -> None:
    """Select the genuine prepared Git host without reopening the child's closed PATH."""
    original = shutil.which

    def which(
        cmd: str | bytes,
        mode: int = os.F_OK | os.X_OK,
        path: str | os.PathLike[str] | None = None,
    ) -> str | bytes | None:
        if isinstance(cmd, bytes):
            return os.fsencode(host) if cmd == b"git" else original(cmd, mode=mode, path=path)
        return str(host) if cmd == "git" else original(cmd, mode=mode, path=path)

    monkeypatch.setattr(shutil, "which", which)


def use_fixture_shared_root(monkeypatch: pytest.MonkeyPatch, root: Path) -> Path:
    """A shared tools place beside the test's work folder, never the machine's real one."""
    shared = root.parent / f"{root.name}-shared-tools"
    monkeypatch.setattr(shared_tools, "SHARED_TOOLS_ROOT", shared)
    return shared


def install_fixture(
    root: Path, locator: str, install: shared_tools.Install, files: Mapping[str, bytes | Path]
) -> Path:
    """Create one complete fixture install of the given files or links, and link it."""

    def create(folder: Path) -> None:
        for relative, content in files.items():
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, Path):
                path.symlink_to(content)
            else:
                path.write_bytes(content)

    folder = shared_tools.ensure(install, create, lambda _folder: None)
    return shared_tools.link(root, locator, folder)


def copy_julia_setup_inputs(root: Path) -> None:
    """Copy project locks and the CPU artifact selector, without replacing the registry."""
    for project in shared_tools.julia_projects(ROOT):
        for name in ("Project.toml", "Manifest.toml", "LocalPreferences.toml"):
            if (ROOT / project / name).exists():
                (root / project).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / project / name, root / project / name)
    helper = Path(shared_tools.JULIA_CPU_ARTIFACT_HELPER)
    (root / helper).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / helper, root / helper)


def julia_checkout(root: Path) -> None:
    """The checkout's registry and the inputs of its Julia setup."""
    copy_julia_setup_inputs(root)
    (root / "spec").mkdir()
    shutil.copyfile(ROOT / "spec/quality-gates.json", root / "spec/quality-gates.json")


def copy_python_pins(root: Path, *locks: str) -> None:
    """The checkout's CPython pin, Torch lock and named hash locks, as their real bytes."""
    for relative in (".python-version", "pylock.toml", *locks):
        target = root / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)


def standalone_triton_checkout(root: Path) -> Path:
    """The real registries, pins and locks, with a test-owned standalone Triton activation."""
    for relative in ("spec/quality-gates.json", "spec/engines.json"):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, root / relative)
    copy_python_pins(root, shared_tools.QUALITY_LOCK, TRITON_LOCK)
    path = root / "spec/quality-gates.json"
    document = json.loads(path.read_text())
    row = next(row for row in document["components"] if row["component_id"] == "python_triton")
    row["development"].update(route="mixed", runtime_lock=TRITON_LOCK)
    path.write_text(json.dumps(document))
    return root


def quality_environment(
    monkeypatch: pytest.MonkeyPatch, root: Path, interpreter: Path | None = None
) -> Path:
    """A fixture install behind `.venv` for the checkout's real quality lock inputs.

    Its interpreter is a placeholder file, or a link to `interpreter` when one is given.
    """
    copy_python_pins(root, shared_tools.QUALITY_LOCK)
    use_fixture_shared_root(monkeypatch, root)
    install = shared_tools.Install(
        "python-quality",
        shared_tools.python_lock_inputs(root, shared_tools.QUALITY_LOCK),
        {"python": "fixture"},
    )
    python = b"not executed" if interpreter is None else interpreter
    locator = install_fixture(
        root, shared_tools.QUALITY_ENVIRONMENT, install, {"bin/python": python}
    )
    return locator / "bin/python"
