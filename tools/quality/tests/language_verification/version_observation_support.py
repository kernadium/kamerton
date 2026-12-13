"""Metadata-only host seams; no compiler, SDK runtime or native child is launched."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from kamerton_quality.development import development_runtime as runtime
from kamerton_quality.duplication_rules import duplication_tools


def install_metadata_hosts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    hosts = tmp_path / "hosts"
    hosts.mkdir()
    for name in ("cmake", "julia", "java", "unmapped-host", "make", "mojo"):
        (hosts / name).symlink_to(sys.executable)

    def probe(_root: Path, argv: tuple[str, ...]) -> str:
        calls.append(Path(argv[0]).name)
        return "observed-version"

    monkeypatch.setattr(runtime, "_probe", probe)
    monkeypatch.setattr("shutil.which", lambda name: str(hosts / Path(name).name))
    monkeypatch.setattr(
        duplication_tools, "selected_tools", lambda _root: SimpleNamespace(cpd=("java",))
    )
    return calls


def install_shared_observations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "_registered_commands", lambda *_args: ())
    monkeypatch.setattr(runtime, "_tools_and_python", lambda *_args: {"python": "observed-python"})
    monkeypatch.setattr(runtime, "_gpu_identity", lambda: "observed-driver-firmware")
    monkeypatch.setattr(runtime, "_system_packages", lambda _root: "observed-rpm-census")
    monkeypatch.setattr(runtime, "_rocm_version", lambda _root: "observed-rocm-census")
