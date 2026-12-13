"""Small source-only front-door fixtures; never native execution evidence."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from kamerton_build import doctor
from kamerton_build.generate import copied_products, products
from kamerton_build.registry import Registry

ROOT = Path(__file__).resolve().parents[4]
PINS = (
    ".python-version",
    "global.json",
    "src/rust/rust-toolchain.toml",
    "src/julia/Kamerton/Project.toml",
    "src/mojo/Makefile",
    "src/cpp/hip/CMakeLists.txt",
)


def repository(path: Path) -> Registry:
    files = (
        "spec/quality-gates.json",
        "spec/development-verification.json",
        "spec/engines.json",
        "spec/source-ownership.json",
        "spec/rust-package-layout.json",
        "canonical-reference/src/kamerton_canonical/optimizer/state_persistence/_codebook_data.py",
        "canonical-reference/tests/fixtures/strict_math/strict-math-kats.json",
        *PINS,
    )
    for relative in files:
        destination = path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    registry = Registry.load(path)
    for row in registry.components:
        (path / row["path"]).mkdir(parents=True, exist_ok=True)
    for relative, body in {**products(registry), **copied_products(path)}.items():
        destination = path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(body)
        if relative == "kamerton":
            destination.chmod(0o755)
    return registry


def change_registry(path: Path, field: str, value: object) -> None:
    registry = path / "spec/quality-gates.json"
    document = json.loads(registry.read_text())
    document["frontdoor"][field] = value
    registry.write_text(json.dumps(document))


def matching_probe_output(requirement: str) -> str:
    """Return a concrete observed version string satisfying an explicit registry predicate."""
    raw = requirement.strip()
    if raw.startswith("=="):
        target = raw[2:].strip()
        return f"{target[:-2]}.10" if target.endswith(".*") else target
    if raw.startswith(">="):
        lower = raw[2:].split(",", 1)[0].strip()
        return lower if "." in lower else f"{lower}.0.0"
    return raw


def matching_tool_versions(registry: Registry) -> dict[str, str]:
    """Collect matching synthetic outputs for every supporting tool in the frontdoor registry."""
    versions: dict[str, str] = {}
    for metadata in registry.configuration["families"].values():
        for tool, requirement in metadata.get("tool_versions", {}).items():
            versions[tool] = f"{tool} version {matching_probe_output(requirement)}"
    return versions


def stub_cpp_doctor_probes(
    monkeypatch: pytest.MonkeyPatch,
    registry: Registry,
    *,
    override_tool: str | None = None,
    override_output: str | None = None,
    fallback_output: str | None = None,
) -> None:
    """Stub native C++ doctor probes at the standard ROCm location without spawning tools."""
    monkeypatch.delenv("ROCM_PATH", raising=False)
    tool_versions = matching_tool_versions(registry)

    def probe(argv: list[str], _root: str) -> tuple[bool, str]:
        if override_tool is not None and argv[0] == override_tool:
            assert override_output is not None
            return True, override_output
        if argv[0] in tool_versions:
            return True, tool_versions[argv[0]]
        if fallback_output is not None:
            return True, fallback_output
        if argv[0] == "cmake":
            return True, f"cmake version {registry.version('cpp')}"
        return True, f"Python {registry.version('python')}.10"

    monkeypatch.setattr(doctor, "_probe", probe)
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
