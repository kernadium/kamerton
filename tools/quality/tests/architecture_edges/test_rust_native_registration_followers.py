"""Native Rust registration joins of the existing component and architecture readers."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import rfc8785
from kamerton_quality import gate_registry
from kamerton_quality.coverage_core import coverage_architecture
from kamerton_quality.manual_core import manual_core_mutations

_ROOT = Path(__file__).resolve().parents[4]
_FOLLOWING_ENGINES = {
    "rust_cubecl",
    "rust_burn",
    "rust_optimized",
    "julia",
    "python_jax",
    "python_iree",
}


def _native_registry(root: Path, native: tuple[str, ...]) -> None:
    registry = json.loads((_ROOT / "spec/engines.json").read_bytes())
    registry["engines"] = [
        row
        for row in registry["engines"]
        if row["engine_id"] not in _FOLLOWING_ENGINES or row["engine_id"] in native
    ]
    registry["engines"].sort(key=lambda row: row["engine_id"])
    (root / "spec/engines.json").write_text(json.dumps(registry), encoding="utf-8")
    manual_core_mutations._copy_engine_documents(_ROOT, root)


def _composition(root: Path, native: tuple[str, ...]) -> Path:
    document = json.loads((_ROOT / "spec/quality-gates.json").read_bytes())
    components = [
        row for row in document["components"] if row["component_id"] not in _FOLLOWING_ENGINES
    ]
    document["components"] = components
    template = next(row for row in components if row["component_id"] == "rust_educational")
    for engine_id in native:
        component = copy.deepcopy(template)
        component["component_id"] = engine_id
        components.append(component)
    components.sort(key=lambda row: row["component_id"])
    (root / "spec").mkdir()
    _native_registry(root, native)
    python_layout = _ROOT / "spec/python-package-layout.json"
    if python_layout.is_file():
        (root / "spec/python-package-layout.json").write_bytes(python_layout.read_bytes())
    path = root / "spec/quality-gates.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "native", [("rust_cubecl",), ("rust_cubecl", "rust_burn")], ids=["rust_cubecl", "rust_burn"]
)
def test_should_require_one_component_per_registered_native_engine_when_the_cut_is_composed(
    tmp_path: Path,
    native: tuple[str, ...],
) -> None:
    # Given: the exact test-selected serial registry and its matching source-component rows.
    path = _composition(tmp_path, native)
    # When: the existing strict byte/component reader evaluates that prospective composition.
    components = gate_registry.validate_quality_registry(path, tmp_path)
    # Then: both engines map to their actual Cargo workspace; no command execution is implied.
    by_id = {component.component_id: component.path for component in components}
    assert all(by_id[engine_id] == Path("src/rust") for engine_id in native)


def test_should_refuse_an_unregistered_native_component_when_its_bytes_are_selected(
    tmp_path: Path,
) -> None:
    # Given: an otherwise authenticated CubeCL component without its required registry identity.
    path = _composition(tmp_path, ("rust_cubecl",))
    registry_path = tmp_path / "spec/engines.json"
    registry = json.loads(registry_path.read_bytes())
    registry["engines"] = [row for row in registry["engines"] if row["engine_id"] != "rust_cubecl"]
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    # When: the existing component census binds only actual registered identities.
    # Then: a future engine row cannot activate itself through a selected file hash alone.
    with pytest.raises(gate_registry.RegistryError, match="aggregate component or engine census"):
        gate_registry.validate_quality_registry(path, tmp_path)


@pytest.mark.parametrize("projection", ["rust", "python"], ids=["rust", "python"])
def test_should_bind_the_rust_projection_only_when_each_native_engine_has_its_designation(
    tmp_path: Path,
    projection: str,
) -> None:
    # Given: the whole prospective Rust cut shares one architecture package-layout projection.
    decision = json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    decision["normative_value"]["architecture_conformance_artifacts"] = [
        {"projection_id": projection, "path": "spec/layout.json"}
    ]
    (tmp_path / "spec/decisions").mkdir(parents=True)
    (tmp_path / "spec/decisions/ARCH-001.json").write_bytes(rfc8785.dumps(decision))
    (tmp_path / "spec/layout.json").write_bytes(b"{}")
    engines = ("rust_burn", "rust_cubecl", "rust_educational")
    # When: the existing run-start binding checks the registered projection denominator.
    if projection != "rust":
        with pytest.raises(
            coverage_architecture.ArchitectureDesignationError,
            match="architecture-conformance projection denominator differs",
        ):
            coverage_architecture.resolve_architecture_binding(tmp_path, engines)
    else:
        binding = coverage_architecture.resolve_architecture_binding(tmp_path, engines)
        # Then: three consuming binaries bind one retained layout, never three owner votes.
        assert binding is not None
        assert len(binding.artifacts) == 1
        assert binding.artifacts[0]["projection_id"] == "rust"
