"""Serial Rust registration binds the same exact native optimizer roles in both readers."""

import json
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from kamerton_quality.manual_core import manual_core_mutations
from kamerton_quality.manual_core._manual_core_scopes import ScopeRegistryError, load_scope_registry
from kamerton_quality.manual_core._manual_core_scopes_native import (
    NATIVE_OPTIMIZER_ROLES,
    _arch_engine_id,
)

_ROOT = Path(__file__).resolve().parents[4]


def _role(row: tuple[object, ...]) -> dict[str, object]:
    return {
        "engine_id": row[0],
        "projection_id": row[1],
        "host_optimizer_selector": {"files": row[2], "roots": row[3]},
        "device_program_selector": {"files": row[4], "roots": row[5]},
        "adapter_selector": {"files": row[6], "roots": row[7]},
        "device_permitted_compiler_namespaces": row[8],
        "host_forbidden_namespaces": row[9],
        "static_program_bindings": row[10],
    }


def _write(root: Path, name: str, document: object) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(rfc8785.dumps(cast(Any, document)))


def _fixture(root: Path, include_burn: bool) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name in ("spec/manual-core-scopes.json", "spec/manual-core-exceptions.json"):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((_ROOT / name).read_bytes())
    manual_core_mutations._copy_engine_documents(_ROOT, root)
    engines = json.loads((_ROOT / "spec/engines.json").read_bytes())
    added = ("rust_cubecl", "rust_burn") if include_burn else ("rust_cubecl",)
    engines["engines"] = [
        row
        for row in engines["engines"]
        if row["engine_id"] not in {"rust_cubecl", "rust_burn"} or row["engine_id"] in added
    ]
    engines["engines"].sort(key=lambda row: row["engine_id"])
    _write(root, "spec/engines.json", engines)
    scopes = json.loads((root / "spec/manual-core-scopes.json").read_bytes())
    native = NATIVE_OPTIMIZER_ROLES if include_burn else NATIVE_OPTIMIZER_ROLES[:1]
    retained = [
        row
        for row in scopes["optimizer_device_roles"]
        if row["engine_id"] not in {"rust_cubecl", "rust_burn"}
    ]
    scopes["optimizer_device_roles"] = sorted(
        [*map(_role, native), *retained], key=lambda row: row["engine_id"]
    )
    _write(root, "spec/manual-core-scopes.json", scopes)
    arch = json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    ports = arch["normative_value"]["optimizer_device_ports"]
    for expected, engine in zip(native, added, strict=True):
        row = next(
            row
            for row in ports["enforcement"]["consumer_path_roles"]
            if _arch_engine_id(row) == expected[0]
        )
        role = _role(expected)
        role.pop("static_program_bindings")
        role.pop("engine_id")
        row.update(role)
        consumer = next(row for row in ports["consumers"] if _arch_engine_id(row) == expected[0])
        consumer["registered_engine_binding"] = engine
        consumer["compiler_language_imports"] = expected[8]
    _write(root, "spec/decisions/ARCH-001.json", arch)
    for engine in added:
        source_root = _ROOT / f"src/rust/{engine.removeprefix('rust_')}/src"
        for source in source_root.rglob("*.rs"):
            target = root / source.relative_to(_ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
    return root


@pytest.mark.parametrize("include_burn", (False, True), ids=("cubecl-only", "cubecl-and-burn"))
def test_should_bind_exact_native_roles_when_the_serial_cut_is_selected(
    tmp_path: Path, include_burn: bool
) -> None:
    # Given: matching test-selected engine, ARCH and scope rows; no installed files change.
    root = _fixture(tmp_path, include_burn)
    # When: the existing scope reader joins those denominators.
    roles = load_scope_registry(root).optimizer_device_roles
    # Then: exact native roles join all retained current consumers in family order.
    assert tuple(role.engine_id for role in roles) == (
        "cpp_hip",
        "cpp_kokkos",
        "julia",
        "mojo",
        "python_iree",
        "python_jax",
        "python_triton",
        *(("rust_burn",) if include_burn else ()),
        "rust_cubecl",
    )
    assert tuple(role.engine_id for role in roles if role.projection_id == "rust") == (
        *(("rust_burn",) if include_burn else ()),
        "rust_cubecl",
    )


@pytest.mark.parametrize(
    "field",
    ("registered_engine_binding", "projection_id", "compiler_language_imports"),
    ids=("engine-binding", "projection", "compiler-imports"),
)
def test_should_refuse_consumer_binding_when_one_identity_field_is_crossed(
    tmp_path: Path, field: str
) -> None:
    # Given: source-bound engine/ARCH/scope fixture identities for the selected native cut.
    root = _fixture(tmp_path, True)
    arch = json.loads((root / "spec/decisions/ARCH-001.json").read_bytes())
    row = next(
        row
        for row in arch["normative_value"]["optimizer_device_ports"]["consumers"]
        if _arch_engine_id(row) == "rust_burn"
    )
    row[field] = [] if field == "compiler_language_imports" else "wrong"
    _write(root, "spec/decisions/ARCH-001.json", arch)
    # When: the reader checks the crossed engine, projection or compiler identity.
    # Then: the exact existing source-binding rule refuses the crossed field.
    with pytest.raises(
        ScopeRegistryError, match=r"MCORE_SCOPE_BINDING.*rust_burn ARCH identity/selectors differ"
    ):
        load_scope_registry(root)


def test_should_refuse_a_native_scope_row_when_its_registered_identity_is_absent(
    tmp_path: Path,
) -> None:
    # Given: a selected CubeCL fixture whose source role remains present.
    root = _fixture(tmp_path, False)
    registry = json.loads((root / "spec/engines.json").read_bytes())
    registry["engines"] = [row for row in registry["engines"] if row["engine_id"] != "rust_cubecl"]
    _write(root, "spec/engines.json", registry)
    # When: the same reader resolves roles without that engine identity.
    # Then: the exact registered denominator rule refuses the orphan role.
    with pytest.raises(ScopeRegistryError, match=r"MCORE_SCOPE_SCHEMA.*exact registered"):
        load_scope_registry(root)


def test_should_refuse_a_program_selector_when_only_the_arch_side_changes(tmp_path: Path) -> None:
    # Given: identical native engine, ARCH and scope source selectors.
    root = _fixture(tmp_path, True)
    arch = json.loads((root / "spec/decisions/ARCH-001.json").read_bytes())
    rows = arch["normative_value"]["optimizer_device_ports"]["enforcement"]["consumer_path_roles"]
    row = next(row for row in rows if _arch_engine_id(row) == "rust_burn")
    row["device_program_selector"]["roots"] = []
    _write(root, "spec/decisions/ARCH-001.json", arch)
    # When: the existing reader sees only the ARCH program-root change.
    # Then: mismatched source selectors fail the existing binding rule.
    with pytest.raises(
        ScopeRegistryError, match=r"MCORE_SCOPE_BINDING.*rust_burn ARCH identity/selectors differ"
    ):
        load_scope_registry(root)


@pytest.mark.parametrize("include_julia", (False, True), ids=("without-julia", "with-julia"))
@pytest.mark.parametrize(
    "mutation",
    sorted(
        value
        for value in sorted(manual_core_mutations.MUTATION_IDS)
        if value.startswith("MCORE_OPTIMIZER_DEVICE_")
    ),
    ids=("host-import", "policy-leak", "program-cycle", "scope"),
)
def test_should_preserve_registered_role_census_when_native_mutation_fixtures_are_copied(
    tmp_path: Path, include_julia: bool, mutation: str
) -> None:
    # Given: actual fixture engine/ARCH/scope identities for both Rust consumers and optional Julia.
    root = _fixture(tmp_path / "source", True)
    if not include_julia:
        engines = json.loads((root / "spec/engines.json").read_bytes())
        engines["engines"] = [row for row in engines["engines"] if row["engine_id"] != "julia"]
        _write(root, "spec/engines.json", engines)
        scopes = json.loads((root / "spec/manual-core-scopes.json").read_bytes())
        scopes["optimizer_device_roles"] = [
            row for row in scopes["optimizer_device_roles"] if row["engine_id"] != "julia"
        ]
        _write(root, "spec/manual-core-scopes.json", scopes)
    else:
        julia_role = next(
            role
            for role in load_scope_registry(_ROOT).optimizer_device_roles
            if role.engine_id == "julia"
        )
        for path in julia_role.explicit_source_files:
            manual_core_mutations._copy_native_source(_ROOT, root, _ROOT / path)
    fixture = tmp_path / "mutation"
    fixture.mkdir()
    # When: the real existing mutation entry copies authority and scans each selected consumer.
    observed = manual_core_mutations.run_mutation(root, mutation, fixture)
    # Then: the exact rule fires and copied fixtures retain the complete actual role census.
    assert observed == mutation
    original = load_scope_registry(root).optimizer_device_roles
    for policy in fixture.rglob("manual-core-scopes.json"):
        assert load_scope_registry(policy.parents[1]).optimizer_device_roles == original
