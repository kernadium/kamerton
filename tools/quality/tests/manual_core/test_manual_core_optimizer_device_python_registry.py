"""Exact Python source bindings in synthetic registration cuts, not engine activation."""

import json
from pathlib import Path

import pytest
import rfc8785
from kamerton_quality.manual_core._manual_core_scopes import ScopeRegistryError, load_scope_registry
from kamerton_quality.manual_core._manual_core_scopes_native import (
    _arch_engine_id,
    registered_python_optimizer_roles,
)

from tools.quality.tests.manual_core.manual_core_optimizer_device_test_support import _fixture


@pytest.mark.parametrize(
    ("family", "package"),
    (pytest.param("python_iree", "iree", id="iree"), pytest.param("python_jax", "jax", id="jax")),
)
@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("none", id="exact-binding"),
        pytest.param("crossed", id="crossed-engine"),
        pytest.param("namespace", id="extra-compiler-namespace"),
        pytest.param("unbound", id="missing-static-binding"),
    ),
)
def test_should_admit_exact_python_role_when_registration_is_source_bound(
    tmp_path: Path, family: str, package: str, fault: str
) -> None:
    # Given: current policy and one explicit preview engine, never an arbitrary admitted subset.
    root = _fixture(tmp_path / "repo")
    registry_path = root / "spec/engines.json"
    registry = json.loads(registry_path.read_bytes())
    template = registry["engines"][0]
    engine_id = f"python_{package}"
    registry["engines"] = [row for row in registry["engines"] if row["engine_id"] != engine_id]
    registry["engines"].append({**template, "engine_id": engine_id})
    registry["engines"].sort(key=lambda row: row["engine_id"])
    registry_path.write_bytes(rfc8785.dumps(registry))
    arch_path = root / "spec/decisions/ARCH-001.json"
    arch = json.loads(arch_path.read_bytes())
    ports = arch["normative_value"]["optimizer_device_ports"]
    consumer = next(row for row in ports["consumers"] if _arch_engine_id(row) == family)
    consumer.update(
        registered_engine_binding=f"python_{package}",
        source_status="registered_device_optimizer_source_bound_at_admission",
    )
    selected = next(
        row for row in ports["enforcement"]["consumer_path_roles"] if _arch_engine_id(row) == family
    )
    source = f"src/python/{package}/src/kamerton_{package}"
    device_roots = [] if family == "python_iree" else [f"{source}/optimizer/device_program"]
    selected["host_optimizer_selector"] = {"files": [], "roots": [f"{source}/optimizer"]}
    selected["device_program_selector"] = {"files": [], "roots": device_roots}
    selected["adapter_selector"] = {"files": [], "roots": [f"{source}/_internal"]}
    arch_path.write_bytes(rfc8785.dumps(arch))
    exact = next(row for row in registered_python_optimizer_roles(root) if row[0] == family)
    scope_path = root / "spec/manual-core-scopes.json"
    scope = json.loads(scope_path.read_bytes())
    scope_row = next(row for row in scope["optimizer_device_roles"] if row["engine_id"] == family)
    for role in ("host_optimizer", "device_program", "adapter"):
        scope_row[f"{role}_selector"] = selected[f"{role}_selector"]
    bindings = exact[-1]
    assert isinstance(bindings, tuple)
    assert all(isinstance(binding, str) for binding in bindings)
    scope_row["static_program_bindings"] = list(bindings)
    if fault == "crossed":
        consumer["registered_engine_binding"] = "python_triton"
    elif fault == "namespace":
        selected["device_permitted_compiler_namespaces"].append("jax.jit")
    elif fault == "unbound":
        if scope_row["static_program_bindings"]:
            scope_row["static_program_bindings"].pop()
        else:
            scope_row["static_program_bindings"].append(
                f"{source}/optimizer/device_program/extra.py"
            )
    arch_path.write_bytes(rfc8785.dumps(arch))
    scope_path.write_bytes(rfc8785.dumps(scope))
    # When: the existing exact registry reader authenticates the proposed current source cut.
    # Then: crossed identities, permission growth and partial bindings are refused.
    if fault != "none":
        with pytest.raises(ScopeRegistryError):
            load_scope_registry(root)
    else:
        loaded = next(
            row
            for row in load_scope_registry(root).optimizer_device_roles
            if row.engine_id == family
        )
        assert loaded.static_program_bindings == exact[-1]
        assert loaded.device_permitted_compiler_namespaces == exact[8]
