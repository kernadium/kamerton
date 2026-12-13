"""Focused controls for ARCH-001 Python optimizer-device source roles."""

import json
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any, cast

import pytest
import rfc8785
from kamerton_quality.manual_core import manual_core_mutations
from kamerton_quality.manual_core._manual_core_scopes import (
    ScopeRegistryError,
    SourceSelector,
    load_scope_registry,
)
from kamerton_quality.manual_core._manual_core_scopes_native import _arch_engine_id
from kamerton_quality.manual_core.manual_core import check_manual_core
from kamerton_quality.manual_core.manual_core_optimizer_device import (
    optimizer_device_python_findings,
)

from tools.quality.tests.manual_core.manual_core_optimizer_device_test_support import (
    _fixture,
    _write_source,
    assert_optimizer_device_role_roots,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_SCOPE_PATH = Path("spec/manual-core-scopes.json")
_EXCEPTION_PATH = Path("spec/manual-core-exceptions.json")
_HOST_ROOT = Path("src/python/triton/src/kamerton_triton/optimizer")
_DEVICE_ROOT = _HOST_ROOT / "device_program"
_OPTIMIZER_DEVICE_MUTATION_COUNT = 4
_OPTIMIZER_DEVICE_FAMILY_IDS = (
    "cpp_hip",
    "cpp_kokkos",
    "julia",
    "mojo",
    "python_iree",
    "python_jax",
    "python_triton",
    "rust_burn",
    "rust_cubecl",
)


def _rule_ids(root: Path) -> tuple[str, ...]:
    return tuple(finding.rule_id for finding in check_manual_core(root).findings)


def test_should_authenticate_all_exact_roles_when_scope_registry_is_loaded() -> None:
    # Given: the RFC8785 v1 manual-core scope registry
    expected_namespaces = ("triton.jit", "triton.language")
    # When: its optimizer-device role is authenticated
    registry = load_scope_registry(_REPOSITORY_ROOT)
    role = next(
        role for role in registry.optimizer_device_roles if role.engine_id == "python_triton"
    )
    # Then: all registered consumers retain their exact projection-specific roles
    assert (
        tuple(item.engine_id for item in registry.optimizer_device_roles)
        == _OPTIMIZER_DEVICE_FAMILY_IDS
    )
    assert (role.engine_id, role.projection_id) == ("python_triton", "python")
    assert_optimizer_device_role_roots(
        role,
        host_root=_HOST_ROOT,
        device_root=_DEVICE_ROOT,
        adapter_root=Path("src/python/triton/src/kamerton_triton/_internal"),
    )
    assert role.device_permitted_compiler_namespaces == expected_namespaces
    assert role.static_program_bindings == (
        (_DEVICE_ROOT / "codebook_data.py").as_posix(),
        (_DEVICE_ROOT / "programs.py").as_posix(),
        (_DEVICE_ROOT / "reset_programs.py").as_posix(),
    )


@pytest.mark.parametrize("family_id", ("python_iree", "python_jax"), ids=["iree", "jax"])
def test_should_match_approved_selectors_when_additional_python_role_is_loaded(
    family_id: str,
) -> None:
    # Given: the approved ARCH-001 optimizer-device row, independent of the runtime scope registry
    decision = json.loads((_REPOSITORY_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    rows = decision["normative_value"]["optimizer_device_ports"]["enforcement"][
        "consumer_path_roles"
    ]
    expected = next(row for row in rows if _arch_engine_id(row) == family_id)
    # When: the existing registry authenticates the additional consumer
    role = next(
        item
        for item in load_scope_registry(_REPOSITORY_ROOT).optimizer_device_roles
        if item.engine_id == family_id
    )
    # Then: no selector or compiler permission is invented by the integration
    for name in ("host_optimizer_selector", "device_program_selector", "adapter_selector"):
        selector = getattr(role, name)
        assert [str(path) for path in selector.files] == expected[name]["files"]
        assert [str(path) for path in selector.roots] == expected[name]["roots"]
    assert role.projection_id == expected["projection_id"]
    assert (
        list(role.device_permitted_compiler_namespaces)
        == expected["device_permitted_compiler_namespaces"]
    )
    assert list(role.host_forbidden_namespaces) == expected["host_forbidden_namespaces"]
    if family_id == "python_iree":
        assert expected["device_program_selector"]["roots"] == []
        assert expected["required_source_mutations"] == [
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
        ]
        assert role.static_program_bindings == ()
    else:
        names = ("__init__", "codebook_data", "programs", "reset_programs")
        program_root = expected["device_program_selector"]["roots"][0]
        assert role.static_program_bindings == tuple(f"{program_root}/{name}.py" for name in names)


@pytest.mark.parametrize(
    ("family_id", "kind", "source", "rule"),
    (
        ("python_iree", "unassigned", "pass\n", "MCORE_OPTIMIZER_DEVICE_SCOPE"),
        (
            "python_iree",
            "host",
            "import iree.runtime as runtime\n",
            "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
        ),
        ("python_jax", "unassigned", "pass\n", "MCORE_OPTIMIZER_DEVICE_SCOPE"),
        ("python_jax", "host", "import jax as runtime\n", "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT"),
        (
            "python_jax",
            "program",
            "from torch.optim import AdamW\n",
            "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
        ),
        (
            "python_jax",
            "program",
            "from .._internal import adapter\n",
            "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
        ),
    ),
    ids=[
        "iree-unassigned",
        "iree-host-import",
        "jax-unassigned",
        "jax-host-import",
        "jax-policy-leak",
        "jax-adapter-cycle",
    ],
)
def test_should_fire_existing_rule_when_additional_consumer_boundary_is_crossed(
    tmp_path: Path,
    family_id: str,
    kind: str,
    source: str,
    rule: str,
) -> None:
    # Given: one isolated violation under either the JAX or the separate IREE source root
    root = _fixture((tmp_path / "repo").resolve())
    role = next(
        item
        for item in load_scope_registry(root).optimizer_device_roles
        if item.engine_id == family_id
    )
    if kind == "unassigned":
        parent = "src/iree" if family_id == "python_iree" else "src/python"
        path = Path(parent) / "unassigned/optimizer/device_program/update.py"
    elif kind == "host":
        path = Path(role.host_optimizer_selector.roots[0]) / "state.py"
    else:
        path = Path(role.device_program_selector.roots[0]) / "update.py"
    _write_source(root, path, source)
    # When: the same top-level gate discovers and classifies the source
    observed = _rule_ids(root)
    # Then: the existing rule fires; IREE is not silently excluded from the Python scan
    assert observed == (rule,)


@pytest.mark.parametrize(
    ("family_id", "source", "expected"),
    (
        ("python_jax", "from jax import numpy as jnp\nVALUE = jnp.float32\n", ()),
        ("python_jax", "import jax\nCOMPILE = jax.jit\n", ("MCORE_OPTIMIZER_DEVICE_SCOPE",)),
        ("python_jax", "import triton\n", ("MCORE_OPTIMIZER_DEVICE_SCOPE",)),
        ("python_iree", "import triton\n", ("MCORE_OPTIMIZER_DEVICE_SCOPE",)),
        ("python_iree", "import iree.runtime\n", ("MCORE_OPTIMIZER_DEVICE_SCOPE",)),
        ("python_iree", "SIGNATURE = 'module {}'\n", ()),
    ),
    ids=["jax-value", "jax-jit", "jax-triton", "iree-triton", "iree-runtime", "iree-literal"],
)
def test_should_use_consumer_compiler_permissions_when_program_source_is_checked(
    tmp_path: Path,
    family_id: str,
    source: str,
    expected: tuple[str, ...],
) -> None:
    # Given: a directly tested static program binding, not an activated registry entry
    root = _fixture((tmp_path / "repo").resolve())
    role = next(
        item
        for item in load_scope_registry(root).optimizer_device_roles
        if item.engine_id == family_id
    )
    program_root = (
        role.device_program_selector.roots[0]
        if role.device_program_selector.roots
        else PurePosixPath("src/python/iree/src/kamerton_iree/optimizer/device_program")
    )
    relative = program_root / "update.py"
    _write_source(root, Path(relative), source)
    role = replace(
        role,
        device_program_selector=SourceSelector((), (program_root,)),
        static_program_bindings=(relative.as_posix(),),
    )
    # When: the same visitor applies this consumer's already-approved compiler namespaces
    findings = optimizer_device_python_findings(root, (root / relative,), (role,))
    # Then: JAX cannot borrow Triton permission and IREE receives no compiler import exception
    assert tuple(finding.rule_id for finding in findings) == expected


def test_should_pass_when_python_triton_host_and_adapter_use_their_exact_permissions(
    tmp_path: Path,
) -> None:
    # Given: backend-free host source and adapter source using only backend allocation
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, _HOST_ROOT / "state.py", "from dataclasses import dataclass\n")
    _write_source(
        root,
        Path("src/python/triton/src/kamerton_triton/_internal/torch_backend.py"),
        "import torch\n\ndef allocate():\n    return torch.empty((1,), device='cuda')\n",
    )
    # When: the existing manual-core gate scans all Python source
    result = check_manual_core(root)
    # Then: backend allocation and backend-free host state remain separated
    assert result.status == "passed"
    assert result.findings == ()


def test_should_allow_local_optimizer_ports_when_jax_source_imports_them(tmp_path: Path) -> None:
    # Given: an python_jax adapter importing its own backend-free parameter-state ports
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(
        root,
        Path("src/python/jax/src/kamerton_jax/_internal/state.py"),
        "from kamerton_jax.optimizer.ports import ParameterState\n",
    )
    # When: both the JAX exception and optimizer-device boundary checks run
    result = check_manual_core(root)
    # Then: a project-owned optimizer is not mistaken for a vendor optimizer
    assert result.status == "passed"
    assert result.findings == ()


def test_should_refuse_when_device_program_has_no_static_binding(tmp_path: Path) -> None:
    # Given: otherwise lawful Triton compiler source without a registered program path
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(
        root,
        _DEVICE_ROOT / "update.py",
        "import triton\nimport triton.language as tl\n\n"
        "@triton.jit\ndef update(value):\n    return tl.load(value)\n",
    )
    # When: the prospective device-program role is scanned before python_triton implementation
    observed = _rule_ids(root)
    # Then: no compiler unit receives source permission without an exact static binding
    assert observed == ("MCORE_OPTIMIZER_DEVICE_SCOPE",)


@pytest.mark.parametrize(
    "source",
    (
        pytest.param(
            "from kamerton_triton._internal import torch_backend\n",
            id="absolute-adapter-import",
        ),
        pytest.param(
            "from .._internal import torch_backend\n",
            id="relative-adapter-import",
        ),
    ),
)
def test_should_refuse_when_host_optimizer_imports_backend_adapter(
    tmp_path: Path, source: str
) -> None:
    # Given: host optimizer source importing the backend adapter through a local package path
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, _HOST_ROOT / "state.py", source)
    # When: the authenticated optimizer-device source roles are scanned
    observed = _rule_ids(root)
    # Then: the adapter cannot launder its vendor-runtime permission into host state code
    assert observed == ("MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",)


@pytest.mark.parametrize(
    ("logical_path", "source", "expected_rule"),
    (
        pytest.param(
            Path("src/python/other/src/borrowed/optimizer/device_program/update.py"),
            "import triton.language as tl\n",
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            id="unregistered-device-program",
        ),
        pytest.param(
            _HOST_ROOT / "state.py",
            "import triton.language as compiler_language\n",
            "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
            id="host-compiler-import",
        ),
        pytest.param(
            _DEVICE_ROOT / "update.py",
            "import triton as compiler\nVENDOR_OPTIMIZER = compiler.optim.AdamW\n",
            "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
            id="vendor-optimizer",
        ),
        pytest.param(
            _DEVICE_ROOT / "update.py",
            "from kamerton_triton._internal import torch_backend\n",
            "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
            id="program-adapter-cycle",
        ),
    ),
)
def test_should_report_exact_rule_when_optimizer_device_boundary_is_crossed(
    tmp_path: Path,
    logical_path: Path,
    source: str,
    expected_rule: str,
) -> None:
    # Given: one isolated python_triton optimizer-device source-boundary violation
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, logical_path, source)
    # When: the authenticated manual-core scanner classifies it
    observed = _rule_ids(root)
    # Then: exactly the dedicated ARCH-001 source rule fires
    assert observed == (expected_rule,)


@pytest.mark.parametrize(
    "source",
    (
        pytest.param("from triton import *\n", id="wildcard-import"),
        pytest.param(
            "import importlib\nMODULE = importlib.import_module('triton.runtime')\n",
            id="dynamic-import",
        ),
        pytest.param(
            "import triton\nRUNTIME = triton.runtime.driver\n",
            id="umbrella-runtime-access",
        ),
    ),
)
def test_should_fail_closed_when_device_program_import_is_not_static_and_allowed(
    tmp_path: Path, source: str
) -> None:
    # Given: a device-program import that cannot be confined to the two compiler namespaces
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, _DEVICE_ROOT / "update.py", source)
    # When: the device-program AST is checked without executing it
    observed = _rule_ids(root)
    # Then: the exact scope guard refuses the unsupported construct
    assert observed == ("MCORE_OPTIMIZER_DEVICE_SCOPE",)


def test_should_reject_when_python_triton_compiler_namespace_registry_is_widened(
    tmp_path: Path,
) -> None:
    # Given: canonical scope bytes with an additional unapproved compiler namespace
    root = _fixture((tmp_path / "repo").resolve())
    document = cast(dict[str, Any], json.loads((root / _SCOPE_PATH).read_text(encoding="utf-8")))
    roles = cast(list[dict[str, Any]], document["optimizer_device_roles"])
    namespaces = cast(list[str], roles[0]["device_permitted_compiler_namespaces"])
    namespaces.append("triton.runtime")
    (root / _SCOPE_PATH).write_bytes(rfc8785.dumps(cast(Any, document)))
    # When: the closed registry is authenticated
    result = check_manual_core(root)
    # Then: the role cannot widen by editing registry bytes
    assert result.status == "failed"
    assert _rule_ids(root) == ("MCORE_SCOPE_SCHEMA",)


def test_should_fire_all_optimizer_device_mutations_when_controls_run(
    tmp_path: Path,
) -> None:
    # Given: the exact four ARCH-001 optimizer-device source mutations
    mutation_ids = tuple(
        sorted(
            mutation_id
            for mutation_id in manual_core_mutations.MUTATION_IDS
            if mutation_id.startswith("MCORE_OPTIMIZER_DEVICE_")
        )
    )
    # When: each existing manual-core mutation route runs in isolation
    observed: dict[str, str] = {}
    for mutation_id in mutation_ids:
        fixture = tmp_path / mutation_id.lower()
        fixture.mkdir()
        observed[mutation_id] = manual_core_mutations.run_mutation(
            _REPOSITORY_ROOT, mutation_id, fixture
        )
    # Then: all four controls fire only their own registered finding ID, and python_iree runs
    # SCOPE and HOST_IMPORT while skipping POLICY_LEAK and PROGRAM_CYCLE per ARCH-001.
    assert len(mutation_ids) == _OPTIMIZER_DEVICE_MUTATION_COUNT
    assert observed == {mutation_id: mutation_id for mutation_id in mutation_ids}
    iree_required = {"MCORE_OPTIMIZER_DEVICE_SCOPE", "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT"}
    for mutation_id in mutation_ids:
        expected_families = (
            set(_OPTIMIZER_DEVICE_FAMILY_IDS)
            if mutation_id in iree_required
            else set(_OPTIMIZER_DEVICE_FAMILY_IDS) - {"python_iree"}
        )
        actual_families = {path.name for path in (tmp_path / mutation_id.lower()).iterdir()}
        assert actual_families == expected_families


@pytest.mark.parametrize("family_id", ("python_jax", "python_triton"), ids=["jax", "triton"])
def test_should_reject_empty_device_program_roots_when_jax_or_triton_is_checked(
    tmp_path: Path, family_id: str
) -> None:
    # Given: a JAX or Triton role whose device_program_selector.roots is unexpectedly cleared
    root = _fixture((tmp_path / "repo").resolve())
    scope_path = root / _SCOPE_PATH
    scope_doc = cast(dict[str, Any], json.loads(scope_path.read_bytes()))
    for row in cast(list[dict[str, Any]], scope_doc["optimizer_device_roles"]):
        if row["engine_id"] == family_id:
            row["device_program_selector"]["roots"] = []
    scope_path.write_bytes(rfc8785.dumps(cast(Any, scope_doc)))
    role = next(
        item
        for item in load_scope_registry(_REPOSITORY_ROOT).optimizer_device_roles
        if item.engine_id == family_id
    )
    emptied_role = replace(role, device_program_selector=SourceSelector((), ()))

    # When: scope loading and device-program mutation dispatch validate the emptied role
    # Then: both paths fail closed for JAX and Triton rather than silently skipping checks
    with pytest.raises(ScopeRegistryError):
        load_scope_registry(root)
    for mutation_id in (
        "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
        "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
    ):
        with pytest.raises(ValueError, match="lacks device_program_selector roots"):
            manual_core_mutations._python_optimizer_device_mutation(
                emptied_role, mutation_id, (Path("fallback.py"), "pass\n")
            )


def test_should_bind_every_device_program_when_python_triton_source_is_present() -> None:
    # Given: the landed python_triton consumer source and its approved optimizer-device role
    device_programs = sorted(
        path.relative_to(_REPOSITORY_ROOT).as_posix()
        for path in (_REPOSITORY_ROOT / _DEVICE_ROOT).glob("*.py")
        if path.name != "__init__.py"
    )
    role = next(
        role
        for role in load_scope_registry(_REPOSITORY_ROOT).optimizer_device_roles
        if role.engine_id == "python_triton"
    )
    # When: the manual-core check scans the current integration candidate
    result = check_manual_core(_REPOSITORY_ROOT)
    # Then: every present device program has an exact static binding and the gate stays green
    assert device_programs
    assert tuple(device_programs) == role.static_program_bindings
    assert result.status == "passed", result.findings
    assert result.findings == ()
