"""Registered rust_cubecl selector controls and its four required Rust source mutations."""

import json
from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest
from kamerton_quality.manual_core import manual_core
from kamerton_quality.manual_core._manual_core_scopes import SourceSelector, load_scope_registry
from kamerton_quality.manual_core._manual_core_scopes_native import _arch_engine_id
from kamerton_quality.manual_core.manual_core import _burn_findings as burn_exception_findings
from kamerton_quality.manual_core.manual_core_optimizer_device_rust import (
    optimizer_device_rust_findings,
)

from tools.quality.tests.manual_core.manual_core_optimizer_device_test_support import (
    retain_registered_julia_sources,
)
from tools.quality.tests.manual_core.optimizer_device_rust_support import (
    _BURN_PROGRAM,
    _BURN_ROOT,
    _DEVICE_FILES,
    _HOST_ROOT,
    _REPOSITORY_ROOT,
    _SOURCE_ROOT,
    _burn_findings,
    _burn_fixture,
    _burn_role,
    _findings,
    _fixture,
    _proposed_role,
    _write,
)


def test_should_accept_repaired_source_when_the_exact_registered_rust_cubecl_role_is_selected() -> (
    None
):
    # Given: the actual repaired rust_cubecl source and its independently pinned ARCH role.
    decision = json.loads((_REPOSITORY_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    rows = decision["normative_value"]["optimizer_device_ports"]["enforcement"][
        "consumer_path_roles"
    ]
    expected = next(row for row in rows if _arch_engine_id(row) == "rust_cubecl")
    # When: the authenticated registry and narrow source scan select registered rust_cubecl.
    registry = load_scope_registry(_REPOSITORY_ROOT)
    role = next(role for role in registry.optimizer_device_roles if role.engine_id == "rust_cubecl")
    # Then: the active role matches the literal selector control and the independent ARCH row.
    assert role == _proposed_role()
    assert role.projection_id == expected["projection_id"] == "rust"
    for name in ("host_optimizer_selector", "device_program_selector", "adapter_selector"):
        selector = getattr(role, name)
        assert [path.as_posix() for path in selector.files] == expected[name]["files"]
        assert [path.as_posix() for path in selector.roots] == expected[name]["roots"]
    assert (
        list(role.device_permitted_compiler_namespaces)
        == expected["device_permitted_compiler_namespaces"]
    )
    assert list(role.host_forbidden_namespaces) == expected["host_forbidden_namespaces"]
    assert _findings(_REPOSITORY_ROOT) == ()
    assert (
        optimizer_device_rust_findings(
            _REPOSITORY_ROOT,
            tuple(sorted((_REPOSITORY_ROOT / "src/rust").rglob("*.rs"))),
            registry.optimizer_device_roles,
        )
        == ()
    )


@pytest.mark.parametrize(
    ("relative", "source", "expected"),
    (
        (
            _SOURCE_ROOT / "backend_adapter/optimizer.rs",
            "#[cube] fn step() {}\n",
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
        ),
        (
            _HOST_ROOT / "policy.rs",
            "use cubecl::prelude::Runtime;\n",
            "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
        ),
        (
            _SOURCE_ROOT / "backend_adapter/optimizer.rs",
            "use crate::optimizer::OptimizerState;\n",
            "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
        ),
        (
            _DEVICE_FILES[0],
            "use crate::backend_adapter::optimizer::bind;\n",
            "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
        ),
    ),
    ids=(
        "MCORE_OPTIMIZER_DEVICE_SCOPE",
        "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
        "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
        "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
    ),
)
def test_should_fire_required_owned_mutation_when_the_exact_source_is_changed(
    tmp_path: Path,
    relative: PurePosixPath,
    source: str,
    expected: str,
) -> None:
    # Given: the exact valid rust_cubecl selector fixture.
    root = _fixture(tmp_path)
    assert _findings(root) == ()
    # When: the selected owner receives one required mutation.
    _write(root, relative, source)
    # Then: its independently named rule fires.
    assert expected in _findings(root)


@pytest.mark.parametrize(
    "source",
    (
        "use cubecl as vendor;\n",
        "use cubecl::{prelude::*, std::tensor::TensorHandle};\n",
        "use cubecl::prelude::*; fn bad(client: ComputeClient<R>) {}\n",
        "use cubecl::prelude::*; fn bad(client: Client) {}\n",
        "use cubecl::prelude::*; fn bad() { kernel::launch(); }\n",
        "use cubecl::prelude::*; fn bad() { client.read_one(handle); }\n",
        "use wgpu as vendor;\n",
        "use super::resident_step::execute_step;\n",
        "use super::*;\n",
        "fn bad() { super::resident_step::execute_step(); }\n",
    ),
    ids=["alias", "tensor", "type", "client", "launch", "read", "wgpu", "step", "glob", "call"],
)
@pytest.mark.parametrize(
    "device_file",
    _DEVICE_FILES,
    ids=[
        "device_program.rs",
        "device_codec_program.rs",
        "device_reset_program.rs",
        "device_status_program.rs",
    ],
)
def test_should_refuse_facilities_when_device_source_escapes(
    tmp_path: Path, source: str, device_file: PurePosixPath
) -> None:
    # Given: the exact valid rust_cubecl selector fixture.
    root = _fixture(tmp_path)
    # When: a device program reaches a noncompiler facility.
    _write(root, device_file, source)
    # Then: the source reader refuses it.
    assert _findings(root)


@pytest.mark.parametrize(
    "source",
    (
        "use super::{device_program as formulas};\n",
        "pub use super::device_codec_program;\n",
        "fn bad() { super::device_reset_program::reset(); }\n",
        "use super::{device_status_program as status};\n",
        "pub use super::device_status_program;\n",
        "fn bad() { super::device_status_program::summarize_status_kernel(); }\n",
        "use burn::{tensor::Tensor as Buffer};\n",
    ),
    ids=[
        "formula-alias",
        "formula-export",
        "formula-call",
        "status-alias",
        "status-export",
        "status-call",
        "tensor-alias",
    ],
)
def test_should_refuse_aliases_when_host_policy_escapes(tmp_path: Path, source: str) -> None:
    # Given: the exact valid rust_cubecl selector fixture.
    root = _fixture(tmp_path)
    # When: host policy imports or reexports a forbidden formula.
    _write(root, _HOST_ROOT / "policy.rs", source)
    # Then: the host import rule fires.
    assert "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT" in _findings(root)


def test_should_refuse_compiler_import_when_source_is_outside_the_exact_selector(
    tmp_path: Path,
) -> None:
    # Given: the exact valid rust_cubecl selector fixture.
    root = _fixture(tmp_path)
    # When: a new production module imports the compiler outside that selector.
    with (root / _SOURCE_ROOT / "optimizer.rs").open("a", encoding="utf-8") as stream:
        stream.write("mod extra_program;\n")
    extra = _HOST_ROOT / "extra_program.rs"
    _write(root, extra, "use cubecl::prelude::*;\n")
    # Then: both unselected source and a crossed selector expansion refuse.
    assert "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT" in _findings(root)
    expanded = replace(
        _proposed_role(), device_program_selector=SourceSelector((*_DEVICE_FILES, extra), ())
    )
    assert "MCORE_OPTIMIZER_DEVICE_SCOPE" in _findings(root, expanded)


def test_should_ignore_nonproduction_references_when_comments_and_test_items_are_read(
    tmp_path: Path,
) -> None:
    # Given: the exact valid rust_cubecl selector fixture.
    root = _fixture(tmp_path)
    # When: comments, a string and an exact test-only item mention forbidden imports.
    _write(
        root,
        _HOST_ROOT / "policy.rs",
        (
            "// cubecl::prelude::Runtime; device_program::run();\n"
            'const NOTE: &str = "backend_adapter::OptimizerState";\n'
            "#[cfg(test)] mod test { use cubecl::prelude::*; }\n"
        ),
    )
    # Then: none becomes a production import.
    assert _findings(root) == ()


def test_should_fail_closed_when_a_production_unit_is_undeclared(tmp_path: Path) -> None:
    # Given: the exact valid rust_cubecl selector fixture.
    root = _fixture(tmp_path)
    # When: an orphan production unit is added.
    _write(root, _HOST_ROOT / "orphan.rs", "fn hidden() {}\n")
    # Then: the exact scope rule refuses it.
    assert "MCORE_OPTIMIZER_DEVICE_SCOPE" in _findings(root)


@pytest.mark.parametrize(
    "target",
    ("cubecl", "cubecl::prelude::Runtime", "crate::native"),
    ids=["crate", "runtime", "alias"],
)
def test_should_resolve_aliases_when_the_crate_root_reexports_them(
    tmp_path: Path, target: str
) -> None:
    # Given: the exact valid rust_cubecl selector fixture.
    root = _fixture(tmp_path)
    # When: crate-root reexports hide a forbidden compiler import.
    _write(
        root,
        _SOURCE_ROOT / "lib.rs",
        f"pub use cubecl::prelude::Runtime as native; pub use {target} as vendor; "
        "mod optimizer; mod backend_adapter;\n",
    )
    _write(root, _HOST_ROOT / "policy.rs", "use crate::vendor::prelude::Runtime;\n")
    # Then: alias resolution retains the host import refusal.
    assert "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT" in _findings(root)


def test_should_accept_actual_burn_program_when_the_explicit_inactive_role_is_selected() -> None:
    # Given: actual Burn production source, without installed rust_burn admission.
    # When: its existing reader receives the explicit private role.
    # Then: the source satisfies that exact role, not an ambient scope expansion.
    assert _burn_findings(_REPOSITORY_ROOT) == ()


@pytest.mark.parametrize(
    ("relative", "source", "expected"),
    (
        (_BURN_PROGRAM, "use burn::tensor::TensorData;\n", "MCORE_OPTIMIZER_DEVICE_SCOPE"),
        (
            _BURN_PROGRAM,
            "fn bad() { value.into_data(); }\n",
            "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
        ),
        (_BURN_PROGRAM, "use crate::backend_adapter::optimizer;\n", "MCORE_OPTIMIZER_DEVICE_SCOPE"),
        (
            _BURN_PROGRAM,
            "fn bad() { OptimizerState::new(); }\n",
            "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
        ),
        (
            _BURN_ROOT / "optimizer/policy.rs",
            "use burn::tensor::Tensor;\n",
            "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
        ),
        (
            _BURN_ROOT / "backend_adapter/optimizer.rs",
            "fn bad() { OptimizerState::new(); }\n",
            "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
        ),
    ),
    ids=["read-import", "read-call", "adapter", "state", "host-tensor", "adapter-state"],
)
def test_should_refuse_burn_escapes_when_device_or_host_ownership_is_crossed(
    tmp_path: Path, relative: PurePosixPath, source: str, expected: str
) -> None:
    # Given: the exact valid rust_burn selector fixture.
    root = _burn_fixture(tmp_path)
    assert _burn_findings(root) == ()
    # When: one owner receives a forbidden transfer, policy or runtime reference.
    _write(root, relative, source)
    # Then: its independently named rule fires.
    assert expected in _burn_findings(root)


def test_should_exclude_burn_readback_when_it_is_an_exact_test_only_item(tmp_path: Path) -> None:
    # Given: the exact valid rust_burn selector fixture.
    root = _burn_fixture(tmp_path)
    # When: a cfg-gated test item imports a readback type.
    _write(
        root,
        _BURN_PROGRAM,
        'mod reset; #[cfg(all(test, feature = "rocm"))] '
        "mod tests { use burn::tensor::TensorData; }\n",
    )
    # Then: it does not become production transfer work.
    assert _burn_findings(root) == ()


def test_should_bind_exact_burn_graph_mechanisms_when_native_selection_is_explicit() -> None:
    # Given: the existing closed graph-autodiff exception, with no installed rust_burn admission.
    scopes = load_scope_registry(_REPOSITORY_ROOT).scopes
    # When: that registered-native source binding is explicitly selected for this private check.
    assert burn_exception_findings(_REPOSITORY_ROOT, scopes, native_burn=True) == ()
    # Then: the inherited pre-admission cut has not silently acquired a backend namespace allowance.
    default_findings = burn_exception_findings(_REPOSITORY_ROOT, scopes)
    assert any(
        finding.subject.startswith("src/rust/burn/src/backend.rs:") for finding in default_findings
    )
    assert all(finding.rule_id == "MCORE_RUST_BURN_BYPASS" for finding in default_findings)


@pytest.mark.parametrize(
    ("relative", "source", "refused"),
    (
        (_BURN_ROOT / "backend.rs", "use burn::backend::Autodiff;\n", False),
        (
            _BURN_ROOT / "engine/swiglu.rs",
            "use burn::backend::{Backend, tensor::FloatTensor};\n",
            False,
        ),
        (
            _BURN_ROOT / "engine/swiglu/adjoint.rs",
            "use super::{Backend, FloatTensor};\n",
            False,
        ),
        (
            _BURN_ROOT / "engine/swiglu/adjoint.rs",
            "use burn::backend::{Backend, tensor::FloatTensor};\n",
            True,
        ),
        (
            _BURN_ROOT / "engine/projection/adjoint.rs",
            "use burn::backend::{Backend, tensor::FloatTensor};\n",
            True,
        ),
        (
            _BURN_ROOT / "engine/projection/bfloat16_route.rs",
            "use burn::backend::cubecl::dtype_to_storage_type;\n",
            False,
        ),
        (
            _BURN_ROOT / "engine/projection/bfloat16_route.rs",
            "use burn::backend::cubecl::*;\n",
            True,
        ),
        (
            _BURN_ROOT / "engine/projection/bfloat16_route/when_simple_unit_is_selected_tests.rs",
            "use burn::{backend::ops::FloatTensorOps, tensor::bf16};\n",
            False,
        ),
        (_BURN_ROOT / "backend.rs", "use burn::backend::*;\n", True),
        (_BURN_ROOT / "backend.rs", "use burn::optim::AdamW;\n", True),
        (_BURN_ROOT / "backend.rs", "use burn as framework;\n", True),
        (_BURN_ROOT / "backend.rs", "use burn::backend::Autodiff; use burn::optim::AdamW;\n", True),
        (_BURN_ROOT / "optimizer/policy.rs", "use burn::backend::Autodiff;\n", True),
    ),
    ids=[
        "backend",
        "compound-parent",
        "adjoint-parent-bindings",
        "adjoint-direct-bypass",
        "projection-adjoint-direct-bypass",
        "storage",
        "route-glob",
        "witness",
        "glob",
        "optimizer",
        "alias",
        "mixed",
        "owner",
    ],
)
def test_should_refuse_namespace_and_owner_expansion_when_burn_graph_bindings_are_selected(
    tmp_path: Path, relative: PurePosixPath, source: str, refused: bool
) -> None:
    # Given: one owned source/reference pair or a neighboring forbidden expansion.
    _write(tmp_path, relative, source)
    scopes = load_scope_registry(_REPOSITORY_ROOT).scopes
    # When: the exact registered-native graph binding is evaluated.
    observed = burn_exception_findings(tmp_path, scopes, native_burn=True)
    # Then: valid graph primitives do not admit an optimizer, wildcard, crate alias or crossed unit.
    assert bool(observed) is refused
    assert all(finding.rule_id == "MCORE_RUST_BURN_BYPASS" for finding in observed)


def test_should_exercise_actual_native_sources_when_the_existing_aggregate_selects_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the actual registered native roles, each independently pinned by its control.
    registry = load_scope_registry(_REPOSITORY_ROOT)
    selected = replace(
        registry,
        optimizer_device_roles=(
            _proposed_role(),
            _burn_role(),
            *(
                role
                for role in registry.optimizer_device_roles
                if role.engine_id not in {"rust_cubecl", "rust_burn"}
            ),
        ),
    )
    monkeypatch.setattr(manual_core, "load_scope_registry", lambda _root: selected)
    # When: the existing entry point scans the complete actual source candidate.
    result = manual_core.check_manual_core(_REPOSITORY_ROOT)
    # Then: the dispatch reaches both native readers and only exact Burn mechanism bindings.
    assert result.status == "passed"
    assert result.findings == ()


def test_should_fire_burn_mutation_when_the_existing_aggregate_reads_the_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: valid fixture source for both selected native roles and the default roles.
    root = _fixture(tmp_path)
    _burn_fixture(root)
    retain_registered_julia_sources(root)
    registry = load_scope_registry(_REPOSITORY_ROOT)
    selected = replace(
        registry,
        optimizer_device_roles=(
            _proposed_role(),
            _burn_role(),
            *(
                role
                for role in registry.optimizer_device_roles
                if role.engine_id not in {"rust_cubecl", "rust_burn"}
            ),
        ),
    )
    monkeypatch.setattr(manual_core, "load_scope_registry", lambda _root: selected)
    assert manual_core.check_manual_core(root).status == "passed"
    # When: the owned Burn device unit attempts an explicit host readback.
    _write(root, _BURN_PROGRAM, "mod reset; fn bad() { tensor.into_data(); }\n")
    result = manual_core.check_manual_core(root)
    # Then: the aggregate exposes exactly the native reader's explicit readback refusal.
    assert result.status == "blocked"
    assert len(result.findings) == 1
    assert result.findings[0].rule_id == "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE"
    assert result.findings[0].subject == f"{_BURN_PROGRAM}:1"
    assert result.findings[0].message == (
        "Burn device program owns runtime, transfer or differentiation work"
    )
