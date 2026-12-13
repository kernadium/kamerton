"""Registry, real-source and mutation-runner controls for the ARCH-001 cpp_hip HIP roles."""

import json
from pathlib import Path

import pytest
from kamerton_quality.manual_core import manual_core_mutations
from kamerton_quality.manual_core._manual_core_scopes import (
    OptimizerDeviceRole,
    ScopeRegistryError,
    load_scope_registry,
)
from kamerton_quality.manual_core._manual_core_scopes_native import _arch_engine_id
from kamerton_quality.manual_core.manual_core import check_manual_core

from tools.quality.tests.manual_core.manual_core_optimizer_device_test_support import (
    _fixture,
    _write_source,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_SCOPE_PATH = Path("spec/manual-core-scopes.json")
_EXCEPTION_PATH = Path("spec/manual-core-exceptions.json")
_HIP_SOURCE = Path("src/cpp/hip/source")
_HOST_ROOT = _HIP_SOURCE / "optimizer"
_ADAPTER_ROOT = _HIP_SOURCE / "backend"
_OPTIMIZER_DEVICE_MUTATION_IDS = (
    "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
    "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
    "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
    "MCORE_OPTIMIZER_DEVICE_SCOPE",
)


def _cpp_hip_role(root: Path) -> OptimizerDeviceRole:
    roles = load_scope_registry(root).optimizer_device_roles
    return next(role for role in roles if role.engine_id == "cpp_hip")


def _real_cpp_hip_sources() -> tuple[Path, ...]:
    return tuple(
        sorted(
            path.relative_to(_REPOSITORY_ROOT)
            for root in (_HOST_ROOT, _ADAPTER_ROOT)
            for path in (_REPOSITORY_ROOT / root).rglob("*")
            if path.suffix in {".cpp", ".hip", ".hpp"} and path.is_file()
        )
    )


def test_should_match_arch001_row_when_cpp_hip_scope_role_is_loaded() -> None:
    # Given: the protected ARCH-001 cpp_hip path-role row, read independently of the registry
    decision = json.loads((_REPOSITORY_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    rows = decision["normative_value"]["optimizer_device_ports"]["enforcement"][
        "consumer_path_roles"
    ]
    expected = next(row for row in rows if _arch_engine_id(row) == "cpp_hip")
    # When: the authenticated scope registry is loaded
    registry = load_scope_registry(_REPOSITORY_ROOT)
    role = _cpp_hip_role(_REPOSITORY_ROOT)
    # Then: cpp_hip sits in family order with the decision's selectors and exactly the
    # eight program units recorded for its committed device program
    assert [item.engine_id for item in registry.optimizer_device_roles] == [
        "cpp_hip",
        "cpp_kokkos",
        "julia",
        "mojo",
        "python_iree",
        "python_jax",
        "python_triton",
        "rust_burn",
        "rust_cubecl",
    ]
    for name in ("host_optimizer_selector", "device_program_selector", "adapter_selector"):
        selector = getattr(role, name)
        assert [path.as_posix() for path in selector.files] == expected[name]["files"]
        assert [path.as_posix() for path in selector.roots] == expected[name]["roots"]
    assert role.projection_id == expected["projection_id"] == "cpp"
    expected_namespaces = expected["device_permitted_compiler_namespaces"]
    assert list(role.device_permitted_compiler_namespaces) == expected_namespaces
    assert expected_namespaces == ["hip/hip_runtime.h"]
    assert list(role.host_forbidden_namespaces) == expected["host_forbidden_namespaces"]
    assert role.static_program_bindings == (
        "src/cpp/hip/source/optimizer/device_program/adamw32_program.hpp#"
        "kamerton::hip::optimizer::device_program::AdvanceCohortProducts",
        "src/cpp/hip/source/optimizer/device_program/adamw32_program.hpp#"
        "kamerton::hip::optimizer::device_program::UpdateBinary32MomentParameter",
        "src/cpp/hip/source/optimizer/device_program/adamw32_program.hpp#"
        "kamerton::hip::optimizer::device_program::run_element_program",
        "src/cpp/hip/source/optimizer/device_program/hybrid_q8_program.hpp#"
        "kamerton::hip::optimizer::device_program::UpdateHybridQ8Block",
        "src/cpp/hip/source/optimizer/device_program/hybrid_q8_program.hpp#"
        "kamerton::hip::optimizer::device_program::run_block_program",
        "src/cpp/hip/source/optimizer/device_program/reset_program.hpp#"
        "kamerton::hip::optimizer::device_program::ResetCohortProducts",
        "src/cpp/hip/source/optimizer/device_program/reset_program.hpp#"
        "kamerton::hip::optimizer::device_program::ResetBinary32MomentParameter",
        "src/cpp/hip/source/optimizer/device_program/reset_program.hpp#"
        "kamerton::hip::optimizer::device_program::ResetHybridQ8Block",
    )


@pytest.mark.parametrize(
    "reset_unit",
    ("ResetCohortProducts", "ResetBinary32MomentParameter", "ResetHybridQ8Block"),
    ids=["cohort-products", "binary32-moment-parameter", "hybrid-q8-block"],
)
def test_should_reject_missing_reset_binding_when_stamped_cpp_hip_scope_is_incomplete(
    tmp_path: Path,
    reset_unit: str,
) -> None:
    # Given: the approved eight-unit registry with one reset unit removed.
    root = _fixture(tmp_path / "repo")
    path = root / _SCOPE_PATH
    document = json.loads(path.read_bytes())
    role = next(row for row in document["optimizer_device_roles"] if row["engine_id"] == "cpp_hip")
    role["static_program_bindings"] = [
        binding
        for binding in role["static_program_bindings"]
        if not binding.endswith("::" + reset_unit)
    ]
    path.write_text(json.dumps(document, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    # When: the existing closed registry authenticates the incomplete declaration.
    # Then: it refuses the missing reset binding.
    with pytest.raises(ScopeRegistryError, match="optimizer-device roles differ"):
        load_scope_registry(root)


def test_should_pass_checked_in_cpp_hip_sources_when_repository_is_scanned() -> None:
    # Given: the lawful checked-in cpp_hip host optimizer and backend adapter sources
    sources = _real_cpp_hip_sources()
    # When: the complete manual-core gate scans the repository
    result = check_manual_core(_REPOSITORY_ROOT)
    # Then: both roles are populated and the gate passes without a finding
    assert any(path.is_relative_to(_HOST_ROOT) for path in sources)
    assert any(path.is_relative_to(_ADAPTER_ROOT) for path in sources)
    assert result.status == "passed", result.findings
    assert result.findings == ()


@pytest.mark.parametrize(
    ("logical_path", "appended", "expected_rule"),
    (
        pytest.param(
            _HOST_ROOT / "layout.cpp",
            "void leak() { (void)hipDeviceSynchronize(); }\n",
            "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
            id="host-runtime-call",
        ),
        pytest.param(
            _ADAPTER_ROOT / "hip_device/hip_device_executor.cpp",
            "void adopt(const kamerton::hip::optimizer::OptimizerState& state);\n",
            "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
            id="adapter-policy",
        ),
    ),
)
def test_should_reject_real_cpp_hip_source_when_one_boundary_violation_is_appended(
    tmp_path: Path, logical_path: Path, appended: str, expected_rule: str
) -> None:
    # Given: byte copies of every real cpp_hip host and adapter source, with one violation appended
    root = _fixture((tmp_path / "repo").resolve())
    for source in _real_cpp_hip_sources():
        _write_source(root, source, (_REPOSITORY_ROOT / source).read_text(encoding="utf-8"))
    clean = check_manual_core(root)
    _write_source(root, logical_path, (root / logical_path).read_text(encoding="utf-8") + appended)
    # When: the same gate scans the copied tree again
    result = check_manual_core(root)
    # Then: the real bytes pass and the appended line proves those files were classified
    assert clean.findings == ()
    assert tuple(finding.rule_id for finding in result.findings) == (expected_rule,)
    assert result.findings[0].subject.startswith(f"{logical_path.as_posix()}:")


def _copied_policy_support_files() -> tuple[str, ...]:
    registry = json.loads((_REPOSITORY_ROOT / "spec/engines.json").read_bytes())
    paths = {
        reference
        for engine in registry["engines"]
        for reference in engine.get("documentation", {}).values()
    }
    if any(engine["engine_id"] == "julia" for engine in registry["engines"]):
        arch = json.loads((_REPOSITORY_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
        ports = arch["normative_value"]["optimizer_device_ports"]
        rows = ports["enforcement"]["consumer_path_roles"]
        julia = next(row for row in rows if row["engine_id"] == "julia")
        for selector in ("host_optimizer_selector", "device_program_selector", "adapter_selector"):
            paths.update(julia[selector]["files"])
    native_roots = {"rust_cubecl": "src/rust/cubecl/src", "rust_burn": "src/rust/burn/src"}
    for engine in registry["engines"]:
        relative = native_roots.get(engine["engine_id"])
        if relative is not None:
            paths.update(
                path.relative_to(_REPOSITORY_ROOT).as_posix()
                for path in (_REPOSITORY_ROOT / relative).rglob("*.rs")
            )
            paths.add(f"{relative}/optimizer/policy.rs")
    return tuple(sorted(path for path in paths if "spec" not in Path(path).parts))


def test_should_run_cpp_hip_owned_fixtures_when_optimizer_device_mutations_execute(
    tmp_path: Path,
) -> None:
    # Given: the four registered ARCH-001 optimizer-device mutation identifiers
    observed: dict[str, str] = {}
    # When: the registered runner executes each in an isolated fixture tree
    for mutation_id in _OPTIMIZER_DEVICE_MUTATION_IDS:
        fixture = tmp_path / mutation_id.lower()
        fixture.mkdir()
        observed[mutation_id] = manual_core_mutations.run_mutation(
            _REPOSITORY_ROOT, mutation_id, fixture
        )
    # Then: every identifier fires, and each cpp_hip case ran on cpp_hip's own HIP source layout
    assert observed == {mutation_id: mutation_id for mutation_id in _OPTIMIZER_DEVICE_MUTATION_IDS}
    written = {
        mutation_id: sorted(
            path.relative_to(tmp_path / mutation_id.lower() / "cpp_hip").as_posix()
            for path in (tmp_path / mutation_id.lower() / "cpp_hip").rglob("*")
            if path.is_file() and "spec" not in path.parts
        )
        for mutation_id in _OPTIMIZER_DEVICE_MUTATION_IDS
    }
    expected_writes = {
        "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT": ["src/cpp/hip/source/optimizer/state_mutation.cpp"],
        "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK": [
            "case-1/src/cpp/hip/source/backend/optimizer_policy.cpp",
            "case-2/src/cpp/hip/source/optimizer/device_program/update.hip",
        ],
        "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE": [
            "case-1/src/cpp/hip/source/optimizer/device_program/update.hip",
            "case-2/src/cpp/hip/source/optimizer/device_program/update.hip",
        ],
        "MCORE_OPTIMIZER_DEVICE_SCOPE": [
            "case-1/src/cpp/hip/source/optimizer/device_program/update.hip",
            "case-2/src/cpp/hip/source/backend/optimizer_launch.hip",
        ],
    }
    support = _copied_policy_support_files()
    for mutation_id, generated in expected_writes.items():
        prefixes = (
            ("",)
            if mutation_id == "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT"
            else (
                "case-1/",
                "case-2/",
            )
        )
        assert written[mutation_id] == sorted(
            [*generated, *(prefix + path for prefix in prefixes for path in support)]
        )
    narrow = tmp_path / "mcore_optimizer_device_program_cycle/cpp_hip/case-2"
    narrowed_program = (
        narrow / "src/cpp/hip/source/optimizer/device_program/update.hip"
    ).read_text(encoding="utf-8")
    assert "#include <hip/hip_runtime.h>" in narrowed_program
    assert "hipMalloc(" in narrowed_program
    closure = tmp_path / "mcore_optimizer_device_scope/cpp_hip/case-2"
    launched = (closure / "src/cpp/hip/source/backend/optimizer_launch.hip").read_text(
        encoding="utf-8"
    )
    assert "run_element_program<device_program::UnregisteredUpdate>" in launched


def test_should_bind_own_cases_when_every_cpp_role_is_registered() -> None:
    # Given: the authenticated C++ optimizer-device consumers
    cpp_family_ids = {
        role.engine_id
        for role in load_scope_registry(_REPOSITORY_ROOT).optimizer_device_roles
        if role.projection_id == "cpp"
    }
    # When: the runner's per-consumer fixture table is inspected
    table = manual_core_mutations._CPP_OPTIMIZER_DEVICE_MUTATIONS
    # Then: every C++ role owns all four cases, and an unregistered role fails closed
    assert set(table) == cpp_family_ids == {"cpp_hip", "cpp_kokkos"}
    assert all(set(cases) == set(_OPTIMIZER_DEVICE_MUTATION_IDS) for cases in table.values())
    assert all(case for cases in table.values() for case in cases.values())
    scope_id = "MCORE_OPTIMIZER_DEVICE_SCOPE"
    assert manual_core_mutations._cpp_optimizer_device_cases("E99", scope_id) == ()
    assert not manual_core_mutations._cases_fire(_REPOSITORY_ROOT, scope_id, _REPOSITORY_ROOT, ())
