"""Mojo layout/path/import/native negative controls; no candidate activation."""

import json
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.architecture_edges.architecture_edges_model import (
    ArchitectureEdgeError,
    evaluate_edge,
    load_dependency_matrix,
)
from kamerton_quality.architecture_edges.architecture_edges_mojo import audit_mojo_layout
from kamerton_quality.architecture_edges.architecture_edges_units import LayoutInput

_ROOT = Path(__file__).resolve().parents[4]


def _fixture(root: Path) -> LayoutInput:
    decision = json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    matrix = load_dependency_matrix(decision)
    package = root / "src/mojo/kamerton_mojo"
    facades = [
        ("configuration", "configuration"),
        ("random_number_generation", "random_number_generation"),
        ("data_type", "data_type"),
        ("tensorpack", "tensorpack"),
        ("kernels", "kernels"),
        ("engine", "engine"),
        ("optimizer", "optimizer"),
        ("diagnostics", "diagnostics"),
        ("runner", "runner"),
    ]
    for _, directory in facades:
        path = package / directory / "__init__.mojo"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("from std.collections import List\n")
    entry = root / "src/mojo/kamerton-engine-mojo.mojo"
    entry.write_text("from kamerton_mojo.runner import main\n")
    document = {
        "schema": "kamerton.mojo-package-layout/v1",
        "layout_root": "src/mojo",
        "native_source_roles": [],
        "shared_packages": [],
        "engines": [
            {
                "engine_id": "mojo",
                "package": {"production_root": "src/mojo/kamerton_mojo"},
                "facade_paths": [
                    {"facade_id": facade, "paths": [f"src/mojo/kamerton_mojo/{directory}"]}
                    for facade, directory in facades
                ],
                "backend_adapter_paths": [],
                "backend_adapter_files": [],
                "executable": {"source_path": "src/mojo/kamerton-engine-mojo.mojo"},
            }
        ],
    }
    return LayoutInput(
        root, document, "spec/mojo-package-layout.json", frozenset({"mojo"}), decision, matrix
    )


def _findings(layout: LayoutInput) -> set[str]:
    units = tuple(audit_mojo_layout(layout))
    return {finding.rule_id for unit in units for finding in unit.findings} | {
        found.rule_id
        for unit in units
        for edge in unit.edges
        if (found := evaluate_edge(layout.matrix, unit.context, edge)) is not None
    }


def test_should_audit_nine_facades_when_semantic_mojo_roles_are_designated(tmp_path: Path) -> None:
    # Given: one registered Mojo unit with nine facade roles, without source fingerprints.
    layout = _fixture(tmp_path)
    # When: the existing edge model receives the Mojo reduction.
    findings = _findings(layout)
    # Then: the positive control has real edges, not an empty pass.
    assert findings == set()
    expected_file_count = 10
    assert next(audit_mojo_layout(layout)).file_count == expected_file_count


@pytest.mark.parametrize(
    ("owner", "statement"),
    [
        pytest.param("kernels", "from max.gpu import block_dim\n", id="compiler-block-dim"),
        pytest.param("kernels", "from max.gpu import block_idx\n", id="compiler-block-idx"),
        pytest.param("kernels", "from max.gpu import thread_idx\n", id="compiler-thread-idx"),
        pytest.param(
            "optimizer", "from max.algorithm import parallelize\n", id="cpu-optimizer-parallelize"
        ),
        pytest.param(
            "kernels", "from max.algorithm import parallelize\n", id="cpu-kernels-parallelize"
        ),
        pytest.param(
            "kernels", "from layout import Coord, TileTensor, row_major\n", id="vendor-layout"
        ),
        pytest.param("kernels", "from linalg.matmul import matmul\n", id="vendor-matmul"),
        pytest.param(
            "kernels",
            "from linalg.utils import elementwise_epilogue_type\n",
            id="vendor-epilogue-type",
        ),
        pytest.param(
            "runner",
            'from std.ffi import external_call\nexternal_call["getpid", Int32]()\n',
            id="platform-getpid",
        ),
        pytest.param(
            "runner",
            'from std.ffi import external_call\nexternal_call["exp", Int32]()\n',
            id="platform-exp",
        ),
    ],
)
def test_should_classify_known_dependency_when_compiler_or_platform_abi_is_used(
    tmp_path: Path, owner: str, statement: str
) -> None:
    # Given: an exact Mojo1.1 compiler member or the existing libc/libm ABI.
    layout = _fixture(tmp_path)
    path = tmp_path / "src/mojo/kamerton_mojo" / owner / "__init__.mojo"
    path.write_text(statement)
    # When: the same dependency reducer classifies the exact import or native call.
    findings = _findings(layout)
    # Then: current compiler/ABI imports are admitted and actually produce classified edges.
    assert findings == set()
    expected_kind = (
        "external" if statement.startswith(("from layout", "from linalg")) else "standard_library"
    )
    edges = [
        edge
        for unit in audit_mojo_layout(layout)
        for edge in unit.edges
        if edge.path == path.relative_to(tmp_path).as_posix()
    ]
    assert any(edge.target.kind == expected_kind for edge in edges)


@pytest.mark.parametrize(
    ("owner", "statement", "rule"),
    [
        pytest.param(
            "engine",
            "from kamerton_mojo.optimizer import state",
            "ARCH_EDGE_ENGINE_OPTIM",
            id="engine-host-optimizer",
        ),
        pytest.param(
            "configuration",
            "from max.gpu.host import DeviceContext",
            "ARCH_EDGE_STANDARD_LIBRARY",
            id="configuration-host-runtime",
        ),
        pytest.param(
            "kernels",
            "from max.gpu.host import DeviceContext",
            "ARCH_EDGE_ADAPTER_BOUNDARY",
            id="kernel-host-runtime",
        ),
        pytest.param(
            "optimizer",
            "from max.gpu.sync import barrier",
            "ARCH_EDGE_ADAPTER_BOUNDARY",
            id="optimizer-device-barrier",
        ),
        pytest.param(
            "optimizer",
            "from max.gpu import barrier",
            "ARCH_EDGE_ADAPTER_BOUNDARY",
            id="optimizer-host-block-barrier",
        ),
        pytest.param(
            "optimizer",
            "from max.algorithm import vectorize",
            "ARCH_EDGE_ADAPTER_BOUNDARY",
            id="optimizer-other-max-algorithm-symbol",
        ),
        pytest.param(
            "optimizer",
            "from max.algorithm.functional import parallelize",
            "ARCH_EDGE_ADAPTER_BOUNDARY",
            id="optimizer-max-algorithm-submodule",
        ),
        pytest.param(
            "kernels",
            "from max.gpu import barrier",
            "ARCH_EDGE_ADAPTER_BOUNDARY",
            id="kernel-block-barrier",
        ),
        pytest.param(
            "engine",
            "from tests import support",
            "ARCH_EDGE_UNCLASSIFIED",
            id="production-test-import",
        ),
        pytest.param(
            "engine",
            "from layout import unknown_runtime",
            "ARCH_EDGE_UNCLASSIFIED",
            id="unknown-vendor-member",
        ),
        pytest.param(
            "runner",
            "external_call[unknown_symbol, Int32]()",
            "ARCH_EDGE_UNCLASSIFIED",
            id="unknown-native-symbol",
        ),
    ],
)
def test_should_fire_existing_edge_when_mojo_dependency_is_forbidden(
    tmp_path: Path,
    owner: str,
    statement: str,
    rule: str,
) -> None:
    # Given: one dependency mutation in an otherwise countable exact unit.
    layout = _fixture(tmp_path)
    path = tmp_path / "src/mojo/kamerton_mojo" / owner / "__init__.mojo"
    path.write_text(statement + "\n")
    # When: actual Mojo source imports are scanned, without a duplicate static source pin.
    findings = _findings(layout)
    # Then: its existing architecture rule fires, never only an opaque digest failure.
    assert rule in findings
    # Configuration is standard-library-only; a MAX import also crosses the adapter boundary.
    expected = {rule, "ARCH_EDGE_ADAPTER_BOUNDARY"} if owner == "configuration" else {rule}
    assert findings == expected


def test_should_admit_block_barrier_when_importer_is_optimizer_device_program(
    tmp_path: Path,
) -> None:
    # Given: a Mojo optimizer device-program module importing the block barrier primitive.
    layout = _fixture(tmp_path)
    device_path = (
        tmp_path / "src/mojo/kamerton_mojo/optimizer/device_program/max_gpu_q8_optimizer.mojo"
    )
    device_path.parent.mkdir(parents=True, exist_ok=True)
    device_path.write_text("from max.gpu import barrier\n")
    # When: the dependency reducer classifies the import inside the device program role.
    findings = _findings(layout)
    # Then: the block barrier is admitted as a compiler thread primitive with no findings.
    assert findings == set()
    device_edges = [
        edge
        for unit in audit_mojo_layout(layout)
        for edge in unit.edges
        if edge.path == device_path.relative_to(tmp_path).as_posix()
    ]
    assert any(
        edge.target.kind == "standard_library" and edge.target.name == "max.gpu.barrier"
        for edge in device_edges
    )


def test_should_admit_device_barrier_when_exact_graph_kernel_is_designated(tmp_path: Path) -> None:
    # Given: Only the graph kernel has the selected device-only barrier designation.
    layout = _fixture(tmp_path)
    path = tmp_path / "src/mojo/kamerton_mojo/kernels/max_gpu_graph.mojo"
    path.write_text("from max.gpu.sync import barrier\n")
    cast(dict[str, object], layout.document)["device_kernel_imports"] = [
        {"path": path.relative_to(tmp_path).as_posix(), "reference": "max.gpu.sync.barrier"}
    ]
    # When: The existing Mojo reader applies the exact source/target scope.
    findings = _findings(layout)
    # Then: the actual exact graph barrier is admitted, with no source-byte fingerprint.
    assert findings == set()
    assert any(
        edge.target.name == "max.gpu.sync.barrier"
        for unit in audit_mojo_layout(layout)
        for edge in unit.edges
    )


def test_should_reject_host_optimizer_when_adapter_has_only_named_device_ports(
    tmp_path: Path,
) -> None:
    # Given: An adapter imports a host update algorithm outside its declared port.
    layout = _fixture(tmp_path)
    path = tmp_path / "src/mojo/kamerton_mojo/engine/adapter.mojo"
    path.write_text("from kamerton_mojo.optimizer.step import apply_step\n")
    engine = cast(list[dict[str, object]], layout.document["engines"])[0]
    engine["backend_adapter_files"] = [path.relative_to(tmp_path).as_posix()]
    cast(dict[str, object], layout.document)["optimizer_device_import_modules"] = [
        "kamerton_mojo.optimizer.device.device_update_authority"
    ]
    # When: The reducer resolves the dependency to optim and enforces its exact module scope.
    findings = _findings(layout)
    # Then: A whole-optim exception cannot admit this host algorithm.
    assert "ARCH_EDGE_EXCEPTION_SCOPE" in findings


def test_should_admit_optimizer_port_when_adapter_imports_exact_named_module(
    tmp_path: Path,
) -> None:
    # Given: A backend adapter and its expressly named optimizer-owned device contract.
    layout = _fixture(tmp_path)
    adapter = tmp_path / "src/mojo/kamerton_mojo/engine/adapter.mojo"
    adapter.write_text(
        "from kamerton_mojo.optimizer.device.device_update_authority import "
        "_OptimizerDeviceUpdateAuthority\n"
    )
    port = tmp_path / "src/mojo/kamerton_mojo/optimizer/device/device_update_authority.mojo"
    port.parent.mkdir(parents=True, exist_ok=True)
    port.write_text("from std.collections import List\n")
    engine = cast(list[dict[str, object]], layout.document["engines"])[0]
    engine["backend_adapter_files"] = [adapter.relative_to(tmp_path).as_posix()]
    cast(dict[str, object], layout.document)["optimizer_device_import_modules"] = [
        "kamerton_mojo.optimizer.device.device_update_authority"
    ]
    # When: The existing reducer applies the named port and existing backend exception.
    findings = _findings(layout)
    # Then: The narrowed import scope admits the legitimate port, not unrelated host algorithms.
    assert "ARCH_EDGE_EXCEPTION_SCOPE" not in findings


def test_should_reject_optimizer_barrier_when_graph_kernel_exception_is_present(
    tmp_path: Path,
) -> None:
    # Given: The graph-only exception and a planted synchronization import in optimizer scope.
    layout = _fixture(tmp_path)
    path = tmp_path / "src/mojo/kamerton_mojo/optimizer/__init__.mojo"
    path.write_text("from max.gpu.sync import barrier\n")
    cast(dict[str, object], layout.document)["device_kernel_imports"] = [
        {
            "path": "src/mojo/kamerton_mojo/kernels/max_gpu_graph.mojo",
            "reference": "max.gpu.sync.barrier",
        }
    ]
    # When: The same exact exception is considered for a different owner.
    findings = _findings(layout)
    # Then: Optimizer synchronization remains adapter-owned and its planted import fails.
    assert "ARCH_EDGE_ADAPTER_BOUNDARY" in findings


def test_should_refuse_private_path_when_layout_is_intended_for_installation(
    tmp_path: Path,
) -> None:
    # Given: an absolute/private native role path, not a repository-relative designation.
    layout = _fixture(tmp_path)
    records = cast(list[dict[str, object]], layout.document["native_source_roles"])
    records.append({"path": "/private/src/mojo/unit.c", "owner": "runner"})
    # When: the layout reader resolves native architecture roles.
    # Then: it fails closed rather than accepting a workstation-specific binding.
    with pytest.raises(ArchitectureEdgeError, match="repository-relative"):
        tuple(audit_mojo_layout(layout))


def test_should_fire_missing_unit_when_mojo_facade_has_no_sources(tmp_path: Path) -> None:
    # Given: one deleted applicable facade body.
    layout = _fixture(tmp_path)
    (tmp_path / "src/mojo/kamerton_mojo/optimizer/__init__.mojo").unlink()
    # When: the complete designated unit is audited.
    findings = _findings(layout)
    # Then: the missing applicable facade cannot become an empty pass.
    assert "ARCH_EDGE_UNIT_MISSING" in findings


def test_should_refuse_unclassified_native_unit_when_its_role_is_not_designated(
    tmp_path: Path,
) -> None:
    # Given: a real new compiled C unit with no native architecture role.
    layout = _fixture(tmp_path)
    native = tmp_path / "src/mojo/native/transport.c"
    native.parent.mkdir()
    native.write_text("int kamerton_mojo_capture(int ordinal) { return ordinal; }\n")
    # When: the ordinary layout reader discovers actual compiled production units.
    findings = _findings(layout)
    # Then: source completeness remains enforced without a fingerprint inventory.
    assert findings == {"ARCH_EDGE_PACKAGE_REFERENCE"}
    records = cast(list[dict[str, object]], layout.document["native_source_roles"])
    records.append({"path": native.relative_to(tmp_path).as_posix(), "owner": "runner"})
    assert _findings(layout) == set()


def test_should_allow_declared_alternative_transport_when_co_linked_duplicates_are_refused(
    tmp_path: Path,
) -> None:
    # Given: the declared mutually exclusive query transport pair vs a second co-linked file.
    layout = _fixture(tmp_path)
    primary = tmp_path / "src/mojo/native/max_gpu_query_transport.c"
    cpu_stub = tmp_path / "src/mojo/native/max_gpu_query_transport_cpu_only.c"
    primary.parent.mkdir(parents=True)
    body = "int kamerton_mojo_capture(int ordinal) { return ordinal; }\n"
    primary.write_text(body)
    cpu_stub.write_text(body)
    records = cast(list[dict[str, object]], layout.document["native_source_roles"])
    records.append({"path": primary.relative_to(tmp_path).as_posix(), "owner": "engine"})
    records.append({"path": cpu_stub.relative_to(tmp_path).as_posix(), "owner": "engine"})
    # When: the declared pair shares an owner, disagrees on owner, or an arbitrary duplicate exists.
    # Then: only the declared alternative pair with matching owner passes.
    assert _findings(layout) == set()
    records[-1]["owner"] = "runner"
    with pytest.raises(ArchitectureEdgeError, match="ambiguous ownership"):
        tuple(audit_mojo_layout(layout))
    records[-1]["owner"] = "engine"
    duplicate = tmp_path / "src/mojo/native/extra_duplicate.c"
    duplicate.write_text(body)
    records.append({"path": duplicate.relative_to(tmp_path).as_posix(), "owner": "engine"})
    with pytest.raises(ArchitectureEdgeError, match="duplicate co-linked definition"):
        tuple(audit_mojo_layout(layout))


def test_should_resolve_live_mojo_memory_policy_edges_when_header_defines_symbol() -> None:
    # Given: the live repository Mojo layout and real Mojo callers of the shared policy header.
    decision = json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    matrix = load_dependency_matrix(decision)
    document = json.loads((_ROOT / "spec/mojo-package-layout.json").read_bytes())
    layout = LayoutInput(
        _ROOT, document, "spec/mojo-package-layout.json", frozenset({"mojo"}), decision, matrix
    )
    # When: audit_mojo_layout scans live Mojo sources and included native headers.
    edges = [
        edge
        for unit in audit_mojo_layout(layout)
        for edge in unit.edges
        if edge.target.name == "kamerton_mojo_max_gpu_apply_default_memory_policy"
    ]
    # Then: both real Mojo callers resolve the header-defined symbol to the engine role.
    paths = {edge.path for edge in edges}
    assert "src/mojo/kamerton_mojo/engine/max_gpu/max_gpu_capability_query.mojo" in paths
    assert "src/mojo/kamerton_mojo/runner/native/native_paths.mojo" in paths
    assert all(edge.target.kind == "role" and edge.target.role == "engine" for edge in edges)


def test_should_resolve_included_header_symbol_when_commented_include_is_ignored(
    tmp_path: Path,
) -> None:
    # Given: a C source including a local header defining a Mojo FFI helper, plus a commented-out
    # include for a second header whose symbol must not be registered.
    layout = _fixture(tmp_path)
    native_dir = tmp_path / "src/mojo/native"
    native_dir.mkdir()
    (native_dir / "shared_helper.h").write_text(
        "int kamerton_mojo_header_helper(int value) { return value; }\n"
    )
    (native_dir / "commented_only.h").write_text(
        "int kamerton_mojo_commented_helper(int value) { return value; }\n"
    )
    source = native_dir / "transport.c"
    source.write_text(
        '#include "shared_helper.h"\n// #include "commented_only.h"\n'
        "int kamerton_mojo_primary(int value) { return kamerton_mojo_header_helper(value); }\n"
    )
    records = cast(list[dict[str, object]], layout.document["native_source_roles"])
    records.append({"path": source.relative_to(tmp_path).as_posix(), "owner": "runner"})
    runner_path = tmp_path / "src/mojo/kamerton_mojo/runner/__init__.mojo"
    runner_path.write_text(
        'from std.ffi import external_call\nexternal_call["kamerton_mojo_header_helper", Int32]()\n'
    )
    # When: Mojo calls the included helper vs the commented-out helper.
    # Then: the real included helper resolves to runner; the commented-out one stays unclassified.
    assert _findings(layout) == set()
    runner_path.write_text(
        "from std.ffi import external_call\n"
        'external_call["kamerton_mojo_commented_helper", Int32]()\n'
    )
    assert _findings(layout) == {"ARCH_EDGE_UNCLASSIFIED"}
