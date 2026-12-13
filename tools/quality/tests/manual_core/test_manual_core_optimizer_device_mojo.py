"""Focused controls for ARCH-001 Mojo optimizer-device source roles."""

import json
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from kamerton_quality.manual_core._manual_core_scopes import load_scope_registry
from kamerton_quality.manual_core.manual_core import check_manual_core

from tools.quality.tests.manual_core.manual_core_optimizer_device_test_support import (
    _write_source,
    assert_optimizer_device_role_roots,
    retain_registered_julia_sources,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_SCOPE_PATH = Path("spec/manual-core-scopes.json")
_EXCEPTION_PATH = Path("spec/manual-core-exceptions.json")
_HOST_ROOT = Path("src/mojo/kamerton_mojo/optimizer")
_DEVICE_ROOT = _HOST_ROOT / "device_program"
_ADAPTER_ROOT = Path("src/mojo/kamerton_mojo/engine/_internal")
_STATIC_BINDING_COUNT = 16


def _fixture(root: Path) -> Path:
    # The scope registry binds native/Julia roles through the real engine and ARCH
    # records; preview metadata also requires its current contained documentation files.
    registry = json.loads((_REPOSITORY_ROOT / "spec/engines.json").read_bytes())
    documentation = {
        Path(path) for row in registry["engines"] for path in row["documentation"].values()
    }
    for logical_path in {
        _SCOPE_PATH,
        _EXCEPTION_PATH,
        Path("spec/engines.json"),
        Path("spec/decisions/ARCH-001.json"),
        Path("spec/quality-gates.json"),
        *documentation,
    }:
        destination = root / logical_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((_REPOSITORY_ROOT / logical_path).read_bytes())
    # Registered Rust device roles require their production module trees even in
    # an isolated Mojo control; retain the real source rather than disabling roles.
    for family in ("cubecl", "burn"):
        source_root = _REPOSITORY_ROOT / "src/rust" / family / "src"
        for source in source_root.rglob("*.rs"):
            destination = root / source.relative_to(_REPOSITORY_ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
    retain_registered_julia_sources(root)
    return root


def _rule_ids(root: Path) -> tuple[str, ...]:
    return tuple(finding.rule_id for finding in check_manual_core(root).findings)


def test_should_authenticate_exact_mojo_roles_when_scope_registry_is_loaded() -> None:
    # Given: the exact v1 scope registry.
    # When: its roles and bindings are authenticated.
    registry = load_scope_registry(_REPOSITORY_ROOT)
    role = next(role for role in registry.optimizer_device_roles if role.engine_id == "mojo")
    # Then: mojo alone owns these exact Mojo source roles and closed programs.
    assert (role.engine_id, role.projection_id) == ("mojo", "mojo")
    assert_optimizer_device_role_roots(
        role,
        host_root=_HOST_ROOT,
        device_root=_DEVICE_ROOT,
        adapter_root=_ADAPTER_ROOT,
    )
    assert role.device_permitted_compiler_namespaces == (
        "max.gpu.barrier",
        "max.gpu.block_dim",
        "max.gpu.block_idx",
        "max.gpu.thread_idx",
    )
    assert role.host_forbidden_namespaces == ("max.gpu",)
    assert len(role.static_program_bindings) == _STATIC_BINDING_COUNT
    assert tuple(binding.rsplit("#", 1)[-1] for binding in role.static_program_bindings) == (
        "fill_fp32_device_kernel",
        "fill_uint64_device_kernel",
        "advance_adamw32_products_device_kernel",
        "advance_adamw32_update_count_device_kernel",
        "adamw32_parameter_device_kernel",
        "validate_reset_fp32_state_device_kernel",
        "reset_parameter_device_kernel",
        "reset_fp32_moment_device_kernel",
        "reset_cohort_products_device_kernel",
        "decode_reset_q8_moment_device_kernel",
        "encode_reset_q8_moment_device_kernel",
        "fill_uint8_device_kernel",
        "validate_q8_moment_device_kernel",
        "hybrid_q8_adamw_parameter_device_kernel",
        "encode_q8_moment_device_kernel",
        "gradient_payload_crc_device_kernel",
    )


def test_should_pass_exact_static_program_and_adapter_launch_when_scanned(
    tmp_path: Path,
) -> None:
    # Given: one complete registered device unit and static MAX adapter launches.
    root = _fixture((tmp_path / "repo").resolve())
    definitions = (
        "fill_fp32_device_kernel",
        "fill_uint64_device_kernel",
        "advance_adamw32_products_device_kernel",
        "advance_adamw32_update_count_device_kernel",
        "adamw32_parameter_device_kernel",
    )
    _write_source(
        root,
        _DEVICE_ROOT / "max_gpu_adamw32.mojo",
        "from max.gpu import thread_idx\n\n"
        + "\n".join(f"def {name}():\n    _ = thread_idx.x\n" for name in definitions),
    )
    _write_source(
        root,
        _ADAPTER_ROOT / "max_gpu_adamw32_adapter.mojo",
        "from max.gpu.host import DeviceContext\n\n"
        "def launch(context: DeviceContext):\n"
        + "".join(f"    context.enqueue_function[{name}]()\n" for name in definitions),
    )
    # When: the existing manual_core gate scans the source.
    # Then: it accepts exact ownership and binding.
    result = check_manual_core(root)
    assert result.status == "passed"
    assert result.findings == ()


@pytest.mark.parametrize(
    ("logical_path", "source", "expected_rule"),
    (
        pytest.param(
            Path("src/mojo/other/optimizer/device_program/update.mojo"),
            "from max.gpu import thread_idx\n",
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            id="unregistered-program",
        ),
        pytest.param(
            _HOST_ROOT / "state.mojo",
            "from max.gpu import thread_idx as compiler_thread\n",
            "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
            id="host-compiler-alias",
        ),
        pytest.param(
            _HOST_ROOT / "state.mojo",
            "from max.gpu import barrier\n",
            "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
            id="host-block-barrier",
        ),
        pytest.param(
            _ADAPTER_ROOT / "optimizer.mojo",
            "from max.nn.optimizer import AdamW\ncomptime POLICY = AdamW\n",
            "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
            id="vendor-policy",
        ),
        pytest.param(
            _DEVICE_ROOT / "max_gpu_adamw32.mojo",
            "from kamerton_mojo.engine._internal.max_gpu_adamw32_adapter import (\n"
            "    enqueue_max_gpu_adamw32_parameter,\n"
            ")\n",
            "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
            id="program-adapter-cycle",
        ),
        pytest.param(
            _DEVICE_ROOT / "max_gpu_adamw32.mojo",
            "from max.gpu.host import DeviceContext\n",
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            id="program-host-runtime",
        ),
        pytest.param(
            _DEVICE_ROOT / "max_gpu_adamw32.mojo",
            "from max.gpu import DeviceContext\n",
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            id="program-unapproved-max-member",
        ),
        pytest.param(
            _DEVICE_ROOT / "max_gpu_adamw32.mojo",
            "from max.gpu.thread_idx import host\n",
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            id="compiler-member-not-namespace",
        ),
        pytest.param(
            _DEVICE_ROOT / "max_gpu_adamw32.mojo",
            "from std.gpu import thread_idx\n",
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            id="disallowed-compiler-namespace",
        ),
    ),
)
def test_should_report_exact_role_violation_when_mojo_optimizer_source_is_scanned(
    tmp_path: Path,
    logical_path: Path,
    source: str,
    expected_rule: str,
) -> None:
    # Given: one isolated mojo optimizer-device source-boundary violation.
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, logical_path, source)
    # When: the Mojo-aware scanner scans the isolated fixture.
    # Then: it emits only its dedicated ARCH-001 rule.
    assert set(_rule_ids(root)) == {expected_rule}


def test_should_reject_when_mojo_compiler_namespace_registry_is_widened(
    tmp_path: Path,
) -> None:
    # Given: canonical scope bytes with one unapproved Mojo runtime namespace.
    root = _fixture((tmp_path / "repo").resolve())
    document = cast(dict[str, Any], json.loads((root / _SCOPE_PATH).read_text(encoding="utf-8")))
    roles = cast(list[dict[str, Any]], document["optimizer_device_roles"])
    role = next(role for role in roles if role["engine_id"] == "mojo")
    namespaces = cast(list[str], role["device_permitted_compiler_namespaces"])
    namespaces.append("max.gpu.host")
    (root / _SCOPE_PATH).write_bytes(rfc8785.dumps(cast(Any, document)))
    # When: the closed registry is authenticated.
    result = check_manual_core(root)
    # Then: source permission cannot widen by changing the registry.
    assert result.status == "failed"
    assert _rule_ids(root) == ("MCORE_SCOPE_SCHEMA",)


def test_should_accept_mojo_role_split_when_checked_in_sources_are_scanned() -> None:
    # Given: the full checked-in Mojo family.
    # When: the family is scanned without execution.
    result = check_manual_core(_REPOSITORY_ROOT)
    # Then: all sixteen program entries remain statically bound to MAX adapters.
    assert result.status == "passed"
    assert result.findings == ()


@pytest.mark.parametrize(
    ("definition", "expected"),
    (
        pytest.param(
            "def _pack[DType: Int]():\n    _ = thread_idx.x\n"
            "def _enqueue():\n    context.enqueue_function[_pack[DType]]()\n",
            (),
            id="non-optimizer-private-graph-packing",
        ),
        pytest.param(
            "def hidden_update():\n    _ = thread_idx.x\n",
            ("MCORE_OPTIMIZER_DEVICE_SCOPE",),
            id="unbound-public-program",
        ),
        pytest.param(
            "def hidden_update[DType: Int]():\n    _ = thread_idx.x\n",
            ("MCORE_OPTIMIZER_DEVICE_SCOPE",),
            id="unbound-generic-public-program",
        ),
    ),
)
def test_should_project_optimizer_selection_when_internal_files_define_other_kernels(
    tmp_path: Path, definition: str, expected: tuple[str, ...]
) -> None:
    # Given: An internal file outside exact optimizer bindings, with private packing or a program.
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(
        root, _ADAPTER_ROOT / "kernel.mojo", "from max.gpu import thread_idx\n" + definition
    )
    # When: All adapter policy checks run, but static optimizer selection follows exact bindings.
    observed = _rule_ids(root)
    # Then: Private graph packing stays unrelated; public unbound compiler programs still refuse.
    assert observed == expected
