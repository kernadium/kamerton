"""Capacity preflight preserves lazy plans and refuses before materialization, not after OOM."""

import hashlib
import json
from pathlib import Path
from typing import Never

import pytest
import rfc8785
import torch
from kamerton_python_shared.data_type.storage import parameter_plan_extent

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import (
    ModelConfiguration,
    OptimizerVariant,
    parse_configuration,
    plan_parameter_shapes,
)
from kamerton_triton.engine import _materialization_capacity as capacity
from kamerton_triton.engine.errors import (
    EngineStateLoadError,
    EngineStateLoadErrorCode,
    ParameterInitializationError,
    ParameterInitializationErrorCode,
)
from kamerton_triton.engine.parameters import initialization
from kamerton_triton.engine.parameters import state as engine_state
from kamerton_triton.optimizer.inventory import (
    build_state_inventory,
    known_state_materialization_extent,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    admitted_configuration,
    torch_engine_device,
)


@pytest.mark.parametrize(
    "limit", [pytest.param(1, id="one-byte-limit"), pytest.param(0, id="zero-finite-limit")]
)
def should_refuse_huge_materialization_when_injected_limit_precedes_the_host_factory(
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
) -> None:
    # Given: A legal huge lazy model; the first real factory is a fail-fast sentinel.
    document = json.loads(initialization_configuration(admitted_configuration()).serialize())
    document["model_configuration"]["block_count"] = 100_000_000
    payload = rfc8785.dumps(document)
    configuration = parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    anchor = torch_backend.admit_contiguous_tensor(torch.zeros((1,), dtype=torch.float32))
    monkeypatch.setattr(
        capacity,
        "query_host_limit",
        lambda: capacity.MaterializationLimit(limit, "TEST_ONLY:limit"),
    )

    def unexpected_factory(*_args: object) -> Never:
        raise AssertionError("capacity guard must precede parameter enumeration/allocation")

    monkeypatch.setattr(initialization, "_materialize_host_parameters", unexpected_factory)
    # When: The actual library initializer is called, not a runner-only guard.
    with pytest.raises(ParameterInitializationError) as caught:
        initialization.initialize(
            configuration, torch_engine_device(anchor), initialization_input=initialization_input(0)
        )
    # Then: Even a guard regression cannot allocate this model in the test.
    assert caught.value.code is ParameterInitializationErrorCode.ALLOCATION_FAILED
    assert "known-byte lower bound" in str(caught.value)
    assert f"exceeds limit {limit} from TEST_ONLY:limit" in str(caught.value)


def should_admit_network2_known_host_bytes_when_capacity_limit_is_sufficient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: The real16-block target and an existing small native view for metadata size only.
    model = ModelConfiguration(32, 768, 2048, 16, 1, False, 1.0e-6)
    anchor = torch_backend.admit_contiguous_tensor(torch.zeros((1,), dtype=torch.float32))
    monkeypatch.setattr(
        capacity,
        "query_host_limit",
        lambda: capacity.MaterializationLimit(8 << 30, "TEST_ONLY:limit"),
    )
    # When: Known retained bytes are derived from fixed role prototypes, not a materialized model.
    known = capacity.known_host_parameter_bytes(model, anchor)
    capacity.require_host_parameter_capacity(model, anchor)
    # Then: Host payload plus ascertainable metadata fits, without claiming complete heap coverage.
    assert 302_143_488 < known < 8 << 30


def should_refuse_state_loading_when_capacity_limit_precedes_physical_plan_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: An authenticated huge model and a fail-fast physical-plan sentinel.
    document = json.loads(initialization_configuration(admitted_configuration()).serialize())
    document["model_configuration"]["block_count"] = 100_000_000
    payload = rfc8785.dumps(document)
    configuration = parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    anchor = torch_backend.admit_contiguous_tensor(torch.zeros((1,), dtype=torch.float32))
    monkeypatch.setattr(
        capacity, "query_host_limit", lambda: capacity.MaterializationLimit(1, "TEST_ONLY:limit")
    )

    def unexpected_expansion(*_args: object) -> Never:
        raise AssertionError("capacity guard must precede physical-plan expansion")

    monkeypatch.setattr(engine_state, "_physical_plan", unexpected_expansion)
    artifact = engine_state.EngineStateArtifact(1, "a" * 64, "b" * 64, "c" * 64)
    # When: The actual native loader receives declared input but has not read its source.
    with pytest.raises(EngineStateLoadError) as caught:
        engine_state.load_state(configuration, b"", artifact, torch_engine_device(anchor))
    # Then: The allocation refusal retains the known-byte extent/limit/source and nested cause.
    assert caught.value.code is EngineStateLoadErrorCode.ALLOCATION_FAILED
    assert "exceeds limit 1 from TEST_ONLY:limit" in str(caught.value)
    assert isinstance(caught.value.__cause__, ParameterInitializationError)


def should_skip_capacity_refusal_when_query_is_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: An unavailable runtime query and a factory that would expose accidental planning.
    monkeypatch.setattr(capacity, "query_host_limit", lambda: None)

    def unexpected_planning(*_args: object) -> Never:
        raise AssertionError("unknown capacity must not invent materialization admission")

    monkeypatch.setattr(capacity, "known_host_parameter_bytes", unexpected_planning)
    model = ModelConfiguration(1, 1, 1, 100_000_000, 1, False, 1.0e-6)
    anchor = torch_backend.admit_contiguous_tensor(torch.zeros((1,), dtype=torch.float32))
    # When: The optional guard sees no limit.
    # Then: Existing allocator/type backstops remain responsible; no huge allocation was requested.
    capacity.require_host_parameter_capacity(model, anchor)


@pytest.mark.parametrize(
    ("physical_kib", "parent", "child", "expected"),
    [
        pytest.param(8192, "1048576", "max", 1 << 20, id="finite-parent-child-max"),
        pytest.param(8192, "1048576", "524288", 1 << 19, id="tighter-child"),
        pytest.param(4, "1048576", "max", 4096, id="tighter-physical"),
        pytest.param(8192, "0", "max", 0, id="zero-finite-parent"),
    ],
)
def should_keep_tightest_visible_capacity_when_child_and_ancestor_limits_differ(
    tmp_path: Path, physical_kib: int, parent: str, child: str, expected: int
) -> None:
    # Given: A synthetic process cgroup tree; neither limit is an availability sample.
    proc = tmp_path / "proc"
    group = tmp_path / "group"
    (proc / "self").mkdir(parents=True)
    (group / "parent/child").mkdir(parents=True)
    (proc / "meminfo").write_text(f"MemTotal: {physical_kib} kB\n", encoding="utf-8")
    (proc / "self/cgroup").write_text("0::/parent/child\n", encoding="utf-8")
    (proc / "self/mountinfo").write_text(
        f"1 0 0:1 / {group} rw - cgroup2 cgroup rw\n", encoding="utf-8"
    )
    (group / "memory.max").write_text("max\n", encoding="utf-8")
    (group / "parent/memory.max").write_text(parent, encoding="utf-8")
    (group / "parent/child/memory.max").write_text(child, encoding="utf-8")
    # When: The same production query walks all visible ancestors.
    observed = capacity.query_host_limit(proc)
    # Then: A child's max never erases a finite ancestor, and the physical limit is also enforced.
    assert observed is not None and observed.byte_count == expected


def should_return_unknown_when_all_runtime_limit_files_are_unreadable(tmp_path: Path) -> None:
    # Given: No usable proc or mount hierarchy was observed.
    # When: The runtime query is attempted without fabricated defaults.
    observed = capacity.query_host_limit(tmp_path)
    # Then: Missing environmental knowledge is not a capability refusal.
    assert observed is None


@pytest.mark.parametrize(
    ("mount_root", "process", "maximum", "expected"),
    [
        pytest.param("/scope", "/scope", "1048576", 1 << 20, id="exact-mount-root"),
        pytest.param("/unrelated", "/scope/child", "0", 8 << 20, id="unrelated-bind-mount"),
    ],
)
def should_query_only_process_cgroup_when_mount_root_is_exact_or_unrelated(
    tmp_path: Path, mount_root: str, process: str, maximum: str, expected: int
) -> None:
    # Given: A mounted subtree whose membership is either exact or unrelated.
    proc, group = tmp_path / "proc", tmp_path / "group"
    (proc / "self").mkdir(parents=True)
    group.mkdir()
    (proc / "meminfo").write_text("MemTotal: 8192 kB\n", encoding="utf-8")
    (proc / "self/cgroup").write_text(f"0::{process}\n", encoding="utf-8")
    (proc / "self/mountinfo").write_text(
        f"1 0 0:1 {mount_root} {group} rw - cgroup2 cgroup rw\n", encoding="utf-8"
    )
    (group / "memory.max").write_text(maximum, encoding="utf-8")
    # When: The same production parser maps the process into this mount.
    observed = capacity.query_host_limit(proc)
    # Then: Exact-root membership is honored; unrelated subtree zero cannot constrain us.
    assert observed is not None and observed.byte_count == expected


@pytest.mark.parametrize(
    "integrated",
    [pytest.param(True, id="shared-host-domain"), pytest.param(False, id="separate-device-domain")],
)
def should_count_device_storage_in_its_own_domain_when_memory_is_shared_or_discrete(
    monkeypatch: pytest.MonkeyPatch, integrated: bool
) -> None:
    # Given: Actual small metadata and a separately stated device capacity.
    configuration = admitted_configuration()
    model = configuration.model_configuration
    anchor = torch_backend.admit_contiguous_tensor(torch.zeros((1,), dtype=torch.float32))
    host = capacity.known_host_parameter_bytes(model, anchor)
    payload = parameter_plan_extent(model)[1]
    monkeypatch.setattr(
        capacity, "query_host_limit", lambda: capacity.MaterializationLimit(host, "TEST_ONLY:host")
    )
    information = (capacity.MaterializationLimit(payload, "TEST_ONLY:device"), integrated)
    # When: Host source bytes and device masters must coexist during native upload.
    if integrated:
        with pytest.raises(ParameterInitializationError, match="TEST_ONLY:host"):
            capacity.require_host_parameter_capacity(model, anchor, information)
        monkeypatch.setattr(
            capacity,
            "query_host_limit",
            lambda: capacity.MaterializationLimit(host + payload, "TEST_ONLY:host"),
        )
    # Then: Shared memory uses one combined host domain; discrete bytes do not inflate host use.
    capacity.require_host_parameter_capacity(model, anchor, information)


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param(OptimizerVariant.ADAMW32, id="adamw32"),
        pytest.param(OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, id="hybrid_blockwise_adamw8bit"),
    ],
)
@pytest.mark.parametrize("bias", [pytest.param(False, id="no-bias"), pytest.param(True, id="bias")])
def should_match_existing_inventory_payload_when_fixed_role_counts_replace_expansion(
    variant: OptimizerVariant, bias: bool
) -> None:
    # Given: A modest multi-block shape, including q8-eligible matrices and tails.
    model = ModelConfiguration(32, 64, 97, 3, 2, bias, 1.0e-6)
    inventory = build_state_inventory(model, plan_parameter_shapes(model), variant)
    # When: The capacity path reuses the existing inventory factory on fixed prototypes.
    payload, metadata = known_state_materialization_extent(model, variant)
    # Then: Its payload is the same existing inventory's exact storage, not a new formula.
    expected = 8
    for parameter in inventory.parameter_moments:
        for moment in (parameter.first_moment, parameter.second_moment):
            expected += sum(spec.byte_extent for spec in moment.tensors)
    expected += inventory.first_beta_product.byte_extent + inventory.second_beta_product.byte_extent
    assert payload == expected
    assert metadata > 0
