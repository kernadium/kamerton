"""Model-derived runner extents, without allocating full network-2 state in unit tests."""

import hashlib
import json
from pathlib import Path

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_python_shared.data_type import artifact_budgets as shared_artifact_budgets
from kamerton_python_shared.runner.artifact_formats import (
    TENSORPACK_CONTRACT,
    TENSORPACK_MEDIA_TYPE,
)

from kamerton_triton import engine
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    OptimizerVariant,
    parse_configuration,
)
from kamerton_triton.engine.errors import ParameterInitializationError
from kamerton_triton.runner import _artifact_budgets, _ordinary_artifacts
from kamerton_triton.runner._artifact_budgets import artifact_budget, parameter_budget
from kamerton_triton.runner._ordinary_artifacts import (
    FORWARD_RESOURCE_BUDGET,
    read_artifact,
    require_parameter_budget,
)
from kamerton_triton.runner._ordinary_errors import ForwardRequestError
from kamerton_triton.runner._ordinary_execution import _classify
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration
from tests.optimizer.state.optimizer_state_test_support import optimizer_configuration


def _network_configuration() -> AdmittedConfiguration:
    document = json.loads(admitted_graph_configuration().serialize())
    document["optimizer_configuration"] = json.loads(
        optimizer_configuration(OptimizerVariant.ADAMW32).serialize()
    )["optimizer_configuration"]
    document["model_configuration"].update(
        input_width=32,
        model_width=768,
        intermediate_width=2048,
        block_count=16,
        output_width=1,
        output_bias=False,
    )
    payload = rfc8785.dumps(document)
    return parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def should_admit_full_network2_extent_when_planning_without_model_storage() -> None:
    # Given: the real pilot model, not the tiny convenience workload.
    configuration = _network_configuration()
    # When: ordinary runner planning derives its transport/allocation bounds.
    require_parameter_budget(configuration)
    budget = parameter_budget(configuration)
    # Then: 302 MB of FP32 masters/gradients is admitted, without changing a literal ceiling.
    assert budget.maximum_total_payload_bytes == 302_143_488
    assert budget.maximum_tensor_count == 67
    assert budget.maximum_file_bytes > FORWARD_RESOURCE_BUDGET.maximum_file_bytes


def should_refuse_huge_record_count_when_no_descriptor_or_extent_has_been_expanded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: A representable model would otherwise expand400million descriptors.
    document = json.loads(_network_configuration().serialize())
    document["model_configuration"]["block_count"] = 100_000_000
    payload = rfc8785.dumps(document)
    configuration = parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )

    def unexpected_expansion(*_args: object) -> None:
        raise AssertionError("record ceiling must precede descriptor/extent expansion")

    monkeypatch.setattr(_artifact_budgets, "plan_parameter_shapes", unexpected_expansion)
    monkeypatch.setattr(shared_artifact_budgets, "tensorpack_extent", unexpected_expansion)
    # When: Native admission applies its preserved independent record-count budget.
    with pytest.raises(ForwardRequestError) as caught:
        require_parameter_budget(configuration)
    # Then: This control cannot allocate a huge layout even if the guard regresses.
    assert caught.value.exit_code == 2
    assert (
        str(caught.value)
        == "parameter plan exceeds its implementation record-count resource budget"
    )


@pytest.mark.parametrize(
    "role",
    [
        pytest.param("parameters", id="parameter-transport"),
        pytest.param("optimizer_state_tensorpack", id="optimizer-transport"),
        pytest.param("gradient_snapshot", id="gradient-transport"),
    ],
)
def should_refuse_artifact_transport_when_known_payload_exceeds_capacity_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    # Given: Authenticated target shape, no file, and an injected runtime LIMIT.
    reference = RequestArtifactReference(
        name=role,
        contract_id=TENSORPACK_CONTRACT,
        media_type=TENSORPACK_MEDIA_TYPE,
        path="absent.tpk",
        byte_count="1",
        sha256="a" * 64,
    )
    monkeypatch.setattr(
        engine, "query_host_limit", lambda: engine.MaterializationLimit(1, "TEST_ONLY:limit")
    )

    def unexpected_read(*_args: object) -> None:
        raise AssertionError("known storage guard must precede artifact read")

    monkeypatch.setattr(_ordinary_artifacts, "read_authenticated_file", unexpected_read)
    # When: The model-derived payload, not the declared one byte, exceeds capacity.
    with pytest.raises(ParameterInitializationError) as caught:
        read_artifact(reference, tmp_path, configuration=_network_configuration())
    # Then: Typed allocation refusal preserves limit/source without any file access.
    failure = _classify(caught.value)
    assert failure.exit_code == 1
    assert failure.status == "failed"
    assert failure.reason_code == "allocation_failed"
    assert "exceeds limit 1 from TEST_ONLY:limit" in str(caught.value)


@pytest.mark.parametrize(
    "fixed_cache_budget",
    [pytest.param(False, id="over-model-bound"), pytest.param(True, id="fixed-cache-ceiling")],
)
def should_refuse_oversized_declaration_when_no_artifact_has_been_read(
    tmp_path: Path,
    fixed_cache_budget: bool,
) -> None:
    # Given: an authenticated model-derived bound, or the fixed forward cache-reader ceiling.
    budget = (
        FORWARD_RESOURCE_BUDGET
        if fixed_cache_budget
        else parameter_budget(_network_configuration())
    )
    reference = RequestArtifactReference(
        name="activation_cache" if fixed_cache_budget else "parameters",
        contract_id=TENSORPACK_CONTRACT,
        media_type=TENSORPACK_MEDIA_TYPE,
        path="absent.tpk",
        byte_count=str(budget.maximum_file_bytes + 1),
        sha256="a" * 64,
    )
    # When: an over-budget artifact is declared, with no file available to read.
    with pytest.raises(ForwardRequestError) as caught:
        read_artifact(reference, tmp_path, budget=budget)
    # Then: typed refusal precedes I/O; neither truncation nor partial acceptance can occur.
    assert caught.value.exit_code == 2
    assert "resource budget" in str(caught.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "role",
    [
        pytest.param("parameters", id="parameter-reader"),
        pytest.param("optimizer_state_tensorpack", id="optimizer-state-reader"),
        pytest.param("gradient_snapshot", id="gradient-reader"),
    ],
)
def should_authenticate_large_transport_when_its_own_role_allows_more_than_sixteen_mib(
    tmp_path: Path, role: str
) -> None:
    # Given: >16MiB identity-authenticated transport bytes, not a valid TensorPack/state claim.
    payload = bytes((16 << 20) + 1)
    (tmp_path / "artifact.tpk").write_bytes(payload)
    reference = RequestArtifactReference(
        name=role,
        contract_id=TENSORPACK_CONTRACT,
        media_type=TENSORPACK_MEDIA_TYPE,
        path="artifact.tpk",
        byte_count=str(len(payload)),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    # When: the ordinary configured reader selects the exact parameter/optimizer/gradient bound.
    actual = read_artifact(reference, tmp_path, configuration=_network_configuration())
    # Then: bytes beyond the 16 MiB fixed-budget ceiling are read without conversion.
    assert actual == payload


@pytest.mark.parametrize(
    "role",
    [
        pytest.param("parameters", id="parameters"),
        pytest.param("optimizer_state_tensorpack", id="optimizer-state"),
        pytest.param("gradient_snapshot", id="gradient"),
        pytest.param("input", id="input-not-state-sized"),
        pytest.param("target", id="target-not-state-sized"),
        pytest.param("step_00000000_input", id="ordered-input-not-state-sized"),
        pytest.param("step_00000000_target", id="ordered-target-not-state-sized"),
    ],
)
def should_refuse_before_io_when_declaration_exceeds_its_role_not_another_roles_limit(
    tmp_path: Path, role: str
) -> None:
    # Given: exact network2 role bounds; no source file exists.
    configuration = _network_configuration()
    budget = artifact_budget(configuration, role)
    reference = RequestArtifactReference(
        name=role,
        contract_id=TENSORPACK_CONTRACT,
        media_type=TENSORPACK_MEDIA_TYPE,
        path="missing.tpk",
        byte_count=str(budget.maximum_file_bytes + 1),
        sha256="a" * 64,
    )
    # When: the configured production reader authenticates its role before opening the file.
    with pytest.raises(ForwardRequestError) as caught:
        read_artifact(reference, tmp_path, configuration=configuration)
    # Then: even a small input cannot borrow the optimizer/cache's much larger read allowance.
    assert caught.value.exit_code == 2
    assert str(caught.value) == "forward input exceeds its implementation resource budget"
    assert list(tmp_path.iterdir()) == []
