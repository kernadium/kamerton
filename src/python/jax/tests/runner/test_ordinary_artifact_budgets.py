"""Exact transport bounds and real capacity-query guards, without model allocation."""

import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_canonical.tensorpack import TensorPackResourceBudget
from kamerton_python_shared.data_type.artifact_budgets import record_budget
from kamerton_python_shared.host_capacity import MaterializationLimit
from kamerton_python_shared.runner.artifact_formats import TENSORPACK_FORMAT
from optimizer.state.optimizer_state_test_support import optimizer_configuration

from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.engine import _materialization_capacity as capacity
from kamerton_jax.optimizer import persistence_codec
from kamerton_jax.optimizer.errors import OptimizerStateError, OptimizerStateErrorCode
from kamerton_jax.runner import _artifact_budgets as budgets
from kamerton_jax.runner._ordinary_admission import ORDINARY_BUDGET
from kamerton_jax.runner._ordinary_artifacts import read_artifact
from kamerton_jax.runner._ordinary_errors import OrdinaryRequestError
from kamerton_jax.runner.training import _apply_gradient
from kamerton_jax.tensorpack import TensorRecord


def _network_configuration() -> ConfigurationRecord:
    original = optimizer_configuration("adamw32")
    return replace(
        original,
        model_configuration=replace(
            original.model_configuration,
            input_width=32,
            model_width=768,
            intermediate_width=2048,
            block_count=16,
            output_width=1,
            output_bias=False,
        ),
    )


def test_should_refuse_state_writer_when_its_inventory_exceeds_the_reader_record_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: valid tiny-width parameters below65536 records but moments above that ceiling.
    original = optimizer_configuration("adamw32")
    configuration = replace(
        original, model_configuration=replace(original.model_configuration, block_count=8192)
    )
    reader = Mock(side_effect=AssertionError("writer ceiling must precede resident source reads"))
    monkeypatch.setattr(persistence_codec, "_parameter_source_reader", Mock(read_source=reader))
    # When: a persistence writer derives its exact configured resource budget.
    with pytest.raises(OptimizerStateError) as refused:
        persistence_codec.persistence_context(configuration, Mock())
    # Then: it cannot emit state that the unchanged ordinary reader would reject.
    assert refused.value.code is OptimizerStateErrorCode.EXTENT_UNREPRESENTABLE
    reader.assert_not_called()


def test_should_derive_full_network2_extent_when_only_host_metadata_is_planned() -> None:
    # Given: the actual pilot shape, not a tiny numerical fixture.
    configuration = _network_configuration()
    # When: each configured artifact role derives its own physical storage extent.
    parameters = budgets.parameter_budget(configuration)
    optimizer = budgets.artifact_budget(configuration, "optimizer_state_tensorpack")
    source = budgets.artifact_budget(configuration, "step_00000000_input")
    # Then: FP32 masters exceed the old adapter ceiling but input cannot borrow that bound.
    assert parameters.maximum_total_payload_byte_count == 302_143_488
    assert parameters.maximum_tensor_count == 67
    assert parameters.maximum_file_byte_count > ORDINARY_BUDGET.maximum_file_byte_count
    assert optimizer.maximum_total_payload_byte_count > parameters.maximum_total_payload_byte_count
    assert source.maximum_total_payload_byte_count == 2 * 32 * 4


def test_should_refuse_record_expansion_when_existing_count_limit_is_exceeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an otherwise legal configuration requiring hundreds of millions of records.
    original = _network_configuration()
    configuration = replace(
        original, model_configuration=replace(original.model_configuration, block_count=100_000_000)
    )

    def unexpected_expansion(*_args: object) -> None:
        raise AssertionError("record ceiling must precede descriptor enumeration")

    monkeypatch.setattr(budgets, "plan_parameter_shapes", unexpected_expansion)
    # When: the ordinary configured budget is selected before any storage allocation.
    with pytest.raises(ValueError, match="record-count resource budget") as refused:
        budgets.parameter_budget(configuration)
    # Then: even a regression cannot enumerate the giant plan in this control.
    assert refused.type is ValueError


@pytest.mark.parametrize(
    "role",
    ["parameters", "optimizer_state_tensorpack", "step_00000000_input"],
    ids=("parameters", "optimizer-state", "first-input"),
)
def test_should_refuse_role_overflow_when_no_artifact_file_exists(
    tmp_path: Path, role: str
) -> None:
    # Given: one byte beyond this role's exact configured file extent, with no actual file.
    configuration = _network_configuration()
    budget = budgets.artifact_budget(configuration, role)
    reference = RequestArtifactReference(
        name=role,
        contract_id=TENSORPACK_FORMAT[0],
        media_type=TENSORPACK_FORMAT[1],
        path="absent.tpk",
        byte_count=str(budget.maximum_file_byte_count + 1),
        sha256="a" * 64,
    )
    # When: transport admission applies the role-specific bound, not a larger unrelated role.
    with pytest.raises(OrdinaryRequestError, match="resource budget"):
        read_artifact(reference, tmp_path, TENSORPACK_FORMAT, configuration=configuration)
    # Then: no file or payload was created to exercise the refusal.
    assert not tuple(tmp_path.iterdir())


@pytest.mark.parametrize(
    "required", [sys.maxsize + 1, -1, True], ids=("overflow", "negative", "boolean")
)
def test_should_refuse_unrepresentable_aggregate_when_native_capacity_is_checked(
    required: int,
) -> None:
    # Given: a value that cannot represent a valid aggregate byte extent.
    # When: the actual native host guard receives it.
    with pytest.raises(ValueError, match="not representable") as refused:
        capacity.require_host_capacity(required, "control")
    # Then: no unavailable-runtime fallback can turn overflow into admission.
    assert refused.type is ValueError


def test_should_keep_unknown_capacity_distinct_when_actual_query_has_no_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: unknown then finite-zero actual query responses; neither is free memory.
    monkeypatch.setattr(capacity, "query_host_limit", lambda: None)
    # When: representable known bytes are checked with no observed limit.
    capacity.require_host_capacity(302_143_488, "control")
    monkeypatch.setattr(
        capacity, "query_host_limit", lambda: MaterializationLimit(0, "TEST_ONLY:zero")
    )
    with pytest.raises(MemoryError, match="TEST_ONLY:zero") as refused:
        capacity.require_host_capacity(1, "control")
    # Then: a finite zero is enforced while unknown remains an allocator backstop.
    assert refused.type is MemoryError


def test_should_preserve_codec_overflow_when_exact_record_extent_is_derived() -> None:
    # Given: an impossible TensorPack payload, not an allocated array.
    # When: exact extent planning delegates to the designated canonical codec owner.
    with pytest.raises(
        ValueError, match="optimizer state TensorPack extent exceeds its unsigned wire fields"
    ) as refused:
        record_budget((("input", 4, (1 << 64,)),))
    # Then: model-derived limits do not bypass the format's integer/shape limits.
    assert refused.type is ValueError


def test_should_use_parameter_extent_when_isolated_apply_decodes_a_gradient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the real model budget and a reader sentinel, not a valid gradient fixture.
    configuration = _network_configuration()
    observed: list[TensorPackResourceBudget] = []

    def decoder(
        _payload: bytes, _digest: str, *, resource_budget: TensorPackResourceBudget
    ) -> tuple[TensorRecord, ...]:
        observed.append(resource_budget)
        return ()

    monkeypatch.setattr(_apply_gradient, "tensor_records", decoder)
    reference = RequestArtifactReference(
        name="gradient_snapshot",
        contract_id=TENSORPACK_FORMAT[0],
        media_type=TENSORPACK_FORMAT[1],
        path="absent.tpk",
        byte_count="1",
        sha256="a" * 64,
    )
    # When: isolated apply selects its decoder budget before rejecting the empty inventory.
    with pytest.raises(OrdinaryRequestError):
        _apply_gradient._gradient_records(configuration, reference, b"")
    # Then: the same configured master extent reaches decode; no numerical success is claimed.
    assert observed == [budgets.parameter_budget(configuration)]


def test_should_map_unrepresentable_optimizer_state_extent_to_usage_error_when_budget_is_derived(
    tmp_path: Path,
) -> None:
    # Given: a model whose parameters fit in sys.maxsize but whose optimizer state exceeds it.
    original = optimizer_configuration("adamw32")
    configuration = replace(
        original,
        model_configuration=replace(
            original.model_configuration,
            input_width=1,
            model_width=1 << 30,
            intermediate_width=1 << 29,
            block_count=1,
            output_width=1,
            output_bias=False,
        ),
    )
    reference = RequestArtifactReference(
        name="optimizer_state_tensorpack",
        contract_id=TENSORPACK_FORMAT[0],
        media_type=TENSORPACK_FORMAT[1],
        path="absent.tpk",
        byte_count="1",
        sha256="a" * 64,
    )
    # When: artifact budgeting and ordinary artifact admission evaluate that configuration.
    with pytest.raises(ValueError, match="complete optimizer-state byte extent") as budget_error:
        budgets.artifact_budget(configuration, "optimizer_state_tensorpack")
    with pytest.raises(OrdinaryRequestError) as admission_error:
        read_artifact(reference, tmp_path, TENSORPACK_FORMAT, configuration=configuration)
    # Then: the refusal maps to a usage/configuration error with exit code 2 and creates no file.
    assert budget_error.type is ValueError
    assert admission_error.value.status == "usage_or_configuration_error"
    assert admission_error.value.exit_code == 2
    assert "complete optimizer-state byte extent" in str(admission_error.value)
    assert not tuple(tmp_path.iterdir())
