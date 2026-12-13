"""Optimizer inventory fixtures and refusal assertions, shared once per Python family."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Never

import pytest
from kamerton_python_shared.configuration.metadata import ParameterDescriptor, ParameterShape
from kamerton_python_shared.optimizer.program import step_admission as optimizer_step_admission
from kamerton_python_shared.optimizer.state.inventory import MomentInventoryFields
from kamerton_python_shared.optimizer.state.values import (
    ParameterMomentFields,
    StateTensorFields,
)
from kamerton_python_shared.optimizer.state.variant import OptimizerVariant

_LARGE_NORMALIZATION_WIDTH = 4096  # Fixture: rank-one extent at the Q8 matrix threshold.
PARAMETER_GENERATION_ID = "17" * 32


@dataclass(frozen=True, slots=True)
class OptimizerFixtureSettings:
    """Group adjustable model and optimizer values for focused test fixtures."""

    input_width: int = 2
    model_width: int = 2
    intermediate_width: int = 3
    block_count: int = 1
    output_width: int = 2
    output_bias: bool = True
    batch_size: int = 2
    learning_rate: float = 0.001
    beta_one: float = 0.9
    beta_two: float = 0.999
    optimizer_epsilon: float = 1.0e-8
    weight_decay: float = 0.01


def capture_step_policy_failures[Error: Exception](
    invocations: tuple[Callable[[], object], Callable[[], object]],
    source_type: type[object],
    monkeypatch: pytest.MonkeyPatch,
    refusal_type: type[Error],
) -> tuple[Error, Error]:
    """Exercise native identity/source ordering and the actual activity allocation boundary."""

    def failed_snapshot(_source: object, _plan: object) -> Never:
        raise RuntimeError("injected parameter-source failure")

    def failed_activity(_count: int, _frozen_cohorts: frozenset[int]) -> Never:
        raise MemoryError("injected cohort-activity allocation failure")

    foreign_state, valid_state = invocations
    with monkeypatch.context() as patch:
        patch.setattr(source_type, "snapshot", failed_snapshot)
        with pytest.raises(refusal_type) as source_failure:
            foreign_state()
    with monkeypatch.context() as patch:
        patch.setattr(optimizer_step_admission, "cohort_activity", failed_activity)
        with pytest.raises(refusal_type) as activity_failure:
            valid_state()
    return source_failure.value, activity_failure.value


def capture_native_port_failure[Error: Exception](
    invoke: Callable[[], object],
    binding: tuple[type[object], str],
    failure: Exception,
    monkeypatch: pytest.MonkeyPatch,
    expected_type: type[Error],
) -> Error:
    """Inject one actual native port failure; callers assert their exact native policy."""

    def failed_port(_device: object, _request: object) -> Never:
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(binding[0], binding[1], failed_port)
        with pytest.raises(expected_type) as refused:
            invoke()
    return refused.value


def assert_optimizer_variant_contract(native_export: type[OptimizerVariant]) -> None:
    """Exercise shared identity, exact wire values and both exhaustive failure paths."""

    observed = native_export("adamw32")
    assert type(observed) is OptimizerVariant
    assert native_export is OptimizerVariant
    assert OptimizerVariant.ADAMW32.wire_value == "adamw32"
    assert OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT.wire_value == "hybrid_blockwise_adamw8bit"
    assert OptimizerVariant.ADAMW32.uses_blockwise_q8() is False
    assert OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT.uses_blockwise_q8() is True
    with pytest.raises(ValueError, match="'unknown' is not a valid OptimizerVariant"):
        OptimizerVariant("unknown")
    forged = str.__new__(OptimizerVariant, "unknown")
    object.__setattr__(forged, "_name_", "UNKNOWN")
    object.__setattr__(forged, "_value_", "unknown")
    with pytest.raises(AssertionError, match="Expected code to be unreachable"):
        _ = forged.wire_value
    with pytest.raises(AssertionError, match="Expected code to be unreachable"):
        forged.uses_blockwise_q8()


def assert_invalid_direct_receipt_output[Shape, DataType, Receipt](
    tensor: StateTensorFields[Shape, DataType, Receipt], expected_message: str
) -> None:
    """Exercise the actual native dataclass constructor; no receipt or seal is fabricated."""

    with pytest.raises(TypeError) as refused:
        replace(tensor, _output_index=1)
    assert str(refused.value) == expected_message


def incomplete_receipt_read_refusal[Shape: ParameterShape, DataType, Receipt, Error: Exception](
    tensor: StateTensorFields[Shape, DataType, Receipt],
    tensor_type: type[object],
    monkeypatch: pytest.MonkeyPatch,
    require_named: Callable[..., None],
    refusal_type: type[Error],
) -> Error:
    """Inject one read failure, then check the actual native reader's typed error and cause."""

    def incomplete_read(_tensor: object) -> Never:
        raise IndexError("incomplete receipt read")

    monkeypatch.setattr(tensor_type, "tensor_view", property(incomplete_read))
    with pytest.raises(refusal_type) as refused:
        require_named(
            tensor,
            canonical_name=tensor.canonical_name,
            shape=tensor.shape.dimensions,
            element_dtype=tensor.element_dtype,
            occupied=set(),
        )
    assert str(refused.value) == f"optimizer state tensor {tensor.canonical_name} is incomplete"
    assert type(refused.value.__cause__) is IndexError
    return refused.value


def moment_inventory_count_refusal[TensorSpec, Error: Exception](
    actual: object,
    expected: MomentInventoryFields[TensorSpec],
    expected_count: int,
    require: Callable[[object, MomentInventoryFields[TensorSpec], set[object]], None],
    refusal_type: type[Error],
) -> Error:
    """Mutate only the private inventory count, then invoke the actual native reader."""

    malformed = replace(expected, tensors=(expected.tensors[0],) * expected_count)
    with pytest.raises(refusal_type) as refused:
        require(actual, malformed, set())
    assert str(refused.value) == "optimizer moment tensor count differs from its inventory"
    return refused.value


def large_normalization_settings[Settings](create: Callable[..., Settings]) -> Settings:
    return create(
        model_width=_LARGE_NORMALIZATION_WIDTH,
        input_width=1,
        intermediate_width=1,
        output_width=1,
    )


def assert_large_normalization_moments[Descriptor: ParameterDescriptor, Moment](
    parameters: tuple[ParameterMomentFields[Descriptor, Moment], ...],
    binary32_type: type[Moment],
) -> None:
    for parameter in parameters:
        assert parameter.descriptor.kind == "normalization_scale"
        assert parameter.descriptor.shape.checked_element_count == _LARGE_NORMALIZATION_WIDTH
        assert type(parameter.first_moment) is binary32_type
        assert type(parameter.second_moment) is binary32_type


@dataclass(frozen=True, slots=True, kw_only=True)
class MixedMomentRefusalOperations[
    Authenticated,
    ParameterState,
    Request,
    Receipt,
    Error: Exception,
]:
    """Named engine seams for mixed-moment refusal capture; callers assert literal wording."""

    with_first_parameter: Callable[[Authenticated, ParameterState], Authenticated]
    build_request: Callable[[Authenticated], Request]
    execute_request: Callable[[Request], Receipt]
    project_moments: Callable[[ParameterState, Receipt], object]
    error_type: type[Error]


@dataclass(frozen=True, slots=True, kw_only=True)
class MixedMomentRefusals[Error: Exception]:
    """Named refusal exceptions captured from mixed-moment step request and apply checks."""

    binary32: Error
    hybrid: Error
    next_moment: Error


def capture_mixed_moment_refusals[
    Authenticated,
    ParameterState: ParameterMomentFields[object, object],
    Moment,
    Request,
    Receipt,
    Error: Exception,
](
    authenticated: Authenticated,
    first_state: ParameterState,
    replacement_moment: Moment,
    operations: MixedMomentRefusalOperations[
        Authenticated, ParameterState, Request, Receipt, Error
    ],
) -> MixedMomentRefusals[Error]:
    """Capture both mixed-pair request refusals and the next-moments drift refusal."""

    def forge(first_moment: object, second_moment: object) -> ParameterState:
        forged = object.__new__(type(first_state))
        object.__setattr__(forged, "descriptor", first_state.descriptor)
        object.__setattr__(forged, "first_moment", first_moment)
        object.__setattr__(forged, "second_moment", second_moment)
        return forged

    mixed_binary32 = forge(first_state.first_moment, replacement_moment)
    mixed_hybrid = forge(replacement_moment, first_state.second_moment)
    with pytest.raises(operations.error_type) as binary32_refusal:
        operations.build_request(operations.with_first_parameter(authenticated, mixed_binary32))
    with pytest.raises(operations.error_type) as hybrid_refusal:
        operations.build_request(operations.with_first_parameter(authenticated, mixed_hybrid))
    receipt = operations.execute_request(operations.build_request(authenticated))
    with pytest.raises(operations.error_type) as next_moment_refusal:
        operations.project_moments(mixed_binary32, receipt)
    return MixedMomentRefusals(
        binary32=binary32_refusal.value,
        hybrid=hybrid_refusal.value,
        next_moment=next_moment_refusal.value,
    )
