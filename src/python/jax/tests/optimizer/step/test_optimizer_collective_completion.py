"""CPU scalar-gate/receipt controls with synthetic views, not device qualification."""

from typing import cast

import jax
import jax.numpy as jnp
import pytest

from kamerton_jax._internal import optimizer_step_adapter as adapter
from kamerton_jax.data_type import TensorView
from kamerton_jax.optimizer import (
    OptimizerStateError,
    OptimizerStateErrorCode,
    OptimizerStepRequest,
    apply_step,
    create_state,
)
from kamerton_jax.optimizer.program_ports import (
    OptimizerProgramRequest,
    _complete_optimizer_program,
)
from optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedGradientSource,
    FixedParameterSource,
    _step_output_view,
    optimizer_configuration,
)


@pytest.mark.parametrize(
    "failure_at",
    (
        pytest.param(None, id="all-statuses-clear"),
        pytest.param(1, id="product-status-invalid"),
        pytest.param(3, id="late-parameter-status-invalid"),
    ),
)
def test_should_seal_only_after_one_status_read_when_optimizer_transaction_completes(
    monkeypatch: pytest.MonkeyPatch, failure_at: int | None
) -> None:
    # Given: existing metadata-only sources, with actual CPU Boolean status arrays.
    configuration = optimizer_configuration("adamw32")
    parameters = FixedParameterSource()
    state = create_state(configuration, parameters, FixedDeviceOperations())
    pending_calls: list[OptimizerProgramRequest] = []
    host_reads: list[object] = []
    seals: list[OptimizerProgramRequest] = []
    real_get = jax.device_get
    real_seal = _complete_optimizer_program

    def pending(
        request: OptimizerProgramRequest,
    ) -> tuple[OptimizerProgramRequest, tuple[TensorView, ...], tuple[jax.Array, ...], jax.Array]:
        pending_calls.append(request)
        views = tuple(
            _step_output_view(spec.role, spec.shape.dimensions, spec.element_dtype)
            for spec in request.output_specs
        )
        owners = tuple(jnp.zeros(spec.shape.dimensions) for spec in request.output_specs)
        return request, views, owners, jnp.asarray(len(pending_calls) == failure_at)

    def read(value: object) -> object:
        host_reads.append(value)
        return real_get(value)

    def seal(
        request: OptimizerProgramRequest,
        views: tuple[TensorView, ...],
        owners: tuple[object, ...],
    ) -> object:
        seals.append(request)
        return real_seal(request, views, owners)

    monkeypatch.setattr(adapter, "_execute_pending_program", pending)
    monkeypatch.setattr(jax, "device_get", read)
    monkeypatch.setattr(adapter, "_complete_optimizer_program", seal)
    operation = adapter.JaxOptimizerStepDeviceOperations()
    request = OptimizerStepRequest(parameters, FixedGradientSource(configuration), state)
    # When: the real apply/adapter orchestration follows all pending device statuses.
    if failure_at is None:
        result = apply_step(configuration, request, operation)
        assert result.optimizer_state.cohort_ages.update_count == 1
    else:
        with pytest.raises(OptimizerStateError) as caught:
            apply_step(configuration, request, operation)
        assert caught.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
    # Then: one actual scalar read gates every receipt; no failed receipt is sealed.
    assert len(host_reads) == 1
    assert len(pending_calls) > 3
    assert len(seals) == (len(pending_calls) if failure_at is None else 0)
    assert state.cohort_ages.update_count == 0
    assert cast(jax.Array, host_reads[0]).shape == ()


def test_should_reuse_identical_uploads_only_when_device_bits_and_transaction_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a transaction-local upload cache observing jax.device_put calls on CPU
    puts: list[tuple[bytes, object]] = []
    real_put = jax.device_put

    def counted_put(value: object, device: object = None, **kwargs: object) -> object:
        raw = cast(jax.Array, real_put(value, device=device, **kwargs))
        puts.append((bytes(memoryview(raw)), device))
        return raw

    monkeypatch.setattr(jax, "device_put", counted_put)
    cpu_device = jax.devices()[0]
    other_device = object()

    # When: identical and distinct (device, fp32 bits, activity bytes/length) requests execute
    first_cache = adapter._TransactionUploadCache({}, {})
    s_pos_zero = first_cache.scalar(cpu_device, 0.0)
    s_pos_zero_again = first_cache.scalar(cpu_device, 0.0)
    s_neg_zero = first_cache.scalar(cpu_device, -0.0)
    s_beta = first_cache.scalar(cpu_device, 0.9)
    a_two = first_cache.activity(cpu_device, b"\x01\x01")
    a_two_again = first_cache.activity(cpu_device, b"\x01\x01")
    a_three = first_cache.activity(cpu_device, b"\x01\x01\x01")
    a_masked = first_cache.activity(cpu_device, b"\x01\x00")
    first_cache.scalars[(other_device, s_beta.tobytes())] = s_beta
    second_cache = adapter._TransactionUploadCache({}, {})
    s_beta_second_tx = second_cache.scalar(cpu_device, 0.9)

    # Then: identical keys reuse the same device array inside one transaction, while -0.0 vs +0.0,
    # different activity lengths/bytes, different devices, and separate transactions upload freshly
    assert s_pos_zero is s_pos_zero_again
    assert s_pos_zero is not s_neg_zero
    assert a_two is a_two_again
    assert a_two is not a_three
    assert a_two is not a_masked
    assert s_beta is not s_beta_second_tx
    assert len(puts) == 7
    assert first_cache.scalar(other_device, 0.9) is s_beta
    assert adapter._ACTIVE_TRANSACTION_UPLOADS.get() is None
