"""Physical ROCm tests for explicit python_triton optimizer checkpoint transfers."""

import pytest

from kamerton_triton._internal import optimizer_device_adapter, torch_backend
from kamerton_triton._internal.optimizer_device_adapter import (
    ParameterRegistrySource,
    TorchOptimizerDeviceOperations,
)
from kamerton_triton.configuration import OptimizerVariant
from kamerton_triton.engine import initialize
from kamerton_triton.optimizer import (
    BlockwiseQ8MomentState,
    OptimizerStateAndLedger,
    OptimizerStateError,
    OptimizerStateErrorCode,
    dump_state,
    load_state,
)
from kamerton_triton.optimizer.ports import UploadStateViewRequest
from kamerton_triton.runner.training.optimizer_state import compose_optimizer_state
from tests.optimizer.persistence.optimizer_persistence_test_support import (
    ledger_for,
    state_bits,
    state_storage_identities,
)
from tests.optimizer.state.optimizer_state_test_support import (
    OptimizerFixtureSettings,
    optimizer_configuration,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm


class WhenOptimizerStateIsPersistedOnTheSelectedGpu:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param(OptimizerVariant.ADAMW32, id="adamw32"),
            pytest.param(
                OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
                id="hybrid_blockwise_adamw8bit",
            ),
        ),
    )
    def should_round_trip_fresh_nonaliasing_storage_when_checkpoint_transfer_completes(
        self,
        variant: OptimizerVariant,
    ) -> None:
        # Given: complete device-resident state for either mandatory optimizer variant
        settings = (
            None
            if variant is OptimizerVariant.ADAMW32
            else OptimizerFixtureSettings(
                input_width=64,
                model_width=64,
                intermediate_width=1,
                output_width=1,
            )
        )
        configuration = optimizer_configuration(variant, settings)
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(require_gpu_anchor()),
            initialization_input=initialization_input(),
        )
        parameter_source = ParameterRegistrySource(parameters)
        device = TorchOptimizerDeviceOperations()
        original = compose_optimizer_state(configuration, parameters)
        original_bits = state_bits(original)
        artifact = dump_state(
            configuration,
            parameter_source,
            OptimizerStateAndLedger(
                optimizer_state=original,
                neuron_reset_generation_ledger=ledger_for(configuration),
            ),
            device,
        )

        # When: all members authenticate before fresh device storage is uploaded
        loaded = load_state(
            configuration,
            parameter_source,
            artifact.payloads,
            artifact.descriptor_identity,
            device,
        )
        redumped = dump_state(configuration, parameter_source, loaded, device)

        # Then: exact bytes survive and every loaded tensor owns physical GPU storage
        assert state_bits(loaded.optimizer_state) == original_bits
        assert redumped == artifact
        loaded_views = tuple(
            tensor.tensor_view
            for parameter in loaded.optimizer_state.parameter_states
            for moment in (parameter.first_moment, parameter.second_moment)
            for tensor in (
                (moment.moment_code, moment.moment_scale)
                if type(moment) is BlockwiseQ8MomentState
                else (moment.values,)
            )
        )
        assert all(torch_backend.has_executable_gpu_device(view) for view in loaded_views)
        assert state_storage_identities(original).isdisjoint(
            state_storage_identities(loaded.optimizer_state)
        )

    def should_preserve_live_state_and_retry_when_a_later_physical_upload_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a valid artifact and an injected failure after two fresh GPU uploads
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(require_gpu_anchor()),
            initialization_input=initialization_input(),
        )
        parameter_source = ParameterRegistrySource(parameters)
        device = TorchOptimizerDeviceOperations()
        original = compose_optimizer_state(configuration, parameters)
        before = state_bits(original)
        artifact = dump_state(
            configuration,
            parameter_source,
            OptimizerStateAndLedger(
                optimizer_state=original,
                neuron_reset_generation_ledger=ledger_for(configuration),
            ),
            device,
        )
        bind_payload_bytes = optimizer_device_adapter._bind_payload_bytes
        calls = 0

        def fail_third(request: UploadStateViewRequest) -> object:
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("injected checkpoint upload failure")
            return bind_payload_bytes(request)

        monkeypatch.setattr(optimizer_device_adapter, "_bind_payload_bytes", fail_third)

        # When: the third private physical upload refuses
        with pytest.raises(OptimizerStateError) as captured:
            load_state(
                configuration,
                parameter_source,
                artifact.payloads,
                artifact.descriptor_identity,
                device,
            )

        # Then: prior state remains exact and restoring the adapter permits a clean retry
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert state_bits(original) == before
        monkeypatch.setattr(optimizer_device_adapter, "_bind_payload_bytes", bind_payload_bytes)
        retried = load_state(
            configuration,
            parameter_source,
            artifact.payloads,
            artifact.descriptor_identity,
            device,
        )
        assert state_bits(retried.optimizer_state) == before
