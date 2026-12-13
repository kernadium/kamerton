"""Physical ROCm tests for python_jax optimizer-state checkpoint download."""

from typing import Literal

import pytest
from engine.graph_test_support import require_rocm_anchor

from kamerton_jax._internal import optimizer_device_adapter
from kamerton_jax.configuration import OptimizerVariant
from kamerton_jax.optimizer import (
    OptimizerStateError,
    OptimizerStateErrorCode,
)
from kamerton_jax.runner.training.optimizer_state import (
    compose_optimizer_state_dump,
    compose_optimizer_state_load,
)
from optimizer.persistence.optimizer_persistence_test_support import optimizer_artifact
from optimizer.persistence.optimizer_persistence_test_support import state_tensors as _state_tensors
from optimizer.state.optimizer_state_test_support import (
    checkpoint_configuration as _configuration,
)
from optimizer.state.optimizer_state_test_support import (
    initialize_optimizer_for_test,
    tensor_bits,
)

type FailureSite = Literal["transfer", "completion"]


@pytest.mark.rocm
class WhenOptimizerStateIsExportedFromRocm:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param("adamw32", id="adamw32"),
            pytest.param(
                "hybrid_blockwise_adamw8bit",
                id="hybrid_blockwise_adamw8bit",
            ),
        ),
    )
    def should_round_trip_exact_bytes_when_checkpoint_download_completes(
        self,
        variant: OptimizerVariant,
    ) -> None:
        # Given: canonical checkpoint state loaded into fresh physical ROCm storage
        configuration = _configuration(variant)
        parameters = initialize_optimizer_for_test(configuration, require_rocm_anchor())
        fixture = optimizer_artifact(configuration, parameters.parameter_generation_id)
        loaded = compose_optimizer_state_load(
            configuration,
            parameters,
            fixture.payloads,
            fixture.descriptor_identity,
        )

        # When: runner composition performs the explicit completed checkpoint readback
        dumped = compose_optimizer_state_dump(configuration, parameters, loaded)

        # Then: shared TensorPack, ledger, descriptor bytes, and identity are exact
        assert dumped.payloads == fixture.payloads
        assert dumped.descriptor_identity == fixture.descriptor_identity

    @pytest.mark.parametrize(
        "failure_site",
        (
            pytest.param("transfer", id="transfer_failure"),
            pytest.param("completion", id="completion_failure"),
        ),
    )
    def should_preserve_resident_state_and_allow_retry_when_download_fails(
        self,
        failure_site: FailureSite,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: live physical state and an injected third explicit-download failure
        configuration = _configuration("adamw32")
        parameters = initialize_optimizer_for_test(configuration, require_rocm_anchor())
        fixture = optimizer_artifact(configuration, parameters.parameter_generation_id)
        candidate = compose_optimizer_state_load(
            configuration,
            parameters,
            fixture.payloads,
            fixture.descriptor_identity,
        )
        before = tuple(tensor_bits(tensor) for tensor in _state_tensors(candidate.optimizer_state))
        function_name = "_download_payload" if failure_site == "transfer" else "_await_completion"
        original = getattr(optimizer_device_adapter, function_name)
        call_count = 0

        def fail_third(*arguments: object, **keywords: object) -> object:
            nonlocal call_count
            call_count += 1
            if call_count == 3:
                raise RuntimeError(f"injected {failure_site} failure")
            return original(*arguments, **keywords)

        monkeypatch.setattr(optimizer_device_adapter, function_name, fail_third)

        # When: the complete private artifact cannot be formed
        with pytest.raises(OptimizerStateError) as captured:
            compose_optimizer_state_dump(configuration, parameters, candidate)

        # Then: state stays exact and restoring the adapter permits an exact retry
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert (
            tuple(tensor_bits(tensor) for tensor in _state_tensors(candidate.optimizer_state))
            == before
        )
        monkeypatch.setattr(optimizer_device_adapter, function_name, original)
        retried = compose_optimizer_state_dump(configuration, parameters, candidate)
        assert retried.payloads == fixture.payloads
