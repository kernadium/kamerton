"""Given/When/Then contracts for python_jax authenticated optimizer-state export."""

from dataclasses import replace
from typing import cast

import pytest
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    decode_optimizer_state_artifact,
)

from kamerton_jax.configuration import ConfigurationRecord, OptimizerVariant
from kamerton_jax.optimizer import (
    OptimizerStateAndLedger,
    OptimizerStateError,
    OptimizerStateErrorCode,
    dump_state,
    load_state,
)
from optimizer.persistence.optimizer_persistence_test_support import optimizer_artifact
from optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedParameterSource,
    OptimizerFixtureSettings,
    optimizer_configuration,
)


def _configuration(variant: OptimizerVariant | str) -> ConfigurationRecord:
    settings = (
        None
        if variant == "adamw32"
        else OptimizerFixtureSettings(
            input_width=64,
            model_width=64,
            intermediate_width=1,
            output_width=1,
        )
    )
    return optimizer_configuration(variant, settings)


class WhenOptimizerStateIsExported:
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
    def should_reproduce_exact_shared_artifact_bytes_when_both_variants_are_dumped(
        self,
        variant: OptimizerVariant,
    ) -> None:
        # Given: one completely authenticated resident state and its continuity ledger
        configuration = _configuration(variant)
        source = FixedParameterSource()
        fixture = optimizer_artifact(configuration, source.generation_id)
        device = FixedDeviceOperations()
        loaded = load_state(
            configuration,
            source,
            fixture.payloads,
            fixture.descriptor_identity,
            device,
        )

        # When: explicit checkpoint download forms a private canonical artifact
        dumped = dump_state(configuration, source, loaded, device)

        # Then: all bytes and identities match the independent shared-codec fixture
        assert dumped.payloads == fixture.payloads
        assert dumped.descriptor_identity == fixture.descriptor_identity
        assert len(device.download_requests) == len(fixture.records) - 1
        assert all(
            request.purpose == "optimizer_state_checkpoint" for request in device.download_requests
        )
        descriptor = decode_optimizer_state_artifact(
            dumped.payloads.descriptor_bytes,
            expected_byte_count=dumped.descriptor_identity.byte_count,
            expected_sha256=dumped.descriptor_identity.sha256,
        )
        assert descriptor.parameter_generation_id == source.generation_id
        assert descriptor.parameter_generation_id != dumped.descriptor_identity.sha256

    def should_preserve_terminal_uint64_metadata_when_state_is_dumped(self) -> None:
        # Given: a valid resident state carrying the terminal host-owned receipt value
        configuration = _configuration("adamw32")
        source = FixedParameterSource()
        fixture = optimizer_artifact(
            configuration,
            source.generation_id,
            update_count=(1 << 64) - 1,
        )
        loaded = load_state(
            configuration,
            source,
            fixture.payloads,
            fixture.descriptor_identity,
            FixedDeviceOperations(),
        )

        # When: dump serializes metadata without asking JAX to represent uint64
        dumped = dump_state(configuration, source, loaded, FixedDeviceOperations())

        # Then: exact rank-zero little-endian bytes survive unchanged
        assert dumped.payloads == fixture.payloads
        assert dumped.payloads.state_tensorpack_bytes == fixture.payloads.state_tensorpack_bytes


class WhenOptimizerStateCannotBeExported:
    def should_refuse_before_observing_live_sources_when_candidate_is_foreign(self) -> None:
        # Given: foreign input posing as the closed state-and-ledger carrier
        configuration = _configuration("adamw32")
        source = FixedParameterSource()
        device = FixedDeviceOperations()

        # When: the foreign value crosses the public dump boundary
        with pytest.raises(OptimizerStateError) as captured:
            dump_state(
                configuration,
                source,
                cast(OptimizerStateAndLedger, object()),
                device,
            )

        # Then: no parameter snapshot or device transfer is observed
        assert captured.value.code is OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH
        assert source.calls == 0
        assert device.download_requests == []

    def should_refuse_before_the_first_download_when_generation_mismatches(self) -> None:
        # Given: complete state metadata rebound to a different parameter generation
        configuration = _configuration("adamw32")
        source = FixedParameterSource()
        fixture = optimizer_artifact(configuration, source.generation_id)
        loaded = load_state(
            configuration,
            source,
            fixture.payloads,
            fixture.descriptor_identity,
            FixedDeviceOperations(),
        )
        foreign = OptimizerStateAndLedger(
            optimizer_state=replace(
                loaded.optimizer_state,
                parameter_generation_id="42" * 32,
            ),
            neuron_reset_generation_ledger=loaded.neuron_reset_generation_ledger,
        )
        device = FixedDeviceOperations()

        # When: complete structural authentication precedes checkpoint transfer
        with pytest.raises(OptimizerStateError) as captured:
            dump_state(configuration, source, foreign, device)

        # Then: the mismatched state refuses without one partial download
        assert captured.value.code is OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH
        assert device.download_requests == []

    def should_preserve_state_and_allow_retry_when_a_late_download_fails(self) -> None:
        # Given: reusable resident state and an injected third checkpoint transfer failure
        configuration = _configuration("adamw32")
        source = FixedParameterSource()
        fixture = optimizer_artifact(configuration, source.generation_id)
        candidate = load_state(
            configuration,
            source,
            fixture.payloads,
            fixture.descriptor_identity,
            FixedDeviceOperations(),
        )
        failing = FixedDeviceOperations(fail_on_download=3)

        # When: a later private download cannot complete
        with pytest.raises(OptimizerStateError) as captured:
            dump_state(configuration, source, candidate, failing)

        # Then: no artifact is returned and the same state retries to exact bytes
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert len(failing.download_requests) == 3
        retried = dump_state(configuration, source, candidate, FixedDeviceOperations())
        assert retried.payloads == fixture.payloads

    def should_refuse_publication_when_downloaded_state_is_nonfinite(self) -> None:
        # Given: valid resident state and a same-width corruption at the download boundary
        configuration = _configuration("adamw32")
        source = FixedParameterSource()
        fixture = optimizer_artifact(configuration, source.generation_id)
        candidate = load_state(
            configuration,
            source,
            fixture.payloads,
            fixture.descriptor_identity,
            FixedDeviceOperations(),
        )
        corrupting = FixedDeviceOperations(corrupt_download_on=1)

        # When: semantic validation observes non-finite first-moment bytes before publication
        with pytest.raises(OptimizerStateError) as captured:
            dump_state(configuration, source, candidate, corrupting)

        # Then: no artifact crosses the boundary and the untouched state retries exactly
        assert captured.value.code is OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH
        retried = dump_state(configuration, source, candidate, FixedDeviceOperations())
        assert retried.payloads == fixture.payloads
