"""Current OPT-STATE-001 persisted compatibility, provenance, and refusal ordering."""

import hashlib
from dataclasses import replace
from typing import Literal

import pytest
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    decode_optimizer_state_artifact,
)

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ConfigurationRecord,
    LossIdentity,
    OptimizerVariant,
    WorkloadConfiguration,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)
from kamerton_triton.optimizer import (
    OptimizerStateAndLedger,
    OptimizerStateDump,
    create_state,
    dump_state,
    load_state,
)
from kamerton_triton.optimizer.errors import OptimizerStateError
from tests.optimizer.persistence.optimizer_persistence_test_support import ledger_for, state_bits
from tests.optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedParameterSource,
    OptimizerFixtureSettings,
    optimizer_configuration,
)


def _admit(record: ConfigurationRecord) -> AdmittedConfiguration:
    payload = serialize_configuration(record)
    return parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _checkpoint(
    variant: OptimizerVariant,
) -> tuple[
    AdmittedConfiguration, FixedParameterSource, OptimizerStateAndLedger, OptimizerStateDump
]:
    configuration = optimizer_configuration(
        variant,
        OptimizerFixtureSettings(
            input_width=64,
            model_width=64,
            intermediate_width=1,
            output_width=1,
        ),
    )
    source = FixedParameterSource()
    device = FixedDeviceOperations()
    candidate = OptimizerStateAndLedger(
        optimizer_state=create_state(configuration, source, device),
        neuron_reset_generation_ledger=ledger_for(configuration),
    )
    return configuration, source, candidate, dump_state(configuration, source, candidate, device)


class WhenPersistedCompatibilityIsIndependentOfProducerConfiguration:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param(OptimizerVariant.ADAMW32, id="adamw32"),
            pytest.param(OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, id="hybrid-q8"),
        ),
    )
    def should_retain_source_provenance_when_compatible_target_fields_differ(
        self,
        variant: OptimizerVariant,
    ) -> None:
        # Given: an authenticated checkpoint and independently admitted target route/workload/knobs
        producer, source, original, checkpoint = _checkpoint(variant)
        record = validate_configuration(producer)
        assert record.optimizer_configuration is not None
        optimizer = record.optimizer_configuration
        target = _admit(
            replace(
                record,
                workload_configuration=WorkloadConfiguration(7, LossIdentity.SOFTMAX_CROSS_ENTROPY),
                execution_configuration=replace(
                    record.execution_configuration, device_id="other_gpu"
                ),
                optimizer_configuration=replace(
                    optimizer,
                    learning_rate=0.125,
                    optimizer_epsilon=0.25,
                    weight_decay=0.0,
                ),
            )
        )
        device = FixedDeviceOperations()

        # When: compatible resume and another checkpoint use the target configuration
        restored = load_state(
            target, source, checkpoint.payloads, checkpoint.descriptor_identity, device
        )
        redump = dump_state(target, source, restored, device)
        descriptor = decode_optimizer_state_artifact(
            redump.payloads.descriptor_bytes,
            expected_byte_count=redump.descriptor_identity.byte_count,
            expected_sha256=redump.descriptor_identity.sha256,
        )

        # Then: source provenance, exact state/ledger bytes and compatibility survive unchanged
        assert target.configuration_sha256 != producer.configuration_sha256
        assert (
            restored.optimizer_state.identity.configuration_sha256 == producer.configuration_sha256
        )
        assert descriptor.configuration_sha256 == producer.configuration_sha256
        assert state_bits(restored.optimizer_state) == state_bits(original.optimizer_state)
        assert restored.neuron_reset_generation_ledger == original.neuron_reset_generation_ledger
        assert redump.payloads == checkpoint.payloads
        assert device.upload_requests

    @pytest.mark.parametrize(
        "field",
        (
            pytest.param("beta_one", id="beta-one"),
            pytest.param("beta_two", id="beta-two"),
            pytest.param("model_sha256", id="model-rms-epsilon"),
        ),
    )
    def should_reject_before_upload_and_allow_retry_when_target_projection_differs(
        self,
        field: Literal["beta_one", "beta_two", "model_sha256"],
    ) -> None:
        # Given: a valid checkpoint and a reauthenticated incompatible target projection
        producer, source, original, checkpoint = _checkpoint(OptimizerVariant.ADAMW32)
        record = validate_configuration(producer)
        assert record.optimizer_configuration is not None
        optimizer = record.optimizer_configuration
        if field == "model_sha256":
            record = replace(
                record, model_configuration=replace(record.model_configuration, rms_epsilon=0.25)
            )
        elif field == "beta_one":
            record = replace(
                record,
                optimizer_configuration=replace(optimizer, beta_one=0.5),
            )
        else:
            record = replace(
                record,
                optimizer_configuration=replace(optimizer, beta_two=0.5),
            )
        target = _admit(record)
        device = FixedDeviceOperations()
        prior = state_bits(original.optimizer_state)

        # When: resume compares the stored projection against the independently derived target
        with pytest.raises(OptimizerStateError, match=field):
            load_state(target, source, checkpoint.payloads, checkpoint.descriptor_identity, device)

        # Then: no upload or owner mutation occurred and the original target remains retryable
        assert device.upload_requests == []
        assert state_bits(original.optimizer_state) == prior
        restored = load_state(
            producer, source, checkpoint.payloads, checkpoint.descriptor_identity, device
        )
        assert state_bits(restored.optimizer_state) == prior
