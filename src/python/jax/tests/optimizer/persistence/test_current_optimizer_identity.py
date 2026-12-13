"""OPT-STATE-001 continuation projection and producer provenance controls for python_jax."""

import hashlib
from dataclasses import replace

import pytest

from kamerton_jax.configuration import WorkloadConfiguration, serialize_configuration
from kamerton_jax.optimizer import (
    OptimizerStateError,
    OptimizerStateErrorCode,
    OptimizerStepRequest,
    apply_step,
    create_state,
    dump_state,
    load_state,
)
from optimizer.persistence.optimizer_persistence_test_support import optimizer_artifact
from optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedGradientSource,
    FixedParameterSource,
    FixedStepDeviceOperations,
    optimizer_configuration,
)


class WhenOptimizerContinuationUsesCurrentAuthority:
    def should_preserve_source_descriptor_when_only_run_values_change(self) -> None:
        # Given: a valid source artifact and changed run values outside state compatibility
        source_configuration = optimizer_configuration("adamw32")
        optimizer = source_configuration.optimizer_configuration
        assert optimizer is not None
        target_configuration = replace(
            source_configuration,
            workload_configuration=WorkloadConfiguration(
                batch_size=3, loss_identity="softmax_cross_entropy"
            ),
            optimizer_configuration=replace(
                optimizer, learning_rate=0.02, weight_decay=0.02, optimizer_epsilon=1.0e-7
            ),
        )
        parameters = FixedParameterSource()
        fixture = optimizer_artifact(source_configuration, parameters.generation_id)
        device = FixedDeviceOperations()

        # When: the exact source state is admitted and reexported under a compatible target
        loaded = load_state(
            target_configuration, parameters, fixture.payloads, fixture.descriptor_identity, device
        )
        dumped = dump_state(target_configuration, parameters, loaded, device)

        # Then: producer provenance and every authenticated member remain byte-exact
        assert loaded.optimizer_state.identity.configuration_sha256 == fixture.configuration_sha256
        assert dumped.payloads == fixture.payloads
        assert dumped.descriptor_identity == fixture.descriptor_identity

    @pytest.mark.parametrize(
        "field",
        (pytest.param("beta_one", id="first_beta"), pytest.param("beta_two", id="second_beta")),
    )
    def should_refuse_incompatible_beta_when_the_artifact_is_self_consistent(
        self, field: str
    ) -> None:
        # Given: valid source bytes and a valid target changing one compatibility authority
        configuration = optimizer_configuration("adamw32")
        optimizer = configuration.optimizer_configuration
        assert optimizer is not None
        target_optimizer = (
            replace(optimizer, beta_one=0.5)
            if field == "beta_one"
            else replace(optimizer, beta_two=0.5)
        )
        target = replace(configuration, optimizer_configuration=target_optimizer)
        parameters = FixedParameterSource()
        fixture = optimizer_artifact(configuration, parameters.generation_id)
        device = FixedDeviceOperations()

        # When: persisted identity is compared with the complete current target projection
        with pytest.raises(OptimizerStateError, match=f"differs at {field}") as refusal:
            load_state(target, parameters, fixture.payloads, fixture.descriptor_identity, device)

        # Then: incompatible live authority refuses before any device allocation
        assert refusal.value.code is OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH
        assert not device.upload_requests

    def should_publish_target_provenance_when_a_compatible_state_is_advanced(self) -> None:
        # Given: retained state and a new learning rate within the same compatibility projection
        configuration = optimizer_configuration("adamw32")
        optimizer = configuration.optimizer_configuration
        assert optimizer is not None
        target = replace(
            configuration, optimizer_configuration=replace(optimizer, learning_rate=0.02)
        )
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())

        # When: a real owned transaction consumes gradients bound to the target configuration
        result = apply_step(
            target,
            OptimizerStepRequest(parameters, FixedGradientSource(target), state),
            FixedStepDeviceOperations(),
        )

        # Then: successful next-state production uses target provenance, preserving the source
        target_digest = hashlib.sha256(serialize_configuration(target)).hexdigest()
        assert result.optimizer_state.identity.configuration_sha256 == target_digest
        assert state.identity.configuration_sha256 != target_digest
        assert result.optimizer_state.identity.compatibility == state.identity.compatibility
