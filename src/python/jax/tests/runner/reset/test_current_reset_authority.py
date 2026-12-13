"""Current explicit initialization authority and independent host reset parity controls."""

import hashlib
from dataclasses import replace

import numpy as np
import pytest
from engine.parameters.initialization_authority_test_support import (
    initialization_input,
    initialization_record_for,
)
from kamerton_canonical.configuration import model_sha256
from kamerton_canonical.engine import (
    NeuronResetSliceAddress,
    materialize_neuron_reset_weights,
)
from kamerton_canonical.optimizer.ports import (
    OptimizerResetMaterialRequest,
    OptimizerResetSelection,
    optimizer_reset_prng_semantics_id,
)
from kamerton_canonical.runner.protocol.initialization_record import encode_initialization_record
from optimizer.reset.optimizer_reset_jax_test_support import (
    assert_reset_parameters,
    parameter_arrays,
)
from optimizer.reset.optimizer_reset_test_support import (
    FixedResetOperations,
    ledger_for,
    reset_request,
)
from optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedParameterSource,
    initialize_optimizer_for_test,
    optimizer_configuration,
)

from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import OptimizerVariant, serialize_configuration
from kamerton_jax.optimizer import (
    OptimizerResetPorts,
    OptimizerStateAndLedger,
    OptimizerStateError,
    create_state,
    reset_state,
)
from kamerton_jax.runner.reset.optimizer_reset import compose_optimizer_reset
from kamerton_jax.runner.reset.optimizer_reset_material import optimizer_reset_material_provider
from kamerton_jax.runner.training.optimizer_state import compose_optimizer_state


class WhenResetMaterialUsesExplicitLineage:
    @pytest.mark.parametrize(
        "seed",
        (
            pytest.param(0, id="0"),
            pytest.param(17, id="17"),
            pytest.param(18446744073709551615, id="18446744073709551615"),
        ),
    )
    @pytest.mark.parametrize("generation", (pytest.param(1, id="1"), pytest.param(7, id="7")))
    def should_match_independent_material_when_seed_and_generation_are_explicit(
        self, seed: int, generation: int
    ) -> None:
        # Given: authenticated configuration and an independently seeded ordinary record
        configuration = optimizer_configuration("adamw32")
        record = initialization_record_for(configuration, parameter_seed=seed)
        provider = optimizer_reset_material_provider(configuration, record)
        cfg_bytes = serialize_configuration(configuration)
        request = OptimizerResetMaterialRequest(
            configuration_identity="kamerton:configuration:1.0",
            configuration_digest=hashlib.sha256(cfg_bytes).hexdigest(),
            current_parameter_generation_id="19" * 32,
            parameter_seed_identity=record.parameter_seed,
            initialization_lineage_identity_sha256=hashlib.sha256(
                encode_initialization_record(record)
            ).hexdigest(),
            selections=(
                OptimizerResetSelection(
                    block_number=0,
                    intermediate_index=1,
                    update_cohort_ordinal=5,
                    neuron_reset_generation=generation,
                ),
            ),
            prng_semantics_id=optimizer_reset_prng_semantics_id(),
        )

        # When: the owned provider samples the complete admitted action
        actual = provider.materialize_reset_material(request)
        expected = materialize_neuron_reset_weights(
            configuration=configuration.model_configuration,
            initialization_input=initialization_input(seed),
            slice_address=NeuronResetSliceAddress(
                block_number=0, intermediate_index=1, neuron_reset_generation=generation
            ),
        )

        # Then: every selected byte and digest matches the independent reference, unchanged
        assert actual.request == request
        tensors = actual.slices[0]
        for observed, reference in zip(
            (
                tensors.up_projection_row,
                tensors.gate_projection_row,
                tensors.down_projection_column,
            ),
            (
                expected.up_projection_row,
                expected.gate_projection_row,
                expected.down_projection_column,
            ),
            strict=True,
        ):
            with observed.little_endian_fp32_source.open_source() as stream:
                payload = stream.read()
            assert payload == reference.astype("<f4", copy=False).tobytes()
            assert observed.payload_sha256 == hashlib.sha256(payload).hexdigest()
            observed.little_endian_fp32_source.close()

    @pytest.mark.parametrize(
        "mismatch",
        (
            pytest.param("seed", id="seed"),
            pytest.param("model", id="model"),
            pytest.param("missing_state", id="missing_state"),
        ),
    )
    def should_refuse_before_upload_when_initialization_record_is_not_bound(
        self, mismatch: str
    ) -> None:
        # Given: valid current state, ledger, and request with a different explicit authority
        configuration = optimizer_configuration("adamw32")
        source = FixedParameterSource()
        current = OptimizerStateAndLedger(
            optimizer_state=create_state(configuration, source, FixedDeviceOperations()),
            neuron_reset_generation_ledger=ledger_for(configuration),
        )
        record = initialization_record_for(configuration)
        if mismatch == "seed":
            record = initialization_record_for(configuration, parameter_seed=17)
        elif mismatch == "model":
            model = replace(configuration.model_configuration, rms_epsilon=1.0e-5)
            record = replace(record, model_sha256=model_sha256(model))
        else:
            record = replace(record, initial_state_tensorpack_or_null=None)
        device = FixedResetOperations()

        # When: the reset transaction authenticates ordinary lineage before any transfer
        with pytest.raises(OptimizerStateError):
            reset_state(
                configuration,
                source,
                current,
                reset_request(
                    configuration, source.generation_id, current.neuron_reset_generation_ledger
                ),
                OptimizerResetPorts(
                    initialization_record=record,
                    reset_material_provider=optimizer_reset_material_provider(
                        configuration, initialization_record_for(configuration)
                    ),
                    device_operations=device,
                ),
            )

        # Then: neither a partial candidate nor any device work is visible
        assert not device.events


class WhenResetCompositionUsesCurrentOrdinaryAuthority:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param("adamw32", id="adamw32"),
            pytest.param("hybrid_blockwise_adamw8bit", id="hybrid_blockwise_adamw8bit"),
        ),
    )
    def should_publish_complete_reset_when_host_storage_stands_for_rocm(
        self, monkeypatch: pytest.MonkeyPatch, variant: OptimizerVariant
    ) -> None:
        # Given: current initialized parameters and a ledger rooted in explicit lineage
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        configuration = optimizer_configuration(variant)
        anchor = jax_backend.admit_host_array(np.empty((1,), dtype=np.float32))
        parameters = initialize_optimizer_for_test(configuration, anchor)
        current = OptimizerStateAndLedger(
            optimizer_state=compose_optimizer_state(configuration, parameters),
            neuron_reset_generation_ledger=ledger_for(configuration),
        )
        before = parameter_arrays(parameters)

        # When: the actual runner and compiled device programs complete one transaction
        result = compose_optimizer_reset(
            configuration,
            parameters,
            current,
            reset_request(
                configuration,
                parameters.parameter_generation_id,
                current.neuron_reset_generation_ledger,
            ),
            initialization_record=initialization_record_for(configuration),
        )

        # Then: the complete matching generation publishes and old parameter owners stay exact
        assert (
            result.parameters.parameter_generation_id
            == result.state_and_ledger.optimizer_state.parameter_generation_id
        )
        assert (
            result.event.post_parameter_generation_id == result.parameters.parameter_generation_id
        )
        assert_reset_parameters(configuration, result.parameters)
        for name, payload in parameter_arrays(parameters).items():
            np.testing.assert_array_equal(payload, before[name])
