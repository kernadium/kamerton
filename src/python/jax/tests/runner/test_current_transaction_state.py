"""Later parameter transactions keep freshness generation separate from content identity."""

import hashlib
import json
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import rfc8785
from engine.parameters.initialization_authority_test_support import initialization_record_for
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    decode_optimizer_state_artifact,
    encode_optimizer_state_artifact,
    payload_identity,
)
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_python_test_support.tensorpack import MemoryStagedSink
from optimizer.reset.optimizer_reset_test_support import ledger_for, reset_request
from optimizer.state.optimizer_state_test_support import (
    initialize_optimizer_for_test,
    optimizer_configuration,
)

from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import ConfigurationRecord, OptimizerVariant
from kamerton_jax.engine import (
    EngineStateDumpError,
    EngineStateDumpErrorCode,
    ParameterRegistry,
    dump_state,
    load_state,
)
from kamerton_jax.optimizer import (
    OptimizerStateAndLedger,
    OptimizerStateDump,
    OptimizerStateError,
)
from kamerton_jax.runner import TrainingStepRequest, compose_training_step
from kamerton_jax.runner._reset_history import authenticate_reset_event
from kamerton_jax.runner.reset.optimizer_reset import (
    OptimizerResetPublication,
    compose_optimizer_reset,
)
from kamerton_jax.runner.training.optimizer_state import (
    compose_optimizer_state,
    compose_optimizer_state_dump,
    compose_optimizer_state_load,
)
from kamerton_jax.tensorpack import TensorPackResourceBudget

_BUDGET = TensorPackResourceBudget(
    maximum_file_byte_count=1 << 20,
    maximum_tensor_count=64,
    maximum_total_payload_byte_count=1 << 18,
)


def _assert_reset_event(
    configuration: ConfigurationRecord, reset: OptimizerResetPublication
) -> None:
    # And: generation hashes the settled post-key-free event, not unrelated
    # configuration/count internals from the inherited draft.
    projection = json.loads(reset.event_payload)
    del projection["post_parameter_generation_id"]
    assert (
        reset.event.post_parameter_generation_id
        == hashlib.sha256(
            b"kamerton.python_jax.reset-generation/v1\0" + rfc8785.dumps(projection)
        ).hexdigest()
    )
    reference = RequestArtifactReference(
        name="last_reset_event",
        contract_id="kamerton:engine_protocol:1.0",
        media_type="application/json",
        path="unused.json",
        byte_count=str(len(reset.event_payload)),
        sha256=reset.event_sha256,
    )
    assert (
        authenticate_reset_event(
            configuration,
            reference,
            reset.event_payload,
            expected_seed=initialization_record_for(configuration).parameter_seed,
        )
        == reset.event
    )


def _assert_descriptor_refuses_upload(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
    optimizer_artifact: OptimizerStateDump,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # And: a self-consistent descriptor with a different transaction refuses before upload
    descriptor = decode_optimizer_state_artifact(
        optimizer_artifact.payloads.descriptor_bytes,
        expected_byte_count=optimizer_artifact.descriptor_identity.byte_count,
        expected_sha256=optimizer_artifact.descriptor_identity.sha256,
    )
    forged = encode_optimizer_state_artifact(replace(descriptor, parameter_generation_id="0" * 64))

    def forbid_upload(*_arguments: object) -> None:
        pytest.fail("tampered transaction reached device upload")

    monkeypatch.setattr(jax_backend, "admit_host_array_on_device", forbid_upload)
    with pytest.raises(OptimizerStateError, match="generation"):
        compose_optimizer_state_load(
            configuration,
            parameters,
            replace(optimizer_artifact.payloads, descriptor_bytes=forged),
            payload_identity(forged),
        )


class WhenLaterTransactionsAreCheckpointed:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param("adamw32", id="adamw32"),
            pytest.param("hybrid_blockwise_adamw8bit", id="hybrid_blockwise_adamw8bit"),
        ),
    )
    @pytest.mark.parametrize(
        "operation",
        (
            pytest.param("apply", id="apply"),
            pytest.param("reset", id="reset"),
        ),
    )
    def should_preserve_generation_and_bytes_when_complete_state_is_reloaded(
        self, monkeypatch: pytest.MonkeyPatch, variant: OptimizerVariant, operation: str
    ) -> None:
        # Given: one initial private generation and separately authenticated reset lineage
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        configuration = optimizer_configuration(variant)
        anchor = jax_backend.admit_host_array(np.empty((1,), dtype=np.float32))
        parameters = initialize_optimizer_for_test(configuration, anchor)
        state = compose_optimizer_state(configuration, parameters)
        ledger = ledger_for(configuration)

        # When: actual device programs produce a later apply or reset transaction
        if operation == "apply":
            result = compose_training_step(
                TrainingStepRequest(
                    configuration=configuration,
                    parameters=parameters,
                    optimizer_state=state,
                    input_tensor=jax_backend.admit_host_array_on_device(
                        np.full((2, 2), 0.25, dtype=np.float32), anchor
                    ),
                    target=jax_backend.admit_host_array_on_device(
                        np.full((2, 2), 0.125, dtype=np.float32), anchor
                    ),
                    batch_identity="later_transaction",
                )
            )
            parameters, state = result.parameters, result.optimizer_state
        else:
            reset = compose_optimizer_reset(
                configuration,
                parameters,
                OptimizerStateAndLedger(
                    optimizer_state=state, neuron_reset_generation_ledger=ledger
                ),
                reset_request(configuration, parameters.parameter_generation_id, ledger),
                initialization_record=initialization_record_for(configuration),
            )
            parameters, state = reset.parameters, reset.state_and_ledger.optimizer_state
            ledger = reset.state_and_ledger.neuron_reset_generation_ledger
            _assert_reset_event(configuration, reset)

        # Then: parameter and optimizer capture/load/reexport preserves all bytes and identities
        sink = MemoryStagedSink()
        artifact = dump_state(configuration, parameters, sink, resource_budget=_BUDGET)
        assert sink.published is not None
        assert artifact.parameter_generation_id != artifact.parameter_fingerprint
        loaded = load_state(
            configuration, BytesIO(sink.published), artifact, anchor, resource_budget=_BUDGET
        )
        candidate = OptimizerStateAndLedger(
            optimizer_state=state, neuron_reset_generation_ledger=ledger
        )
        optimizer_artifact = compose_optimizer_state_dump(configuration, parameters, candidate)
        loaded_state = compose_optimizer_state_load(
            configuration,
            loaded.parameters,
            optimizer_artifact.payloads,
            optimizer_artifact.descriptor_identity,
        )
        replay = MemoryStagedSink()
        replay_artifact = dump_state(
            configuration, loaded.parameters, replay, resource_budget=_BUDGET
        )
        assert replay.published == sink.published and replay_artifact == artifact
        assert compose_optimizer_state_dump(configuration, loaded.parameters, loaded_state) == (
            optimizer_artifact
        )
        assert (
            loaded_state.optimizer_state.parameter_generation_id == artifact.parameter_generation_id
        )

        _assert_descriptor_refuses_upload(
            configuration, loaded.parameters, optimizer_artifact, monkeypatch
        )

    def should_refuse_generation_tampering_when_published_registry_metadata_is_changed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: immutable published owners with hostile replacement of the visible generation
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        configuration = optimizer_configuration("adamw32")
        anchor = jax_backend.admit_host_array(np.empty((1,), dtype=np.float32))
        parameters = initialize_optimizer_for_test(configuration, anchor)
        object.__setattr__(parameters, "_parameter_generation_id", "0" * 64)
        sink = MemoryStagedSink()

        # When: explicit capture reauthenticates the independently retained publication receipt
        with pytest.raises(EngineStateDumpError) as refusal:
            dump_state(configuration, parameters, sink, resource_budget=_BUDGET)

        # Then: tampered generation refuses before any staging or publication
        assert refusal.value.code is EngineStateDumpErrorCode.PARAMETER_GENERATION_MISMATCH
        assert not sink.staging_open_count and sink.published is None
