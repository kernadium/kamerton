"""Current initialization authority and proposed family-leaf host KAT controls."""

import hashlib
import struct
from dataclasses import replace
from io import BytesIO
from typing import cast

import numpy as np
import pytest
from kamerton_canonical.configuration import (
    AuthenticatedInitializationInput,
    WorkloadConfiguration,
    plan_parameter_shapes,
)
from kamerton_canonical.configuration.initialization_input import (
    decode_initialization_input,
    initialization_input_bytes,
)
from kamerton_python_test_support.tensorpack import MemoryStagedSink

from engine.parameters.initialization_test_support import (
    EXPECTED_BITS,
    EXPECTED_GENERATION_ID,
    EXPECTED_NAMES,
    capture_initialization_error,
    initialization_configuration,
    initialize_for_test,
)
from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine import (
    EngineStateLoadError,
    EngineStateLoadErrorCode,
    ParameterInitializationErrorCode,
    dump_state,
    initialize,
    load_state,
)
from kamerton_jax.engine.parameters import initialization as initialization_module
from kamerton_jax.tensorpack import TensorPackResourceBudget


class WhenCurrentInitializationInputIsAuthenticated:
    @pytest.mark.parametrize(
        "fault", ("foreign", "incomplete", "tampered"), ids=("foreign", "incomplete", "tampered")
    )
    def should_refuse_before_device_work_when_the_explicit_seed_is_not_authenticated(
        self,
        fault: str,
    ) -> None:
        # Given: a separately supplied initialization object with one invalid authority property
        payload = initialization_input_bytes(0)
        supplied: object = decode_initialization_input(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
        if fault == "foreign":
            supplied = object()
        elif fault == "incomplete":
            supplied = object.__new__(AuthenticatedInitializationInput)
        else:
            object.__setattr__(supplied, "_canonical_bytes", initialization_input_bytes(1))

        # When: initialization authenticates the seed before inspecting even a forged device anchor
        error = capture_initialization_error(
            lambda: initialize(
                initialization_configuration(),
                cast(TensorView, object()),
                initialization_input=cast(AuthenticatedInitializationInput, supplied),
            )
        )

        # Then: the invalid seed owns the exact typed refusal and cannot select a device
        assert error.code is ParameterInitializationErrorCode.INVALID_INITIALIZATION_INPUT
        assert str(error) == "engine.initialize could not authenticate the initialization input"

    def should_refuse_batched_configuration_when_initialization_has_no_workload(self) -> None:
        # Given: a valid current workload record supplied to the batch-free init operation
        configuration = replace(
            initialization_configuration(),
            workload_configuration=WorkloadConfiguration(
                batch_size=1,
                loss_identity="mean_squared_error",
            ),
        )

        # When: initialization authenticates its configuration before any device work
        error = capture_initialization_error(
            lambda: initialize_for_test(configuration, cast(TensorView, object()))
        )

        # Then: an explicit null workload is required and no old model seed is consulted
        assert error.code is ParameterInitializationErrorCode.INVALID_CONFIGURATION
        assert str(error) == "engine.initialize requires null workload_configuration"

    def should_keep_the_retained_small_kat_when_host_materialization_uses_the_family_proposal(
        self,
    ) -> None:
        # Given: the original eight-parameter seed-zero cross-language initialization KAT
        model = initialization_configuration().model_configuration
        plan = plan_parameter_shapes(model)

        # When: the proposed shared mechanism creates bytes without importing a device backend
        parameters, fingerprint = initialization_module._materialize_host_parameters(model, plan, 0)

        # Then: every independently retained bit and the original generation identity are unchanged
        assert tuple(item.descriptor.name.canonical_name for item in parameters) == EXPECTED_NAMES
        assert {
            item.descriptor.name.canonical_name: struct.unpack("<I", item.payload_bytes)
            for item in parameters
        } == EXPECTED_BITS
        assert fingerprint == EXPECTED_GENERATION_ID


class WhenTheCurrentParameterLifecycleUsesHostStandingStorage:
    @pytest.mark.parametrize("output_bias", (False, True), ids=("biasless", "biased"))
    def should_preserve_bytes_and_refuse_a_forged_fingerprint_when_state_is_reloaded(
        self,
        monkeypatch: pytest.MonkeyPatch,
        output_bias: bool,
    ) -> None:
        # Given: CPU-backed JAX storage stands for the device; only its ROCm predicate is replaced
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        configuration = initialization_configuration(output_bias=output_bias)
        anchor = jax_backend.admit_host_array(np.empty((1,), dtype=np.float32))
        source = initialize_for_test(configuration, anchor)
        sink = MemoryStagedSink()
        budget = TensorPackResourceBudget(
            maximum_file_byte_count=1 << 20,
            maximum_tensor_count=64,
            maximum_total_payload_byte_count=1 << 18,
        )

        # When: the real state owners publish, load and republish the complete parameter generation
        artifact = dump_state(configuration, source, sink, resource_budget=budget)
        assert sink.published is not None
        loaded = load_state(
            configuration, BytesIO(sink.published), artifact, anchor, resource_budget=budget
        )
        replay = MemoryStagedSink()
        reproduced = dump_state(configuration, loaded.parameters, replay, resource_budget=budget)

        # Then: every byte and generation matches, and a forged content fingerprint cannot upload
        assert replay.published == sink.published and reproduced == artifact
        assert loaded.parameters.parameter_generation_id == source.parameter_generation_id
        assert sink.publish_count == replay.publish_count == 1

        def forbid_upload(*_arguments: object) -> None:
            raise AssertionError("a forged generation must not reach device upload")

        monkeypatch.setattr(jax_backend, "admit_host_array_on_device", forbid_upload)
        with pytest.raises(
            EngineStateLoadError,
            match="loaded bytes do not match the declared parameter fingerprint",
        ) as refusal:
            load_state(
                configuration,
                BytesIO(sink.published),
                replace(artifact, parameter_fingerprint="0" * 64),
                anchor,
                resource_budget=budget,
            )
        assert refusal.value.code is EngineStateLoadErrorCode.PARAMETER_FINGERPRINT_MISMATCH
