"""Current model/workload separation and authenticated seed-consumer boundaries."""

import hashlib
from dataclasses import fields, replace
from typing import cast

import pytest
import torch
from kamerton_canonical.configuration import AuthenticatedInitializationInput

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ConfigurationError,
    ModelConfiguration,
    WorkloadConfiguration,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)
from kamerton_triton.data_type import TensorView
from kamerton_triton.engine import (
    ForwardResult,
    GraphBackwardError,
    GraphBackwardErrorCode,
    GraphForwardError,
    GraphForwardErrorCode,
    ParameterInitializationError,
    ParameterInitializationErrorCode,
    ParameterRegistry,
    backward,
    forward,
    initialize,
)
from tests.configuration.current_configuration_test_support import configuration_bytes
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    admitted_configuration,
    device_anchor,
    torch_engine_device,
)


def _admit(payload: bytes) -> AdmittedConfiguration:
    return parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


class WhenCurrentConfigurationSeparatesWorkloadFromModel:
    def should_preserve_exact_model_when_nullable_workload_changes(self) -> None:
        # Given: current canonical DTO bytes and one seven-field python_triton model
        configuration = _admit(configuration_bytes(training=True))
        record = validate_configuration(configuration)
        assert len(fields(ModelConfiguration)) == 7

        # When: initialization and inference configuration use null workload or null loss
        initialization = _admit(
            serialize_configuration(replace(record, workload_configuration=None))
        )
        inference = _admit(
            serialize_configuration(
                replace(record, workload_configuration=WorkloadConfiguration(17, None))
            )
        )

        # Then: model identity matches while outer configuration and operation authority differ
        assert (
            initialization.model_configuration
            == inference.model_configuration
            == record.model_configuration
        )
        assert initialization.workload_configuration is None
        assert inference.require_workload() == WorkloadConfiguration(17, None)
        assert initialization.configuration_sha256 != inference.configuration_sha256
        with pytest.raises(ConfigurationError):
            inference.require_workload(loss_required=True)

    @pytest.mark.parametrize(
        "field",
        (
            pytest.param(b'"batch_size":2,', id="unknown-model-batch"),
            pytest.param(b'"loss_identity":"mean_squared_error",', id="unknown-model-loss"),
            pytest.param(b'"parameter_seed":"0x0000000000000000",', id="unknown-model-seed"),
        ),
    )
    def should_reject_unknown_model_fields_even_when_outer_identity_is_valid(
        self, field: bytes
    ) -> None:
        # Given: authenticated current bytes with one field outside the model schema
        payload = configuration_bytes(training=False).replace(
            b'"model_configuration":{',
            b'"model_configuration":{' + field,
        )

        # When: the exact count and hash authenticate these bytes
        # Then: the closed current model schema refuses the unknown field
        with pytest.raises(ConfigurationError):
            _admit(payload)

    def should_refuse_before_parameter_access_when_workload_or_loss_is_missing(self) -> None:
        # Given: model-only initialization authority and inference authority without a selected loss
        initialization = admitted_configuration()
        inference = _admit(
            serialize_configuration(
                replace(
                    validate_configuration(initialization),
                    workload_configuration=WorkloadConfiguration(1, None),
                )
            )
        )
        parameters = cast(ParameterRegistry, object())
        view = cast(TensorView, object())

        # When: graph forward lacks workload or graph backward lacks a selected loss
        with pytest.raises(GraphForwardError) as forward_error:
            forward(initialization, parameters, view, batch_identity="missing_workload")
        with pytest.raises(GraphBackwardError) as backward_error:
            backward(inference, parameters, cast(ForwardResult, object()), view)

        # Then: both failures identify configuration admission before any parameter or device access
        assert forward_error.value.code is GraphForwardErrorCode.INVALID_CONFIGURATION
        assert backward_error.value.code is GraphBackwardErrorCode.INVALID_CONFIGURATION


class WhenInitializationSeedAuthorityCannotBeAuthenticated:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("foreign", id="foreign-input"),
            pytest.param("incomplete", id="incomplete-input"),
            pytest.param("payload", id="changed-retained-seed"),
            pytest.param("count", id="changed-retained-count"),
            pytest.param("digest", id="changed-retained-digest"),
        ),
    )
    def should_refuse_before_device_admission_when_input_authority_is_forged(
        self,
        mutation: str,
    ) -> None:
        # Given: one explicit seed authority or a forged exact/foreign input
        candidate = initialization_input(0x0123_4567_89AB_CDEF)
        if mutation == "foreign":
            candidate = cast(AuthenticatedInitializationInput, object())
        elif mutation == "incomplete":
            candidate = object.__new__(AuthenticatedInitializationInput)
        elif mutation == "payload":
            object.__setattr__(
                candidate, "_canonical_bytes", b'{"parameter_seed":"0x0000000000000001"}'
            )
        elif mutation == "count":
            object.__setattr__(candidate, "_expected_byte_count", 1)
        else:
            object.__setattr__(candidate, "_expected_sha256", "0" * 64)
        anchor = device_anchor(torch.device("cpu"))

        # When: initialization consumes the seed before checking the deliberately non-GPU anchor
        with pytest.raises(ParameterInitializationError) as captured:
            initialize(
                admitted_configuration(),
                torch_engine_device(anchor),
                initialization_input=candidate,
            )

        # Then: no seed is fabricated and invalid input authority wins over device selection
        assert captured.value.code is ParameterInitializationErrorCode.INVALID_INITIALIZATION_INPUT
