"""Given/When/Then host-boundary tests for Triton engine initialization."""

from __future__ import annotations

from typing import cast

import pytest
import torch

from kamerton_triton.configuration import AdmittedConfiguration
from kamerton_triton.data_type import TensorView
from kamerton_triton.engine import (
    ParameterInitializationError,
    ParameterInitializationErrorCode,
    initialize,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    admitted_configuration,
    device_anchor,
    torch_engine_device,
)


class WhenEngineInitializationAuthenticatesItsInputs:
    def should_refuse_before_random_sampling_when_configuration_identity_is_stale(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an admitted configuration whose retained digest is changed after admission
        configuration = admitted_configuration()
        object.__setattr__(configuration, "configuration_sha256", "0" * 64)
        anchor = device_anchor(torch.device("cpu"))
        host_generations: list[object] = []
        monkeypatch.setattr(
            "kamerton_triton.engine.parameters.initialization.shared_materialize_host_parameters",
            lambda *_arguments, **_options: host_generations.append(object()),
        )

        # When: engine.initialize reauthenticates the configuration before device selection
        with pytest.raises(ParameterInitializationError) as captured:
            initialize(
                configuration,
                torch_engine_device(anchor),
                initialization_input=initialization_input(),
            )

        # Then: the stale identity is typed and shared host generation never starts
        assert captured.value.code is ParameterInitializationErrorCode.INVALID_CONFIGURATION
        assert host_generations == []

    def should_refuse_before_random_sampling_when_device_anchor_is_not_a_gpu(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an authentic configuration and reauthenticatable CPU TensorView anchor
        configuration = admitted_configuration()
        anchor = device_anchor(torch.device("cpu"))
        host_generations: list[object] = []
        monkeypatch.setattr(
            "kamerton_triton.engine.parameters.initialization.shared_materialize_host_parameters",
            lambda *_arguments, **_options: host_generations.append(object()),
        )

        # When: initialization resolves the anchor's executable device route
        with pytest.raises(ParameterInitializationError) as captured:
            initialize(
                configuration,
                torch_engine_device(anchor),
                initialization_input=initialization_input(),
            )

        # Then: GPU unavailability refuses before shared host generation starts
        assert captured.value.code is ParameterInitializationErrorCode.GPU_DEVICE_UNAVAILABLE
        assert host_generations == []

    @pytest.mark.parametrize(
        "configuration",
        (
            pytest.param(object(), id="foreign_object"),
            pytest.param(object.__new__(AdmittedConfiguration), id="incomplete_exact_type"),
        ),
    )
    def should_refuse_when_configuration_admission_is_forged(self, configuration: object) -> None:
        # Given: a foreign or incomplete object posing as admitted configuration input
        anchor = device_anchor(torch.device("cpu"))

        # When: engine.initialize validates exact admitted configuration state
        with pytest.raises(ParameterInitializationError) as captured:
            initialize(
                cast(AdmittedConfiguration, configuration),
                torch_engine_device(anchor),
                initialization_input=initialization_input(),
            )

        # Then: neither forged route reaches device or parameter materialization
        assert captured.value.code is ParameterInitializationErrorCode.INVALID_CONFIGURATION

    @pytest.mark.parametrize(
        "anchor",
        (
            pytest.param(object(), id="foreign_object"),
            pytest.param(object.__new__(TensorView), id="incomplete_exact_type"),
        ),
    )
    def should_refuse_before_random_sampling_when_device_anchor_is_forged(
        self,
        anchor: object,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a foreign or incomplete object posing as an admitted TensorView anchor
        configuration = admitted_configuration()
        host_generations: list[object] = []
        monkeypatch.setattr(
            "kamerton_triton.engine.parameters.initialization.shared_materialize_host_parameters",
            lambda *_arguments, **_options: host_generations.append(object()),
        )

        # When: engine.initialize reauthenticates the device anchor
        with pytest.raises(ParameterInitializationError) as captured:
            initialize(
                configuration,
                torch_engine_device(cast(TensorView, anchor)),
                initialization_input=initialization_input(),
            )

        # Then: the forged anchor is typed and shared host generation never starts
        assert captured.value.code is (
            ParameterInitializationErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED
        )
        assert host_generations == []
