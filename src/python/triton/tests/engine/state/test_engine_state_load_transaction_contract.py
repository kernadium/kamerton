"""Given/When/Then contracts for the complete engine.load_state transaction on CPU storage.

``load_state`` reauthenticates the configuration, artifact and device anchor, authenticates the
TensorPack against the configuration-owned inventory and the declared parameter fingerprint, then
materializes and publishes one registry. Only the executable-device predicate is doubled (CPU
tensors stand for device storage); the TensorPack bytes come from a real registry encoded through
the TensorPack facade. Each test fixes one published result or one refusal code.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from io import BytesIO

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import AdmittedConfiguration
from kamerton_triton.engine import (
    EngineStateArtifact,
    EngineStateLoadError,
    EngineStateLoadErrorCode,
    EngineStateLoadResult,
    ParameterRegistry,
    load_state,
)
from kamerton_triton.engine.errors import (
    ParameterInitializationError,
    ParameterInitializationErrorCode,
)
from kamerton_triton.engine.parameters import state as state_module
from kamerton_triton.engine.parameters.state import authenticate_graph_parameters
from kamerton_triton.tensorpack import TensorRecord
from tests.engine.graph.engine_graph_test_support import admit, graph_parameters
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration
from tests.engine.state.engine_state_test_support import (
    checkpoint,
    parameter_records,
    registry_bits,
)
from tests.random_number_generation.parameter_initialization_test_support import torch_engine_device


def _loadable(
    monkeypatch: pytest.MonkeyPatch,
    records: Callable[[ParameterRegistry], tuple[TensorRecord, ...]] | None = None,
) -> tuple[AdmittedConfiguration, ParameterRegistry, bytes, EngineStateArtifact]:
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    configuration = admitted_graph_configuration()
    parameters = graph_parameters(configuration)
    payload, _artifact = checkpoint(parameters, None if records is None else records(parameters))
    artifact = authenticate_graph_parameters(
        configuration,
        checkpoint(parameters)[0],
        hashlib.sha256(checkpoint(parameters)[0]).hexdigest(),
    )
    if records is not None:
        artifact = EngineStateArtifact(
            len(payload),
            hashlib.sha256(payload).hexdigest(),
            artifact.parameter_generation_id,
            artifact.parameter_fingerprint,
        )
    return configuration, parameters, payload, artifact


def _anchor() -> object:
    return admit(torch.zeros((1,), dtype=torch.float32))


class WhenAStateArtifactLoads:
    def should_publish_exactly_the_authenticated_parameters_under_the_artifact_generation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one TensorPack of a real registry and its authenticated graph artifact
        configuration, parameters, payload, artifact = _loadable(monkeypatch)

        # When: engine.load_state loads it from a stream
        device = torch_engine_device(_anchor())  # type: ignore[arg-type]  # negative control: an admitted CPU view stands for the device anchor
        result = load_state(configuration, BytesIO(payload), artifact, device)

        # Then: the published registry holds the exact bits under the artifact's generation
        assert registry_bits(result.parameters) == registry_bits(parameters)
        assert result.artifact == artifact
        assert result.parameters.parameter_generation_id == artifact.parameter_generation_id

    def should_keep_the_result_immutable_and_engine_created(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one loaded result
        configuration, _parameters, payload, artifact = _loadable(monkeypatch)
        result = load_state(configuration, payload, artifact, torch_engine_device(_anchor()))  # type: ignore[arg-type]  # negative control: an admitted CPU view stands for the device anchor

        # When: a caller rebinds it or constructs one directly
        with pytest.raises(AttributeError) as rebinding:
            result.__setattr__("_parameters", None)
        with pytest.raises(TypeError) as construction:
            EngineStateLoadResult()

        # Then: neither route forges a loaded generation
        assert str(rebinding.value) == "EngineStateLoadResult is immutable"
        assert str(construction.value) == (
            "EngineStateLoadResult values are created only by engine.load_state"
        )


def _foreign_name(parameters: ParameterRegistry) -> tuple[TensorRecord, ...]:
    first, *rest = parameter_records(parameters)
    return (
        TensorRecord("foreign.weight", first.element_data_type, first.shape, first.payload),
        *rest,
    )


def _nonfinite(parameters: ParameterRegistry) -> tuple[TensorRecord, ...]:
    first, *rest = parameter_records(parameters)
    payload = bytes.fromhex("0000807f") + first.payload[4:]
    return (TensorRecord(first.name, first.element_data_type, first.shape, payload), *rest)


class WhenAStateArtifactIsRefused:
    @pytest.mark.parametrize(
        ("records", "code"),
        (
            pytest.param(_foreign_name, EngineStateLoadErrorCode.INVENTORY_MISMATCH, id="name"),
            pytest.param(_nonfinite, EngineStateLoadErrorCode.NONFINITE_VALUE, id="infinity"),
        ),
    )
    def should_refuse_records_that_differ_from_the_plan(
        self,
        monkeypatch: pytest.MonkeyPatch,
        records: Callable[[ParameterRegistry], tuple[TensorRecord, ...]],
        code: EngineStateLoadErrorCode,
    ) -> None:
        # Given: a TensorPack whose first record breaks one inventory rule
        configuration, _parameters, payload, artifact = _loadable(monkeypatch, records)

        # When: engine.load_state loads it
        with pytest.raises(EngineStateLoadError) as refused:
            load_state(configuration, payload, artifact, torch_engine_device(_anchor()))  # type: ignore[arg-type]  # negative control: an admitted CPU view stands for the device anchor

        # Then: the record rule is refused with its stable code
        assert refused.value.code is code

    @pytest.mark.parametrize(
        ("forge", "code"),
        (
            pytest.param(
                lambda artifact: EngineStateArtifact(
                    artifact.byte_count - 1,
                    artifact.sha256,
                    artifact.parameter_generation_id,
                    artifact.parameter_fingerprint,
                ),
                EngineStateLoadErrorCode.INVALID_ARTIFACT,
                id="byte-count",
            ),
            pytest.param(
                lambda artifact: EngineStateArtifact(
                    artifact.byte_count,
                    "0" * 64,
                    artifact.parameter_generation_id,
                    artifact.parameter_fingerprint,
                ),
                EngineStateLoadErrorCode.TENSORPACK_AUTHENTICATION_FAILED,
                id="sha256",
            ),
            pytest.param(
                lambda artifact: EngineStateArtifact(
                    artifact.byte_count,
                    artifact.sha256,
                    artifact.parameter_generation_id,
                    "1" * 64,
                ),
                EngineStateLoadErrorCode.PARAMETER_FINGERPRINT_MISMATCH,
                id="fingerprint",
            ),
        ),
    )
    def should_refuse_an_artifact_identity_the_bytes_do_not_match(
        self,
        monkeypatch: pytest.MonkeyPatch,
        forge: Callable[[EngineStateArtifact], EngineStateArtifact],
        code: EngineStateLoadErrorCode,
    ) -> None:
        # Given: authentic bytes and an artifact identity with one field changed
        configuration, _parameters, payload, artifact = _loadable(monkeypatch)

        # When: engine.load_state loads the bytes under the changed identity
        with pytest.raises(EngineStateLoadError) as refused:
            load_state(configuration, payload, forge(artifact), torch_engine_device(_anchor()))  # type: ignore[arg-type]  # negative control: an admitted CPU view stands for the device anchor

        # Then: the identity mismatch is refused with its stable code
        assert refused.value.code is code

    def should_refuse_a_configuration_that_is_not_admitted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: authentic bytes and a value that is not an admitted configuration
        _configuration, _parameters, payload, artifact = _loadable(monkeypatch)

        # When: engine.load_state is asked to load for it
        with pytest.raises(EngineStateLoadError) as refused:
            load_state(object(), payload, artifact, torch_engine_device(_anchor()))  # type: ignore[arg-type]  # negative control: exactness is checked at run time

        # Then: the configuration is refused before any byte is read
        assert refused.value.code is EngineStateLoadErrorCode.INVALID_CONFIGURATION


class WhenMaterializationFails:
    @pytest.mark.parametrize(
        ("raised", "code"),
        (
            pytest.param(
                ParameterInitializationErrorCode.ALLOCATION_FAILED,
                EngineStateLoadErrorCode.ALLOCATION_FAILED,
                id="allocation",
            ),
            pytest.param(
                ParameterInitializationErrorCode.EXTENT_UNREPRESENTABLE,
                EngineStateLoadErrorCode.EXTENT_UNREPRESENTABLE,
                id="extent",
            ),
            pytest.param(
                ParameterInitializationErrorCode.GPU_DEVICE_UNAVAILABLE,
                EngineStateLoadErrorCode.GPU_DEVICE_UNAVAILABLE,
                id="device",
            ),
            pytest.param(
                ParameterInitializationErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED,
                EngineStateLoadErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED,
                id="anchor",
            ),
            pytest.param(
                ParameterInitializationErrorCode.OUTPUT_ALIASING,
                EngineStateLoadErrorCode.RESULT_PUBLICATION_FAILED,
                id="aliasing",
            ),
        ),
    )
    def should_map_each_materialization_refusal_to_its_load_code(
        self,
        monkeypatch: pytest.MonkeyPatch,
        raised: ParameterInitializationErrorCode,
        code: EngineStateLoadErrorCode,
    ) -> None:
        # Given: authentic bytes and a materialization that refuses with one initialization code
        configuration, _parameters, payload, artifact = _loadable(monkeypatch)

        def refusing(*_arguments: object) -> object:
            raise ParameterInitializationError(raised, "synthetic materialization refusal")

        monkeypatch.setattr(state_module, "_materialize_gpu_views", refusing)

        # When: engine.load_state loads them
        with pytest.raises(EngineStateLoadError) as refused:
            load_state(configuration, payload, artifact, torch_engine_device(_anchor()))  # type: ignore[arg-type]  # negative control: an admitted CPU view stands for the device anchor

        # Then: the initialization code maps to exactly one load code with the same cause
        assert refused.value.code is code
        assert refused.value.__cause__ is not None and refused.value.__cause__.code is raised  # type: ignore[attr-defined]  # negative control: the cause is the raised initialization error

    @pytest.mark.parametrize(
        ("failure", "code"),
        (
            pytest.param(
                MemoryError("synthetic"), EngineStateLoadErrorCode.ALLOCATION_FAILED, id="memory"
            ),
            pytest.param(
                TypeError("synthetic"),
                EngineStateLoadErrorCode.RESULT_PUBLICATION_FAILED,
                id="type",
            ),
        ),
    )
    def should_refuse_publication_when_the_candidate_cannot_be_completed(
        self, monkeypatch: pytest.MonkeyPatch, failure: Exception, code: EngineStateLoadErrorCode
    ) -> None:
        # Given: authentic bytes and a materialization that fails outside the initialization codes
        configuration, _parameters, payload, artifact = _loadable(monkeypatch)

        def failing(*_arguments: object) -> object:
            raise failure

        monkeypatch.setattr(state_module, "_materialize_gpu_views", failing)

        # When: engine.load_state loads them
        with pytest.raises(EngineStateLoadError) as refused:
            load_state(configuration, payload, artifact, torch_engine_device(_anchor()))  # type: ignore[arg-type]  # negative control: an admitted CPU view stands for the device anchor

        # Then: nothing is published and the failure class selects the code
        assert refused.value.code is code


class WhenBareGraphParametersAreAuthenticated:
    def should_refuse_a_payload_whose_extent_differs_from_the_inventory(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an admitted graph and a payload one byte short of its inventory
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        configuration = admitted_graph_configuration()
        payload = checkpoint(graph_parameters(configuration))[0][:-1]

        # When: the bare parameters are authenticated
        with pytest.raises(EngineStateLoadError) as refused:
            authenticate_graph_parameters(
                configuration, payload, hashlib.sha256(payload).hexdigest()
            )

        # Then: the extent is refused as an invalid artifact
        assert (refused.value.code, str(refused.value)) == (
            EngineStateLoadErrorCode.INVALID_ARTIFACT,
            "graph parameter extent differs",
        )
