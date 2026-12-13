"""Given/When/Then physical-GPU proofs for atomic engine-state loading."""

from __future__ import annotations

from io import BytesIO

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.engine import (
    EngineStateArtifact,
    EngineStateLoadError,
    EngineStateLoadErrorCode,
    EngineStateLoadResult,
    ParameterRegistry,
    initialize,
    load_state,
)
from kamerton_triton.tensorpack import TensorRecord
from tests.engine.state.engine_state_test_support import (
    checkpoint,
    parameter_records,
    registry_bits,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    admitted_configuration,
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm


class WhenAnAuthenticatedEngineStateIsLoadedOnGpu:
    def should_publish_exact_bits_in_one_complete_fresh_parameter_registry(self) -> None:
        # Given: a canonical checkpoint and independently owned physical-GPU anchor
        configuration = admitted_configuration()
        anchor = require_gpu_anchor()
        source_parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        payload, artifact = checkpoint(source_parameters)
        source_identities = {
            entry.tensor_view.descriptor.storage_identity for entry in source_parameters
        }

        # When: engine.load_state authenticates and privately materializes the checkpoint
        loaded = load_state(configuration, BytesIO(payload), artifact, torch_engine_device(anchor))

        # Then: exact bits and identity are published only in complete fresh GPU storage
        assert type(loaded) is EngineStateLoadResult
        assert type(loaded.parameters) is ParameterRegistry
        assert loaded.artifact == artifact
        assert loaded.artifact is not artifact
        assert (
            loaded.parameters.parameter_generation_id == source_parameters.parameter_generation_id
        )
        assert registry_bits(loaded.parameters) == registry_bits(source_parameters)
        loaded_identities = {
            entry.tensor_view.descriptor.storage_identity for entry in loaded.parameters
        }
        assert loaded_identities.isdisjoint(source_identities)
        assert anchor.descriptor.storage_identity not in loaded_identities
        assert all(
            torch_backend.logical_tensor(entry.tensor_view).device.type == "cuda"
            for entry in loaded.parameters
        )

    def should_preserve_authority_and_allow_retry_after_late_gpu_allocation_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a valid checkpoint and an injected fourth-allocation failure
        configuration = admitted_configuration()
        anchor = require_gpu_anchor()
        source_parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        source_bits = registry_bits(source_parameters)
        payload, artifact = checkpoint(source_parameters)
        original_binding = torch_backend.bind_fp32_payload_bytes
        candidate_allocations: list[torch.Tensor] = []

        def fail_after_partial_gpu_work(
            reference: TensorView,
            shape_dimensions: tuple[int, ...],
            payload_bytes: bytes,
        ) -> torch.Tensor:
            if len(candidate_allocations) == 3:
                raise RuntimeError("injected late engine-state allocation failure")
            result = original_binding(reference, shape_dimensions, payload_bytes)
            candidate_allocations.append(result)
            return result

        published: EngineStateLoadResult | None = None

        # When: private materialization fails after three candidate tensors
        with monkeypatch.context() as context:
            context.setattr(torch_backend, "bind_fp32_payload_bytes", fail_after_partial_gpu_work)
            try:
                published = load_state(
                    configuration, BytesIO(payload), artifact, torch_engine_device(anchor)
                )
            except EngineStateLoadError as error:
                observed = error
            else:
                raise AssertionError("injected engine-state allocation failure was not observed")

        # Then: no partial result escaped, the source stayed intact, and a clean retry succeeds
        assert observed.code is EngineStateLoadErrorCode.ALLOCATION_FAILED
        assert len(candidate_allocations) == 3
        assert published is None
        assert registry_bits(source_parameters) == source_bits
        retry = load_state(configuration, BytesIO(payload), artifact, torch_engine_device(anchor))
        assert registry_bits(retry.parameters) == source_bits
        assert retry.parameters.parameter_generation_id == source_parameters.parameter_generation_id

    def should_refuse_declared_fingerprint_mismatch_before_any_gpu_parameter_allocation(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: authentic bytes whose declared parameter generation is different
        configuration = admitted_configuration()
        anchor = require_gpu_anchor()
        source_parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        payload, artifact = checkpoint(source_parameters)
        wrong_fingerprint = "0" * 64
        if wrong_fingerprint == artifact.parameter_fingerprint:
            wrong_fingerprint = "1" * 64
        forged = EngineStateArtifact(
            artifact.byte_count,
            artifact.sha256,
            artifact.parameter_generation_id,
            wrong_fingerprint,
        )
        gpu_allocations: list[object] = []
        monkeypatch.setattr(
            torch_backend,
            "bind_fp32_payload_bytes",
            lambda *_arguments: gpu_allocations.append(object()),
        )

        # When: engine.load_state recomputes the fingerprint from decoded plan-order bytes
        with pytest.raises(EngineStateLoadError) as captured:
            load_state(configuration, BytesIO(payload), forged, torch_engine_device(anchor))

        # Then: fingerprint authentication refuses before any GPU destination exists
        assert captured.value.code is EngineStateLoadErrorCode.PARAMETER_FINGERPRINT_MISMATCH
        assert gpu_allocations == []

    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("dtype", id="wrong_dtype"),
            pytest.param("nonfinite", id="nonfinite_payload"),
        ),
    )
    def should_refuse_semantically_invalid_records_before_gpu_allocation(
        self,
        mutation: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a fully authenticated checkpoint with one semantic record mutation
        configuration = admitted_configuration()
        anchor = require_gpu_anchor()
        source_parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        records = list(parameter_records(source_parameters))
        first = records[0]
        if mutation == "dtype":
            records[0] = TensorRecord(
                first.name, ElementDataType.UINT32, first.shape, first.payload
            )
            expected_code = EngineStateLoadErrorCode.INVENTORY_MISMATCH
        else:
            records[0] = TensorRecord(
                first.name,
                first.element_data_type,
                first.shape,
                (0x7F80_0000).to_bytes(4, "little") + first.payload[4:],
            )
            expected_code = EngineStateLoadErrorCode.NONFINITE_VALUE
        payload, artifact = checkpoint(source_parameters, tuple(records))
        gpu_allocations: list[object] = []
        monkeypatch.setattr(
            torch_backend,
            "bind_fp32_payload_bytes",
            lambda *_arguments: gpu_allocations.append(object()),
        )

        # When: engine.load_state authenticates the complete semantic inventory
        with pytest.raises(EngineStateLoadError) as captured:
            load_state(configuration, BytesIO(payload), artifact, torch_engine_device(anchor))

        # Then: the exact semantic refusal occurs before GPU candidate materialization
        assert captured.value.code is expected_code
        assert gpu_allocations == []
