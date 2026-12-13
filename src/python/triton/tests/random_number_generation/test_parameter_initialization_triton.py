"""Given/When/Then executable-device tests for fresh Triton GPU parameters."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from kamerton_python_shared.initialization import normal_arrays

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, TensorViewClass
from kamerton_triton.engine import (
    ParameterInitializationError,
    ParameterInitializationErrorCode,
    ParameterRegistry,
    initialize,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    CROSS_LANGUAGE_BITS,
    CROSS_LANGUAGE_GENERATION_ID,
    CROSS_LANGUAGE_NAMES,
    admitted_configuration,
    parameter_bits,
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm


class WhenAParameterGenerationIsInitializedOnGpu:
    def should_publish_cross_language_bits_in_complete_fresh_gpu_storage(self) -> None:
        # Given: an admitted tiny configuration and one independently owned GPU device anchor
        configuration = admitted_configuration()
        anchor = require_gpu_anchor()

        # When: engine.initialize privately materializes the complete parameter generation
        registry = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )

        # Then: order, bits, identity, layout, device, and fresh ownership are exact
        assert type(registry) is ParameterRegistry
        assert tuple(entry.name.canonical_name for entry in registry) == CROSS_LANGUAGE_NAMES
        assert {
            name: parameter_bits(registry, name) for name in CROSS_LANGUAGE_NAMES
        } == CROSS_LANGUAGE_BITS
        assert registry.parameter_generation_id == CROSS_LANGUAGE_GENERATION_ID
        storage_identities = tuple(
            entry.tensor_view.descriptor.storage_identity for entry in registry
        )
        assert len(set(storage_identities)) == len(storage_identities)
        assert anchor.descriptor.storage_identity not in storage_identities
        for entry in registry:
            descriptor = entry.tensor_view.descriptor
            assert descriptor.element_dtype is ElementDataType.FP32
            assert descriptor.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
            assert torch_backend.logical_tensor(entry.tensor_view).device.type == "cuda"

    def should_preserve_shared_bytes_and_freshness_when_bias_or_call_identity_changes(self) -> None:
        # Given: otherwise identical configurations selecting both output-bias branches
        anchor = require_gpu_anchor()
        biasless_configuration = admitted_configuration(output_bias=False)
        biased_configuration = admitted_configuration(output_bias=True)

        # When: two biased generations and one biasless generation initialize independently
        first_biased = initialize(
            initialization_configuration(biased_configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        second_biased = initialize(
            initialization_configuration(biased_configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        biasless = initialize(
            initialization_configuration(biasless_configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )

        # Then: deterministic bytes persist while every published GPU allocation remains fresh
        for entry in biasless:
            name = entry.name.canonical_name
            assert parameter_bits(biasless, name) == parameter_bits(first_biased, name)
        assert parameter_bits(first_biased, "output_projection.bias") == (0,)
        assert first_biased.parameter_generation_id == second_biased.parameter_generation_id
        for first, second in zip(first_biased, second_biased, strict=True):
            assert parameter_bits(first_biased, first.name.canonical_name) == parameter_bits(
                second_biased,
                second.name.canonical_name,
            )
            assert first.tensor_view.descriptor.storage_identity != (
                second.tensor_view.descriptor.storage_identity
            )

    def should_refuse_before_sampling_when_anchor_storage_is_rebound(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an admitted GPU anchor whose live tensor is rebound to a fresh allocation
        configuration = admitted_configuration()
        anchor = require_gpu_anchor()
        tensor = torch_backend.logical_tensor(anchor)
        replacement = torch.empty_like(tensor)
        tensor.set_(
            replacement.untyped_storage(),
            0,
            replacement.size(),
            replacement.stride(),
        )
        host_generations: list[object] = []
        monkeypatch.setattr(
            "kamerton_triton.engine.parameters.initialization.shared_materialize_host_parameters",
            lambda *_arguments, **_options: host_generations.append(object()),
        )

        # When: initialization reauthenticates the anchor before deriving its device
        with pytest.raises(ParameterInitializationError) as captured:
            initialize(
                initialization_configuration(configuration),
                torch_engine_device(anchor),
                initialization_input=initialization_input(),
            )

        # Then: the storage-identity mismatch refuses before shared random sampling
        assert captured.value.code is (
            ParameterInitializationErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED
        )
        assert host_generations == []

    def should_publish_nothing_when_shared_sampling_fails_after_partial_host_work(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a whole-matrix sampler that refuses on the fourth matrix after three matrices
        configuration = admitted_configuration()
        anchor = require_gpu_anchor()
        sample_count = 0
        gpu_allocations: list[object] = []

        def failing_matrix(
            _key: int, _ordinal: int, element_count: int, _normal_math: object
        ) -> np.ndarray[tuple[int], np.dtype[np.uint32]]:
            nonlocal sample_count
            sample_count += 1
            if sample_count == 4:
                raise ValueError("injected late normal refusal")
            return np.zeros(element_count, dtype=np.uint32)

        def record_gpu_allocation(*_arguments: object) -> object:
            gpu_allocations.append(object())
            raise AssertionError("GPU allocation must follow complete host sampling")

        monkeypatch.setattr(normal_arrays, "matrix_normal_bits", failing_matrix)
        monkeypatch.setattr(torch_backend, "bind_fp32_payload_bytes", record_gpu_allocation)
        published: ParameterRegistry | None = None

        # When: initialization reaches the injected late shared-sampler refusal
        try:
            published = initialize(
                initialization_configuration(configuration),
                torch_engine_device(anchor),
                initialization_input=initialization_input(),
            )
        except ParameterInitializationError as error:
            observed = error
        else:
            raise AssertionError("injected shared-sampler refusal was not observed")

        # Then: exact typed failure escapes before any GPU destination or registry publication
        assert observed.code is ParameterInitializationErrorCode.RANDOM_GENERATION_FAILED
        assert sample_count == 4
        assert gpu_allocations == []
        assert published is None
