"""Given/When/Then contract and physical coverage for python_jax engine.initialize."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from kamerton_canonical.configuration import (
    ConfigurationRecord,
    plan_parameter_shapes,
)
from kamerton_canonical.random_number_generation import RandomInputError
from kamerton_python_shared.initialization.values import materialize_host_parameters

from engine.parameters.initialization_test_support import (
    EXPECTED_BITS,
    EXPECTED_GENERATION_ID,
    EXPECTED_NAMES,
    capture_initialization_error,
    initialization_configuration,
    initialize_for_test,
)
from kamerton_jax import engine
from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import ElementDataType, TensorView, TensorViewClass
from kamerton_jax.engine import (
    ParameterInitializationErrorCode,
    ParameterRegistry,
)
from kamerton_jax.engine.parameters import initialization as initialization_module
from kamerton_jax.engine.parameters.parameter_registry import (
    ParameterRegistryAuthenticationError,
    reauthenticate_parameter_registry,
)


def _device_anchor() -> TensorView:
    return jax_backend.admit_host_array(np.empty((1,), dtype=np.float32))


def _require_rocm_anchor() -> TensorView:
    anchor = _device_anchor()
    assert jax_backend.is_rocm_device(anchor), "an executable JAX ROCm device is required"
    return anchor


def _parameter_bits(registry: ParameterRegistry, name: str) -> tuple[int, ...]:
    values = np.asarray(jax_backend.copy_to_host(registry[name].tensor_view))
    return tuple(int(value) for value in values.view(np.uint32).flat)


class WhenEngineInitializationContractIsObserved:
    def should_expose_the_owned_registry_and_shared_host_leaf_without_an_identity_claim(
        self,
    ) -> None:
        # Given: the first python_jax engine operation and its owned result/refusal types
        expected_names = (
            "JAX_GRAD_ROUTE_DISCLOSURE",
            "ActivationCache",
            "BackwardResult",
            "BlockActivationCacheEntry",
            "EngineStateArtifact",
            "EngineStateDumpError",
            "EngineStateDumpErrorCode",
            "EngineStateLoadError",
            "EngineStateLoadErrorCode",
            "EngineStateLoadResult",
            "FinalNormalizationCacheEntry",
            "ForwardResult",
            "GradientRegistry",
            "GradientRegistryEntry",
            "GraphBackwardError",
            "GraphBackwardErrorCode",
            "GraphForwardError",
            "GraphForwardErrorCode",
            "ParameterInitializationError",
            "ParameterInitializationErrorCode",
            "ParameterRegistry",
            "ParameterRegistryEntry",
            "ProgramOwner",
            "ResidentPredictionOwner",
            "backward",
            "backward_with_jax_grad",
            "dump_state",
            "forward",
            "initialize",
            "load_state",
            "resident_forward_sequence_supported",
        )

        # When: the facade and private host-materialization binding are inspected
        observed_names = tuple(engine.__all__)

        # Then: JAX owns device state and binds the proposed leaf, never canonical engine math
        assert observed_names == expected_names
        assert initialization_module._SHARED_INITIALIZE_PARAMETERS is materialize_host_parameters


class WhenEngineInitializationAuthenticatesItsInputs:
    @pytest.mark.parametrize(
        "configuration",
        (
            pytest.param(object(), id="foreign_object"),
            pytest.param(object.__new__(ConfigurationRecord), id="incomplete_exact_type"),
        ),
    )
    def should_refuse_when_configuration_admission_is_forged(self, configuration: object) -> None:
        # Given: a foreign or incomplete object posing as a validated configuration
        anchor = _device_anchor()

        # When: initialization reconstructs the configuration before device selection
        error = capture_initialization_error(
            lambda: initialize_for_test(cast(ConfigurationRecord, configuration), anchor)
        )

        # Then: no forged configuration reaches host parameter generation
        assert error.code is ParameterInitializationErrorCode.INVALID_CONFIGURATION

    def should_refuse_before_host_generation_when_configuration_values_are_stale(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a once-valid record whose nested model value was hostilely replaced
        configuration = initialization_configuration()
        object.__setattr__(configuration.model_configuration, "block_count", True)
        host_calls: list[object] = []
        monkeypatch.setattr(
            initialization_module,
            "_SHARED_INITIALIZE_PARAMETERS",
            lambda *_arguments: host_calls.append(object()),
        )

        # When: engine.initialize reauthenticates the complete typed record
        error = capture_initialization_error(
            lambda: initialize_for_test(configuration, _device_anchor())
        )

        # Then: the stale value is typed before shared PRNG materialization
        assert error.code is ParameterInitializationErrorCode.INVALID_CONFIGURATION
        assert host_calls == []

    def should_refuse_before_host_generation_when_anchor_is_not_rocm(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a valid configuration and an authenticated CPU TensorView anchor
        host_calls: list[object] = []
        monkeypatch.setattr(
            initialization_module,
            "_SHARED_INITIALIZE_PARAMETERS",
            lambda *_arguments: host_calls.append(object()),
        )

        # When: initialization resolves the physically executed anchor route
        error = capture_initialization_error(
            lambda: initialize_for_test(initialization_configuration(), _device_anchor())
        )

        # Then: CPU substitution refuses before the shared host leaf executes
        assert error.code is ParameterInitializationErrorCode.GPU_DEVICE_UNAVAILABLE
        assert host_calls == []

    @pytest.mark.parametrize(
        "anchor",
        (
            pytest.param(object(), id="foreign_object"),
            pytest.param(object.__new__(TensorView), id="incomplete_exact_type"),
        ),
    )
    def should_refuse_before_host_generation_when_anchor_is_forged(
        self,
        anchor: object,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a foreign or incomplete object posing as an admitted device anchor
        host_calls: list[object] = []
        monkeypatch.setattr(
            initialization_module,
            "_SHARED_INITIALIZE_PARAMETERS",
            lambda *_arguments: host_calls.append(object()),
        )

        # When: engine.initialize reauthenticates its device selection input
        error = capture_initialization_error(
            lambda: initialize_for_test(initialization_configuration(), cast(TensorView, anchor))
        )

        # Then: the adapter rejects it before shared PRNG materialization
        assert error.code is (ParameterInitializationErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED)
        assert host_calls == []


@pytest.mark.rocm
class WhenAParameterGenerationIsInitializedOnRocm:
    def should_publish_cross_language_bits_in_complete_fresh_device_storage(self) -> None:
        # Given: a validated tiny graph and one independently owned ROCm device anchor
        configuration = initialization_configuration()
        anchor = _require_rocm_anchor()

        # When: engine.initialize privately materializes the complete parameter generation
        registry = initialize_for_test(configuration, anchor)
        plan = plan_parameter_shapes(configuration.model_configuration)
        authenticated_views = reauthenticate_parameter_registry(registry, plan)

        # Then: order, bytes, identity, layout, residency, and fresh ownership are exact
        assert type(registry) is ParameterRegistry
        assert tuple(entry.name.canonical_name for entry in registry) == EXPECTED_NAMES
        assert {name: _parameter_bits(registry, name) for name in EXPECTED_NAMES} == EXPECTED_BITS
        assert registry.parameter_generation_id == EXPECTED_GENERATION_ID
        assert authenticated_views == tuple(entry.tensor_view for entry in registry)
        storage_identities = tuple(view.descriptor.storage_identity for view in authenticated_views)
        assert len(set(storage_identities)) == len(storage_identities)
        assert anchor.descriptor.storage_identity not in storage_identities
        for view in authenticated_views:
            assert view.descriptor.element_dtype is ElementDataType.FP32
            assert view.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
            assert jax_backend.device_identity(view) == ("kDLROCM", 0)

    def should_preserve_bytes_while_bias_and_call_identity_change(self) -> None:
        # Given: the same seed across both output-bias branches on one ROCm device
        anchor = _require_rocm_anchor()
        biased_configuration = initialization_configuration(output_bias=True)
        biasless_configuration = initialization_configuration(output_bias=False)

        # When: two biased and one biasless generations are initialized independently
        first_biased = initialize_for_test(biased_configuration, anchor)
        second_biased = initialize_for_test(biased_configuration, anchor)
        biasless = initialize_for_test(biasless_configuration, anchor)

        # Then: shared bytes persist but every live JAX allocation remains distinct
        for entry in biasless:
            name = entry.name.canonical_name
            assert _parameter_bits(biasless, name) == _parameter_bits(first_biased, name)
        assert _parameter_bits(first_biased, "output_projection.bias") == (0,)
        assert first_biased.parameter_generation_id == second_biased.parameter_generation_id
        for first, second in zip(first_biased, second_biased, strict=True):
            name = first.name.canonical_name
            assert _parameter_bits(first_biased, name) == _parameter_bits(second_biased, name)
            assert first.tensor_view.descriptor.storage_identity != (
                second.tensor_view.descriptor.storage_identity
            )

    def should_publish_nothing_when_shared_generation_fails_and_allow_retry(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an injected shared-PRNG refusal before the first device allocation
        configuration = initialization_configuration()
        anchor = _require_rocm_anchor()
        allocation_calls: list[object] = []
        original_initializer = initialization_module._SHARED_INITIALIZE_PARAMETERS
        original_allocator = jax_backend.admit_host_array_on_device
        monkeypatch.setattr(
            initialization_module,
            "_SHARED_INITIALIZE_PARAMETERS",
            lambda *_arguments: (_ for _ in ()).throw(RandomInputError("injected refusal")),
        )
        monkeypatch.setattr(
            jax_backend,
            "admit_host_array_on_device",
            lambda *_arguments: allocation_calls.append(object()),
        )

        # When: initialization reaches the failing shared host leaf
        error = capture_initialization_error(lambda: initialize_for_test(configuration, anchor))

        # Then: no device candidate or registry publishes and the same anchor remains reusable
        assert error.code is ParameterInitializationErrorCode.RANDOM_GENERATION_FAILED
        assert allocation_calls == []
        monkeypatch.setattr(
            initialization_module,
            "_SHARED_INITIALIZE_PARAMETERS",
            original_initializer,
        )
        monkeypatch.setattr(jax_backend, "admit_host_array_on_device", original_allocator)
        assert (
            initialize_for_test(configuration, anchor).parameter_generation_id
            == EXPECTED_GENERATION_ID
        )

    def should_publish_nothing_when_device_allocation_fails_late_and_allow_retry(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: allocation succeeds three times before an injected fourth-device refusal
        configuration = initialization_configuration()
        anchor = _require_rocm_anchor()
        original_allocator = jax_backend.admit_host_array_on_device
        allocation_count = 0

        def fail_fourth_allocation(values: object, selected_anchor: TensorView) -> TensorView:
            nonlocal allocation_count
            allocation_count += 1
            if allocation_count == 4:
                raise MemoryError("injected late allocation refusal")
            return original_allocator(values, selected_anchor)

        monkeypatch.setattr(
            jax_backend,
            "admit_host_array_on_device",
            fail_fourth_allocation,
        )

        # When: private JAX parameter materialization reaches that late refusal
        error = capture_initialization_error(lambda: initialize_for_test(configuration, anchor))

        # Then: no partial registry escapes and a clean retry on the same anchor succeeds
        assert error.code is ParameterInitializationErrorCode.ALLOCATION_FAILED
        assert allocation_count == 4
        monkeypatch.setattr(jax_backend, "admit_host_array_on_device", original_allocator)
        assert (
            initialize_for_test(configuration, anchor).parameter_generation_id
            == EXPECTED_GENERATION_ID
        )

    def should_refuse_a_tampered_registry_without_changing_live_parameter_bytes(self) -> None:
        # Given: a complete registry whose private name index is hostilely replaced
        configuration = initialization_configuration()
        registry = initialize_for_test(configuration, _require_rocm_anchor())
        plan = plan_parameter_shapes(configuration.model_configuration)
        before = {name: _parameter_bits(registry, name) for name in EXPECTED_NAMES}
        object.__setattr__(registry, "_entry_indices", {})

        # When: a graph borrower authenticates the complete registry structure
        with pytest.raises(ParameterRegistryAuthenticationError, match="index differs"):
            reauthenticate_parameter_registry(registry, plan)

        # Then: the owned parameter allocations remain unchanged and unpublished for graph use
        assert {
            entry.name.canonical_name: tuple(
                int(value)
                for value in np.asarray(jax_backend.copy_to_host(entry.tensor_view))
                .view(np.uint32)
                .flat
            )
            for entry in registry
        } == before
