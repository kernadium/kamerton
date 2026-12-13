"""CPU native registry-field controls; no graph execution or producer qualification."""

import pytest
from optimizer.state.optimizer_state_test_support import _fixture_view

from engine.parameters.initialization_test_support import initialization_configuration
from kamerton_jax.configuration import plan_parameter_shapes
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.engine.parameters import gradient_registry as gradients
from kamerton_jax.engine.parameters import parameter_registry as parameters


class WhenNativeRegistriesReuseReadOnlyFields:
    def should_retain_name_index_views_and_generation_when_parameter_fields_are_shared(
        self,
    ) -> None:
        # Given: actual CPU views and native private constructors, not GPU admission.
        plan = plan_parameter_shapes(
            initialization_configuration(output_bias=False).model_configuration
        )
        descriptors = tuple(plan)
        entries = tuple(
            parameters.ParameterRegistryEntry(
                descriptor,
                _fixture_view(descriptor.shape.dimensions, ElementDataType.FP32),
                parameters._CONSTRUCTION_TOKEN,
            )
            for descriptor in descriptors
        )

        # When: the native constructor seals its entries and synthetic structural generation.
        registry = parameters.ParameterRegistry(entries, "1" * 64, parameters._CONSTRUCTION_TOKEN)

        # Then: lookup/getters retain input objects, bool indexing and exact refusals.
        assert registry.entries is entries and registry.parameter_generation_id == "1" * 64
        assert tuple(registry) == entries and registry[:] == entries
        assert registry[0] is entries[0] and registry[True] is entries[1]
        for descriptor, entry in zip(descriptors, entries, strict=True):
            assert entry.descriptor is descriptor
            assert entry.name is descriptor.name
            assert registry[descriptor.name] is entry
            assert registry[descriptor.name.canonical_name] is entry
        with pytest.raises(KeyError) as missing:
            registry["output_projection.bias"]
        assert missing.value.args == ("output_projection.bias",)
        with pytest.raises(AttributeError, match=r"^ParameterRegistry is immutable$"):
            registry._parameter_generation_id = "2" * 64
        assert registry.parameter_generation_id == "1" * 64

    def should_retain_native_gradient_scope_and_tokens_when_gradient_fields_are_shared(
        self,
    ) -> None:
        # Given: one real CPU view and one canonical graph name at the native private seam.
        descriptor = plan_parameter_shapes(initialization_configuration().model_configuration)[0]
        view = _fixture_view(descriptor.shape.dimensions, ElementDataType.FP32)
        entry = gradients.GradientRegistryEntry(
            descriptor.name, view, gradients._CONSTRUCTION_TOKEN
        )
        entries = (entry,)

        # When: the native constructor publishes synthetic scope metadata without executing a graph.
        registry = gradients.GradientRegistry(
            entries, "2" * 64, "structural-batch", "3" * 64, gradients._CONSTRUCTION_TOKEN
        )

        # Then: exact native fields remain readonly, and a caller without its token is refused.
        assert registry.entries is entries
        assert registry[descriptor.name] is entry
        assert entry.name is descriptor.name and entry.tensor_view is view
        assert registry.configuration_sha256 == "2" * 64
        assert registry.batch_identity == "structural-batch"
        assert registry.source_parameter_generation_id == "3" * 64
        with pytest.raises(AttributeError, match=r"^GradientRegistryEntry is immutable$"):
            entry._tensor_view = _fixture_view(descriptor.shape.dimensions, ElementDataType.FP32)
        assert entry.tensor_view is view
        with pytest.raises(
            TypeError, match=r"^gradient entries are created only by engine\.backward$"
        ):
            gradients.GradientRegistryEntry(descriptor.name, view, object())
