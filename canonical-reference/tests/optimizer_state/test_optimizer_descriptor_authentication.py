"""Adversarial proofs for optimizer authentication of configuration-owned descriptor truth."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Literal, cast, final

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
    ParameterName,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    plan_parameter_shapes,
)
from kamerton_canonical.data_type import FloatTensor, ParameterMap
from kamerton_canonical.engine import GradientRegistry
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE, optimizer_cohort_layout
from kamerton_canonical.optimizer.ports import (
    OptimizerError,
    OptimizerParameterSpec,
    OptimizerRegistryError,
    OptimizerStorageSpec,
    optimizer_parameter_specifications,
)
from kamerton_canonical.optimizer.state_persistence.codec import optimizer_storage_eligibility
from kamerton_canonical.optimizer.state_persistence.state_resource_budget import (
    optimizer_state_resource_budget,
)
from kamerton_canonical.optimizer.update import core as optimizer_module
from kamerton_canonical.optimizer.update.core import OptimizerState, OptimizerStepRequest
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.artifacts.artifact_records import optimizer_state_records
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from kamerton_canonical.tensorpack import encode_tensorpack
from tests.optimizer_state.optimizer_state_codec_support import CanonicalPortForwarding

type _DescriptorMutation = Literal["name", "order", "shape", "kind", "graph_role", "block_ordinal"]
type _DescriptorFieldMutation = Literal["name", "shape", "kind", "graph_role", "block_ordinal"]
type _ProviderMutation = Literal["name", "order", "shape", "classification", "foreign_type"]


def _graph_configuration(
    *,
    input_width: int = 64,
    model_width: int = 64,
    output_width: int = 64,
    block_count: int = 1,
) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=input_width,
        model_width=model_width,
        intermediate_width=64,
        block_count=block_count,
        output_width=output_width,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _optimizer_configuration() -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant="adamw32",
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.999,
        optimizer_epsilon=1.0e-8,
        weight_decay=0.1,
        variant_payload=OptimizerVariantPayload(),
    )


def _constant_registry(graph: ModelConfiguration) -> ParameterMap:
    return {
        descriptor.name.canonical_name: np.zeros(descriptor.shape.dimensions, dtype=np.float32)
        for descriptor in plan_parameter_shapes(graph)
    }


def _registry_bytes(registry: Mapping[str, FloatTensor]) -> tuple[tuple[str, bytes], ...]:
    return tuple((name, tensor.tobytes(order="C")) for name, tensor in registry.items())


def _state_bytes(graph: ModelConfiguration, state: OptimizerState) -> bytes:
    return encode_tensorpack(optimizer_state_records(graph, state))


def _forged_descriptor(
    source: ParameterShapeDescriptor,
    field_name: _DescriptorFieldMutation,
    replacement: object,
) -> ParameterShapeDescriptor:
    forged = object.__new__(ParameterShapeDescriptor)
    for descriptor_field in fields(ParameterShapeDescriptor):
        value = (
            replacement
            if descriptor_field.name == field_name
            else getattr(source, descriptor_field.name)
        )
        object.__setattr__(forged, descriptor_field.name, value)
    return forged


def _mutated_plan(
    graph: ModelConfiguration, mutation: _DescriptorMutation
) -> tuple[ParameterShapeDescriptor, ...]:
    plan = list(plan_parameter_shapes(graph))
    if mutation == "order":
        plan[0], plan[1] = plan[1], plan[0]
        return tuple(plan)
    source = plan[0]
    replacements: dict[_DescriptorFieldMutation, object] = {
        "name": ParameterName("output_projection.weight"),
        "shape": TensorShape((63, 64)),
        "kind": "bias",
        "graph_role": "output_projection_bias",
        "block_ordinal": 0,
    }
    plan[0] = _forged_descriptor(source, mutation, replacements[mutation])
    return tuple(plan)


@final
@dataclass(frozen=True, slots=True)
class _ForeignStorageSpec:
    name: str
    shape: tuple[int, ...]


@final
@dataclass(slots=True)
class _StoragePort(CanonicalPortForwarding):
    mutation: _ProviderMutation | None = None
    calls: list[str] = field(default_factory=list)
    mutation_attempt_blocked: bool = False

    def specifications(
        self, registry: Mapping[str, FloatTensor]
    ) -> tuple[OptimizerStorageSpec, ...]:
        self.calls.append("specifications")
        first_name = next(iter(registry))
        first = registry[first_name]
        try:
            first.setflags(write=True)
        except ValueError:
            self.mutation_attempt_blocked = True
        observed: list[object] = [
            OptimizerStorageSpec(name=name, shape=tensor.shape) for name, tensor in registry.items()
        ]
        if self.mutation == "name":
            observed[0] = replace(cast(OptimizerStorageSpec, observed[0]), name="laundered.weight")
        elif self.mutation == "order":
            observed[0], observed[1] = observed[1], observed[0]
        elif self.mutation == "shape":
            observed[0] = replace(cast(OptimizerStorageSpec, observed[0]), shape=(1, 1))
        elif self.mutation == "classification":
            observed[0] = OptimizerParameterSpec(
                name=first_name,
                shape=first.shape,
                kind="bias",
                graph_role="output_projection_bias",
                block_ordinal=None,
            )
        elif self.mutation == "foreign_type":
            observed[0] = _ForeignStorageSpec(name=first_name, shape=first.shape)
        return cast(tuple[OptimizerStorageSpec, ...], tuple(observed))

    def fingerprint(self, registry: Mapping[str, FloatTensor]) -> str:
        if self.calls != ["specifications"]:
            raise AssertionError("fingerprint requested before storage metadata")
        self.calls.append("fingerprint")
        return super().fingerprint(registry)


@final
class _InfiniteMapping(Mapping[str, FloatTensor]):
    def __init__(self, values: Mapping[str, FloatTensor]) -> None:
        self._values = values

    def __getitem__(self, name: str) -> FloatTensor:
        return self._values[name]

    def __iter__(self) -> Iterator[str]:
        yield from self._values
        extra_number = 0
        while True:
            yield f"extra.{extra_number}"
            extra_number += 1

    def __len__(self) -> int:
        raise AssertionError("bounded authentication must not request an adversarial length")


class WhenConfigurationPlansParameterShapes:
    def should_match_the_closed_five_field_known_answer(self) -> None:
        # Given: one graph exercising block-local, global, matrix, scale, and bias parameters
        graph = _graph_configuration()

        # When: configuration derives the complete ordered descriptor plan
        observed = plan_parameter_shapes(graph)

        # Then: protected values carry the five authoritative fields and exact first descriptor
        assert tuple(field.name for field in fields(ParameterShapeDescriptor)) == (
            "name",
            "shape",
            "kind",
            "graph_role",
            "block_ordinal",
        )
        assert observed[0] == ParameterShapeDescriptor(
            name=ParameterName("input_projection.weight"),
            shape=TensorShape((64, 64)),
            kind="matrix_weight",
            graph_role="input_projection_weight",
            block_ordinal=None,
        )
        expected_parameter_count = 8
        assert len(observed) == expected_parameter_count

    @pytest.mark.parametrize(
        "mutation",
        ("name", "order", "shape", "kind", "graph_role", "block_ordinal"),
        ids=("name", "order", "shape", "kind", "graph_role", "block_ordinal"),
    )
    def should_refuse_each_descriptor_field_mutation_before_provider_access(
        self, mutation: _DescriptorMutation
    ) -> None:
        # Given: an exact descriptor tuple with one forged field or order mutation
        graph = _graph_configuration()
        provider = _StoragePort()

        # When: optimizer authenticates the configuration-owned plan
        # Then: global plan validation refuses before storage metadata or fingerprint access
        with pytest.raises(OptimizerRegistryError):
            optimizer_module.create_state(
                parameter_plan=cast(ParameterShapePlan, _mutated_plan(graph, mutation)),
                optimizer_configuration=_optimizer_configuration(),
                parameter_registry=_constant_registry(graph),
                parameter_registry_port=provider,
            )
        assert provider.calls == []

    def should_keep_extreme_plan_authentication_and_budget_derivation_constant_memory(
        self,
    ) -> None:
        # Given: the maximum admitted block count represented by one lazy exact plan
        maximum_block_count = 100_000_000
        graph = _graph_configuration(block_count=maximum_block_count)
        parameter_plan = plan_parameter_shapes(graph)
        provider = _StoragePort()

        # When: optimizer derives strategic dimensions/budgets and sees absent live storage
        layout = optimizer_cohort_layout(parameter_plan)
        adamw_budget = optimizer_state_resource_budget(parameter_plan, "adamw32")
        hybrid_budget = optimizer_state_resource_budget(
            parameter_plan, "hybrid_blockwise_adamw8bit"
        )

        # Then: public O(1) plan access succeeds and invalid storage refuses before its provider
        assert layout.block_count == maximum_block_count
        assert adamw_budget.maximum_tensor_count == 8 * maximum_block_count + 11
        assert hybrid_budget.maximum_tensor_count == 14 * maximum_block_count + 15
        assert hybrid_budget.maximum_file_byte_count < adamw_budget.maximum_file_byte_count
        with pytest.raises(OptimizerRegistryError, match="names or order"):
            optimizer_module.create_state(
                parameter_plan=parameter_plan,
                optimizer_configuration=_optimizer_configuration(),
                parameter_registry={},
                parameter_registry_port=provider,
            )
        assert provider.calls == []


class WhenAStorageProviderClaimsNormativeParameterFacts:
    @pytest.mark.parametrize(
        "mutation",
        ("name", "order", "shape", "classification", "foreign_type"),
        ids=("name", "order", "shape", "classification", "foreign_type"),
    )
    def should_refuse_provider_mutation_after_read_only_snapshot_without_fingerprint(
        self, mutation: _ProviderMutation
    ) -> None:
        # Given: caller-owned bytes and a provider returning poisoned storage metadata
        graph = _graph_configuration(input_width=2, model_width=2, output_width=2)
        parameters = _constant_registry(graph)
        before = _registry_bytes(parameters)
        provider = _StoragePort(mutation)

        # When: optimizer copies and authenticates storage before requesting a fingerprint
        # Then: mutation is blocked, metadata refuses, and caller bytes remain exact
        with pytest.raises(OptimizerRegistryError, match="provider storage metadata differs"):
            optimizer_module.create_state(
                parameter_plan=plan_parameter_shapes(graph),
                optimizer_configuration=_optimizer_configuration(),
                parameter_registry=parameters,
                parameter_registry_port=provider,
            )
        assert provider.mutation_attempt_blocked
        assert provider.calls == ["specifications"]
        assert _registry_bytes(parameters) == before

    def should_bound_name_access_for_an_infinite_adversarial_mapping(self) -> None:
        # Given: a Mapping whose iterator never terminates after the valid expected prefix
        graph = _graph_configuration(input_width=2, model_width=2, output_width=2)
        provider = _StoragePort()

        # When: optimizer checks ordered names
        # Then: it reads only expected-count plus one and refuses before provider access
        with pytest.raises(OptimizerRegistryError, match="names or order"):
            optimizer_module.create_state(
                parameter_plan=plan_parameter_shapes(graph),
                optimizer_configuration=_optimizer_configuration(),
                parameter_registry=_InfiniteMapping(_constant_registry(graph)),
                parameter_registry_port=provider,
            )
        assert provider.calls == []


class WhenTheOptimizerDerivesCurrentVariantStorage:
    def should_use_only_authenticated_plan_facts_for_each_existing_variant(self) -> None:
        # Given: authenticated large and small matrix facts plus nonmatrix controls
        large = optimizer_parameter_specifications(plan_parameter_shapes(_graph_configuration()))
        small = optimizer_parameter_specifications(
            plan_parameter_shapes(_graph_configuration(input_width=2))
        )

        # When: each existing optimizer variant selects its between-step storage
        observed = (
            optimizer_storage_eligibility("adamw32", large[0]),
            optimizer_storage_eligibility("hybrid_blockwise_adamw8bit", large[0]),
            optimizer_storage_eligibility("hybrid_blockwise_adamw8bit", small[0]),
            optimizer_storage_eligibility("hybrid_blockwise_adamw8bit", large[1]),
            optimizer_storage_eligibility("hybrid_blockwise_adamw8bit", large[-1]),
        )

        # Then: optimizer—not configuration or provider—owns the closed variant mapping
        assert tuple(field.name for field in fields(OptimizerStorageSpec)) == ("name", "shape")
        assert observed == (
            "fp32_moment",
            "blockwise_q8_moment",
            "fp32_moment",
            "fp32_moment",
            "fp32_moment",
        )
        with pytest.raises(OptimizerError, match="outside OPT-STATE-001"):
            optimizer_storage_eligibility(cast(OptimizerVariant, "future_muon"), large[0])


class WhenGradientRegistryGenerationIsStale:
    def should_refuse_before_optimizer_arithmetic_without_mutation(self) -> None:
        # Given: valid gradient bytes authenticated against a different parameter generation
        graph = _graph_configuration(input_width=2, model_width=2, output_width=2)
        plan = plan_parameter_shapes(graph)
        parameters = _constant_registry(graph)
        gradients = {
            name: np.full(tensor.shape, np.float32(0.25), dtype=np.float32)
            for name, tensor in parameters.items()
        }
        provider = canonical_optimizer_parameter_registry_port()
        state = optimizer_module.create_state(
            parameter_plan=plan,
            optimizer_configuration=_optimizer_configuration(),
            parameter_registry=parameters,
            parameter_registry_port=provider,
        )
        before = (
            _registry_bytes(parameters),
            _registry_bytes(gradients),
            _state_bytes(graph, state),
        )

        # When: apply authenticates the gradient source against current parameter bytes
        # Then: stale lineage refuses and all borrowed bytes remain exact
        with pytest.raises(OptimizerError, match="does not match parameters"):
            optimizer_module.apply_step(
                parameter_plan=plan,
                optimizer_configuration=_optimizer_configuration(),
                request=OptimizerStepRequest(
                    phase_context=OptimizerOnlyContext(),
                    parameter_registry=parameters,
                    gradient_registry=GradientRegistry(
                        entries=gradients, source_parameter_generation_id="f" * 64
                    ),
                    optimizer_state=state,
                    freeze_selection=ALL_COHORTS_ACTIVE,
                ),
                parameter_registry_port=provider,
            )
        assert (
            _registry_bytes(parameters),
            _registry_bytes(gradients),
            _state_bytes(graph, state),
        ) == before
