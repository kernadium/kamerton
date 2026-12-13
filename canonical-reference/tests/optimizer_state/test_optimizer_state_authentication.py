"""Adversarial proofs for deep optimizer-state snapshot authentication."""

from collections.abc import Iterator, Mapping
from copy import replace
from io import BytesIO
from typing import BinaryIO

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
    optimizer_state_compatibility_sha256,
    plan_parameter_shapes,
)
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.engine import GradientRegistry, parameter_specs
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.ports import OptimizerError, OptimizerParameterSpec
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    decode_optimizer_state_artifact,
    encode_optimizer_state_artifact,
    optimizer_state_artifact_sha256,
)
from kamerton_canonical.optimizer.state_persistence.state_codec import dump_state
from kamerton_canonical.optimizer.state_persistence.state_records import (
    optimizer_state_records as optimizer_owned_state_records,
)
from kamerton_canonical.optimizer.state_persistence.state_streaming import (
    OptimizerStateArtifactSources,
    load_state_from_sources,
)
from kamerton_canonical.optimizer.update import core as optimizer_module
from kamerton_canonical.optimizer.update.core import (
    AdamW32Payload,
    OptimizerState,
    OptimizerStepRequest,
    UpdateCohortAgeState,
)
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.optimizer.update.update import _ParameterUpdateContext, _update_parameter
from kamerton_canonical.runner.artifacts.artifact_records import (
    optimizer_state_records,
    parameter_records,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
)
from kamerton_canonical.tensorpack import encode_tensorpack
from tests.optimizer_state.optimizer_state_codec_support import (
    bindings,
    candidate,
    graph,
    optimizer,
    parameters,
)


class _ForeignInteger(int):
    pass


class _ForeignString(str):
    pass


class _SingleReadMapping(Mapping[str, FloatTensor]):
    def __init__(self, values: Mapping[str, FloatTensor]) -> None:
        self._values = values
        self.read_counts = dict.fromkeys(values, 0)

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, name: str) -> FloatTensor:
        self.read_counts[name] += 1
        if self.read_counts[name] != 1:
            raise AssertionError(f"optimizer reread caller-owned state for {name}")
        return self._values[name]


def _graph() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=3,
        block_count=1,
        output_width=2,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _optimizer() -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant="adamw32",
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.999,
        optimizer_epsilon=1.0e-8,
        weight_decay=0.1,
        variant_payload=OptimizerVariantPayload(),
    )


def _registry(graph: ModelConfiguration, value: float) -> dict[str, FloatTensor]:
    return {
        specification.name: np.full(specification.shape, value, dtype=np.float32)
        for specification in parameter_specs(graph)
    }


def _apply(
    graph: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    parameters: Mapping[str, FloatTensor],
    gradients: Mapping[str, FloatTensor],
    state: OptimizerState,
) -> tuple[bytes, bytes]:
    result = apply_step(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        request=OptimizerStepRequest(
            phase_context=OptimizerOnlyContext(),
            parameter_registry=parameters,
            gradient_registry=GradientRegistry(
                entries=gradients,
                source_parameter_generation_id=state.parameter_generation_id,
            ),
            optimizer_state=state,
            freeze_selection=ALL_COHORTS_ACTIVE,
        ),
    )
    return (
        encode_tensorpack(parameter_records(graph, result.parameter_registry)),
        encode_tensorpack(optimizer_state_records(graph, result.optimizer_state)),
    )


class WhenCallerOwnedStateArraysMutateDuringArithmetic:
    def should_compute_only_from_the_previously_authenticated_snapshot(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: valid but caller-owned mutable moment/product arrays and a clean baseline
        graph = _graph()
        optimizer = _optimizer()
        parameters = _registry(graph, 0.25)
        gradients = _registry(graph, 0.125)
        fresh = create_state(
            graph_configuration=graph,
            optimizer_configuration=optimizer,
            parameter_registry=parameters,
        )
        expected = _apply(graph, optimizer, parameters, gradients, fresh)
        fresh_payload = fresh.payload
        assert isinstance(fresh_payload, AdamW32Payload)
        first = {name: tensor.copy() for name, tensor in fresh_payload.first_moment.items()}
        second = {name: tensor.copy() for name, tensor in fresh_payload.second_moment.items()}
        first_product = fresh.cohort_ages.first_beta_product.copy()
        second_product = fresh.cohort_ages.second_beta_product.copy()
        mutable_state = replace(
            fresh,
            payload=AdamW32Payload(first_moment=first, second_moment=second),
            cohort_ages=UpdateCohortAgeState(
                first_beta_product=first_product,
                second_beta_product=second_product,
                update_count=0,
            ),
        )
        original_update = _update_parameter
        mutation_pending = [True]

        def mutate_then_update(
            *,
            context: _ParameterUpdateContext,
            spec: OptimizerParameterSpec,
            operands: tuple[FloatTensor, FloatTensor, FloatTensor, FloatTensor],
        ) -> tuple[FloatTensor, FloatTensor, FloatTensor]:
            if mutation_pending[0]:
                mutation_pending[0] = False
                for tensor in (*first.values(), *second.values()):
                    tensor.fill(np.float32(7.0))
                first_product.fill(np.float32(0.25))
                second_product.fill(np.float32(0.25))
            return original_update(context=context, spec=spec, operands=operands)

        # When: original arrays mutate after state authentication but before the first update
        monkeypatch.setattr(optimizer_module, "_update_parameter", mutate_then_update)
        observed = _apply(graph, optimizer, parameters, gradients, mutable_state)

        # Then: the complete candidate is byte-identical to the pre-mutation baseline
        assert not mutation_pending[0]
        assert observed == expected


class WhenCallerOwnedStateMappingsChangeBetweenReads:
    def should_serialize_only_the_single_authenticated_payload_capture(self) -> None:
        # Given: a valid state whose first-moment mapping refuses every second value read
        graph = _graph()
        optimizer = _optimizer()
        parameters = _registry(graph, 0.25)
        fresh = create_state(
            graph_configuration=graph,
            optimizer_configuration=optimizer,
            parameter_registry=parameters,
        )
        assert type(fresh.payload) is AdamW32Payload
        expected = optimizer_owned_state_records(plan_parameter_shapes(graph), fresh)
        single_read = _SingleReadMapping(fresh.payload.first_moment)
        hostile = replace(
            fresh,
            payload=AdamW32Payload(
                first_moment=single_read,
                second_moment=fresh.payload.second_moment,
            ),
        )

        # When: the optimizer-owned persisted mapping authenticates the state
        observed = optimizer_owned_state_records(plan_parameter_shapes(graph), hostile)

        # Then: bytes derive only from one bounded, owned capture of each caller value
        assert observed == expected
        assert set(single_read.read_counts.values()) == {1}


@pytest.mark.parametrize(
    "mutation",
    ("generation_subclass", "generation_shape", "update_count_subclass"),
    ids=("generation_subclass", "generation_shape", "update_count_subclass"),
)
def test_should_refuse_foreign_state_identity_and_count_types_when_authenticating_optimizer_state(
    mutation: str,
) -> None:
    # Given: one fresh state with a foreign generation identity or update-count value
    graph = _graph()
    optimizer = _optimizer()
    parameters = _registry(graph, 0.25)
    state = create_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    if mutation == "generation_subclass":
        malformed = replace(
            state,
            parameter_generation_id=_ForeignString(state.parameter_generation_id),
        )
    elif mutation == "generation_shape":
        malformed = replace(state, parameter_generation_id="not-a-sha256")
    else:
        malformed = replace(
            state,
            cohort_ages=replace(
                state.cohort_ages,
                update_count=_ForeignInteger(state.cohort_ages.update_count),
            ),
        )
    # When: optimizer-owned state authentication runs before arithmetic
    # Then: equality or integer inheritance cannot bypass the exact boundary
    with pytest.raises(OptimizerError):
        optimizer_module.validate_authenticated_optimizer_state(
            parameter_plan=plan_parameter_shapes(graph),
            optimizer_configuration=optimizer,
            parameter_generation_id=state.parameter_generation_id,
            optimizer_state=malformed,
        )


class _ClosingSource:
    def __init__(self, payload: bytes, declared_byte_count: int) -> None:
        self.payload = payload
        self.byte_count = declared_byte_count
        self.opened = False
        self.closed = False

    def open_source(self) -> BinaryIO:
        self.opened = True
        return BytesIO(self.payload)

    def close(self) -> None:
        self.closed = True


class WhenStreamedStateOuterAuthorityDoesNotMatch:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("model_sha256", id="model_sha256"),
            pytest.param("variant", id="variant"),
            pytest.param("generation", id="generation"),
            pytest.param("state_count", id="state_count"),
            pytest.param("ledger_count", id="ledger_count"),
        ),
    )
    def should_refuse_before_decoding_contained_state(self, mutation: str) -> None:
        # Given: valid resident payloads with one forged streamed outer authority
        model = graph("adamw32")
        optimizer_configuration = optimizer("adamw32")
        registry = parameters(model)
        operation_bindings = bindings(model, optimizer_configuration, registry)
        payloads = dump_state(
            bindings=operation_bindings,
            candidate=candidate(model, optimizer_configuration, registry),
        )
        descriptor = decode_optimizer_state_artifact(
            payloads.descriptor_bytes,
            expected_byte_count=len(payloads.descriptor_bytes),
            expected_sha256=optimizer_state_artifact_sha256(payloads.descriptor_bytes),
        )
        expected_message = "mismatch"
        if mutation == "model_sha256":
            compatibility = replace(descriptor.optimizer_state_compatibility, model_sha256="b" * 64)
            descriptor = replace(
                descriptor,
                optimizer_state_compatibility=compatibility,
                optimizer_state_compatibility_sha256=(
                    optimizer_state_compatibility_sha256(compatibility)
                ),
            )
            expected_message = "^persisted optimizer state is incompatible at field model_sha256$"
        elif mutation == "variant":
            compatibility = replace(
                descriptor.optimizer_state_compatibility,
                optimizer_variant="hybrid_blockwise_adamw8bit",
                optimizer_state_codec_id="dynamic_blockwise_q8_moment_tensors_v1",
            )
            descriptor = replace(
                descriptor,
                optimizer_variant="hybrid_blockwise_adamw8bit",
                optimizer_state_compatibility=compatibility,
                optimizer_state_compatibility_sha256=(
                    optimizer_state_compatibility_sha256(compatibility)
                ),
            )
            expected_message = (
                "^persisted optimizer state is incompatible at field optimizer_variant$"
            )
        elif mutation == "generation":
            descriptor = replace(descriptor, parameter_generation_id="b" * 64)
        descriptor_bytes = encode_optimizer_state_artifact(descriptor)
        state_source = _ClosingSource(
            payloads.state_tensorpack_bytes,
            len(payloads.state_tensorpack_bytes) + int(mutation == "state_count"),
        )
        ledger_source = _ClosingSource(
            payloads.neuron_reset_generation_ledger_bytes,
            len(payloads.neuron_reset_generation_ledger_bytes) + int(mutation == "ledger_count"),
        )
        sources = OptimizerStateArtifactSources(
            descriptor_bytes=descriptor_bytes,
            state_tensorpack_source=state_source,
            neuron_reset_generation_ledger_source=ledger_source,
        )
        # When: streamed load binds descriptor and contained extents to live truth
        # Then: the mismatch refuses before either contained payload is decoded
        with pytest.raises(OptimizerError, match=expected_message):
            load_state_from_sources(
                bindings=operation_bindings,
                sources=sources,
                descriptor_byte_count=len(descriptor_bytes),
                descriptor_sha256=optimizer_state_artifact_sha256(descriptor_bytes),
            )
        assert state_source.closed and ledger_source.closed
        assert not state_source.opened and not ledger_source.opened

    def should_preserve_producer_configuration_as_provenance(self) -> None:
        # Given: compatible state authenticated under a different producer configuration
        model = graph("adamw32")
        optimizer_configuration = optimizer("adamw32")
        registry = parameters(model)
        operation_bindings = bindings(model, optimizer_configuration, registry)
        state_candidate = candidate(model, optimizer_configuration, registry)
        payloads = dump_state(
            bindings=operation_bindings,
            candidate=state_candidate,
        )
        descriptor = decode_optimizer_state_artifact(
            payloads.descriptor_bytes,
            expected_byte_count=len(payloads.descriptor_bytes),
            expected_sha256=optimizer_state_artifact_sha256(payloads.descriptor_bytes),
        )
        descriptor_bytes = encode_optimizer_state_artifact(
            replace(descriptor, configuration_sha256="b" * 64)
        )
        state_source = _ClosingSource(
            payloads.state_tensorpack_bytes, len(payloads.state_tensorpack_bytes)
        )
        ledger_payload = payloads.neuron_reset_generation_ledger_bytes
        ledger_source = _ClosingSource(ledger_payload, len(ledger_payload))
        sources = OptimizerStateArtifactSources(
            descriptor_bytes=descriptor_bytes,
            state_tensorpack_source=state_source,
            neuron_reset_generation_ledger_source=ledger_source,
        )
        # When: streamed admission authenticates contained bytes against compatible live state
        loaded = load_state_from_sources(
            bindings=operation_bindings,
            sources=sources,
            descriptor_byte_count=len(descriptor_bytes),
            descriptor_sha256=optimizer_state_artifact_sha256(descriptor_bytes),
        )
        # Then: producer provenance survives without becoming state-continuation authority
        assert loaded.source_configuration_sha256 == "b" * 64
        assert loaded.optimizer_state.parameter_generation_id == descriptor.parameter_generation_id
        assert (
            loaded.neuron_reset_generation_ledger == state_candidate.neuron_reset_generation_ledger
        )
        assert state_source.opened and ledger_source.opened
        assert state_source.closed and ledger_source.closed
