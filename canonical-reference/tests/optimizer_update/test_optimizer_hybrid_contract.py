"""Refusal, ownership, and rollback controls for Hybrid Blockwise AdamW8bit state."""

from collections.abc import Mapping
from copy import replace
from types import MappingProxyType
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    plan_parameter_shapes,
)
from kamerton_canonical.engine import GradientRegistry, parameter_specs
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.state_persistence import codec as optimizer_codec
from kamerton_canonical.optimizer.state_persistence import storage as optimizer_storage
from kamerton_canonical.optimizer.state_persistence.codec import (
    SIGNED_FIRST_MOMENT_CODEBOOK,
    BlockwiseMomentEncoding,
    encode_first_moment,
    encode_second_moment,
)
from kamerton_canonical.optimizer.state_persistence.storage import StoredMoment
from kamerton_canonical.optimizer.update.core import (
    HybridBlockwiseAdamW8bitPayload,
    OptimizerState,
    OptimizerStepRequest,
)
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
)
from tests.optimizer_update.optimizer_update_test_support import hybrid_graph, hybrid_optimizer

type FloatTensor = NDArray[np.float32]
type Registry = dict[str, FloatTensor]
type ApplyContext = tuple[ModelConfiguration, OptimizerConfiguration, Registry, Registry]
type StoredBytes = tuple[str, bytes, bytes]
type StateBytes = tuple[
    bytes, bytes, bytes, bytes, bytes, tuple[StoredBytes, ...], tuple[StoredBytes, ...]
]

_ELIGIBLE_NAME = "input_projection.weight"
_INELIGIBLE_NAME = "blocks.00000000.normalization_scale"
_Q8_MATRIX_COUNT = 5


def _graph_configuration() -> ModelConfiguration:
    return hybrid_graph()


def _optimizer_configuration(variant: OptimizerVariant) -> OptimizerConfiguration:
    return hybrid_optimizer(variant)


def _registry(graph: ModelConfiguration, value: float = 0.0) -> Registry:
    return {
        spec.name: np.full(spec.shape, value, dtype=np.float32) for spec in parameter_specs(graph)
    }


def _hybrid_payload(state: OptimizerState) -> HybridBlockwiseAdamW8bitPayload:
    assert type(state.payload) is HybridBlockwiseAdamW8bitPayload
    return state.payload


def _stored_bytes(value: StoredMoment) -> StoredBytes:
    if type(value) is BlockwiseMomentEncoding:
        return (
            value.kind,
            value.moment_code.tobytes(order="C"),
            value.moment_scale.tobytes(order="C"),
        )
    return "fp32", value.tobytes(order="C"), b""


def _state_bytes(state: OptimizerState) -> StateBytes:
    return (
        state.optimizer_variant.encode("ascii"),
        state.parameter_generation_id.encode("ascii"),
        state.cohort_ages.update_count.to_bytes(8, byteorder="little"),
        state.cohort_ages.first_beta_product.tobytes(order="C"),
        state.cohort_ages.second_beta_product.tobytes(order="C"),
        tuple(_stored_bytes(value) for value in state.payload.first_moment.values()),
        tuple(_stored_bytes(value) for value in state.payload.second_moment.values()),
    )


def _request_bytes(
    parameters: Mapping[str, FloatTensor],
    gradients: Mapping[str, FloatTensor],
    state: OptimizerState,
) -> tuple[tuple[bytes, ...], tuple[bytes, ...], StateBytes]:
    return (
        tuple(value.tobytes(order="C") for value in parameters.values()),
        tuple(value.tobytes(order="C") for value in gradients.values()),
        _state_bytes(state),
    )


def _replace_stored(
    state: OptimizerState, *, first: bool, name: str, value: StoredMoment
) -> OptimizerState:
    payload = _hybrid_payload(state)
    first_moment = dict(payload.first_moment)
    second_moment = dict(payload.second_moment)
    (first_moment if first else second_moment)[name] = value
    return replace(
        state,
        payload=HybridBlockwiseAdamW8bitPayload(
            first_moment=first_moment, second_moment=second_moment
        ),
    )


def _assert_refuses_without_mutation(
    *,
    context: ApplyContext,
    state: OptimizerState,
    match: str,
) -> None:
    graph, optimizer, parameters, gradients = context
    before = _request_bytes(parameters, gradients, state)
    with pytest.raises(CanonicalReferenceError, match=match):
        apply_step(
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
    assert _request_bytes(parameters, gradients, state) == before


class WhenVariantAndPayloadTagsDisagree:
    def should_refuse_both_directions_before_update_construction(self) -> None:
        # Given: valid AdamW32 and Hybrid states over the same parameter generation
        graph = _graph_configuration()
        parameters = _registry(graph)
        gradients = _registry(graph)
        adam_configuration = _optimizer_configuration("adamw32")
        hybrid_configuration = _optimizer_configuration("hybrid_blockwise_adamw8bit")
        adam = create_state(
            graph_configuration=graph,
            optimizer_configuration=adam_configuration,
            parameter_registry=parameters,
        )
        hybrid = create_state(
            graph_configuration=graph,
            optimizer_configuration=hybrid_configuration,
            parameter_registry=parameters,
        )

        # When: either exact outer tag contains the other variant's payload
        # Then: preflight refuses without inferring a variant from stored value types
        _assert_refuses_without_mutation(
            context=(graph, hybrid_configuration, parameters, gradients),
            state=replace(hybrid, payload=adam.payload),
            match="must use its Hybrid payload",
        )
        _assert_refuses_without_mutation(
            context=(graph, adam_configuration, parameters, gradients),
            state=replace(adam, payload=hybrid.payload),
            match="must use an AdamW32Payload",
        )


class WhenOptimizerStorageVariantIsUnsupported:
    def should_refuse_validation_and_storage_without_guessing_a_variant(self) -> None:
        # Given: valid AdamW32 logical moments and payload under an unsupported outer tag
        graph = _graph_configuration()
        parameter_plan = plan_parameter_shapes(graph)
        moments = _registry(graph)
        state = create_state(
            graph_configuration=graph,
            optimizer_configuration=_optimizer_configuration("adamw32"),
            parameter_registry=moments,
        )
        unsupported_variant = cast(OptimizerVariant, "foreign_optimizer")

        # When: either public optimizer-storage conversion receives that tag
        # Then: both refuse rather than infer a variant from the payload or moment tensors
        with pytest.raises(CanonicalReferenceError, match="outside OPT-STATE-001"):
            optimizer_storage.validate_and_decode_payload(
                parameter_plan=parameter_plan,
                optimizer_variant=unsupported_variant,
                payload=state.payload,
            )
        with pytest.raises(CanonicalReferenceError, match="outside OPT-STATE-001"):
            optimizer_storage.store_payload(
                parameter_plan=parameter_plan,
                optimizer_variant=unsupported_variant,
                first_moment=moments,
                second_moment=moments,
            )


class WhenHybridMomentStorageIsMalformed:
    def should_refuse_role_kind_shape_order_and_sign_mismatches(self) -> None:
        # Given: structurally constructible mutations of one valid Hybrid payload
        graph = _graph_configuration()
        parameters = _registry(graph)
        gradients = _registry(graph)
        optimizer = _optimizer_configuration("hybrid_blockwise_adamw8bit")
        state = create_state(
            graph_configuration=graph,
            optimizer_configuration=optimizer,
            parameter_registry=parameters,
        )
        payload = _hybrid_payload(state)
        eligible_first = payload.first_moment[_ELIGIBLE_NAME]
        assert type(eligible_first) is BlockwiseMomentEncoding
        flat_encoding = BlockwiseMomentEncoding(
            kind=eligible_first.kind,
            moment_code=np.array(eligible_first.moment_code, copy=True).reshape(-1),
            moment_scale=np.array(eligible_first.moment_scale, copy=True),
        )
        reordered = dict(reversed(tuple(payload.first_moment.items())))
        failures = (
            (
                _replace_stored(
                    state,
                    first=True,
                    name=_ELIGIBLE_NAME,
                    value=np.zeros((64, 64), dtype=np.float32),
                ),
                "must use canonical q8 storage",
            ),
            (
                _replace_stored(
                    state,
                    first=True,
                    name=_INELIGIBLE_NAME,
                    value=encode_first_moment(np.zeros((64,), dtype=np.float32)),
                ),
                "must use fp32 storage",
            ),
            (
                _replace_stored(
                    state,
                    first=True,
                    name=_ELIGIBLE_NAME,
                    value=payload.second_moment[_ELIGIBLE_NAME],
                ),
                "wrong q8 moment kind",
            ),
            (
                _replace_stored(state, first=True, name=_ELIGIBLE_NAME, value=flat_encoding),
                "q8 code shape",
            ),
            (
                replace(
                    state,
                    payload=HybridBlockwiseAdamW8bitPayload(
                        first_moment=reordered, second_moment=payload.second_moment
                    ),
                ),
                "parameter names or order",
            ),
            (
                _replace_stored(
                    state,
                    first=False,
                    name=_INELIGIBLE_NAME,
                    value=-np.ones((64,), dtype=np.float32),
                ),
                "second_moment entries must be nonnegative",
            ),
        )
        # When: each malformed payload reaches complete state preflight
        # Then: its exact invariant refuses without changing any borrowed byte
        for malformed, match in failures:
            _assert_refuses_without_mutation(
                context=(graph, optimizer, parameters, gradients),
                state=malformed,
                match=match,
            )


class WhenHybridStateIsPublished:
    def should_own_readonly_nonaliasing_maps_codes_scales_and_fp32_tensors(self) -> None:
        # Given: caller-owned parameters and a fresh Hybrid state
        graph = _graph_configuration()
        parameters = _registry(graph)
        state = create_state(
            graph_configuration=graph,
            optimizer_configuration=_optimizer_configuration("hybrid_blockwise_adamw8bit"),
            parameter_registry=parameters,
        )
        payload = _hybrid_payload(state)

        # When: every published storage value is inspected
        # Then: maps and bytes are immutable, owned, and do not alias caller tensors
        assert isinstance(payload.first_moment, MappingProxyType)
        with pytest.raises(TypeError):
            cast(dict[str, StoredMoment], payload.first_moment)[_ELIGIBLE_NAME] = np.zeros(
                (64, 64), dtype=np.float32
            )
        for mapping in (payload.first_moment, payload.second_moment):
            for name, value in mapping.items():
                if type(value) is BlockwiseMomentEncoding:
                    for tensor in (value.moment_code, value.moment_scale):
                        assert not tensor.flags.writeable
                        with pytest.raises(ValueError):
                            tensor.setflags(write=True)
                else:
                    assert not value.flags.writeable
                    assert not np.shares_memory(value, parameters[name])
                    with pytest.raises(ValueError):
                        value.setflags(write=True)


class WhenAuthenticatedCodebookIdentityChanges:
    def should_refuse_before_using_any_old_q8_moment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: valid state but a process-local signed codebook with one changed payload byte
        graph = _graph_configuration()
        parameters = _registry(graph)
        gradients = _registry(graph)
        optimizer = _optimizer_configuration("hybrid_blockwise_adamw8bit")
        state = create_state(
            graph_configuration=graph,
            optimizer_configuration=optimizer,
            parameter_registry=parameters,
        )
        changed = np.array(SIGNED_FIRST_MOMENT_CODEBOOK, copy=True)
        changed[1] = np.nextafter(changed[1], np.float32(0.0))
        monkeypatch.setattr(optimizer_codec, "SIGNED_FIRST_MOMENT_CODEBOOK", changed)

        # When: the old stored q8 state reaches authenticated decode
        # Then: the table digest mismatch refuses without request or state mutation
        _assert_refuses_without_mutation(
            context=(graph, optimizer, parameters, gradients),
            state=state,
            match="codebook SHA-256 mismatch",
        )


class WhenHybridComputationFailsLate:
    def should_not_publish_earlier_parameter_candidates(self) -> None:
        # Given: only the last parameter's finite gradient overflows during its square
        graph = _graph_configuration()
        parameters = _registry(graph)
        gradients = _registry(graph)
        gradients["output_projection.bias"][0] = np.finfo(np.float32).max
        optimizer = _optimizer_configuration("hybrid_blockwise_adamw8bit")
        state = create_state(
            graph_configuration=graph,
            optimizer_configuration=optimizer,
            parameter_registry=parameters,
        )
        before = _request_bytes(parameters, gradients, state)

        # When: all preceding parameter candidates exist before the last arithmetic refusal
        # Then: no result is returned and every borrowed byte remains unchanged
        with pytest.raises(CanonicalReferenceError, match="gradient square"):
            apply_step(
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
        assert _request_bytes(parameters, gradients, state) == before

    def should_not_publish_when_the_last_second_moment_encode_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a failure injected only after four second-moment q8 tensors encode successfully
        graph = _graph_configuration()
        parameters = _registry(graph)
        gradients = _registry(graph, 0.25)
        optimizer = _optimizer_configuration("hybrid_blockwise_adamw8bit")
        state = create_state(
            graph_configuration=graph,
            optimizer_configuration=optimizer,
            parameter_registry=parameters,
        )
        before = _request_bytes(parameters, gradients, state)
        original = encode_second_moment
        call_count = 0

        def fail_on_last(moment: FloatTensor) -> BlockwiseMomentEncoding:
            nonlocal call_count
            call_count += 1
            if call_count == _Q8_MATRIX_COUNT:
                raise CanonicalReferenceError("injected final q8 encode refusal")
            return original(moment)

        monkeypatch.setattr(optimizer_storage, "encode_second_moment", fail_on_last)

        # When: complete arithmetic succeeds but final between-step storage does not
        # Then: the operation exposes no partial next state and mutates no input
        with pytest.raises(CanonicalReferenceError, match="injected final q8 encode refusal"):
            apply_step(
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
        assert call_count == _Q8_MATRIX_COUNT
        assert _request_bytes(parameters, gradients, state) == before
