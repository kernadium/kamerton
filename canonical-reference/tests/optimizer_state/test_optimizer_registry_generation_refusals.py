"""Registry-inventory and source-generation refusal controls for optimizer apply."""

import hashlib
from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
    plan_parameter_shapes,
)
from kamerton_canonical.engine.inference import CachedForwardRequest, forward
from kamerton_canonical.engine.registry import (
    GradientRegistry,
    ParameterRegistry,
    parameter_fingerprint,
)
from kamerton_canonical.engine.training import BackwardRequest, backward
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import FreezeSelection, cohort_count
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    optimizer_state_artifact_sha256,
)
from kamerton_canonical.optimizer.state_persistence.state_codec import dump_state, load_state
from kamerton_canonical.optimizer.update.core import OptimizerStepRequest, OptimizerStepResult
from kamerton_canonical.optimizer.update.transaction_generation import (
    OptimizerOnlyContext,
    OptimizerPhaseContext,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
    optimizer_phase_context,
)
from kamerton_canonical.runner.protocol.protocol_records import encode_freeze_selection_json
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack
from tests.optimizer_state import optimizer_state_codec_support as support
from tests.optimizer_update.test_optimizer_contract import (
    _assert_apply_refuses_without_mutation,
    _fresh_state,
    _registry,
)

_COMMITTED_APPLIES = 2
_INITIAL_AND_COMMITTED_GENERATIONS = 1 + _COMMITTED_APPLIES


class WhenRegistryOrGenerationIdentityMismatches:
    def should_refuse_each_specific_mismatch_without_mutation(self) -> None:
        # Given: explicit parameter and gradient omissions plus a different generation
        parameters = _registry(0.0)
        gradients = _registry(0.0)
        state = _fresh_state(parameters)
        missing_parameters = dict(parameters)
        missing_parameters.pop("output_projection.bias")
        missing_gradients = dict(gradients)
        missing_gradients.pop("output_projection.bias")
        different_parameters = _registry(1.0)

        # When: apply validates each registry and generation identity
        # Then: every specific mismatch refuses without touching any borrowed byte
        _assert_apply_refuses_without_mutation(
            parameters=missing_parameters,
            gradients=gradients,
            state=state,
            match="parameter registry names or order",
        )
        _assert_apply_refuses_without_mutation(
            parameters=parameters,
            gradients=missing_gradients,
            state=state,
            match="gradient registry names or order",
        )
        _assert_apply_refuses_without_mutation(
            parameters=different_parameters,
            gradients=gradients,
            state=state,
            match="parameter_generation_id",
        )


def _logical_payload(value: np.ndarray, name: str = "input") -> bytes:
    return encode_tensorpack(
        (
            TensorRecord(
                name=name,
                dtype=TensorDType.FP32,
                shape=value.shape,
                payload=value.astype("<f4").tobytes(),
            ),
        )
    )


def _frozen_request() -> tuple[ModelConfiguration, OptimizerConfiguration, OptimizerStepRequest]:
    graph = support.graph("adamw32")
    optimizer = support.optimizer("adamw32")
    parameters = support.parameters(graph)
    state = create_state(
        graph_configuration=graph, optimizer_configuration=optimizer, parameter_registry=parameters
    )
    context = optimizer_phase_context(
        support.CONFIGURATION_DIGEST,
        _logical_payload(np.asarray([[0.25, 0.5]], dtype=np.float32)),
        _logical_payload(np.asarray([[0.0, 0.0]], dtype=np.float32), "target"),
    )
    return (
        graph,
        optimizer,
        OptimizerStepRequest(
            parameter_registry=parameters,
            gradient_registry=GradientRegistry(
                entries=parameters, source_parameter_generation_id=state.parameter_generation_id
            ),
            optimizer_state=state,
            freeze_selection=FreezeSelection(
                update_cohort_ordinals=tuple(
                    str(value) for value in range(cohort_count(plan_parameter_shapes(graph)))
                )
            ),
            phase_context=context,
        ),
    )


def _continuation(
    request: OptimizerStepRequest, result: OptimizerStepResult
) -> OptimizerStepRequest:
    return replace(
        request,
        parameter_registry=result.parameter_registry,
        optimizer_state=result.optimizer_state,
        gradient_registry=GradientRegistry(
            entries=request.gradient_registry.entries,
            source_parameter_generation_id=result.optimizer_state.parameter_generation_id,
        ),
    )


def test_should_chain_distinct_generations_when_frozen_transactions_keep_identical_bytes() -> None:
    # Given: one all-frozen graph-backed request with authenticated original content identities
    graph, optimizer, request = _frozen_request()
    fingerprint = parameter_fingerprint(request.parameter_registry)
    assert request.optimizer_state.parameter_generation_id == fingerprint
    # When: the same inputs are committed twice in a lineage and independently replayed
    first = apply_step(
        graph_configuration=graph, optimizer_configuration=optimizer, request=request
    )
    replay = apply_step(
        graph_configuration=graph, optimizer_configuration=optimizer, request=request
    )
    second = apply_step(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        request=_continuation(request, first),
    )
    # Then: bytes remain exact while deterministic transaction identities advance every time
    assert (
        first.optimizer_state.parameter_generation_id
        == replay.optimizer_state.parameter_generation_id
    )
    assert (
        len(
            {
                fingerprint,
                first.optimizer_state.parameter_generation_id,
                second.optimizer_state.parameter_generation_id,
            }
        )
        == _INITIAL_AND_COMMITTED_GENERATIONS
    )
    assert second.optimizer_state.cohort_ages.update_count == _COMMITTED_APPLIES
    for result in (first, second):
        assert type(result.parameter_registry) is ParameterRegistry
        assert result.parameter_registry.parameter_fingerprint_sha256 == fingerprint
        assert parameter_fingerprint(result.parameter_registry) == fingerprint


def test_should_preserve_generation_and_continuation_when_native_checkpoint_is_restored() -> None:
    # Given: committed generation and an independently retained parameter-content authority
    graph, optimizer, request = _frozen_request()
    first = apply_step(
        graph_configuration=graph, optimizer_configuration=optimizer, request=request
    )
    expected_fingerprint = parameter_fingerprint(first.parameter_registry)
    candidate = replace(
        support.candidate(graph, optimizer, request.parameter_registry),
        optimizer_state=first.optimizer_state,
    )
    payloads = dump_state(
        bindings=support.bindings(graph, optimizer, first.parameter_registry), candidate=candidate
    )
    descriptor = support.descriptor(payloads)
    restored_parameters = ParameterRegistry(
        entries={name: tensor.copy() for name, tensor in first.parameter_registry.items()},
        parameter_generation_id=descriptor.parameter_generation_id,
        parameter_fingerprint_sha256=expected_fingerprint,
    )
    # When: descriptor, state, ledger and the independently bound live parameter pair join
    loaded = load_state(
        bindings=support.bindings(graph, optimizer, restored_parameters),
        payloads=payloads,
        descriptor_byte_count=len(payloads.descriptor_bytes),
        descriptor_sha256=optimizer_state_artifact_sha256(payloads.descriptor_bytes),
    )
    restored = OptimizerStepResult(
        parameter_registry=restored_parameters, optimizer_state=loaded.optimizer_state
    )
    next_live = apply_step(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        request=_continuation(request, first),
    )
    next_restored = apply_step(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        request=_continuation(request, restored),
    )
    # Then: generation is adopted unchanged, and both continuation routes remain byte-identical
    assert (
        loaded.optimizer_state.parameter_generation_id
        == first.optimizer_state.parameter_generation_id
    )
    assert (
        dump_state(
            bindings=support.bindings(graph, optimizer, restored_parameters), candidate=loaded
        )
        == payloads
    )
    assert (
        next_live.optimizer_state.parameter_generation_id
        == next_restored.optimizer_state.parameter_generation_id
    )
    assert parameter_fingerprint(next_live.parameter_registry) == parameter_fingerprint(
        next_restored.parameter_registry
    )
    assert (
        next_live.optimizer_state.cohort_ages.update_count
        == next_restored.optimizer_state.cohort_ages.update_count
    )


def test_should_refuse_stale_native_generation_even_when_parameter_fingerprint_is_identical() -> (
    None
):
    # Given: one all-frozen commit and an otherwise byte-identical older gradient/state
    graph, optimizer, request = _frozen_request()
    first = apply_step(
        graph_configuration=graph, optimizer_configuration=optimizer, request=request
    )
    continuation = _continuation(request, first)
    before = parameter_fingerprint(first.parameter_registry)
    # When: stale gradient or optimizer-state generation is reused with the new live registry
    # Then: both refuse without adopting another transaction or changing any parameter bytes
    for malformed in (
        replace(continuation, gradient_registry=request.gradient_registry),
        replace(continuation, optimizer_state=request.optimizer_state),
    ):
        with pytest.raises(CanonicalReferenceError, match="does not match parameters"):
            apply_step(
                graph_configuration=graph, optimizer_configuration=optimizer, request=malformed
            )
    assert parameter_fingerprint(first.parameter_registry) == before
    assert first.optimizer_state.cohort_ages.update_count == 1


def test_should_refuse_changed_parameter_bytes_when_restoring_an_independent_native_binding() -> (
    None
):
    # Given: an authenticated checkpoint pair and separately supplied corrupted parameter bytes
    graph, optimizer, request = _frozen_request()
    first = apply_step(
        graph_configuration=graph, optimizer_configuration=optimizer, request=request
    )
    parameters = {name: tensor.copy() for name, tensor in first.parameter_registry.items()}
    parameters[next(iter(parameters))].flat[0] += np.float32(1.0)
    # When: native adoption verifies the expected fingerprint rather than deriving its authority
    # Then: the unrelated bytes cannot be blessed with the checkpoint's generation
    with pytest.raises(CanonicalReferenceError, match="fingerprint"):
        ParameterRegistry(
            entries=parameters,
            parameter_generation_id=first.optimizer_state.parameter_generation_id,
            parameter_fingerprint_sha256=parameter_fingerprint(first.parameter_registry),
        )


def test_should_bind_original_content_when_transport_roles_change_before_rounding() -> None:
    # Given: two distinct logical fp32 inputs that have identical bf16 execution values
    graph, optimizer, request = _frozen_request()
    first = np.asarray([[1.0001, 1.0001]], dtype=np.float32)
    second = np.asarray([[1.0002, 1.0002]], dtype=np.float32)
    target = _logical_payload(np.zeros((1, 2), dtype=np.float32), "target")
    original = optimizer_phase_context(
        support.CONFIGURATION_DIGEST, _logical_payload(first), target
    )
    isolated_role, isolated_payload = "input", _logical_payload(first)
    train_role, train_payload = "step_00000000_input", isolated_payload
    renamed = optimizer_phase_context(support.CONFIGURATION_DIGEST, train_payload, target)
    different = optimizer_phase_context(
        support.CONFIGURATION_DIGEST, _logical_payload(second), target
    )
    # When: the all-frozen apply binds each original phase identity independently of arithmetic
    results = tuple(
        apply_step(
            graph_configuration=graph,
            optimizer_configuration=optimizer,
            request=replace(request, phase_context=context),
        )
        for context in (original, renamed, different)
    )
    # Then: transport aliases agree, but distinct original content cannot collapse after rounding
    np.testing.assert_array_equal(first.view(np.uint32) >> 16, second.view(np.uint32) >> 16)
    assert original == renamed
    assert isolated_role != train_role and isolated_payload == train_payload
    assert original.input_sha256 != different.input_sha256
    assert (
        results[0].optimizer_state.parameter_generation_id
        == results[1].optimizer_state.parameter_generation_id
    )
    assert (
        results[0].optimizer_state.parameter_generation_id
        != results[2].optimizer_state.parameter_generation_id
    )


def test_should_refuse_an_old_cache_when_frozen_apply_advances_only_generation() -> None:
    # Given: cached forward on the initial registry and an all-frozen later transaction
    graph, optimizer, request = _frozen_request()
    workload = WorkloadConfiguration(batch_size=1, loss_identity="mean_squared_error")
    target = np.zeros((1, 2), dtype=np.float32)
    cached = forward(
        graph,
        workload,
        request.parameter_registry,
        np.asarray([[0.25, 0.5]], dtype=np.float32),
        CachedForwardRequest("same-bytes", support.CONFIGURATION_DIGEST),
    )
    first = apply_step(
        graph_configuration=graph, optimizer_configuration=optimizer, request=request
    )
    # When: backward receives the old cache with the byte-identical later native generation
    # Then: lineage refuses, without consuming the still-valid initial cache
    with pytest.raises(CanonicalReferenceError, match="different parameter generation"):
        backward(
            graph,
            workload,
            first.parameter_registry,
            cached,
            BackwardRequest(target, support.CONFIGURATION_DIGEST),
        )
    result = backward(
        graph,
        workload,
        request.parameter_registry,
        cached,
        BackwardRequest(target, support.CONFIGURATION_DIGEST),
    )
    assert (
        result.gradient_registry.source_parameter_generation_id
        == request.optimizer_state.parameter_generation_id
    )


def test_should_keep_diagnostic_generation_distinct_when_graph_origin_is_absent() -> None:
    # Given: the same actual optimizer operands under graph-backed and operator-only contexts
    graph, optimizer, request = _frozen_request()
    # When: each explicitly different native scope executes the same arithmetic
    graph_result = apply_step(
        graph_configuration=graph, optimizer_configuration=optimizer, request=request
    )
    local_result = apply_step(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        request=replace(request, phase_context=OptimizerOnlyContext()),
    )
    # Then: numeric storage agrees without claiming a shared graph-composition identity
    assert parameter_fingerprint(graph_result.parameter_registry) == parameter_fingerprint(
        local_result.parameter_registry
    )
    assert (
        graph_result.optimizer_state.parameter_generation_id
        != local_result.optimizer_state.parameter_generation_id
    )


def test_should_bind_exact_freeze_wire_digest_when_graph_generation_is_derived() -> None:
    # Given: a graph-backed native transaction and the current freeze-selection byte spelling
    graph, optimizer, request = _frozen_request()
    context = request.phase_context
    assert type(context) is OptimizerPhaseContext
    selection = FreezeSelection(update_cohort_ordinals=())
    freeze_payload = b'{"frozen_cohort_ordinals":[]}'
    assert encode_freeze_selection_json(graph, selection) == freeze_payload
    # When: an independent framed-hash calculation binds the actual gradient and freeze SHA
    digest = hashlib.sha256(b"kamerton.canonical.parameter-transaction-generation/v1\0")
    for value in (
        "apply",
        request.optimizer_state.parameter_generation_id,
        context.configuration_sha256,
        context.input_sha256,
        context.target_sha256,
        parameter_fingerprint(request.gradient_registry.entries),
        hashlib.sha256(freeze_payload).hexdigest(),
    ):
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    result = apply_step(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        request=replace(request, freeze_selection=selection),
    )
    # Then: generation uses current wire authority, not the native property's old spelling
    assert result.optimizer_state.parameter_generation_id == digest.hexdigest()


@pytest.mark.parametrize("role", ("input", "target"), ids=("input", "target"))
@pytest.mark.parametrize("payload", (b"", bytearray(b"payload")), ids=("empty", "mutable"))
def test_should_refuse_phase_context_when_original_artifact_bytes_are_not_admitted(
    role: str,
    payload: object,
) -> None:
    # Given: one invalid original artifact and an unchanged valid peer payload
    peer = _logical_payload(
        np.asarray([[1.0]], dtype=np.float32), "input" if role == "target" else "target"
    )
    original = bytes(payload) if isinstance(payload, bytearray) else payload
    source = cast(bytes, payload)
    # When: the runner captures original identities before any execution rounding
    # Then: empty/mutable artifacts cannot earn a phase context, and borrowed bytes stay exact
    with pytest.raises(
        CanonicalReferenceError, match="phase artifacts must be nonempty exact bytes"
    ):
        optimizer_phase_context(
            support.CONFIGURATION_DIGEST,
            source if role == "input" else peer,
            source if role == "target" else peer,
        )
    assert (bytes(payload) if isinstance(payload, bytearray) else payload) == original
