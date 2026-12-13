"""Strict neuron-reset-event wire admission and byte-exact replay verification."""

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy, replace
from typing import Any, cast

import numpy as np
import pytest
import rfc8785

from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    plan_parameter_shapes,
)
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.engine import initialize_parameters, parameter_specs
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset.neuron_reset import (
    NeuronResetRequest,
    NeuronResetResult,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import (
    decode_neuron_reset_event,
    encode_neuron_reset_event,
    neuron_reset_event_sha256,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    create_neuron_reset_generation_ledger_root,
    encode_neuron_reset_generation_ledger,
    neuron_reset_generation_ledger_sha256,
)
from kamerton_canonical.optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    optimizer_reset_prng_semantics_id,
)
from kamerton_canonical.optimizer.update.core import OptimizerState
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    create_state,
    reset_neurons,
    verify_neuron_reset_event_replay,
)
from tests.configuration.configuration_authority_support import (
    authenticated_initialization_input,
    produced_configuration_authority,
    produced_initialization_record_authority,
    produced_optimizer_reset_authority,
)
from tests.neuron_reset.reset_configuration_support import reset_configuration_record
from tests.neuron_reset.reset_configuration_support import reset_graph as _graph
from tests.neuron_reset.reset_configuration_support import reset_optimizer as _optimizer

type Registry = dict[str, FloatTensor]
type ReplayContext = tuple[
    ModelConfiguration,
    OptimizerConfiguration,
    Mapping[str, FloatTensor],
    OptimizerState,
    NeuronResetRequest,
    NeuronResetResult,
]

_ACTION_IDENTITY = "02" * 32
_OTHER_ACTION_IDENTITY = "03" * 32
_POLICY_IDENTITY = "04" * 32
_EVENT_SCHEMA = "kamerton.neuron-reset-event/v1"


def _configuration_record(
    graph: ModelConfiguration, optimizer: OptimizerConfiguration
) -> ConfigurationRecord:
    return reset_configuration_record(
        graph, optimizer, configuration_id="neuron_reset_event_replay"
    )


def _constant_registry(graph: ModelConfiguration) -> Registry:
    return {
        spec.name: np.full(spec.shape, np.float32(0.25), dtype=np.float32)
        for spec in parameter_specs(graph)
    }


def _context(
    *, q8: bool = False, selected: tuple[tuple[int, int], ...] = ((0, 1),)
) -> ReplayContext:
    graph = _graph(q8=q8)
    variant: OptimizerVariant = "hybrid_blockwise_adamw8bit" if q8 else "adamw32"
    optimizer = _optimizer(variant)
    parameters: Mapping[str, FloatTensor] = (
        _constant_registry(graph)
        if q8
        else initialize_parameters(graph, authenticated_initialization_input(0x123))
    )
    state = create_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    configuration_record = _configuration_record(graph, optimizer)
    _, _, configuration_digest = produced_configuration_authority(configuration_record)
    _, _, initialization_digest = produced_initialization_record_authority(
        configuration_record, parameter_seed=0x123
    )
    ledger = create_neuron_reset_generation_ledger_root(initialization_digest)
    ledger_payload = encode_neuron_reset_generation_ledger(plan_parameter_shapes(graph), ledger)
    request = NeuronResetRequest(
        configuration_identity=OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
        configuration_digest=configuration_digest,
        current_parameter_generation_id=state.parameter_generation_id,
        parameter_seed_identity=f"0x{authenticated_initialization_input(0x123).parameter_seed:016x}",
        selected_coordinates=selected,
        neuron_reset_generation_ledger_payload=ledger_payload,
        neuron_reset_generation_ledger_sha256=neuron_reset_generation_ledger_sha256(ledger_payload),
        initialization_event_identity_sha256=initialization_digest,
        action_identity_sha256=_ACTION_IDENTITY,
        policy_identity_sha256=_POLICY_IDENTITY,
        prng_semantics_id=optimizer_reset_prng_semantics_id(),
    )
    result = reset_neurons(
        authority=produced_optimizer_reset_authority(configuration_record, parameter_seed=0x123),
        current=(parameters, state),
        request=request,
    )
    return graph, optimizer, parameters, state, request, result


def _verify(
    *,
    graph: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    current: tuple[Mapping[str, FloatTensor], OptimizerState],
    request: NeuronResetRequest,
    expected_result: NeuronResetResult,
) -> None:
    configuration_record = _configuration_record(graph, optimizer)
    verify_neuron_reset_event_replay(
        authority=produced_optimizer_reset_authority(configuration_record, parameter_seed=0x123),
        current=current,
        pre_state_request=request,
        expected_result=expected_result,
    )


def _decode(graph: ModelConfiguration, payload: bytes) -> object:
    return decode_neuron_reset_event(
        graph,
        payload,
        parameter_seed_identity="0x0000000000000123",
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _document(payload: bytes) -> dict[str, object]:
    return cast(dict[str, object], json.loads(payload))


def _encode(document: dict[str, object]) -> bytes:
    return rfc8785.dumps(cast(Any, document))


def _slices(document: dict[str, object]) -> list[dict[str, object]]:
    return [
        cast(dict[str, object], value) for value in cast(list[object], document["selected_slices"])
    ]


def test_should_decode_exact_typed_event_when_external_digest_matches() -> None:
    # Given: one transaction-produced canonical event with a non-null policy identity
    graph, *_, result = _context()

    # When: its external digest and strict JSON representation are admitted
    decoded = decode_neuron_reset_event(
        graph,
        result.event_payload,
        parameter_seed_identity="0x0000000000000123",
        expected_byte_count=len(result.event_payload),
        expected_sha256=result.event_sha256,
    )

    # Then: every typed field and the exact canonical bytes round trip without normalization
    assert decoded == result.event
    assert decoded.policy_identity_sha256 == _POLICY_IDENTITY
    assert encode_neuron_reset_event(decoded) == result.event_payload
    assert neuron_reset_event_sha256(result.event_payload) == result.event_sha256


def test_should_refuse_wire_when_json_is_not_strict_closed_and_canonical() -> None:
    # Given: independently malformed encodings with matching external digests
    graph, *_, result = _context()
    payload = result.event_payload
    unknown = _document(payload)
    unknown["unknown"] = 0
    missing = _document(payload)
    missing.pop("action_identity_sha256")
    adjacent = _document(payload)
    adjacent["schema"] = "kamerton.neuron-reset-event/v2"
    duplicate = b'{"schema":"' + _EVENT_SCHEMA.encode("ascii") + b'",' + payload[1:]
    nonfinite = payload.replace(b'"neuron_reset_generation":1', b'"neuron_reset_generation":NaN')
    failures = (
        b"\xef\xbb\xbf" + payload,
        b"\xff",
        b"{",
        duplicate,
        nonfinite,
        payload + b"\n",
        _encode(unknown),
        _encode(missing),
        _encode(adjacent),
    )

    # When: each malformed payload reaches the authenticated strict decoder
    # Then: BOM, encoding, JSON, duplicate, nonfinite, canonicality, and closure all refuse
    for malformed in failures:
        with pytest.raises(CanonicalReferenceError):
            _decode(graph, malformed)


def test_should_refuse_slices_when_fields_digests_order_or_derivation_drift() -> None:
    # Given: a valid two-slice event and canonical semantic mutations of each nested contract
    graph, *_, result = _context(selected=((0, 0), (0, 1)))
    original = _document(result.event_payload)
    mutations: list[dict[str, object]] = []

    numeric_coordinate = deepcopy(original)
    _slices(numeric_coordinate)[0]["block_number"] = 0
    mutations.append(numeric_coordinate)
    leading_zero = deepcopy(original)
    _slices(leading_zero)[0]["intermediate_index"] = "00"
    mutations.append(leading_zero)
    out_of_range = deepcopy(original)
    _slices(out_of_range)[0]["block_number"] = "1"
    mutations.append(out_of_range)
    wrong_ordinal = deepcopy(original)
    _slices(wrong_ordinal)[0]["update_cohort_ordinal"] = "0"
    mutations.append(wrong_ordinal)
    malformed_digest = deepcopy(original)
    reset_digests = cast(dict[str, object], _slices(malformed_digest)[0]["reset_slice_sha256"])
    reset_digests["up_projection_row"] = "AA" * 32
    mutations.append(malformed_digest)
    reversed_order = deepcopy(original)
    reversed_order["selected_slices"] = list(reversed(_slices(reversed_order)))
    mutations.append(reversed_order)
    duplicate_coordinate = deepcopy(original)
    _slices(duplicate_coordinate)[1]["block_number"] = "0"
    _slices(duplicate_coordinate)[1]["intermediate_index"] = "0"
    _slices(duplicate_coordinate)[1]["update_cohort_ordinal"] = _slices(duplicate_coordinate)[0][
        "update_cohort_ordinal"
    ]
    mutations.append(duplicate_coordinate)
    unknown_nested = deepcopy(original)
    _slices(unknown_nested)[0]["unknown"] = 0
    mutations.append(unknown_nested)
    missing_nested = deepcopy(original)
    _slices(missing_nested)[0].pop("reset_slice_sha256")
    mutations.append(missing_nested)
    wrong_decision = deepcopy(original)
    cast(dict[str, object], wrong_decision["spec_versions"])["neuron_reset_prng"] = "ff" * 32
    mutations.append(wrong_decision)

    # When: each canonical mutation reaches the typed event mapping
    # Then: exact decimals, digests, order, uniqueness, closure, and derivation are enforced
    for malformed in mutations:
        with pytest.raises(CanonicalReferenceError):
            _decode(graph, _encode(malformed))


def test_should_authenticate_event_digest_when_payload_is_not_parseable() -> None:
    # Given: non-JSON bytes with independently wrong outer count and digest identities
    graph = _graph()

    # When: strict decoding authenticates count and then SHA before inspecting content
    # Then: byte-count mismatch wins first and SHA mismatch wins with the exact count
    with pytest.raises(CanonicalReferenceError, match="nonnegative integer"):
        decode_neuron_reset_event(
            graph,
            b"\xff",
            parameter_seed_identity="0x0000000000000123",
            expected_byte_count=cast(int, True),
            expected_sha256="ff" * 32,
        )
    with pytest.raises(CanonicalReferenceError, match="byte count mismatch"):
        decode_neuron_reset_event(
            graph,
            b"\xff",
            parameter_seed_identity="0x0000000000000123",
            expected_byte_count=2,
            expected_sha256="ff" * 32,
        )
    with pytest.raises(CanonicalReferenceError, match="SHA-256 mismatch"):
        decode_neuron_reset_event(
            graph,
            b"\xff",
            parameter_seed_identity="0x0000000000000123",
            expected_byte_count=1,
            expected_sha256="ff" * 32,
        )


@pytest.mark.parametrize("q8", (False, True), ids=("adamw32", "hybrid"))
def test_should_replay_every_post_artifact_when_pre_state_is_exact(q8: bool) -> None:
    # Given: an exact pre-state request and its accepted transaction result
    graph, optimizer, parameters, state, request, result = _context(q8=q8)

    # When: the audit replay reruns that exact request
    # Then: completion requires every event and post-state byte to agree
    _verify(
        graph=graph,
        optimizer=optimizer,
        current=(parameters, state),
        request=request,
        expected_result=result,
    )


def _changed_parameters(result: NeuronResetResult) -> Mapping[str, FloatTensor]:
    changed = {name: tensor.copy() for name, tensor in result.parameter_registry.items()}
    changed["input_projection.weight"][0, 0] += np.float32(1.0)
    return changed


def _changed_state(result: NeuronResetResult) -> OptimizerState:
    ages = replace(
        result.optimizer_state.cohort_ages,
        update_count=result.optimizer_state.cohort_ages.update_count + 1,
    )
    return replace(result.optimizer_state, cohort_ages=ages)


@pytest.mark.parametrize(
    "failure",
    (
        "digest",
        "event",
        "parameters",
        "optimizer-state",
        "parameter-generation",
        "ledger-bytes",
        "typed-ledger",
        "pre-state-request",
    ),
    ids=(
        "digest",
        "event",
        "parameters",
        "optimizer-state",
        "parameter-generation",
        "ledger-bytes",
        "typed-ledger",
        "pre-state-request",
    ),
)
def test_should_refuse_replay_when_any_identity_or_post_artifact_differs(failure: str) -> None:
    # Given: one valid replay pair with exactly one authoritative component changed
    graph, optimizer, parameters, state, request, result = _context()
    expected = result
    replay_request = request
    if failure == "digest":
        expected = replace(result, event_sha256="ff" * 32)
    elif failure == "event":
        changed_event = replace(result.event, action_identity_sha256=_OTHER_ACTION_IDENTITY)
        changed_payload = encode_neuron_reset_event(changed_event)
        expected = replace(
            result,
            event=changed_event,
            event_payload=changed_payload,
            event_sha256=neuron_reset_event_sha256(changed_payload),
        )
    elif failure == "parameters":
        expected = replace(result, parameter_registry=_changed_parameters(result))
    elif failure == "optimizer-state":
        expected = replace(result, optimizer_state=_changed_state(result))
    elif failure == "parameter-generation":
        expected = replace(
            result,
            optimizer_state=replace(result.optimizer_state, parameter_generation_id="ff" * 32),
        )
    elif failure == "ledger-bytes":
        expected = replace(result, neuron_reset_generation_ledger_payload=b"changed")
    elif failure == "typed-ledger":
        expected = replace(
            result,
            neuron_reset_generation_ledger=create_neuron_reset_generation_ledger_root(
                request.initialization_event_identity_sha256
            ),
        )
    else:
        replay_request = replace(request, action_identity_sha256=_OTHER_ACTION_IDENTITY)

    # When: the changed pair reaches deterministic replay verification
    # Then: replay refuses rather than accepting any event, state, or ledger drift
    with pytest.raises(CanonicalReferenceError):
        _verify(
            graph=graph,
            optimizer=optimizer,
            current=(parameters, state),
            request=replay_request,
            expected_result=expected,
        )
