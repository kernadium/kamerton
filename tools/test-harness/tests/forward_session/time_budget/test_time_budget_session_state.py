"""Ordinary forward sessions FINISH a positive prefix; training retains its exact-count rule."""

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, canonical_json_bytes, sha256_bytes
from kamerton_benchmark.measurement.measurement_inference_inputs import (
    MAXIMUM_FORWARD_COUNT,
    MAXIMUM_SESSION_FORWARD_COUNT,
    final_target_reference,
    forward_count_maximum,
    inference_control,
    loss_count,
)
from kamerton_benchmark.ordinary.ordinary_session import SessionState, fresh_session_id

_SOURCE: JsonObject = {"source_tree": "17" * 20}
_DECLARED = 512


def _ready_state(verb: str, limit: int, *, positive_prefix: bool) -> SessionState:
    request = canonical_json_bytes({"verb": verb, "request_id": "request-synthetic"})
    state = SessionState.for_request(
        request, fresh_session_id(), _SOURCE, limit, positive_prefix=positive_prefix
    )
    state.accept_ready(
        {
            "kind": "ready",
            "sequence": 0,
            "session_id": state.session_id,
            "initial_request_sha256": sha256_bytes(request),
            "source_binding": _SOURCE,
            "session_work_limit": limit,
        }
    )
    return state


def _complete_run(state: SessionState, count: int) -> None:
    state.command("run", count)
    state.acknowledge(
        {
            "kind": "completed",
            "sequence": state.sequence,
            "session_id": state.session_id,
            "completed_work": count,
            "completed_total_work": state.attempted_work,
        }
    )


def test_should_finish_the_actual_prefix_when_a_forward_session_declared_the_safety_bound() -> None:
    # Given: A ordinary forward session declaring the safety bound, with five forwards completed.
    state = _ready_state("forward", MAXIMUM_SESSION_FORWARD_COUNT, positive_prefix=True)
    _complete_run(state, 5)
    # When: FINISH is sent below the declared maximum.
    frame = state.command("finish")
    # Then: The harness admits the positive actual prefix.
    assert frame and state.outstanding == {"kind": "finish", "sequence": 2}


def test_should_refuse_an_early_finish_when_the_session_uses_the_exact_prefix_rule() -> None:
    # Given: An exact-prefix forward session declaring ten forwards, five completed.
    state = _ready_state("forward", 10, positive_prefix=False)
    _complete_run(state, 5)
    # When: the session is told to finish.
    # Then: the unchanged exact-prefix rule refuses FINISH.
    with pytest.raises(BenchmarkError, match="complete OPEN prefix"):
        state.command("finish")


def test_should_refuse_a_zero_work_finish_when_a_forward_session_completed_nothing() -> None:
    # Given: A ordinary forward session with no completed RUN.
    state = _ready_state("forward", 100, positive_prefix=True)
    # When: the session is told to finish.
    # Then: FINISH with zero work is illegal; the session must fail terminally instead.
    with pytest.raises(BenchmarkError, match="positive completed prefix"):
        state.command("finish")


def test_should_refuse_the_positive_prefix_when_a_training_session_asks_for_it() -> None:
    # Given: A training request.
    request = canonical_json_bytes({"verb": "train", "request_id": "request-synthetic"})
    # When: the training session is told to finish.
    # Then: the positive-prefix finish rule cannot leak into non-cyclic training.
    with pytest.raises(BenchmarkError, match="train_sequence_control"):
        SessionState.for_request(request, fresh_session_id(), _SOURCE, 2, positive_prefix=True)


@pytest.mark.parametrize(
    ("positive_prefix", "limit", "admitted"),
    [
        pytest.param(False, MAXIMUM_FORWARD_COUNT, True, id="exact-prefix-at-4096"),
        pytest.param(False, MAXIMUM_FORWARD_COUNT + 1, False, id="exact-prefix-above-4096"),
        pytest.param(True, MAXIMUM_SESSION_FORWARD_COUNT, True, id="session-at-safety-bound"),
        pytest.param(True, MAXIMUM_SESSION_FORWARD_COUNT + 1, False, id="session-above-bound"),
    ],
)
def test_should_bound_the_declared_forward_limit_when_the_session_mode_differs(
    positive_prefix: bool, limit: int, admitted: bool
) -> None:
    # Given: A forward request.
    request = canonical_json_bytes({"verb": "forward", "request_id": "request-synthetic"})
    # When: A session is opened with this limit and mode.
    try:
        SessionState.for_request(
            request, fresh_session_id(), _SOURCE, limit, positive_prefix=positive_prefix
        )
        opened = True
    except BenchmarkError:
        opened = False
    # Then: Only the pilot mode widens the bound, and only to the safety bound.
    assert opened is admitted


def test_should_keep_the_single_request_control_bound_when_no_maximum_is_named() -> None:
    # Given: The forward control serializer.
    # When: the control is serialized with and without an explicit session maximum.
    # Then: the default bound stays 4096; only an explicit session maximum admits more.
    with pytest.raises(BenchmarkError):
        inference_control(MAXIMUM_FORWARD_COUNT + 1)
    assert inference_control(
        MAXIMUM_SESSION_FORWARD_COUNT, maximum=MAXIMUM_SESSION_FORWARD_COUNT
    ).endswith(b"}")


def _reference(label: str) -> JsonObject:
    return {"byte_count": 16, "sha256": sha256_bytes(label.encode())}


def _cyclic_profile(length: int, rows: int) -> JsonObject:
    return {
        "steps": [
            {
                "input": _reference(f"input-{row % length}"),
                "target": _reference(f"t-{row % length}"),
            }
            for row in range(rows)
        ]
    }


@pytest.mark.parametrize(
    ("completed", "expected"),
    [
        pytest.param(1, "t-0", id="first-forward"),
        pytest.param(7, "t-0", id="seventh-wraps-to-first"),
        pytest.param(8, "t-1", id="eighth-is-second"),
        pytest.param(3_000_000, "t-2", id="beyond-the-profile-rows"),
    ],
)
def test_should_take_the_final_target_from_the_actual_count_when_inputs_cycle(
    completed: int, expected: str
) -> None:
    # Given: Three distinct inputs repeated over six profile rows; a session FINISHed this total.
    profile = _cyclic_profile(3, 6)
    response: JsonObject = {"session_time_budget": {"completed_total_work": completed}}
    # When: The final target is chosen from the session's actual completed total.
    count = loss_count(response, 2_000_000_000)
    target = final_target_reference(profile, count)
    # Then: It is target[(total - 1) mod K], whatever the declared maximum was.
    assert count == completed
    assert target == _reference(expected)


def test_should_keep_ordered_counts_when_a_request_is_not_a_forward_session() -> None:
    # Given: The post-timing memory request of a pilot plan, which is an ordinary request.
    # When: Its bound and loss count are chosen.
    # Then: It keeps 4096 and its own declared count; only forward sessions widen either.
    assert forward_count_maximum(None) == MAXIMUM_FORWARD_COUNT
    assert forward_count_maximum({"policy": "session_time_budget"}) == (
        MAXIMUM_SESSION_FORWARD_COUNT
    )
    assert loss_count({"status": "succeeded"}, _DECLARED) == _DECLARED
