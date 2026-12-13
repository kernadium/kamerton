"""Closed controls, immutable allowances, poisoned completions and ordinary-prefix parity."""

from std.testing import TestSuite, assert_equal
from kamerton_mojo.runner.canonical_json import _append_ascii
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.session.controls import (
    SessionCommand,
    SessionOpen,
    SessionPrefixPolicy,
    SessionState,
    SessionWorkBound,
    parse_command,
    parse_open,
    resolve_session_policy,
)
from kamerton_mojo.runner.train.train_request import (
    admit_train,
    ordinal_text,
)
from tests.ordinary.ordinary_cyclic_train_assertions_support import (
    open_staged_cpu_train_session,
)
from tests.ordinary.ordinary_cyclic_train_test_support import (
    CyclicTrainRecipe,
    build_cyclic_train_fixture,
    cyclic_control_json,
)
from kamerton_mojo.runner.forward.forward_preparation import (
    _capture,
    _admit_authenticated_forward,
)
from kamerton_mojo.runner.forward.forward_sequence_preparation import (
    finish_model_sequence,
    prepare_cpu_sequence_owner,
)
from kamerton_mojo.runner.tensor_artifacts import _payload
from tests.ordinary.ordinary_forward_sequence_tests import _sequence_inputs
from tests.ordinary.ordinary_forward_tests import _request, _prepared
from kamerton_mojo.runner.optimizer.cpu_optimizer_ops import CpuOptimizerOps
from kamerton_mojo.runner.train.train_preparation import (
    PreparedModelTrain,
    prepare_cpu_train_owner,
    prepare_train_artifacts,
)
from kamerton_mojo.runner.snapshot.snapshot_json import canonical
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from tests.max_gpu.native.max_gpu_native_train_support import (
    _native_train_fixture,
)


def _bytes(value: String) -> List[UInt8]:
    var bytes = List[UInt8]()
    _append_ascii(bytes, value)
    return bytes^


def _opening(count: Int = 3) -> SessionOpen:
    return SessionOpen(
        List[UInt8](), String("0123456789abcdef0123456789abcdef"), count
    )


def test_should_retain_original_request_bytes_when_open_is_canonical() raises:
    # Given: The canonical frame embeds a request and a fixed cumulative allowance.
    var request = String('{"request_id":"captured"}')
    var frame = _bytes(
        '{"kind":"open","request":'
        + request
        + ',"sequence":0,"session_id":"0123456789abcdef0123456789abcdef","session_work_limit":3}'
    )
    # When: The family parser admits the first frame.
    var opening: SessionOpen
    try:
        opening = parse_open(frame)
    except _:
        raise Error("valid_session_open_refused")
    # Then: Custody is the received request slice, never a reconstructed request DTO.
    assert_equal(opening.request_bytes, _bytes(request))
    assert_equal(opening.work_limit, 3)


def test_should_hold_maximum_forward_allowance_when_requested_at_scalar_maximum() raises:
    # Given: A tiny OPEN document with the approved scalar forward maximum.
    var frame = _bytes(
        '{"kind":"open","request":{},"sequence":0,"session_id":"0123456789abcdef0123456789abcdef","session_work_limit":2147483647}'
    )
    # When: The frame is parsed at the scalar maximum forward allowance.
    var opening: SessionOpen
    var command: SessionCommand
    try:
        opening = parse_open(frame)
        command = parse_command(
            _bytes('{"kind":"run","sequence":1,"work_count":2147483647}'),
            SessionWorkBound.extended,
        )
    except _:
        raise Error("maximum_forward_session_allowance_refused")
    var excess_refused = False
    try:
        _ = parse_command(
            _bytes('{"kind":"run","sequence":1,"work_count":2147483648}'),
            SessionWorkBound.extended,
        )
    except _:
        excess_refused = True
    # Then: Storage is only the two request bytes; extended work limit is enforced.
    assert_equal(opening.work_limit, 2147483647)
    assert_equal(command.count, 2147483647)
    assert_equal(opening.request_bytes, _bytes("{}"))
    assert_equal(excess_refused, True)


def test_should_reject_control_mutations_when_closed_grammar_or_bounds_differ() raises:
    # Given: Adjacent malformed, noncanonical, extra-field and out-of-domain controls.
    var mutations: List[String] = [
        "{}",
        '{"kind":"run","sequence":1,"work_count":0}',
        '{"kind":"run","sequence":1,"work_count":4097}',
        '{"kind":"run","sequence":1,"work_count":1.5}',
        '{"kind":"empty","sequence":0}',
        '{"kind":"empty","sequence":9007199254740992}',
        '{"extra":0,"kind":"empty","sequence":1}',
        '{"sequence":1,"kind":"empty"}',
        '{"kind":"unknown","sequence":1}',
    ]
    for mutation in mutations:
        var refused = False
        # When: Each received control is parsed by the production parser.
        try:
            _ = parse_command(_bytes(mutation), SessionWorkBound.standard)
        except _:
            refused = True
        # Then: No altered command can reach a resident owner.
        assert_equal(refused, True, mutation)


def test_should_reject_open_mutations_when_nonce_or_allowance_differs() raises:
    # Given: Canonical OPEN controls adjacent to the accepted shape.
    var tails: List[String] = [
        '"sequence":1,"session_id":"0123456789abcdef0123456789abcdef","session_work_limit":3}',
        '"sequence":0,"session_id":"ABCDEF0123456789abcdef0123456789","session_work_limit":3}',
        '"sequence":0,"session_id":"0123456789abcdef0123456789abcdef","session_work_limit":0}',
        '"sequence":0,"session_id":"0123456789abcdef0123456789abcdef","session_work_limit":2147483648}',
    ]
    for tail in tails:
        var refused = False
        # When: The real opening parser receives each mutation.
        try:
            _ = parse_open(_bytes('{"kind":"open","request":{},' + tail))
        except _:
            refused = True
        # Then: No owner preparation is authorized.
        assert_equal(refused, True, tail)
    assert_equal(SessionWorkBound.standard.maximum(), UInt64(4096))


def test_should_ack_only_actual_cumulative_work_when_prefixes_complete() raises:
    # Given: One immutable three-forward session and an EMPTY round trip.
    var opening = _opening()
    var state = SessionState(opening, SessionPrefixPolicy.exact_limit)
    var first: List[UInt8]
    var second: List[UInt8]
    var partial_refused = False
    try:
        state.accept(SessionCommand("empty", 1, 0))
        state.accept(SessionCommand("run", 2, 1))
        # When: The first prefix completes, then the remaining two complete.
        first = state.completed(1)
        try:
            state.accept(SessionCommand("finish", 3, 0))
        except _:
            partial_refused = True
        state.accept(SessionCommand("run", 3, 2))
        second = state.completed(3)
        state.accept(SessionCommand("finish", 4, 0))
    except _:
        raise Error("valid_session_completion_refused")
    # Then: ACKs identify the actual per-prefix and cumulative completion.
    assert_equal(
        first,
        _bytes(
            '{"completed_total_work":1,"completed_work":1,"kind":"completed","sequence":2,"session_id":"0123456789abcdef0123456789abcdef"}'
        ),
    )
    assert_equal(
        second,
        _bytes(
            '{"completed_total_work":3,"completed_work":2,"kind":"completed","sequence":3,"session_id":"0123456789abcdef0123456789abcdef"}'
        ),
    )
    assert_equal(state._terminal, True)
    assert_equal(partial_refused, True)


def test_should_finish_actual_forward_prefix_when_no_work_is_outstanding() raises:
    # Given: A three-work maximum, not an exact forward-session work target.
    var opening = _opening()
    var state = SessionState(opening, SessionPrefixPolicy.positive_prefix)
    var zero_code = Int32(0)
    var zero_msg = String("")
    try:
        state.accept(SessionCommand("finish", 1, 0))
    except error:
        zero_code = error.exit_code()
        zero_msg = error.message()
    var outstanding_refused = False
    var finished: List[UInt8]
    try:
        state.accept(SessionCommand("run", 1, 1))
        _ = state.completed(1)
        state.accept(SessionCommand("run", 2, 1))
        try:
            state.accept(SessionCommand("finish", 3, 0))
        except _:
            outstanding_refused = True
        _ = state.completed(2)
        # When: Both actual work units finish, leaving one unit unused.
        state.accept(SessionCommand("finish", 3, 0))
        finished = state.response(
            "finished", ',"completed_total_work":' + String(state._completed)
        )
    except _:
        raise Error("valid_forward_prefix_finish_refused")
    var closed_refused = False
    try:
        state.accept(SessionCommand("run", 4, 1))
    except _:
        closed_refused = True
    # Then: Zero/outstanding/closed controls refuse; FINISHED reports actual, not maximum.
    assert_equal(zero_code, Int32(2))
    assert_equal(zero_msg, "session_finish_requires_positive_work")
    assert_equal(outstanding_refused, True)
    assert_equal(closed_refused, True)
    assert_equal(state._completed, 2)
    assert_equal(state._limit, 3)
    assert_equal(state._sequence, UInt64(3))
    assert_equal(
        finished,
        _bytes(
            '{"completed_total_work":2,"kind":"finished","sequence":3,"session_id":"0123456789abcdef0123456789abcdef"}'
        ),
    )


def test_should_refuse_finish_after_an_overrun_when_forward_has_completed_work() raises:
    # Given: One acknowledged forward with two units of allowance remaining.
    var opening = _opening()
    var state = SessionState(opening, SessionPrefixPolicy.positive_prefix)
    try:
        state.accept(SessionCommand("run", 1, 1))
        _ = state.completed(1)
    except _:
        raise Error("valid_forward_prefix_refused")
    var overrun_refused = False
    try:
        state.accept(SessionCommand("run", 2, 3))
    except _:
        overrun_refused = True
    var finish_refused = False
    # When: FINISH follows the failed overrun admission without any engine call.
    try:
        state.accept(SessionCommand("finish", 2, 0))
    except _:
        finish_refused = True
    # Then: No final publication is admitted and all accepted counters stay unchanged.
    assert_equal(overrun_refused, True)
    assert_equal(finish_refused, True)
    assert_equal(state._completed, 1)
    assert_equal(state._sequence, UInt64(1))


def test_should_poison_outstanding_work_when_engine_reports_short_completion() raises:
    # Given: A reserved two-forward prefix in an otherwise valid session.
    var opening = _opening()
    var state = SessionState(opening, SessionPrefixPolicy.exact_limit)
    try:
        state.accept(SessionCommand("run", 1, 2))
    except _:
        raise Error("valid_session_run_refused")
    var short_refused = False
    # When: The owner reports only one completion and the controller tries to resume.
    try:
        _ = state.completed(1)
    except error:
        short_refused = error.exit_code() == 4
    var resume_refused = False
    try:
        state.accept(SessionCommand("run", 2, 1))
    except error:
        resume_refused = error.exit_code() == 2
    # Then: No short ACK or retry can turn failed work into a successful session.
    assert_equal(short_refused, True)
    assert_equal(resume_refused, True)
    assert_equal(state._completed, 0)


def test_should_refuse_invalid_order_when_controls_exceed_the_declared_prefix() raises:
    # Given: Fresh sessions for replay, early FINISH and excess work.
    var commands = List[SessionCommand]()
    commands.append(SessionCommand("empty", 2, 0))
    commands.append(SessionCommand("finish", 1, 0))
    commands.append(SessionCommand("run", 1, 4))
    for command in commands:
        var opening = _opening()
        var state = SessionState(opening, SessionPrefixPolicy.exact_limit)
        var refused = False
        # When: The production state machine admits the invalid next command.
        try:
            state.accept(command)
        except error:
            refused = error.exit_code() == 2
        # Then: The allowance and completion counters remain unchanged.
        assert_equal(refused, True, command.kind)
        assert_equal(state._completed, 0)
        assert_equal(state._sequence, UInt64(0))


def _exercise_session_prefix[dtype: DType](dtype_name: String) raises:
    var inputs = _sequence_inputs(
        '{"forward_count":3,"schema":"kamerton.forward-sequence-control/v1"}'
    )
    var request = _request(False, dtype_name, inputs)
    var expected = _prepared(request, inputs)
    var first: UInt64
    var total: UInt64
    var actual_bytes: List[UInt8]
    var preparations: UInt64
    try:
        var admission = _admit_authenticated_forward(request, inputs)
        var source = _capture(
            admission.configuration.model_configuration(),
            _payload(inputs, "parameters"),
        )
        var prepared = prepare_cpu_sequence_owner[dtype](
            inputs, source, admission^
        )
        first = prepared.run(1)
        total = prepared.run(2)
        var actual = finish_model_sequence(request, prepared)
        actual_bytes = actual.outputs()[0].bytes()
        preparations = prepared._owner.compute_preparation_count()
    except _:
        raise Error("prepared_session_prefix_refused:" + dtype_name)
    assert_equal(first, UInt64(1), dtype_name)
    assert_equal(total, UInt64(3), dtype_name)
    assert_equal(actual_bytes, expected[0].bytes(), dtype_name)
    assert_equal(preparations, UInt64(1), dtype_name)


def test_should_match_ordinary_output_when_run_chunks_cross_the_input_cycle() raises:
    # Given: Three passes over two distinct inputs in either supported storage format.
    # When: Two RUN chunks stop and restart in the middle of the input cycle.
    _exercise_session_prefix[DType.float32]("fp32")
    _exercise_session_prefix[DType.bfloat16]("bf16")
    # Then: One-shot and session share numerical code, absolute position and bytes.


def _assert_train_prefix_parity[dtype: DType](dtype_name: String) raises:
    var fixture = _native_train_fixture(dtype_name, False, True)
    var expected: PreparedGraphArtifacts
    var actual: PreparedGraphArtifacts
    var first: UInt64
    var total: UInt64
    var actual_provenance: List[UInt8]
    var expected_provenance: List[UInt8]
    try:
        expected = prepare_train_artifacts(fixture.request, fixture.inputs)
        var prepared = prepare_cpu_train_owner[dtype](
            fixture.request, fixture.inputs, admit_train(fixture.request)
        )
        first = prepared.run(fixture.request, 1)
        total = prepared.run(fixture.request, 1)
        actual = prepared.finish(fixture.request)
        actual_provenance = canonical(actual.provenance().value())
        expected_provenance = canonical(expected.provenance().value())
    except _:
        raise Error("resident_train_prefix_parity_refused:" + dtype_name)
    var outputs = actual.outputs()
    var controls = expected.outputs()
    assert_equal(first, UInt64(1), dtype_name)
    assert_equal(total, UInt64(2), dtype_name)
    assert_equal(len(outputs), len(controls), dtype_name)
    for ordinal in range(len(outputs)):
        assert_equal(
            outputs[ordinal].bytes(),
            controls[ordinal].bytes(),
            dtype_name + String(ordinal),
        )
    assert_equal(actual_provenance, expected_provenance, dtype_name)


def test_should_match_ordinary_checkpoint_when_training_steps_use_separate_run_prefixes() raises:
    # Given: Identical initial CPU state and the ordinary two-step request in either dtype.
    # When: Each acknowledged prefix advances the same retained engine and optimizer.
    # Then: All final checkpoint bytes and complete step-chain provenance match one-shot.
    _assert_train_prefix_parity[DType.float32]("fp32")
    _assert_train_prefix_parity[DType.bfloat16]("bf16")


def test_should_refuse_finish_when_later_training_prefix_overflows() raises:
    # Given: A finite first CPU step and a finite second target that overflows its loss.
    var fixture = _native_train_fixture("fp32", True, True)
    var failed = False
    var finish_refused = False
    var prepared: PreparedModelTrain[CpuOptimizerOps[DType.float32]]
    var first: UInt64
    try:
        prepared = prepare_cpu_train_owner[DType.float32](
            fixture.request, fixture.inputs, admit_train(fixture.request)
        )
        first = prepared.run(fixture.request, 1)
    except _:
        raise Error("resident_train_failure_fixture_refused")
    # When: The later RUN fails after the earlier private state transition.
    try:
        _ = prepared.run(fixture.request, 1)
    except error:
        failed = error.exit_code() == 3
    try:
        _ = prepared.finish(fixture.request)
    except error:
        finish_refused = error.exit_code() == 2
    # Then: No partial checkpoint/provenance product or successful final ACK can escape.
    assert_equal(first, UInt64(1))
    assert_equal(failed, True)
    assert_equal(finish_refused, True)
    assert_equal(prepared._progress.poisoned, True)
    assert_equal(prepared._progress.completed, 1)


def test_should_resolve_session_policy_and_o1_provenance_when_cyclic_train_uses_max_allowance() raises:
    # Given: Forward, cyclic train at L=2147483647, and non-cyclic train requests.
    var forward_req = _request(False, "fp32", _sequence_inputs())
    var cyclic = build_cyclic_train_fixture(
        "fp32",
        cyclic_control_json(2147483647),
        2,
        CyclicTrainRecipe.adamw32_mse,
        ExecutionTarget.cpu(),
    )
    var non_cyclic = _native_train_fixture("fp32", False, True)
    # When: resolve_session_policy classifies each request and cyclic owner runs 1 step.
    var fwd_pol = resolve_session_policy(forward_req)
    var cyc_pol = resolve_session_policy(cyclic.request)
    var std_pol = resolve_session_policy(non_cyclic.request)
    var pair_count: Int
    var retained_record_bytes: Int
    var retained_last_loss: Bool
    var completed: UInt64
    var output_count: Int
    try:
        var session = open_staged_cpu_train_session[DType.float32](
            "max-allowance", cyclic, 2147483647
        )
        pair_count = len(session._train._context.pairs)
        retained_record_bytes = len(session._train._progress.records)
        completed = session.run(cyclic.request, 1)
        retained_last_loss = Bool(session._train._trainer._last_loss)
        var finished = session.finish(cyclic.request)
        output_count = len(finished.outputs())
    except error:
        raise Error("cyclic_max_allowance_test_failed:" + error.message())
    # Then: Policy bounds match PROTOCOL-001 and O(1) cyclic provenance holds at L=2^31-1.
    assert_equal(fwd_pol.work_bound == SessionWorkBound.extended, True)
    assert_equal(
        fwd_pol.prefix_policy == SessionPrefixPolicy.positive_prefix, True
    )
    assert_equal(cyc_pol.work_bound == SessionWorkBound.extended, True)
    assert_equal(
        cyc_pol.prefix_policy == SessionPrefixPolicy.positive_prefix, True
    )
    assert_equal(std_pol.work_bound == SessionWorkBound.standard, True)
    assert_equal(std_pol.prefix_policy == SessionPrefixPolicy.exact_limit, True)
    assert_equal(std_pol.work_bound.maximum(), UInt64(4096))
    assert_equal(cyc_pol.work_bound.maximum(), UInt64(2147483647))
    assert_equal(pair_count, 2)
    assert_equal(retained_record_bytes, 0)
    assert_equal(retained_last_loss, True)
    assert_equal(completed, UInt64(1))
    assert_equal(output_count, 4)
    assert_equal(ordinal_text(99999999), "99999999")
    assert_equal(ordinal_text(2147483647), "2147483647")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
