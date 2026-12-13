"""Ordinary weights-only forward-sequence outputs and admission controls."""

from std.collections import List
from std.testing import TestSuite, assert_equal
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.forward.forward_preparation import prepare_forward
from kamerton_mojo.runner.forward.forward_sequence_request import (
    ForwardSequenceBound,
    forward_sequence_count,
    forward_sequence_pass_identity,
)
from kamerton_mojo.runner.forward.forward_preparation import (
    _admit_authenticated_forward,
    _capture,
)
from kamerton_mojo.runner.forward.forward_sequence_preparation import (
    finish_model_sequence,
    prepare_cpu_sequence_owner,
)
from kamerton_mojo.runner.tensor_artifacts import _payload as _captured_payload
from kamerton_mojo.runner.forward.forward_request import admit_forward
from kamerton_mojo.runner.types import ArtifactReference
from tests.ordinary.ordinary_forward_tests import (
    _inputs,
    _payload,
    _request,
    _prepared,
)
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.runner.runner_tensor_artifacts_tests import _encode
from tests.tensor_view_support import _contiguous, _data_type, _fp32_bits


def _control(document: String) raises -> RunnerInputPayload:
    var bytes = List[UInt8]()
    for byte in document.as_bytes():
        bytes.append(byte)
    var reference = ArtifactReference(
        "forward_sequence_control",
        "kamerton:engine_protocol:1.0",
        "application/json",
        "control.json",
        String(len(bytes)),
        _hash(bytes),
    )
    return RunnerInputPayload(reference, bytes^)


def _sequence_inputs(
    document: String = '{"forward_count":5,"schema":"kamerton.forward-sequence-control/v1"}',
    second_role: String = "step_00000001_input",
    duplicate: Bool = False,
) raises -> List[RunnerInputPayload]:
    var ordinary = _inputs(False)
    var inputs = List[RunnerInputPayload]()
    inputs.append(ordinary[0].copy())
    inputs.append(_payload("step_00000000_input", ordinary[1].bytes()))
    var second = _contiguous(
        _fp32_bits([-0.5]), [UInt64(1), UInt64(1)], _data_type("fp32")
    )
    inputs.append(
        _payload(
            second_role,
            ordinary[1].bytes() if duplicate else _encode("input", second),
        )
    )
    inputs.append(_control(document))
    return inputs^


def _exercise_sequence(dtype: String) raises:
    var inputs = _sequence_inputs()
    var request = _request(False, dtype, inputs)
    var actual = _prepared(request, inputs)
    var ordinary = _inputs(False)
    var expected = _prepared(_request(False, dtype, ordinary), ordinary)
    assert_equal(len(actual), 1, dtype)
    assert_equal(actual[0].bytes(), expected[0].bytes(), dtype)


def test_should_preserve_wide_forward_ordinals_when_train_grammar_is_unchanged() raises:
    # Given: Ordinals at the eight-digit boundary and the forward-session safety bound.
    # When: Internal pass identities are rendered without executing any passes.
    # Then: Pass identities preserve every digit, including for wider ordinals.
    assert_equal(
        forward_sequence_pass_identity(99999999), "forward_sequence_99999999"
    )
    assert_equal(
        forward_sequence_pass_identity(100000000), "forward_sequence_100000000"
    )
    assert_equal(
        forward_sequence_pass_identity(2147483647),
        "forward_sequence_2147483647",
    )


def _exercise_maximum_prefix[dtype: DType](dtype_name: String) raises:
    var inputs = _sequence_inputs(
        '{"forward_count":2147483647,"schema":"kamerton.forward-sequence-control/v1"}'
    )
    var request = _request(False, dtype_name, inputs)
    var ordinary = _inputs(False)
    var expected = _prepared(_request(False, dtype_name, ordinary), ordinary)
    var exact_refused = False
    try:
        _ = _admit_authenticated_forward(request, inputs)
    except _:
        exact_refused = True
    var incomplete_refused = False
    var output: List[UInt8]
    var completed: UInt64
    var retained_inputs: Int
    try:
        var admission = _admit_authenticated_forward(
            request, inputs, ForwardSequenceBound.session
        )
        var source = _capture(
            admission.configuration.model_configuration(),
            _captured_payload(inputs, "parameters"),
        )
        var prepared = prepare_cpu_sequence_owner[dtype](
            inputs, source, admission^
        )
        retained_inputs = len(prepared._batches)
        completed = prepared.run(1)
        try:
            _ = finish_model_sequence(request, prepared)
        except _:
            incomplete_refused = True
        var actual = finish_model_sequence(request, prepared, True)
        output = actual.outputs()[0].bytes()
    except _:
        raise Error("forward_session_maximum_prefix_refused:" + dtype_name)
    assert_equal(exact_refused, True, dtype_name)
    assert_equal(incomplete_refused, True, dtype_name)
    assert_equal(completed, UInt64(1), dtype_name)
    assert_equal(retained_inputs, 2, dtype_name)
    assert_equal(output, expected[0].bytes(), dtype_name)


def test_should_publish_actual_prefix_when_forward_allowance_is_maximum_only() raises:
    # Given: Two actual inputs under a scalar maximum, in both supported storage formats.
    # When: One actual RUN completes, fewer than K and much less than maximum.
    _exercise_maximum_prefix[DType.float32]("fp32")
    _exercise_maximum_prefix[DType.bfloat16]("bf16")
    # Then: No storage/loop follows the declared maximum; ordinary exact rules remain.


def test_should_publish_last_fp32_prediction_when_forward_sequence_cycles() raises:
    # Given: A five-pass sequence over two distinct inputs starts at input zero.
    # When: The ordinary forward adapter consumes its bounded list.
    _exercise_sequence("fp32")
    # Then: The final result is the independently executed first input's result.


def test_should_publish_last_bf16_prediction_when_forward_sequence_cycles() raises:
    # Given: The same weights-only forward list with BF16 compute and no optimizer/loss.
    # When: Five fresh passes are requested through ordinary forward.
    _exercise_sequence("bf16")
    # Then: Final BF16 output bytes match the ordinary single-pass control.


def test_should_follow_logical_input_order_when_transport_order_differs() raises:
    # Given: Four passes end at input one, despite reversed transport order.
    var inputs = _sequence_inputs(
        '{"forward_count":4,"schema":"kamerton.forward-sequence-control/v1"}'
    )
    var saved = inputs[1].copy()
    inputs[1] = inputs[2].copy()
    inputs[2] = saved^
    var ordinary = _inputs(False)
    var second = _contiguous(
        _fp32_bits([-0.5]), [UInt64(1), UInt64(1)], _data_type("fp32")
    )
    ordinary[1] = _payload("input", _encode("input", second))
    # When: Both sequence and final-input control execute ordinary BF16 forward.
    var actual = _prepared(_request(False, "bf16", inputs), inputs)
    var expected = _prepared(_request(False, "bf16", ordinary), ordinary)
    # Then: Cycling uses contiguous logical ordinals, never file-array order.
    assert_equal(actual[0].bytes(), expected[0].bytes())


def test_should_reject_changed_control_when_authenticated_input_digest_differs() raises:
    # Given: The control bytes are modified without changing their declared identity.
    var inputs = _sequence_inputs()
    var original = inputs[3].reference()
    var changed = _control(
        '{"forward_count":4,"schema":"kamerton.forward-sequence-control/v1"}'
    )
    inputs[3] = RunnerInputPayload(original, changed.bytes())
    var request = _request(False, "bf16", inputs)
    var refused = False
    # When: Ordinary forward authenticates its full input snapshot.
    try:
        _ = prepare_forward(request, inputs)
    except error:
        refused = error.exit_code() == 4
    # Then: The new control role cannot bypass existing content authentication.
    assert_equal(refused, True)


def test_should_reject_duplicate_inputs_when_forward_sequence_reuses_content() raises:
    # Given: Two names designate identical authenticated input bytes.
    var inputs = _sequence_inputs(duplicate=True)
    var request = _request(False, "bf16", inputs)
    var refused = False
    # When: The forward input closure is admitted.
    try:
        _ = admit_forward(request)
    except error:
        refused = (
            error.exit_code() == 2
            and error.message() == "forward_sequence_inputs_must_be_distinct"
        )
    # Then: Distinct names cannot bypass the distinct-content requirement.
    assert_equal(refused, True)


def test_should_reject_gaps_when_forward_sequence_ordinals_are_not_contiguous() raises:
    # Given: The second input skips ordinal one.
    var inputs = _sequence_inputs(second_role="step_00000002_input")
    var request = _request(False, "fp32", inputs)
    var refused = False
    # When: The exact current input grammar is admitted.
    try:
        _ = admit_forward(request)
    except error:
        refused = (
            error.exit_code() == 2
            and error.message()
            == "forward_sequence_ordinals_must_be_contiguous_from_zero"
        )
    # Then: No input is silently omitted or selected by transport order.
    assert_equal(refused, True)


def test_should_reject_invalid_counts_when_forward_sequence_control_is_not_current() raises:
    # Given: Current-role controls cover out-of-range, boolean and noncanonical counts.
    for document in [
        '{"forward_count":1,"schema":"kamerton.forward-sequence-control/v1"}',
        '{"forward_count":4097,"schema":"kamerton.forward-sequence-control/v1"}',
        '{"forward_count":true,"schema":"kamerton.forward-sequence-control/v1"}',
        ' {"forward_count":5,"schema":"kamerton.forward-sequence-control/v1"}',
    ]:
        var inputs = _sequence_inputs(document)
        var refused = False
        # When: The control parser applies the same count and canonical-byte law.
        try:
            _ = forward_sequence_count(inputs, 2, ForwardSequenceBound.one_shot)
        except error:
            refused = error.exit_code() == 2
        # Then: Every invalid control is usage failure, not successful work.
        assert_equal(refused, True, document)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
