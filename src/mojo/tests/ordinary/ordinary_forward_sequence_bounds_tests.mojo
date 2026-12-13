"""Sequence identity, final-input, native-work and admission boundary controls."""

from std.testing import TestSuite, assert_equal
from kamerton_mojo.runner.forward.forward_preparation import (
    prepare_forward,
    _admit_authenticated_forward,
)
from kamerton_mojo.runner.forward.forward_request import ForwardAdmission
from kamerton_mojo.engine.cpu_compute_backend import CpuComputeBackend
from kamerton_mojo.engine.model_prediction import ModelPredictionOwner
from kamerton_mojo.runner.forward.forward_request import admit_forward
from kamerton_mojo.runner.forward.forward_sequence_request import (
    forward_sequence_pass_identity,
    forward_sequence_role,
)
from kamerton_mojo.runner.forward.forward_sequence_execution import (
    require_forward_sequence_work,
    execute_forward_sequence,
    publish_forward_sequence,
)
from kamerton_mojo.runner.operation_failure import OperationFailure
from kamerton_mojo.data_type import TensorView
from tests.engine.resident_prediction_tests import (
    _cpu_owner,
    _predict_view,
    _prediction_workload,
)
from kamerton_mojo.runner.tensor_artifacts import (
    _encode_max_forward_view,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.types import ArtifactReference
from kamerton_mojo.runner.request.request_identity import (
    _canonical_request_bytes,
)
from tests.runner.runner_dispatch_test_support import _parse
from tests.ordinary.ordinary_forward_sequence_tests import (
    _sequence_inputs,
    _control,
)
from tests.ordinary.ordinary_forward_tests import (
    _inputs,
    _payload,
    _request,
    _prepared,
    _refusal,
)
from tests.engine.engine_state_load_support import _state_bytes
from tests.graph.graph_forward_support import _initialize, _model
from tests.tensor_view_support import _contiguous, _data_type, _fp32_bits
from tests.runner.runner_tensor_artifacts_tests import _encode


def _control_count(count: Int) -> String:
    return (
        '{"forward_count":'
        + String(count)
        + ',"schema":"kamerton.forward-sequence-control/v1"}'
    )


def test_should_execute_last_input_when_counts_reach_exact_and_maximum_bounds() raises:
    # Given: K=2 and final ordinals that select input one, in both formats.
    for dtype in [String("fp32"), "bf16"]:
        var ordinary = _inputs(False)
        var first = _prepared(_request(False, dtype, ordinary), ordinary)
        var second = _contiguous(
            _fp32_bits([-0.5]), [UInt64(1), UInt64(1)], _data_type("fp32")
        )
        ordinary[1] = _payload("input", _encode("input", second))
        var expected = _prepared(_request(False, dtype, ordinary), ordinary)
        assert_equal(first[0].bytes() != expected[0].bytes(), True)
        # When: N=K, a partial cycle, and the actual N=4096 upper bound execute.
        for count in [2, 4, 4096]:
            var inputs = _sequence_inputs(_control_count(count))
            var actual = _prepared(_request(False, dtype, inputs), inputs)
            # Then: Fresh native-work witnesses cover every pass and the true tail wins.
            assert_equal(
                actual[0].bytes(),
                expected[0].bytes(),
                dtype + "-N" + String(count),
            )


def test_should_keep_pass_identity_bounded_when_request_ids_use_the_full_grammar() raises:
    # Given: A valid 128-byte request identity and a count crossing ordinal 1000.
    var inputs = _sequence_inputs(_control_count(1002))
    var request = _request(False, "fp32", inputs)
    request._request_id = String("r") * 128
    var canonical: List[UInt8]
    try:
        canonical = _canonical_request_bytes(request)
    except _:
        raise Error("long_request_fixture_refused")
    request = _parse(String(from_utf8=canonical))
    # When: The ordinary adapter completes all actual passes with local bounded IDs.
    var outputs = _prepared(request, inputs)
    # Then: Neither request length nor ordinal digits overflow graph identity admission.
    assert_equal(len(outputs), 1)
    assert_equal(
        len(forward_sequence_pass_identity(4095).as_bytes()) <= 128, True
    )
    assert_equal(
        forward_sequence_pass_identity(0)
        != forward_sequence_pass_identity(4095),
        True,
    )


def test_should_reject_input_list_bounds_when_cycle_is_empty_or_above_2045() raises:
    # Given: The admitted closure but zero inputs, then 2046 distinct references.
    var ordinary = _inputs(False)
    var inputs = List[RunnerInputPayload]()
    inputs.append(ordinary[0].copy())
    inputs.append(_control(_control_count(4096)))
    # When: Ordinary grammar inspects K, independently from N.
    var empty = _request(False, "fp32", inputs)
    assert_equal(_refusal(empty, inputs), Int32(2))
    var request = _request(False, "fp32", inputs)
    for ordinal in range(2046):
        request._inputs.append(
            ArtifactReference(
                forward_sequence_role(ordinal),
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "input-" + String(ordinal),
                String(ordinal + 1),
                String("1") * 64,
            )
        )
    var refused = False
    try:
        _ = admit_forward(request)
    except error:
        refused = error.exit_code() == 2
    # Then: Both K boundaries fail usage admission without loading any weights.
    assert_equal(refused, True)


def test_should_reject_bad_control_first_when_authenticated_parameters_are_nonfinite() raises:
    # Given: Authenticated nonfinite weights and a syntactically invalid count.
    var inputs = _sequence_inputs(
        '{"forward_count":true,"schema":"kamerton.forward-sequence-control/v1"}'
    )
    var engine = _initialize(
        _model(
            input_width=1, model_width=1, intermediate_width=1, output_width=1
        )
    )
    inputs[0] = _payload(
        "parameters", _state_bytes(engine, nonfinite_first_value=True)
    )
    # When: The ordinary forward operation admits the control before capture.
    var request = _request(False, "fp32", inputs)
    # Then: Usage exit 2 takes precedence over nonfinite exit 3.
    assert_equal(_refusal(request, inputs), Int32(2))


def test_should_classify_execution_failure_when_native_work_is_missing() raises:
    # Given: A fake completion receipt without any native projection dispatch.
    var refused = False
    # When: The same shared witness check used by both adapters observes it.
    try:
        require_forward_sequence_work(0, 0, 1)
    except error:
        refused = error.exit_code() == 1 and not error.is_unimplemented()
    # Then: This invariant is execution failure, never I/O, usage or unsupported.
    assert_equal(refused, True)


@fieldwise_init
struct _CachedSequenceOwner(Movable):
    var output: TensorView
    var resident: ModelPredictionOwner[CpuComputeBackend[DType.float32]]
    var claimed_completed: UInt64


def _return_cached_sequence_output(
    mut owner: _CachedSequenceOwner, input: TensorView, identity: String
) raises OperationFailure -> TensorView:
    owner.claimed_completed += 1
    try:
        return owner.output.retained_copy()
    except _:
        raise OperationFailure(1, False, "cached_sequence_fixture_invalid")


def _cached_owner_projection_count(owner: _CachedSequenceOwner) -> UInt64:
    return owner.resident.completed_projection_count()


def test_should_refuse_cached_return_when_sequence_callback_claims_completion_without_work() raises:
    # Given: A real native forward and its production owner's nonzero work witness.
    var inputs = _sequence_inputs(_control_count(2))
    var request = _request(False, "fp32", inputs)
    var admission: ForwardAdmission
    try:
        admission = _admit_authenticated_forward(request, inputs)
    except _:
        raise Error("cached_sequence_admission_refused")
    var source = _initialize(
        _model(
            input_width=1, model_width=1, intermediate_width=1, output_width=1
        )
    )
    var resident = _cpu_owner[DType.float32](source, _prediction_workload())
    var output = _predict_view(resident, [Float32(2.0)], "real-native-work")
    var before = resident.completed_projection_count()
    assert_equal(before, UInt64(5))  # derived:2+3*oneblock native projections.
    var owner = _CachedSequenceOwner(output^, resident^, UInt64(0))
    var batches = List[TensorView]()
    batches.append(
        _contiguous(
            _fp32_bits([-0.5]), [UInt64(1), UInt64(1)], _data_type("fp32")
        )
    )
    batches.append(
        _contiguous(
            _fp32_bits([1.0]), [UInt64(1), UInt64(1)], _data_type("fp32")
        )
    )
    var refused = False
    # When: The unchanged shared CPU/GPU executor receives this typed callback.
    try:
        _ = execute_forward_sequence[
            _CachedSequenceOwner,
            TensorView,
            TensorView,
            _return_cached_sequence_output,
            _cached_owner_projection_count,
        ](owner, batches, admission)
    except error:
        refused = (
            error.exit_code() == 1
            and error.message() == "forward_sequence_native_work_mismatch"
        )
    # Then: It refuses before output publication despite the owner's claimed count.
    assert_equal(refused, True)
    assert_equal(owner.claimed_completed, UInt64(1))
    assert_equal(_cached_owner_projection_count(owner), before)


def test_should_classify_output_encoding_failure_when_internal_max_record_name_is_invalid() raises:
    # Given: A valid output view but an invalid internally supplied TensorPack name.
    var refused = False
    # When: The existing single-forward MAX output encoder reaches record encoding.
    try:
        _ = _encode_max_forward_view(
            "", [UInt64(0x3F800000)], [UInt64(1), UInt64(1)], "fp32"
        )
    except error:
        refused = (
            error.exit_code() == 1
            and error.message() == "max_forward_output_encoding_failed"
        )
    # Then: Internal encoding failure is execution1, not I/O4 or usage2.
    assert_equal(refused, True)


def test_should_preserve_view_failure_when_internal_max_extent_is_invalid() raises:
    # Given: A valid output word but a shape requiring a second storage element.
    var refused = False
    # When: The shared single-forward port fails before TensorPack encoding.
    try:
        _ = _encode_max_forward_view(
            "output", [UInt64(0x3F800000)], [UInt64(1), UInt64(2)], "fp32"
        )
    except error:
        refused = (
            error.exit_code() == 1
            and error.message() == "max_forward_output_view_invalid"
        )
    # Then: The distinct view failure remains execution1, not encoding or I/O4.
    assert_equal(refused, True)


def test_should_refuse_before_callback_when_decoded_input_count_does_not_match_admission() raises:
    # Given: Authenticated K=2 but an empty decoded list and an actual native owner.
    var inputs = _sequence_inputs(_control_count(2))
    var request = _request(False, "fp32", inputs)
    var admission: ForwardAdmission
    try:
        admission = _admit_authenticated_forward(request, inputs)
    except error:
        raise Error("sequence_count_fixture_refused:" + error.message())
    var source = _initialize(
        _model(
            input_width=1, model_width=1, intermediate_width=1, output_width=1
        )
    )
    var resident = _cpu_owner[DType.float32](source, _prediction_workload())
    var output = _contiguous(
        _fp32_bits([2.0]), [UInt64(1), UInt64(1)], _data_type("fp32")
    )
    var owner = _CachedSequenceOwner(output^, resident^, UInt64(0))
    var batches = List[TensorView]()
    var refused = False
    # When: The common production executor receives mismatched decoded inputs.
    try:
        _ = execute_forward_sequence[
            _CachedSequenceOwner,
            TensorView,
            TensorView,
            _return_cached_sequence_output,
            _cached_owner_projection_count,
        ](owner, batches, admission)
    except error:
        refused = (
            error.exit_code() == 1
            and error.message() == "forward_sequence_input_count_mismatch"
        )
    # Then: It reports the exact internal mismatch without any callback/native work.
    assert_equal(refused, True)
    assert_equal(owner.claimed_completed, UInt64(0))
    assert_equal(_cached_owner_projection_count(owner), UInt64(0))


def test_should_classify_internal_failure_when_sequence_output_encoding_cannot_complete() raises:
    # Given: A test-owned output whose internal storage extent was damaged after construction.
    var inputs = _sequence_inputs(_control_count(2))
    var request = _request(False, "fp32", inputs)
    var output = _contiguous(
        _fp32_bits([2.0]), [UInt64(1), UInt64(1)], _data_type("fp32")
    )
    output._storage_extent_elements = 0
    var refused = False
    # When: Actual final sequence publication attempts to encode that internal result.
    try:
        _ = publish_forward_sequence(request, output)
    except error:
        refused = (
            error.exit_code() == 1
            and error.message() == "forward_sequence_output_encoding_failed"
        )
    # Then: The internal encoder error is execution1 rather than persisted-input I/O4.
    assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
