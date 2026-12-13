"""Delayed-completion controls proving RUN ACK waits for final session sync."""

from std.collections import List
from std.ffi import external_call
from std.sys import argv, exit
from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.model_engine import ModelEngine
from kamerton_mojo.runner.device.visibility_mapping import (
    PrivateMaxGpuVisibilityMapping,
)
from kamerton_mojo.runner.forward.forward_preparation import (
    prepare_forward_artifacts,
)
from kamerton_mojo.runner.forward.forward_sequence_preparation import (
    prepare_model_sequence_owner,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.native.native_paths import (
    absolute_path,
    native_cwd,
    require_contained,
)
from kamerton_mojo.runner.native.native_publication import NativeArtifactWriter
from kamerton_mojo.runner.operation_failure import OperationFailure
from kamerton_mojo.runner.optimizer.model_trainer import (
    ModelTrainer,
    model_trainer_error,
    model_trainer_failure,
)
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
    _canonical_request_bytes,
)
from kamerton_mojo.runner.request.request_parsing import parse_request
from kamerton_mojo.runner.session.controls import (
    parse_open,
    resolve_session_policy,
)
from kamerton_mojo.runner.session.prepared_operation import (
    AdmittedSessionInputs,
    ForwardSessionOperation,
    TrainSessionOperation,
    _authenticate_forward_admission,
    _capture_forward_source,
    admit_session_inputs,
)
from kamerton_mojo.runner.session.process import (
    _SessionContext,
    _publish_failure,
    _serve_prepared_session,
)
from kamerton_mojo.runner.session.source import authenticate_source
from kamerton_mojo.runner.session.transport import (
    SessionChannels,
    read_frame,
    write_all,
)
from kamerton_mojo.runner.train.train_preparation import (
    PreparedModelTrain,
    _admit_train_setup,
)
from kamerton_mojo.runner.types import EngineRequest, OutputDeclaration
from tests.max_gpu.native.max_gpu_native_artifact_support import (
    _NativeArtifactFixture,
)
from tests.ordinary.ordinary_cyclic_train_assertions_support import (
    prepare_test_train_artifacts,
)
from tests.ordinary.ordinary_cyclic_train_test_support import (
    CyclicTrainRecipe,
    ascii_bytes,
    build_cyclic_train_fixture,
    build_unrolled_train_fixture,
    cyclic_control_json,
)
from tests.ordinary.ordinary_forward_sequence_tests import _sequence_inputs
from tests.ordinary.ordinary_forward_tests import _request as _forward_request
from tests.runner.ordinary_session_delayed_pipe_support import (
    DelayedSessionResult,
    decode_child_wait_status,
    parse_fd_arg,
    require_clean_child_exit,
    run_delayed_session,
)
from tests.runner.ordinary_session_delayed_sync_support import (
    _DelayedSyncBackend,
    _DelayedSyncOptimizerOps,
)
from tests.runner.runner_dispatch_test_support import _parse


def _serve_delayed_train(
    mut ctx: _SessionContext,
    var admitted: AdmittedSessionInputs,
    *,
    entered_fd: Int32,
    release_fd: Int32,
) raises OperationFailure -> Int32:
    var admission = admitted.train_admission.take()
    var setup = _admit_train_setup(ctx.request, admitted.inputs, admission^)
    var model = setup.state.parameters._engine.model_configuration()
    var backend = _DelayedSyncBackend(
        model,
        setup.workload,
        entered_fd=entered_fd,
        release_fd=release_fd,
        hold_forward_sync=False,
    )
    var engine: ModelEngine[_DelayedSyncBackend]
    try:
        engine = ModelEngine[_DelayedSyncBackend](
            backend^, setup.state.parameters._engine, setup.workload
        )
    except error:
        return _publish_failure(ctx, model_trainer_failure(error))
    var trainer: ModelTrainer[_DelayedSyncOptimizerOps]
    try:
        trainer = ModelTrainer[_DelayedSyncOptimizerOps](
            engine^,
            _DelayedSyncOptimizerOps(),
            setup.state.parameters,
            setup.admission.value().configuration,
            setup.state.optimizer,
            setup.continuity,
        )
    except error:
        return _publish_failure(ctx, model_trainer_error(error))
    var prepared = PreparedModelTrain[_DelayedSyncOptimizerOps](
        trainer^, setup^, admitted.inputs
    )
    var op = TrainSessionOperation[_DelayedSyncOptimizerOps](
        prepared^, Optional[PrivateMaxGpuVisibilityMapping]()
    )
    return _serve_prepared_session(ctx, op^)


def _serve_delayed_forward(
    mut ctx: _SessionContext,
    var admitted: AdmittedSessionInputs,
    *,
    entered_fd: Int32,
    release_fd: Int32,
) raises OperationFailure -> Int32:
    var admission = _authenticate_forward_admission(
        ctx.request, admitted.inputs, ctx.opening.work_limit
    )
    var source = _capture_forward_source(admitted.inputs, admission)
    var model = admission.configuration.model_configuration()
    var workload = admission.configuration._workload.value()
    var backend = _DelayedSyncBackend(
        model,
        workload,
        entered_fd=entered_fd,
        release_fd=release_fd,
        hold_forward_sync=True,
    )
    var sequence = prepare_model_sequence_owner[_DelayedSyncBackend](
        backend^, admitted.inputs, source, admission^
    )
    var op = ForwardSessionOperation[_DelayedSyncBackend](
        sequence^, Optional[PrivateMaxGpuVisibilityMapping]()
    )
    return _serve_prepared_session(ctx, op^)


def _decode_opening_request(
    opening_bytes: List[UInt8],
) raises OperationFailure -> EngineRequest:
    try:
        return parse_request(opening_bytes)
    except error:
        raise OperationFailure(error.exit_code(), False, error.identifier())


def _digest_opening_request(
    request: EngineRequest,
) raises OperationFailure -> String:
    try:
        return _authenticate_request_identity(request).sha256()
    except error:
        raise OperationFailure(error.exit_code(), False, error.identifier())


def _run_delayed_child(
    *, mode: String, entered_fd: Int32, release_fd: Int32
) -> Int32:
    _ = external_call["alarm", UInt32](UInt32(60))
    try:
        var channels = SessionChannels()
        var directory = native_cwd()
        var report_path = absolute_path(directory, "outputs/report.json")
        require_contained(directory, report_path)
        var opening = parse_open(read_frame(channels.input))
        var request = _decode_opening_request(opening.request_bytes)
        var digest = _digest_opening_request(request)
        var policy = resolve_session_policy(request)
        var source = authenticate_source(directory)
        var writer = NativeArtifactWriter(directory, request.output_directory())
        var ctx = _SessionContext(
            channels^,
            opening^,
            request^,
            digest,
            source^,
            directory,
            report_path,
            writer^,
            policy,
        )
        var admitted = admit_session_inputs(
            ctx.request, ctx.directory, ctx.opening.work_limit
        )
        if mode == "train":
            return _serve_delayed_train(
                ctx, admitted^, entered_fd=entered_fd, release_fd=release_fd
            )
        return _serve_delayed_forward(
            ctx, admitted^, entered_fd=entered_fd, release_fd=release_fd
        )
    except error:
        try:
            write_all(Int32(3), ascii_bytes(error.message()))
        except _:
            pass
        return error.exit_code()


def _forward_session_fixture() raises -> _NativeArtifactFixture:
    var inputs = _sequence_inputs(
        '{"forward_count":2,"schema":"kamerton.forward-sequence-control/v1"}'
    )
    var request = _forward_request(False, "fp32", inputs)
    request._expected_outputs[0] = OutputDeclaration(
        "output",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
        "outputs/output.stpk",
    )
    var canonical_bytes: List[UInt8]
    try:
        canonical_bytes = _canonical_request_bytes(request)
    except _:
        raise Error("forward_session_fixture_encode_failed")
    var parsed = _parse(String(from_utf8=canonical_bytes))
    return _NativeArtifactFixture(parsed^, inputs^)


def _assert_delayed_run_and_finish(
    result: DelayedSessionResult,
    *,
    expected_steps: Int,
) raises:
    var count_text = String(expected_steps)
    assert_equal(result.exit_code, Int32(0), result.failure_message)
    assert_equal(result.held_sync_count, expected_steps)
    assert_equal(result.ack_premature, False)
    assert_equal(result.wrote_early, False)
    assert_equal(result.no_extra, True)
    assert_equal(
        result.ack_text,
        '{"completed_total_work":'
        + count_text
        + ',"completed_work":'
        + count_text
        + ',"kind":"completed","sequence":1,"session_id":"0123456789abcdef0123456789abcdef"}',
    )
    assert_equal(
        '"completed_total_work":' + count_text in result.finish_text, True
    )
    assert_equal('"kind":"finished"' in result.finish_text, True)


def test_should_hold_run_ack_until_completion_when_train_session_sync_is_delayed() raises:
    # Given: A cyclic K=2, L=3 train session holding final adopt_updated_masters sync per step.
    var cyclic = build_cyclic_train_fixture(
        "fp32",
        cyclic_control_json(3),
        2,
        CyclicTrainRecipe.adamw32_mse,
        ExecutionTarget.cpu(),
    )
    var unrolled = build_unrolled_train_fixture(
        "fp32", 2, 2, CyclicTrainRecipe.adamw32_mse, ExecutionTarget.cpu()
    )
    var expected = prepare_test_train_artifacts(
        unrolled.request, unrolled.inputs, ExecutionTarget.cpu()
    )
    # When: RUN(2) executes over real pipes while both step final sync barriers are held.
    var result = run_delayed_session(
        tag="train-hold",
        mode="train",
        fixture=cyclic,
        work_limit=3,
        run_count=2,
    )
    # Then: ACK stays pending across both held syncs, arrives after release, and outputs match.
    _assert_delayed_run_and_finish(result, expected_steps=2)
    var expected_outputs = expected.outputs()
    assert_equal(len(result.output_bytes), 4)
    for idx in range(4):
        assert_equal(
            result.output_bytes[idx],
            expected_outputs[idx].bytes(),
            "delayed_train_output_" + String(idx),
        )


def test_should_hold_run_ack_until_completion_when_forward_session_sync_is_delayed() raises:
    # Given: A 2-pass forward session holding final download_compute_bits_and_status sync per pass.
    var fixture = _forward_session_fixture()
    var expected_bytes: List[UInt8]
    try:
        var expected = prepare_forward_artifacts(
            fixture.request,
            fixture.inputs,
            target=Optional(ExecutionTarget.cpu()),
        )
        expected_bytes = expected.outputs()[0].bytes()
    except error:
        raise Error("forward_expected_failed:" + error.message())
    # When: RUN(2) executes over real pipes while both pass completion sync barriers are held.
    var result = run_delayed_session(
        tag="forward-hold",
        mode="forward",
        fixture=fixture,
        work_limit=2,
        run_count=2,
    )
    # Then: ACK stays pending across both held syncs, arrives after release, and output matches.
    _assert_delayed_run_and_finish(result, expected_steps=2)
    assert_equal(len(result.output_bytes), 1)
    assert_equal(result.output_bytes[0], expected_bytes)


def _assert_clean_exit_rejected(
    *,
    expected_pid: Int32,
    waited_pid: Int32,
    raw_status: Int32,
    expected_prefix: String,
) raises:
    var raised_message = String("")
    try:
        _ = require_clean_child_exit(
            expected_pid=expected_pid,
            waited_pid=waited_pid,
            raw_status=raw_status,
        )
    except error:
        raised_message = String(error)
    assert_equal(
        raised_message.startswith(expected_prefix),
        True,
        "unexpected_wait_rejection:" + raised_message,
    )


def test_should_reject_child_exit_when_wait_status_is_nonzero_or_signaled() raises:
    # Given: Representative waitpid return values and POSIX raw wait statuses.
    var pid = Int32(42)
    var rejected_cases: List[Tuple[Int32, Int32, String]] = [
        (pid, Int32(7 << 8), "delayed_child_nonzero_exit:7"),
        (pid, Int32(14), "delayed_child_signaled:signal=14"),
        (pid, Int32(9), "delayed_child_signaled:signal=9"),
        (pid, Int32(11), "delayed_child_signaled:signal=11"),
        (pid, Int32(11 | 0x80), "delayed_child_signaled:signal=11"),
        (pid, Int32((19 << 8) | 0x7F), "delayed_child_stopped_or_continued:"),
        (pid, Int32(0xFFFF), "delayed_child_stopped_or_continued:"),
        (pid, Int32(0x80), "delayed_child_invalid_wait_status:"),
        (Int32(-1), Int32(0), "delayed_child_waitpid_failed:"),
        (Int32(0), Int32(0), "delayed_child_waitpid_failed:"),
        (Int32(99), Int32(0), "delayed_child_waitpid_failed:"),
    ]
    # When: Normal exit statuses are decoded and non-clean statuses are checked.
    var zero_decoded = decode_child_wait_status(
        expected_pid=pid, waited_pid=pid, raw_status=Int32(0)
    )
    var clean_exit = require_clean_child_exit(
        expected_pid=pid, waited_pid=pid, raw_status=Int32(0)
    )
    var nonzero_decoded = decode_child_wait_status(
        expected_pid=pid, waited_pid=pid, raw_status=Int32(7 << 8)
    )
    # Then: Normal exit 0 passes; nonzero, signaled, stopped, and wait errors fail.
    assert_equal(zero_decoded, Int32(0))
    assert_equal(clean_exit, Int32(0))
    assert_equal(nonzero_decoded, Int32(7))
    for case_item in rejected_cases:
        _assert_clean_exit_rejected(
            expected_pid=pid,
            waited_pid=case_item[0],
            raw_status=case_item[1],
            expected_prefix=case_item[2],
        )


def main() raises:
    var args = argv()
    if len(args) == 5 and String(args[1]) == "--run-delayed-child":
        var entered_fd = parse_fd_arg(String(args[3]))
        var release_fd = parse_fd_arg(String(args[4]))
        exit(
            _run_delayed_child(
                mode=String(args[2]),
                entered_fd=entered_fd,
                release_fd=release_fd,
            )
        )
    TestSuite.discover_tests[__functions_in_module()]().run()
