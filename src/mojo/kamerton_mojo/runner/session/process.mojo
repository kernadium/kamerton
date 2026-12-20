"""One family session loop over generic SessionOperation and report-last publication."""

from std.sys import has_accelerator

from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.engine.cpu_compute_backend import CpuComputeBackend
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
)
from kamerton_mojo.runner.optimizer.cpu_optimizer_ops import CpuOptimizerOps
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerOutputPayload
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.native.native_paths import (
    absolute_path,
    apply_default_max_gpu_memory_manager_env,
    native_cwd,
    require_contained,
)
from kamerton_mojo.runner.native.native_publication import (
    NativeArtifactWriter,
    _UnregisteredCandidateCapabilities,
    _publish_native_operation,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _unimplemented,
    _usage,
)
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.runner.request.request_parsing import parse_request
from kamerton_mojo.runner.session.controls import (
    SessionOpen,
    SessionPolicy,
    SessionState,
    parse_command,
    parse_open,
    resolve_session_policy,
)
from kamerton_mojo.runner.session.prepared_operation import (
    AdmittedSessionInputs,
    ForwardSessionOperation,
    SessionOperation,
    TrainSessionOperation,
    admit_session_inputs,
    open_cpu_forward_session,
    open_cpu_train_session,
    open_gpu_forward_session,
    open_gpu_train_session,
)
from kamerton_mojo.runner.session.source import (
    authenticate_source,
    committed_report_reference,
)
from kamerton_mojo.runner.session.transport import (
    SessionChannels,
    read_frame,
    require_end,
    write_frame,
)
from kamerton_mojo.runner.snapshot.snapshot_json import canonical
from kamerton_mojo.runner.types import EngineRequest, RunnerJsonValue


@fieldwise_init
struct _SessionContext(Movable):
    var channels: SessionChannels
    var opening: SessionOpen
    var request: EngineRequest
    var digest: String
    var source: RunnerJsonValue
    var directory: String
    var report_path: String
    var writer: NativeArtifactWriter
    var policy: SessionPolicy


def _json_text(bytes: List[UInt8]) raises OperationFailure -> String:
    try:
        return String(from_utf8=bytes)
    except _:
        raise _io("session_response_encoding_failed")


def _publish_failure(
    mut ctx: _SessionContext,
    failure: OperationFailure,
) raises OperationFailure -> Int32:
    return _publish_native_operation(
        ctx.request,
        ctx.digest,
        ctx.report_path,
        ctx.writer,
        List[RunnerOutputPayload](),
        Optional[RunnerJsonValue](),
        Optional(failure),
        Optional[RunnerJsonValue](),
        _UnregisteredCandidateCapabilities(),
    )


def _serve_prepared_session[
    Op: SessionOperation
](mut ctx: _SessionContext, var prepared: Op,) raises OperationFailure -> Int32:
    var state = SessionState(ctx.opening, ctx.policy.prefix_policy)
    write_frame(
        ctx.channels.output,
        state.response(
            "ready",
            ',"initial_request_sha256":"'
            + ctx.digest
            + '","session_work_limit":'
            + String(ctx.opening.work_limit)
            + ',"source_binding":'
            + _json_text(canonical(ctx.source)),
        ),
    )
    return _serve_commands(ctx, state, prepared)


def _open_and_serve_forward[
    dtype: DType
](
    mut ctx: _SessionContext,
    var admitted: AdmittedSessionInputs,
) raises OperationFailure -> Int32:
    if admitted.target.is_cpu():
        var op: ForwardSessionOperation[CpuComputeBackend[dtype]]
        try:
            op = open_cpu_forward_session[dtype](
                ctx.request, admitted^, ctx.opening.work_limit
            )
        except error:
            return _publish_failure(ctx, error)
        return _serve_prepared_session(ctx, op^)
    comptime if has_accelerator():
        var gpu_op: ForwardSessionOperation[MaxGpuComputeBackend[dtype]]
        try:
            gpu_op = open_gpu_forward_session[dtype](
                ctx.request, admitted^, ctx.opening.work_limit
            )
        except error:
            return _publish_failure(ctx, error)
        return _serve_prepared_session(ctx, gpu_op^)
    else:
        return _publish_failure(
            ctx, _unimplemented("max_gpu_accelerator_unavailable")
        )


def _open_and_serve_train[
    dtype: DType
](
    mut ctx: _SessionContext,
    var admitted: AdmittedSessionInputs,
) raises OperationFailure -> Int32:
    if admitted.target.is_cpu():
        var op: TrainSessionOperation[CpuOptimizerOps[dtype]]
        try:
            op = open_cpu_train_session[dtype](ctx.request, admitted^)
        except error:
            return _publish_failure(ctx, error)
        return _serve_prepared_session(ctx, op^)
    comptime if has_accelerator():
        var gpu_op: TrainSessionOperation[MaxGpuOptimizerOps[dtype]]
        try:
            gpu_op = open_gpu_train_session[dtype](ctx.request, admitted^)
        except error:
            return _publish_failure(ctx, error)
        return _serve_prepared_session(ctx, gpu_op^)
    else:
        return _publish_failure(
            ctx, _unimplemented("max_gpu_accelerator_unavailable")
        )


def _dispatch_session_operation(
    mut ctx: _SessionContext, var admitted: AdmittedSessionInputs
) raises OperationFailure -> Int32:
    var compute = admitted.compute_dtype
    if ctx.request.verb() == "train":
        if compute == "bf16":
            return _open_and_serve_train[DType.bfloat16](ctx, admitted^)
        if compute == "fp32":
            return _open_and_serve_train[DType.float32](ctx, admitted^)
        return _publish_failure(
            ctx, _unimplemented("unsupported_session_compute_dtype")
        )
    if compute == "bf16":
        return _open_and_serve_forward[DType.bfloat16](ctx, admitted^)
    if compute == "fp32":
        return _open_and_serve_forward[DType.float32](ctx, admitted^)
    return _publish_failure(
        ctx, _unimplemented("unsupported_session_compute_dtype")
    )


def run_session(arguments: List[String]) raises OperationFailure -> Int32:
    apply_default_max_gpu_memory_manager_env()
    if (
        len(arguments) != 5
        or (arguments[1] != "forward" and arguments[1] != "train")
        or arguments[2] != "--session"
        or arguments[3] != "--report"
    ):
        raise _usage("invalid_session_invocation")
    var channels = SessionChannels()
    var directory = native_cwd()
    var report_path = absolute_path(directory, arguments[4])
    require_contained(directory, report_path)
    var opening = parse_open(read_frame(channels.input))
    var request: EngineRequest
    var digest: String
    try:
        request = parse_request(opening.request_bytes)
    except error:
        raise OperationFailure(error.exit_code(), False, error.identifier())
    try:
        digest = _authenticate_request_identity(request).sha256()
    except error:
        raise OperationFailure(error.exit_code(), False, error.identifier())
    if request.verb() != arguments[1]:
        raise _usage("session_request_verb_differs")
    var policy = resolve_session_policy(request)
    if UInt64(opening.work_limit) > policy.work_bound.maximum():
        raise _usage("session_open_schema_invalid")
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
    var admitted: AdmittedSessionInputs
    try:
        admitted = admit_session_inputs(
            ctx.request, ctx.directory, ctx.opening.work_limit
        )
    except error:
        return _publish_failure(ctx, error)
    return _dispatch_session_operation(ctx, admitted^)


def _serve_commands[
    Op: SessionOperation
](
    mut ctx: _SessionContext,
    mut state: SessionState,
    mut prepared: Op,
) raises OperationFailure -> Int32:
    while True:
        # No owner mutation or output publication occurs for invalid/truncated controls.
        var command = parse_command(
            read_frame(ctx.channels.input), ctx.policy.work_bound
        )
        state.accept(command)
        if command.kind == "empty":
            write_frame(ctx.channels.output, state.response("empty"))
        elif command.kind == "run":
            var completed: UInt64
            try:
                completed = prepared.run(ctx.request, command.count)
            except error:
                return _publish_failure(ctx, error)
            write_frame(ctx.channels.output, state.completed(completed))
        else:
            require_end(ctx.channels.input)
            var product: PreparedGraphArtifacts
            try:
                product = prepared.finish(ctx.request)
            except error:
                return _publish_failure(ctx, error)
            _ = _publish_native_operation(
                ctx.request,
                ctx.digest,
                ctx.report_path,
                ctx.writer,
                product.outputs(),
                product.provenance(),
                Optional[OperationFailure](),
                Optional[RunnerJsonValue](),
                _UnregisteredCandidateCapabilities(),
            )
            # A transport failure after commit never replaces the report.
            var report = committed_report_reference(
                ctx.directory, ctx.report_path
            )
            write_frame(
                ctx.channels.output,
                state.response(
                    "finished",
                    ',"completed_total_work":'
                    + String(state._completed)
                    + ',"report":'
                    + _json_text(report),
                ),
            )
            return 0
