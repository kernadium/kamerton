"""Standalone no-accelerator GPU refusal probes (direct guarded callers and wire contract)."""

from std.collections import List
from std.ffi import external_call
from std.sys import argv, has_accelerator
from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.initialization import InitializedEngine
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactWrite,
)
from kamerton_mojo.runner.canonical_json import _append_ascii
from kamerton_mojo.runner.device.route_selection import (
    PrivateMaxGpuDeviceSelection,
    admit_private_max_gpu_execution_shape,
)
from kamerton_mojo.runner.device.visibility_mapping import (
    PrivateMaxGpuVisibilityMapping,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.forward.forward_preparation import (
    _admit_authenticated_forward,
    _capture,
)
from kamerton_mojo.runner.forward.forward_request import ForwardAdmission
from kamerton_mojo.runner.forward.forward_sequence_preparation import (
    prepare_forward_sequence,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.native.native_publication import NativeArtifactWriter
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.runner.session.controls import (
    SessionOpen,
    resolve_session_policy,
)
from kamerton_mojo.runner.session.prepared_operation import (
    AdmittedSessionInputs,
)
from kamerton_mojo.runner.session.process import (
    _SessionContext,
    _open_and_serve_forward,
    _open_and_serve_train,
)
from kamerton_mojo.runner.session.transport import SessionChannels
from kamerton_mojo.runner.snapshot.snapshot_json import field, text
from kamerton_mojo.runner.tensor_artifacts import _payload as _captured_payload
from kamerton_mojo.runner.train.train_preparation import prepare_train_artifacts
from kamerton_mojo.runner.train.train_request import TrainAdmission
from kamerton_mojo.runner.types import EngineRequest, RunnerJsonValue
from tests.dtype_conversion.dtype_conversion_support import _numeric_data_type
from tests.max_gpu.native.max_gpu_native_train_support import (
    _native_train_fixture,
)
from tests.native.native_process_support import (
    _context,
    _directory,
    _process,
    _report,
    _request_bytes,
    _write_fixture,
)
from tests.ordinary.ordinary_cyclic_train_pipe_support import (
    _source_binding_bytes,
)
from tests.ordinary.ordinary_forward_sequence_tests import _sequence_inputs
from tests.ordinary.ordinary_forward_tests import _request
from tests.native.gpu_request_fixture_support import _as_gpu_request
from tests.runner.runner_dispatch_test_support import _parse
from tests.runner.runner_snapshot_producer_identity_tests import _value

comptime _UNAVAILABLE = "max_gpu_accelerator_unavailable"
comptime _UNIMPLEMENTED_CODE = "operation_not_implemented"


def _require_no_accelerator():
    comptime assert (
        not has_accelerator()
    ), "no_accelerator_gpu_refusal_tests requires has_accelerator() == False"


def _selected_gpu_target() -> ExecutionTarget:
    return ExecutionTarget.max_gpu(
        Optional(PrivateMaxGpuDeviceSelection(0, "hip", True, False))
    )


def _admit_forward_or_error(
    request: EngineRequest, inputs: List[RunnerInputPayload]
) raises -> ForwardAdmission:
    try:
        return _admit_authenticated_forward(request, inputs)
    except error:
        raise Error("forward_admission_refused:" + error.message())


def _capture_engine_or_error(
    admission: ForwardAdmission, inputs: List[RunnerInputPayload]
) raises -> InitializedEngine:
    try:
        return _capture(
            admission.configuration.model_configuration(),
            _captured_payload(inputs, "parameters"),
        )
    except error:
        raise Error("forward_capture_refused:" + error.message())


def _framed_open_bytes(
    request: EngineRequest, work_limit: Int
) raises -> List[UInt8]:
    var request_text = String(from_utf8=_request_bytes(request))
    var body_text = (
        '{"kind":"open","request":'
        + request_text
        + ',"sequence":0,"session_id":"0123456789abcdef0123456789abcdef","session_work_limit":'
        + String(work_limit)
        + "}"
    )
    var body = List[UInt8]()
    _append_ascii(body, body_text)
    var count = UInt32(len(body))
    var framed: List[UInt8] = [
        UInt8(count >> 24),
        UInt8(count >> 16),
        UInt8(count >> 8),
        UInt8(count),
    ]
    for byte in body:
        framed.append(byte)
    return framed^


def _assert_wire_unavailable(report_path: String, label: String) raises:
    var parsed = _report(report_path)
    assert_equal(parsed.exit_code, Int32(1), label + ":exit")
    var reason_code: String
    var message: String
    try:
        reason_code = text(field(parsed.protocol_error, "reason_code"))
        message = text(field(parsed.protocol_error, "message"))
    except _:
        raise Error("malformed_failure_report:" + label)
    assert_equal(reason_code, _UNIMPLEMENTED_CODE, label + ":reason")
    assert_equal(message, _UNAVAILABLE, label + ":message")


def _session_process(
    var binary: String,
    var verb: String,
    var report: String,
    var working_directory: String,
    var source_binding_ref: String,
    framed_open: List[UInt8],
) raises -> Tuple[Int32, UInt32]:
    var argv_ptrs: List[Int] = [
        Int(binary.as_c_string_span().ptr()),
        Int(verb.as_c_string_span().ptr()),
        Int(report.as_c_string_span().ptr()),
        Int(working_directory.as_c_string_span().ptr()),
        Int(source_binding_ref.as_c_string_span().ptr()),
    ]
    var result = external_call["kamerton_mojo_test_session_process", UInt64](
        argv_ptrs.unsafe_ptr(),
        framed_open.unsafe_ptr(),
        UInt(len(framed_open)),
    )
    _ = (
        binary.byte_length()
        + verb.byte_length()
        + report.byte_length()
        + working_directory.byte_length()
        + source_binding_ref.byte_length()
    )
    if result == UInt64.MAX:
        raise Error("session_process_failed_or_timed_out:" + verb)
    return (Int32(result >> 32), UInt32(result & UInt64(UInt32.MAX)))


def _stage_binary_fixture(
    directory: String,
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    binding_bytes: List[UInt8],
) raises:
    _directory(directory + "/outputs")
    var writes = List[ArtifactWrite]()
    for index in range(len(inputs)):
        writes.append(
            ArtifactWrite(
                inputs[index].reference().path(),
                inputs[index].bytes(),
                False,
            )
        )
    writes.append(ArtifactWrite("request.json", _request_bytes(request), False))
    writes.append(
        ArtifactWrite("source-binding.json", binding_bytes.copy(), True)
    )
    _write_fixture(directory, writes^)


def _exec_direct_session_body[
    dtype: DType,
    is_train: Bool,
](
    directory: String,
    report_path: String,
    request: EngineRequest,
    dtype_name: String,
) -> Int32:
    var req_bytes: List[UInt8]
    var digest: String
    var raw_source: RunnerJsonValue
    try:
        req_bytes = _request_bytes(request)
        raw_source = _value("{}")
    except _:
        return Int32(124)
    try:
        digest = _authenticate_request_identity(request).sha256()
    except _:
        return Int32(125)
    try:
        var channels = SessionChannels()
        var opening = SessionOpen(
            req_bytes^,
            String("0123456789abcdef0123456789abcdef"),
            2,
        )
        var writer = NativeArtifactWriter(directory, directory + "/outputs")
        var policy = resolve_session_policy(request)
        var ctx = _SessionContext(
            channels^,
            opening^,
            request.copy(),
            digest,
            raw_source^,
            directory,
            report_path,
            writer^,
            policy,
        )
        var admitted = AdmittedSessionInputs(
            List[RunnerInputPayload](),
            _selected_gpu_target(),
            Optional[PrivateMaxGpuVisibilityMapping](),
            dtype_name,
            Optional[TrainAdmission](),
        )
        comptime if is_train:
            return _open_and_serve_train[dtype](ctx, admitted^)
        return _open_and_serve_forward[dtype](ctx, admitted^)
    except _:
        return Int32(126)


def _run_direct_session_child[
    dtype: DType,
    is_train: Bool,
](
    directory: String, request: EngineRequest, dtype_name: String
) raises -> Tuple[Int32, UInt32]:
    _directory(directory + "/outputs")
    var report_path = directory + "/outputs/report.json"
    var in_pipe: List[Int32] = [Int32(-1), Int32(-1)]
    var out_pipe: List[Int32] = [Int32(-1), Int32(-1)]
    if external_call["pipe", Int32](in_pipe.unsafe_ptr()) != 0:
        raise Error("direct_session_in_pipe_failed")
    if external_call["pipe", Int32](out_pipe.unsafe_ptr()) != 0:
        _ = external_call["kamerton_mojo_fs_close", Int32](in_pipe[0])
        _ = external_call["kamerton_mojo_fs_close", Int32](in_pipe[1])
        raise Error("direct_session_out_pipe_failed")
    var child = external_call["fork", Int32]()
    if child < 0:
        raise Error("direct_session_fork_failed")
    if child == 0:
        _ = external_call["kamerton_mojo_fs_close", Int32](in_pipe[1])
        _ = external_call["kamerton_mojo_fs_close", Int32](out_pipe[0])
        if (
            external_call["dup2", Int32](in_pipe[0], Int32(0)) < 0
            or external_call["dup2", Int32](out_pipe[1], Int32(1)) < 0
        ):
            external_call["_exit", NoneType](Int32(127))
        _ = external_call["kamerton_mojo_fs_close", Int32](in_pipe[0])
        _ = external_call["kamerton_mojo_fs_close", Int32](out_pipe[1])
        var code = _exec_direct_session_body[dtype, is_train](
            directory, report_path, request, dtype_name
        )
        external_call["_exit", NoneType](code)
    _ = external_call["kamerton_mojo_fs_close", Int32](in_pipe[0])
    _ = external_call["kamerton_mojo_fs_close", Int32](in_pipe[1])
    _ = external_call["kamerton_mojo_fs_close", Int32](out_pipe[1])
    var pair: List[Int32] = [out_pipe[0], child]
    var waited = external_call["kamerton_mojo_test_wait_bounded_pipe", UInt64](
        pair.unsafe_ptr()
    )
    if waited == UInt64.MAX:
        raise Error("direct_session_child_failed_or_timed_out")
    return (
        Int32(waited >> 32),
        UInt32(waited & UInt64(UInt32.MAX)),
    )


def test_should_refuse_direct_gpu_one_shot_train_when_no_accelerator() raises:
    _require_no_accelerator()
    # Given: Authenticated one-shot GPU train fixtures in bf16 and fp32.
    var dtypes: List[String] = ["bf16", "fp32"]
    for compute in dtypes:
        var fixture = _native_train_fixture(compute, False, False)
        var request = _as_gpu_request(fixture.request.copy(), compute)
        var refused = False
        var exit_code = Int32(0)
        var is_unimplemented = False
        var message = String("")
        # When: prepare_train_artifacts invokes _dispatch_train_dtype directly on GPU target.
        try:
            _ = prepare_train_artifacts(
                request,
                fixture.inputs,
                Optional(_selected_gpu_target()),
            )
        except error:
            refused = True
            exit_code = error.exit_code()
            is_unimplemented = error.is_unimplemented()
            message = error.message()
        # Then: Exact max_gpu_accelerator_unavailable refusal is returned.
        assert_equal(refused, True, "direct_train:" + compute)
        assert_equal(exit_code, Int32(1), "direct_train_exit:" + compute)
        assert_equal(
            is_unimplemented, True, "direct_train_unimplemented:" + compute
        )
        assert_equal(message, _UNAVAILABLE, "direct_train_msg:" + compute)


def test_should_refuse_direct_gpu_forward_sequence_and_keep_dtype_error_when_no_accelerator() raises:
    _require_no_accelerator()
    # Given: Valid GPU forward-sequence requests in bf16 and fp32 plus an invalid fp16 compute dtype.
    var dtypes: List[String] = ["bf16", "fp32"]
    for compute in dtypes:
        var inputs = _sequence_inputs()
        var request = _as_gpu_request(_request(False, compute, inputs), compute)
        var admission = _admit_forward_or_error(request, inputs)
        var engine = _capture_engine_or_error(admission, inputs)
        var refused = False
        var exit_code = Int32(0)
        var is_unimplemented = False
        var message = String("")
        # When: prepare_forward_sequence runs directly with ExecutionTarget.max_gpu().
        try:
            _ = prepare_forward_sequence(
                _selected_gpu_target(),
                request,
                inputs,
                engine^,
                admission^,
            )
        except error:
            refused = True
            exit_code = error.exit_code()
            is_unimplemented = error.is_unimplemented()
            message = error.message()
        # Then: Exact max_gpu_accelerator_unavailable refusal is returned for both dtypes.
        assert_equal(refused, True, "direct_fwd:" + compute)
        assert_equal(exit_code, Int32(1), "direct_fwd_exit:" + compute)
        assert_equal(
            is_unimplemented, True, "direct_fwd_unimplemented:" + compute
        )
        assert_equal(message, _UNAVAILABLE, "direct_fwd_msg:" + compute)

    # Invalid compute dtype must still return unsupported_forward_compute_dtype before the GPU guard.
    var bad_inputs = _sequence_inputs()
    var bad_request = _as_gpu_request(
        _request(False, "fp32", bad_inputs), "fp32"
    )
    var bad_admission = _admit_forward_or_error(bad_request, bad_inputs)
    var bad_engine = _capture_engine_or_error(bad_admission, bad_inputs)
    bad_admission.configuration._execution._compute_data_type = (
        _numeric_data_type("fp16")
    )
    var bad_message = String("")
    try:
        _ = prepare_forward_sequence(
            _selected_gpu_target(),
            bad_request,
            bad_inputs,
            bad_engine^,
            bad_admission^,
        )
    except error:
        bad_message = error.message()
    assert_equal(
        bad_message,
        "unsupported_forward_compute_dtype",
        "direct_fwd_invalid_dtype",
    )


def test_should_refuse_direct_gpu_sessions_before_ready_when_no_accelerator() raises:
    _require_no_accelerator()
    # Given: Valid GPU forward and train session requests with admitted GPU inputs.
    var context = _context()
    var fwd_inputs = _sequence_inputs()
    var fwd_bf16 = _as_gpu_request(_request(False, "bf16", fwd_inputs), "bf16")
    var fwd_fp32 = _as_gpu_request(_request(False, "fp32", fwd_inputs), "fp32")
    var train_bf16 = _as_gpu_request(
        _native_train_fixture("bf16", False, False).request.copy(), "bf16"
    )
    var train_fp32 = _as_gpu_request(
        _native_train_fixture("fp32", False, False).request.copy(), "fp32"
    )
    var d_fb = context[1] + "/direct-session-fwd-bf16"
    var d_ff = context[1] + "/direct-session-fwd-fp32"
    var d_tb = context[1] + "/direct-session-train-bf16"
    var d_tf = context[1] + "/direct-session-train-fp32"
    # When: Direct _open_and_serve_forward and _open_and_serve_train run for both dtypes.
    var r_fb = _run_direct_session_child[DType.bfloat16, False](
        d_fb, fwd_bf16, "bf16"
    )
    var r_ff = _run_direct_session_child[DType.float32, False](
        d_ff, fwd_fp32, "fp32"
    )
    var r_tb = _run_direct_session_child[DType.bfloat16, True](
        d_tb, train_bf16, "bf16"
    )
    var r_tf = _run_direct_session_child[DType.float32, True](
        d_tf, train_fp32, "fp32"
    )
    # Then: Every session exits 1 with zero stdout bytes (no READY) and wire unavailable error.
    for pair_idx in range(4):
        var res = r_fb if pair_idx == 0 else (
            r_ff if pair_idx == 1 else (r_tb if pair_idx == 2 else r_tf)
        )
        var d_path = d_fb if pair_idx == 0 else (
            d_ff if pair_idx == 1 else (d_tb if pair_idx == 2 else d_tf)
        )
        assert_equal(res[1], UInt32(0), d_path + ":no_ready_frame")
        assert_equal(res[0], Int32(1), d_path + ":exit")
        _assert_wire_unavailable(d_path + "/outputs/report.json", d_path)


def test_should_refuse_binary_gpu_capabilities_and_forward_when_no_accelerator() raises:
    _require_no_accelerator()
    # Given: Real standalone binary, authenticated source binding, and admitted GPU requests.
    var context = _context()
    var binding = _source_binding_bytes()
    var cap_dir = context[1] + "/bin-capabilities"
    _directory(cap_dir + "/outputs")
    var cap_req = _parse(
        '{"allow_substitution":false,"configuration":{},"contract_id":"kamerton:engine_protocol:1.0",'
        + '"expected_outputs":[{"contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json",'
        + '"name":"capability_evidence","path":"outputs/capability.json"}],"inputs":[],"output_directory":"outputs",'
        + '"request_id":"no-accel-gpu-capabilities","requested_execution":{"accumulation_dtype":"fp32",'
        + '"backend_id":"gpu_max","compute_dtype":"bf16","configuration_id":"mojo_gpu_max_bf16",'
        + '"device_id":"hip_gpu0","engine_id":"mojo","master_dtype":"fp32","materialization_permission":"forbid",'
        + '"provider_id":"project_owned_max","storage_dtype":"bf16","target_id":"gpu"},"verb":"capabilities"}'
    )
    try:
        admit_private_max_gpu_execution_shape(cap_req.requested_execution())
    except error:
        raise Error("cap_gpu_route_refused:" + error.message())
    var cap_writes = List[ArtifactWrite]()
    cap_writes.append(
        ArtifactWrite("request.json", _request_bytes(cap_req), True)
    )
    _write_fixture(cap_dir, cap_writes^)
    var cap_report = cap_dir + "/outputs/report.json"
    # When: Standalone binary handles GPU capabilities, one-shot forward, and forward --session.
    var cap_exit = _process(
        context[0], "capabilities", cap_dir + "/request.json", cap_report
    )
    # Then: Capabilities, one-shot forward, and authenticated forward --session refuse cleanly.
    assert_equal(cap_exit, Int32(1), "bin_capabilities:exit")
    _assert_wire_unavailable(cap_report, "bin_capabilities")
    var dtypes: List[String] = ["bf16", "fp32"]
    for compute in dtypes:
        var fwd_dir = context[1] + "/bin-forward-" + compute
        var inputs = _sequence_inputs()
        var req = _as_gpu_request(
            _request(False, compute, inputs), compute, True
        )
        _stage_binary_fixture(fwd_dir, req, inputs, binding.bytes)
        var fwd_report = fwd_dir + "/outputs/report.json"
        var fwd_exit = _process(
            context[0], "forward", fwd_dir + "/request.json", fwd_report
        )
        assert_equal(fwd_exit, Int32(1), "bin_forward:" + compute)
        _assert_wire_unavailable(fwd_report, "bin_forward:" + compute)
        var framed = _framed_open_bytes(req, 5)
        var outcome = _session_process(
            context[0],
            "forward",
            "outputs/session-report.json",
            fwd_dir,
            binding.env_ref,
            framed,
        )
        assert_equal(outcome[0], Int32(1), "bin_fwd_session:exit:" + compute)
        assert_equal(
            outcome[1], UInt32(0), "bin_fwd_session:no_ready:" + compute
        )
        _assert_wire_unavailable(
            fwd_dir + "/outputs/session-report.json",
            "bin_fwd_session:" + compute,
        )


def test_should_refuse_binary_gpu_train_and_session_when_no_accelerator() raises:
    _require_no_accelerator()
    # Given: Real standalone binary, authenticated source binding, and admitted GPU train fixtures.
    var context = _context()
    var binding = _source_binding_bytes()
    var dtypes: List[String] = ["bf16", "fp32"]
    for compute in dtypes:
        var train_dir = context[1] + "/bin-train-" + compute
        var train_fix = _native_train_fixture(compute, False, False)
        var train_req = _as_gpu_request(train_fix.request.copy(), compute)
        _stage_binary_fixture(
            train_dir, train_req, train_fix.inputs, binding.bytes
        )
        var train_report = train_dir + "/outputs/report.json"
        var train_framed = _framed_open_bytes(train_req, 2)
        # When: Standalone binary runs GPU one-shot train and authenticated train --session.
        var train_exit = _process(
            context[0], "train", train_dir + "/request.json", train_report
        )
        var train_outcome = _session_process(
            context[0],
            "train",
            "outputs/session-report.json",
            train_dir,
            binding.env_ref,
            train_framed,
        )
        # Then: Both refuse with exit 1, zero READY stdout bytes, and wire unavailable contract.
        assert_equal(train_exit, Int32(1), "bin_train:exit:" + compute)
        _assert_wire_unavailable(train_report, "bin_train:" + compute)
        assert_equal(
            train_outcome[0], Int32(1), "bin_train_session:exit:" + compute
        )
        assert_equal(
            train_outcome[1], UInt32(0), "bin_train_session:no_ready:" + compute
        )
        _assert_wire_unavailable(
            train_dir + "/outputs/session-report.json",
            "bin_train_session:" + compute,
        )


def main() raises:
    _require_no_accelerator()
    var arguments = argv()
    var framework_arguments = List[type_of(arguments[0])]()
    framework_arguments.append(arguments[0])
    for index in range(4, len(arguments)):
        framework_arguments.append(arguments[index])
    TestSuite.discover_tests[__functions_in_module()](
        cli_args=framework_arguments^
    ).run()
