"""Cyclic train-session staging, report encoding, and parity assertions for CPU and MAX GPU."""

from std.collections import List
from std.ffi import external_call
from std.testing import assert_equal

from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerOps,
)
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactWrite,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.native.native_paths import native_cwd
from kamerton_mojo.runner.operation_failure import OperationFailure
from kamerton_mojo.runner.optimizer.cpu_optimizer_ops import CpuOptimizerOps
from kamerton_mojo.runner.optimizer.model_trainer import model_trainer_failure
from kamerton_mojo.runner.parameter.parameter_producer_admission import (
    admit_parameter_producer,
)
from kamerton_mojo.runner.report.report_parsing import (
    _ParsedReport,
    _parse_canonical_report,
)
from kamerton_mojo.runner.report.report_production import encode_success_report
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.runner.session.prepared_operation import (
    AdmittedSessionInputs,
    TrainSessionOperation,
    admit_session_inputs,
    open_cpu_train_session,
    open_gpu_train_session,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    field,
    text,
)
from kamerton_mojo.runner.train.train_preparation import prepare_train_artifacts
from kamerton_mojo.runner.train.train_request import ordinal_text
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    RunnerJsonValue,
)
from tests.max_gpu.native.max_gpu_native_artifact_support import (
    _NativeArtifactFixture,
)
from tests.native.native_process_support import _directory, _write_fixture
from tests.optimizer.state.optimizer_state_load_support import _hash


def _cleanup_staged_inputs(directory: String, paths: List[String]):
    for path in paths:
        var copy = path
        _ = external_call["unlink", Int32](copy.as_c_string_span().ptr())
    var dir_copy = directory
    _ = external_call["rmdir", Int32](dir_copy.as_c_string_span().ptr())


def admit_staged_session_inputs(
    tag: String,
    fixture: _NativeArtifactFixture,
    work_limit: Int,
) raises OperationFailure -> AdmittedSessionInputs:
    """Stage fixture inputs in build/mojo, invoke shipping admit_session_inputs, and clean up."""
    var pid = external_call["getpid", Int32]()
    var cwd = native_cwd()
    var directory = cwd + "/build/mojo/cyclic-open-" + String(pid) + "-" + tag
    var paths = List[String]()
    try:
        _directory(directory)
        var writes = List[ArtifactWrite]()
        for idx in range(len(fixture.inputs)):
            var reference = fixture.inputs[idx].reference()
            var is_last = idx == len(fixture.inputs) - 1
            writes.append(
                ArtifactWrite(
                    reference.path(), fixture.inputs[idx].bytes(), is_last
                )
            )
            paths.append(directory + "/" + reference.path())
        _write_fixture(directory, writes^)
    except _:
        _cleanup_staged_inputs(directory, paths)
        raise OperationFailure(4, False, "cyclic_stage_write_failed")
    try:
        var admitted = admit_session_inputs(
            fixture.request,
            directory,
            work_limit,
        )
        _cleanup_staged_inputs(directory, paths)
        return admitted^
    except error:
        _cleanup_staged_inputs(directory, paths)
        raise error


def open_staged_cpu_train_session[
    dtype: DType
](
    tag: String,
    fixture: _NativeArtifactFixture,
    work_limit: Int,
) raises OperationFailure -> TrainSessionOperation[CpuOptimizerOps[dtype]]:
    """Open a CPU cyclic train session through shipping admit_session_inputs + open_cpu_train_session."""
    var admitted = admit_staged_session_inputs(tag, fixture, work_limit)
    return open_cpu_train_session[dtype](fixture.request, admitted^)


def open_staged_gpu_train_session[
    dtype: DType
](
    tag: String,
    fixture: _NativeArtifactFixture,
    work_limit: Int,
) raises OperationFailure -> TrainSessionOperation[MaxGpuOptimizerOps[dtype]]:
    """Open a MAX GPU cyclic train session through shipping admit_session_inputs + open_gpu_train_session."""
    var admitted = admit_staged_session_inputs(tag, fixture, work_limit)
    return open_gpu_train_session[dtype](fixture.request, admitted^)


def exercise_staged_cyclic_session[
    Ops: ModelOptimizerOps
](
    mut session: TrainSessionOperation[Ops],
    cyclic_request: EngineRequest,
    expected: PreparedGraphArtifacts,
    first_chunk: Int,
    second_chunk: Int,
    tag: String,
) raises:
    """Run two chunks, check post-run update count and generation advance before finish, and verify parity."""
    var total_steps = first_chunk + second_chunk
    var first_done: UInt64
    var mid_host_count: UInt64
    var mid_observed_count: UInt64
    var mid_gen_advanced: Bool
    var total_done: UInt64
    var actual: PreparedGraphArtifacts
    try:
        var initial_gen = session._train._trainer.parameter_generation_id()
        first_done = session.run(cyclic_request, first_chunk)
        mid_host_count = session._train._trainer.current_update_count()
        try:
            mid_observed_count = session._train._trainer._observe_update_count()
        except error:
            raise model_trainer_failure(error)
        mid_gen_advanced = (
            session._train._trainer.parameter_generation_id() != initial_gen
        )
        total_done = session.run(cyclic_request, second_chunk)
        actual = session.finish(cyclic_request)
    except error:
        raise Error(tag + ":failed:" + error.message())
    assert_equal(first_done, UInt64(first_chunk), tag)
    assert_equal(mid_host_count, UInt64(first_chunk), tag)
    assert_equal(mid_observed_count, UInt64(first_chunk), tag)
    assert_equal(mid_gen_advanced, True, tag)
    assert_equal(total_done, UInt64(total_steps), tag)
    assert_cyclic_matches_unrolled(
        cyclic_request,
        actual,
        expected,
        total_steps,
        (total_steps - 1) % 2,
        tag,
    )


def parse_test_report(bytes: List[UInt8]) raises -> _ParsedReport:
    try:
        return _parse_canonical_report(bytes)
    except error:
        raise Error("test_report_parse_failed:" + error.identifier())


def prepare_test_train_artifacts(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    target: ExecutionTarget,
) raises -> PreparedGraphArtifacts:
    try:
        return prepare_train_artifacts(request, inputs, Optional(target))
    except error:
        raise Error("test_train_prepare_failed:" + error.message())


def admit_test_producer(inputs: List[RunnerInputPayload]) raises -> UInt64:
    try:
        return admit_parameter_producer(inputs).update_count.value()
    except error:
        raise Error("test_producer_admit_failed:" + error.message())


def report_error_message(bytes: List[UInt8]) raises -> String:
    var report = parse_test_report(bytes)
    try:
        return text(field(report.protocol_error, "message"))
    except error:
        raise Error("test_report_error_message_failed:" + error.message())


def build_cyclic_report_bytes(
    request: EngineRequest,
    artifacts: PreparedGraphArtifacts,
) raises -> List[UInt8]:
    """Encode an authenticated success EngineReport using the production encoder."""
    try:
        var req_sha = _authenticate_request_identity(request).sha256()
        return encode_success_report(
            request,
            req_sha,
            artifacts.outputs(),
            artifacts.provenance(),
            Optional[RunnerJsonValue](),
        )
    except error:
        raise Error("cyclic_report_encode_failed:" + error.identifier())


def make_producer_check_inputs(
    next_parameters_bytes: List[UInt8],
    report_bytes: List[UInt8],
) raises -> List[RunnerInputPayload]:
    """Build the two-artifact authority input list for admit_parameter_producer."""
    var out = List[RunnerInputPayload]()
    out.append(
        RunnerInputPayload(
            ArtifactReference(
                "parameters",
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "outputs/next_parameters.bin",
                String(len(next_parameters_bytes)),
                _hash(next_parameters_bytes),
            ),
            next_parameters_bytes.copy(),
        )
    )
    out.append(
        RunnerInputPayload(
            ArtifactReference(
                "parameter_state_report",
                "kamerton:engine_protocol:1.0",
                "application/json",
                "outputs/report.json",
                String(len(report_bytes)),
                _hash(report_bytes),
            ),
            report_bytes.copy(),
        )
    )
    return out^


def _assert_cyclic_provenance(
    cyclic: PreparedGraphArtifacts,
    unrolled: PreparedGraphArtifacts,
    expected_completed: Int,
    expected_pair_ordinal: Int,
    tag: String,
) raises -> String:
    var cyclic_prov = cyclic.provenance().value().copy()
    var unrolled_prov = unrolled.provenance().value().copy()
    var c_steps: List[RunnerJsonValue]
    var u_steps: List[RunnerJsonValue]
    var c_before_gen: String
    var c_after_gen: String
    var c_after_count: String
    var c_step_ord: String
    var c_step_in: String
    var u_last_step_in: String
    var c_step_out: String
    var c_input_name: String
    var c_target_name: String
    var c_loss: List[UInt8]
    var u_loss: List[UInt8]
    try:
        c_steps = array(field(cyclic_prov, "train_steps"))
        u_steps = array(field(unrolled_prov, "train_steps"))
        var c_update = field(cyclic_prov, "update_evidence")
        c_before_gen = text(
            field(field(c_update, "before"), "parameter_generation_id")
        )
        c_after_gen = text(
            field(field(c_update, "after"), "parameter_generation_id")
        )
        c_after_count = text(field(field(c_update, "after"), "update_count"))
        c_step_ord = text(field(c_steps[0], "step_ordinal"))
        c_step_in = text(field(c_steps[0], "incoming_parameter_generation_id"))
        u_last_step_in = text(
            field(u_steps[len(u_steps) - 1], "incoming_parameter_generation_id")
        )
        c_step_out = text(field(c_steps[0], "outgoing_parameter_generation_id"))
        c_input_name = text(
            field(field(c_steps[0], "input_artifact_identity"), "name")
        )
        c_target_name = text(
            field(field(c_steps[0], "target_artifact_identity"), "name")
        )
        c_loss = canonical(field(c_steps[0], "loss"))
        u_loss = canonical(field(u_steps[len(u_steps) - 1], "loss"))
    except error:
        raise Error(tag + ":provenance_parse_failed:" + error.message())
    var expected_ord = ordinal_text(expected_pair_ordinal)
    assert_equal(len(c_steps), 1, tag)
    assert_equal(len(u_steps), expected_completed, tag)
    assert_equal(c_after_count, String(expected_completed), tag)
    assert_equal(c_step_ord, expected_ord, tag)
    assert_equal(c_input_name, "step_" + expected_ord + "_input", tag)
    assert_equal(c_target_name, "step_" + expected_ord + "_target", tag)
    assert_equal(c_step_out, c_after_gen, tag)
    assert_equal(c_step_in, u_last_step_in, tag)
    assert_equal(c_step_in == c_before_gen, expected_completed == 1, tag)
    assert_equal(c_loss, u_loss, tag)
    return c_after_gen


def assert_cyclic_matches_unrolled(
    cyclic_request: EngineRequest,
    cyclic: PreparedGraphArtifacts,
    unrolled: PreparedGraphArtifacts,
    expected_completed: Int,
    expected_pair_ordinal: Int,
    tag: String,
) raises:
    """Assert bit-exact checkpoint, generation, final loss, and producer admission."""
    var actual_outputs = cyclic.outputs()
    var expected_outputs = unrolled.outputs()
    assert_equal(len(actual_outputs), 4, tag)
    assert_equal(len(expected_outputs), 4, tag)
    for idx in range(4):
        assert_equal(
            actual_outputs[idx].bytes(),
            expected_outputs[idx].bytes(),
            tag + ":output:" + String(idx),
        )
    var c_after_gen = _assert_cyclic_provenance(
        cyclic, unrolled, expected_completed, expected_pair_ordinal, tag
    )
    var report_bytes = build_cyclic_report_bytes(cyclic_request, cyclic)
    var check_inputs = make_producer_check_inputs(
        actual_outputs[0].bytes(), report_bytes
    )
    var admitted_count: UInt64
    var admitted_gen: String
    try:
        var admitted = admit_parameter_producer(check_inputs)
        admitted_count = admitted.update_count.value()
        admitted_gen = admitted.generation
    except error:
        raise Error(tag + ":producer_admission_failed:" + error.message())
    assert_equal(admitted_count, UInt64(expected_completed), tag)
    assert_equal(admitted_gen, c_after_gen, tag)
