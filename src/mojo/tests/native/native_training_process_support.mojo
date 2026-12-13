"""Native atomic training fixture, complete outputs and independent API comparisons."""

from std.collections import (
    List,
)
from std.testing import (
    assert_equal,
)
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactWrite,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerOutputPayload,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
)
from kamerton_mojo.runner.native.native_files import (
    read_file,
)
from kamerton_mojo.runner.request.request_parsing import (
    _TokenCursor,
)
from kamerton_mojo.runner.report.report_parsing import (
    _ParsedReport,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
    RunnerJsonTokenKind,
    RunnerJsonValue,
)
from tests.graph.graph_forward_support import (
    _workload,
)
from tests.runner.runner_graph_snapshot_tests import (
    _canonical,
    _field,
)
from tests.byte_support import _bytes
from tests.ordinary.ordinary_initialization_tests import (
    _configuration as _initial_configuration,
)
from tests.runner.runner_snapshot_producer_identity_tests import (
    _value,
)
from kamerton_mojo.configuration import (
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.validation import (
    _validate_configuration_records,
)
from kamerton_mojo.configuration.serialization import (
    serialize_configuration,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    admit_mojo_snapshot_producer,
)
from kamerton_mojo.runner.train.training_step_preparation import (
    prepare_training_step_artifacts,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    text,
)
from tests.optimizer.state.optimizer_state_load_support import (
    _hash,
)
from tests.tensor_view_support import _contiguous, _data_type
from tests.runner.runner_dispatch_test_support import (
    _append_output_declarations,
    _parse,
)
from tests.runner.runner_tensor_artifacts_tests import (
    _encode,
)
from tests.native import native_process_support as process
from tests.native.native_initialization_support import (
    _init_fixture,
)
from tests.native.native_graph_support import (
    _assert_actual_snapshot,
)


def _append_initial_training_artifacts(
    mut request: EngineRequest,
    mut writes: List[ArtifactWrite],
    init_report: _ParsedReport,
    producer_directory: String,
) raises:
    for reference in init_report.outputs:
        var role = reference.name()
        if role == "initial_parameters":
            role = "parameters"
        elif role == "initial_optimizer_state":
            role = "optimizer_state"
        elif role == "initial_optimizer_state_tensorpack":
            role = "optimizer_state_tensorpack"
        elif role == "initial_neuron_reset_ledger":
            role = "neuron_reset_ledger"
        var path = role + (
            ".stpk" if reference.media_type() != "application/json" else ".json"
        )
        var bytes = process._read(producer_directory + "/" + reference.path())
        request._inputs.append(
            ArtifactReference(
                role,
                reference.contract_id(),
                reference.media_type(),
                path,
                String(len(bytes)),
                _hash(bytes),
            )
        )
        writes.append(ArtifactWrite(path, bytes^, False))


def _append_training_inputs(
    mut request: EngineRequest,
    mut writes: List[ArtifactWrite],
    frozen: Bool,
    invalid_freeze: Bool,
) raises:
    for role in ["input", "target", "freeze_selection"]:
        var bytes: List[UInt8]
        if role == "input":
            bytes = _encode(
                role,
                _contiguous(
                    [UInt64(0x3F800000), UInt64(0xBF000000)],
                    [UInt64(1), UInt64(2)],
                    _data_type("fp32"),
                ),
            )
        elif role == "target":
            bytes = _encode(
                role,
                _contiguous(
                    [UInt64(0), UInt64(0)],
                    [UInt64(1), UInt64(2)],
                    _data_type("fp32"),
                ),
            )
        else:
            bytes = _bytes(
                '{"frozen_cohort_ordinals":'
                + (
                    '["11"]' if invalid_freeze else (
                        '["0","1","2","3","4","5","6","7","8","9","10"]' if frozen else "[]"
                    )
                )
                + "}"
            )
        var tensor = role != "freeze_selection"
        var path = role + (".stpk" if tensor else ".json")
        request._inputs.append(
            ArtifactReference(
                role,
                "kamerton:tensorpack:1.0" if tensor else "kamerton:engine_protocol:1.0",
                "application/vnd.kamerton.tensorpack.v1" if tensor else "application/json",
                path,
                String(len(bytes)),
                _hash(bytes),
            )
        )
        writes.append(ArtifactWrite(path, bytes^, False))


def _set_output_declarations(mut request: EngineRequest, roles: List[String]):
    request._expected_outputs = List[OutputDeclaration]()
    _append_output_declarations(request, roles)


def _set_training_outputs(mut request: EngineRequest):
    _set_output_declarations(
        request,
        [
            "output",
            "backward_output",
            "gradient_snapshot",
            "next_parameters",
            "next_optimizer_state",
            "next_optimizer_state_tensorpack",
            "next_neuron_reset_ledger",
        ],
    )


def _training_fixture(
    directory: String, frozen: Bool, invalid_freeze: Bool = False
) raises -> EngineRequest:
    var context = process._context()
    var producer_directory = directory + "/init"
    var initial = _init_fixture(producer_directory, True)
    assert_equal(
        process._process(
            context[0],
            "init",
            producer_directory + "/request.json",
            producer_directory + "/outputs/report.json",
        ),
        Int32(0),
    )
    var init_report = process._report(
        producer_directory + "/outputs/report.json"
    )
    process._directory(directory + "/outputs")
    var request = initial^
    var configuration = _initial_configuration(True)
    var configuration_bytes: List[UInt8]
    var workload = _workload()
    try:
        var training_configuration = _validate_configuration_records(
            "kamerton:configuration:1.0",
            configuration.model_configuration(),
            Optional[WorkloadConfiguration](workload),
            configuration.optimizer_configuration(),
            configuration.execution_configuration(),
        )
        configuration_bytes = serialize_configuration(training_configuration)
    except _:
        raise Error("native_training_fixture_configuration_failed")
    request._configuration = _value(String(from_utf8=configuration_bytes))
    request._verb = "train-step"
    request._request_id = "native-training-step"
    request._inputs = List[ArtifactReference]()
    var writes = List[ArtifactWrite]()
    _append_initial_training_artifacts(
        request, writes, init_report, producer_directory
    )
    _append_training_inputs(request, writes, frozen, invalid_freeze)
    _set_training_outputs(request)
    request = _parse(String(from_utf8=process._request_bytes(request)))
    writes.append(
        ArtifactWrite("request.json", process._request_bytes(request), True)
    )
    process._write_fixture(directory, writes^)
    return request^


def _expected_native_training_outputs(
    directory: String,
    request: EngineRequest,
    report: _ParsedReport,
) raises -> List[RunnerOutputPayload]:
    var snapshots = _field(report.provenance, "snapshots")
    var snapshot: RunnerJsonValue
    try:
        var cursor = _TokenCursor(snapshots.tokens())
        cursor.take_kind(RunnerJsonTokenKind.array_start)
        snapshot = cursor.take_json_value()
    except _:
        raise Error("native_training_snapshot_missing")
    var inputs = List[RunnerInputPayload]()
    for reference in request.inputs():
        inputs.append(
            RunnerInputPayload(
                reference,
                process._read(directory + "/" + reference.path()),
            )
        )
    var expected: List[RunnerOutputPayload]
    var producer_value = _field(snapshot, "producer_identity")
    var spec = _canonical(_field(snapshot, "spec_versions"))
    var formats = _canonical(_field(snapshot, "file_format_versions"))
    var protocol = _canonical(_field(snapshot, "protocol_versions"))
    try:
        var producer = admit_mojo_snapshot_producer(producer_value)
        var decisions = SnapshotConsumedVersions(spec, formats, protocol)
        var prepared = prepare_training_step_artifacts(
            request, inputs, producer, decisions
        )
        expected = prepared.outputs()
    except error:
        raise Error("native_training_api_failed:" + error.message())
    return expected^


def _assert_training_step(frozen: Bool) raises:
    var context = process._context()
    var directory = context[1] + (
        "/training-frozen" if frozen else "/training-update"
    )
    var request = _training_fixture(directory, frozen)
    # When: One literal process composes actual forward/reverse and the existing atomic optimizer.
    var code = process._process(
        context[0],
        "train-step",
        directory + "/request.json",
        directory + "/outputs/report.json",
    )
    var report = process._report(directory + "/outputs/report.json")
    if code != 0:
        raise Error(
            "native_training_failed:" + _canonical(report.protocol_error)
        )
    assert_equal(len(report.outputs), 7)
    _assert_actual_snapshot(report, context[0], context[2])
    var update = _field(report.provenance, "update_evidence")
    var before = _field(update, "before")
    var after = _field(update, "after")
    assert_equal(_canonical(_field(before, "update_count")), '"0"')
    assert_equal(_canonical(_field(after, "update_count")), '"1"')
    assert_equal(
        _canonical(_field(before, "parameter_generation_id"))
        != _canonical(_field(after, "parameter_generation_id")),
        True,
    )
    assert_equal(
        process._read(directory + "/parameters.stpk")
        == process._read(directory + "/outputs/next_parameters.stpk"),
        frozen,
    )
    var descriptor = _value(
        String(from_utf8=process._read(directory + "/optimizer_state.json"))
    )
    assert_equal(
        _canonical(
            _field(report.provenance, "source_state_configuration_sha256")
        ),
        _canonical(_field(descriptor, "configuration_sha256")),
    )
    assert_equal(
        _canonical(_field(descriptor, "configuration_sha256"))
        != '"' + _hash(_bytes(_canonical(request.configuration()))) + '"',
        True,
    )
    # Then: All seven immutable outputs and mandatory evidence exactly match native API composition.
    var expected = _expected_native_training_outputs(directory, request, report)
    for index in range(len(expected)):
        var actual = process._read(
            directory + "/" + expected[index].declaration().path()
        )
        assert_equal(actual, expected[index].bytes())
        assert_equal(report.outputs[index].sha256(), _hash(actual))


def _exercise_native_publish_real_native_training_step_with_complete_gradient_and_state_evidence() raises:
    # Case: Current initialization supports compatible workload addition, not source-hash replacement.
    _assert_training_step(False)


def _exercise_native_advance_generation_and_count_without_changing_all_frozen_parameters() raises:
    # Case: All eleven actual cohorts are frozen for one complete training transaction.
    _assert_training_step(True)


def _exercise_native_refuse_out_of_range_freeze_without_publishing_partial_training_outputs() raises:
    # Given: A fully authenticated canonical leaf selecting ordinal eleven outside the eleven-cohort plan.
    var context = process._context()
    var directory = context[1] + "/training-bad-freeze"
    var request = _training_fixture(directory, False, True)
    # When: The actual process admits state and validates the selection before graph execution.
    assert_equal(
        process._process(
            context[0],
            "train-step",
            directory + "/request.json",
            directory + "/outputs/report.json",
        ),
        Int32(2),
    )
    # Then: A current usage report contains no artifact outputs and no partial files exist.
    var report = process._report(directory + "/outputs/report.json")
    assert_equal(len(report.outputs), 0)
    for declaration in request.expected_outputs():
        try:
            _ = read_file(
                directory + "/" + declaration.path(), 16 * 1024 * 1024
            )
        except _:
            continue
        raise Error("native_training_failure_published_partial_output")
