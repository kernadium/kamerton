"""Shared manifest loading and artifact publication for calibrated captures."""

from std.collections import List
from std.sys import argv

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    WorkloadConfiguration,
)
from kamerton_mojo.data_type import TensorView
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.engine.state import capture_parameters
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactWrite,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.native.native_files import read_file
from kamerton_mojo.runner.native.native_paths import (
    absolute_path,
    answer_directory,
)
from kamerton_mojo.runner.native.native_publication import (
    NativeArtifactWriter,
)
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _cas_path,
    _decimal_extent,
    _integer_extent,
    capture_selftest_fixtures,
)
from kamerton_mojo.runner.selftest.selftest_graph import (
    _fixture_configuration,
    _fixture_payload,
)
from kamerton_mojo.runner.selftest.selftest_optimizer_fixture import (
    _PreparedOptimizerFixture,
    _prepare_optimizer_fixture,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    digest,
    field,
    text,
)
from kamerton_mojo.runner.tensor_artifacts import _target, decode_tensor_view
from kamerton_mojo.runner.types import RunnerJsonValue


@fieldwise_init
struct _CalibratedGraphInputs(Movable):
    var configuration: ConfigurationRecord
    var engine: InitializedEngine
    var input: TensorView
    var target: TensorView


def _string_bytes(value: String) -> List[UInt8]:
    var raw = value.as_bytes()
    var out = List[UInt8](capacity=len(raw))
    for index in range(len(raw)):
        out.append(raw[index])
    return out^


def _load_v1_suite_manifest(
    root: String,
) raises OperationFailure -> RunnerJsonValue:
    _ = capture_selftest_fixtures(root)
    var selftest_path = absolute_path(
        absolute_path(root, "tests/conformance/selftest-fixtures"),
        "manifest.json",
    )
    var selftest = _json_value(
        read_file(selftest_path, UInt64(16 * 1024 * 1024))
    )
    var locator = field(field(selftest, "retained_suite"), "manifest")
    var sha = digest(field(locator, "sha256"))
    var count = _integer_extent(field(locator, "byte_count"))
    var suite_root = answer_directory(root, "docs/evidence/goldens/v1")
    return _json_value(
        read_file(absolute_path(suite_root, _cas_path(sha)), count)
    )


def _load_case_manifest(
    root: String, case_row: RunnerJsonValue
) raises OperationFailure -> RunnerJsonValue:
    var locator = field(case_row, "manifest")
    var sha = digest(field(locator, "sha256"))
    var count = _decimal_extent(text(field(locator, "byte_count")))
    var suite_root = answer_directory(root, "docs/evidence/goldens/v1")
    return _json_value(
        read_file(absolute_path(suite_root, _cas_path(sha)), count)
    )


def _padded_ordinal(index: Int) -> String:
    var ordinal = String(index)
    while len(ordinal.as_bytes()) < 8:
        ordinal = "0" + ordinal
    return ordinal


def _calibrated_output_name(
    workload: WorkloadConfiguration,
) raises OperationFailure -> String:
    if workload.matches_loss_identity("mean_squared_error"):
        return String("prediction")
    if workload.matches_loss_identity("softmax_cross_entropy"):
        return String("logits")
    raise _io("calibrated_unsupported_loss_identity")


def _load_graph_phase_inputs(
    root: String,
    manifest: RunnerJsonValue,
    parameter_role: String,
    mode: String,
) raises OperationFailure -> _CalibratedGraphInputs:
    var configuration = _fixture_configuration(root, manifest, mode)
    var parameters = _fixture_payload(root, manifest, parameter_role)
    var engine: InitializedEngine
    try:
        engine = capture_parameters(
            configuration.model_configuration(),
            parameters.bytes(),
            UInt64(len(parameters.bytes())),
            parameters.reference().sha256(),
        )
    except _:
        raise _io("calibrated_graph_parameters_refused")
    var workload = configuration._workload.value()
    var model = configuration.model_configuration()
    var input = decode_tensor_view(
        _fixture_payload(root, manifest, "logical_input"),
        "input",
        [UInt64(workload.batch_size()), UInt64(model.input_width())],
        "fp32",
    )
    var target = _target(
        configuration, _fixture_payload(root, manifest, "logical_target")
    )
    return _CalibratedGraphInputs(configuration^, engine^, input^, target^)


def _load_optimizer_phase_fixture(
    root: String,
    manifest: RunnerJsonValue,
    ordinal: Int,
    mode: String,
) raises OperationFailure -> _PreparedOptimizerFixture:
    var configuration = _fixture_configuration(root, manifest, mode)
    if not configuration._optimizer:
        raise _io("calibrated_optimizer_configuration_missing")
    var variant = (
        configuration._optimizer.value().optimizer_variant().identifier()
    )
    var step = _json_value(
        _string_bytes('{"apply_index":"' + String(ordinal) + '"}')
    )
    return _prepare_optimizer_fixture(root, manifest, step, variant, mode)


def _publish_graph_artifacts(
    mut writer: NativeArtifactWriter,
    directory: String,
    mode: String,
    roster_id: String,
    phase: String,
    var forward_bytes: List[UInt8],
    var backward_bytes: List[UInt8],
) raises OperationFailure:
    var stem = directory + "/" + mode + "-" + roster_id + "-" + phase
    var writes = List[ArtifactWrite]()
    writes.append(ArtifactWrite(stem + "-forward", forward_bytes^, False))
    writes.append(ArtifactWrite(stem + "-backward", backward_bytes^, True))
    try:
        _ = writer.publish_create_once(directory, writes^)
    except error:
        raise _io("calibrated_graph_publication_refused:" + error.identifier())


def _publish_optimizer_artifacts(
    mut writer: NativeArtifactWriter,
    directory: String,
    mode: String,
    roster_id: String,
    prefix: String,
    var parameter_bytes: List[UInt8],
    var descriptor_bytes: List[UInt8],
    var state_bytes: List[UInt8],
    var ledger_bytes: List[UInt8],
) raises OperationFailure:
    var stem = directory + "/" + mode + "-" + roster_id + "-" + prefix
    var writes = List[ArtifactWrite]()
    writes.append(ArtifactWrite(stem + "-parameters", parameter_bytes^, False))
    writes.append(ArtifactWrite(stem + "-descriptor", descriptor_bytes^, False))
    writes.append(ArtifactWrite(stem + "-state", state_bytes^, False))
    writes.append(ArtifactWrite(stem + "-ledger", ledger_bytes^, True))
    try:
        _ = writer.publish_create_once(directory, writes^)
    except error:
        raise _io(
            "calibrated_optimizer_publication_refused:" + error.identifier()
        )


def _calibrated_apply_count(
    roster_id: String,
) raises OperationFailure -> Int:
    if roster_id == "1a" or roster_id == "1b":
        return 0
    if roster_id == "1-adv":
        return 1
    if roster_id == "2a" or roster_id == "2b" or roster_id == "3":
        return 4
    raise _io("calibrated_unsupported_roster_id:" + roster_id)


def _verify_calibrated_closure(
    label: String,
    mode: String,
    scenarios_seen: Int,
    graph_phases: Int,
    optimizer_phases: Int,
) raises OperationFailure:
    if scenarios_seen != 6 or graph_phases != 15 or optimizer_phases != 13:
        raise _io("calibrated_capture_scenario_closure_incomplete")
    print(
        label,
        "mode=" + mode,
        "scenarios=6",
        "graph_phases=15",
        "optimizer_phases=13",
    )


def _run_calibrated_suite[
    Context: Movable,
    capture_graph: def(
        mut Context,
        String,
        String,
        RunnerJsonValue,
        String,
        String,
        String,
        String,
    ) thin raises OperationFailure -> None,
    capture_optimizer: def(
        mut Context,
        String,
        String,
        RunnerJsonValue,
        String,
        Int,
        String,
    ) thin raises OperationFailure -> None,
](
    mut context: Context,
    label: String,
    root: String,
    directory: String,
    mode: String,
) raises OperationFailure:
    var suite = _load_v1_suite_manifest(root)
    var cases = array(field(suite, "cases"))
    var graph_phases = 0
    var optimizer_phases = 0
    var scenarios_seen = 0
    for index in range(len(cases)):
        var row = cases[index].copy()
        if text(field(row, "numeric_mode")) != mode:
            continue
        var manifest = _load_case_manifest(root, row)
        var roster_id = text(field(manifest, "roster_id"))
        var apply_count = _calibrated_apply_count(roster_id)
        if apply_count == 0:
            capture_graph(
                context,
                root,
                directory,
                manifest,
                roster_id,
                "phase01",
                "initial_parameters",
                mode,
            )
            graph_phases += 1
        else:
            for ordinal in range(1, apply_count + 1):
                var phase = "apply0" + String(ordinal)
                capture_graph(
                    context,
                    root,
                    directory,
                    manifest,
                    roster_id,
                    phase,
                    phase + "_starting_parameters",
                    mode,
                )
                capture_optimizer(
                    context,
                    root,
                    directory,
                    manifest,
                    roster_id,
                    ordinal,
                    mode,
                )
            graph_phases += apply_count
            optimizer_phases += apply_count
        scenarios_seen += 1
    _verify_calibrated_closure(
        label, mode, scenarios_seen, graph_phases, optimizer_phases
    )


@fieldwise_init
struct _CalibratedCaptureCli(Copyable, Movable):
    var output_directory: String
    var numeric_mode: String


def _parse_capture_cli() raises -> _CalibratedCaptureCli:
    var args = argv()
    if len(args) != 3:
        raise Error(
            "calibrated_comparison_capture_requires_directory_and_numeric_mode"
        )
    var mode = String(args[2])
    if mode != "bf16" and mode != "fp32":
        raise Error("calibrated_unsupported_numeric_mode:" + mode)
    return _CalibratedCaptureCli(String(args[1]), mode)
