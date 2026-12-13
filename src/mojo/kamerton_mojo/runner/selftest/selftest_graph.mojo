"""Device-generic graph selftest execution over ModelEngine[Backend].

Executes CPU and MAX GPU graph forward/backward over authenticated retained
templates. Expected packs remain independent; collected numeric outputs retain
NoEvidence without promoting qualification or public route activation.
"""

from std.collections import List
from std.memory import bitcast
from std.sys import has_accelerator

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    NumericDataType,
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.admission import (
    parse_configuration,
    validate_configuration,
)
from kamerton_mojo.engine.cpu_compute_backend import CpuComputeBackend
from kamerton_mojo.engine.device_backend import ComputeBackend
from kamerton_mojo.engine.initialization import InitializedEngine
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
)
from kamerton_mojo.engine.model_selftest_capture import (
    _ModelGraphSelftestEvidence,
    capture_model_selftest_residual_records,
    execute_model_graph_evidence,
)
from kamerton_mojo.engine.state import capture_parameters
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _unimplemented,
)
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _AuthenticatedSelftestFixtures,
    _case_reference,
    _retained_fixture_content,
    _selftest_numeric_modes,
    _selftest_template_row,
)
from kamerton_mojo.runner.selftest.selftest_numeric_phase import (
    _NumericSelftestResult,
    _collect_numeric_phase,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    closed,
    digest,
    field,
    text,
)
from kamerton_mojo.runner.tensor_artifacts import _target, decode_tensor_view
from kamerton_mojo.runner.types import ArtifactReference, RunnerJsonValue


def _private_selftest_configuration(
    retained: ConfigurationRecord, numeric_mode: String
) raises OperationFailure -> ConfigurationRecord:
    try:
        var fp32 = NumericDataType.from_identifier("fp32")
        var compute = NumericDataType.from_identifier(numeric_mode)
        var execution = ExecutionConfiguration(
            "mojo",
            "cpu_scalar",
            "project_owned_scalar",
            "mojo_private_selftest_" + numeric_mode,
            "cpu",
            "host_cpu",
            fp32,
            compute,
            fp32,
            compute,
            "forbid",
        )
        var workload = Optional(retained.workload_configuration())
        var optimizer = Optional(
            retained.optimizer_configuration()
        ) if retained.has_optimizer_configuration() else Optional[
            OptimizerConfiguration
        ]()
        return ConfigurationRecord(
            retained.contract_id(),
            retained.model_configuration(),
            workload,
            optimizer,
            execution^,
        )
    except _:
        raise _io("selftest_configuration_projection_failed")


def _fixture_configuration(
    repository_root: String, manifest: RunnerJsonValue, numeric_mode: String
) raises OperationFailure -> ConfigurationRecord:
    var reference = _case_reference(manifest, "configuration")
    var bytes = _retained_fixture_content(repository_root, reference)
    var sha256 = digest(field(reference, "sha256"))
    var retained: ConfigurationRecord
    var execution: ExecutionConfiguration
    try:
        retained = validate_configuration(
            parse_configuration(bytes, UInt64(len(bytes)), sha256)
        )
        execution = retained.execution_configuration()
    except _:
        raise _io("selftest_retained_configuration_refused")
    if (
        execution.compute_data_type().identifier() != numeric_mode
        or execution.storage_data_type().identifier() != numeric_mode
    ):
        raise _io("selftest_retained_numeric_mode_mismatch")
    return _private_selftest_configuration(retained, numeric_mode)


def _fixture_payload(
    repository_root: String,
    manifest: RunnerJsonValue,
    role: String,
    logical_role: String = "",
) raises OperationFailure -> RunnerInputPayload:
    var reference = _case_reference(manifest, role)
    var bytes = _retained_fixture_content(repository_root, reference)
    return RunnerInputPayload(
        ArtifactReference(
            role if logical_role == "" else logical_role,
            text(field(reference, "contract_id")),
            text(field(reference, "media_type")),
            text(field(reference, "path")),
            text(field(reference, "byte_count")),
            digest(field(reference, "sha256")),
        ),
        bytes^,
    )


def _graph_manifest(
    fixtures: _AuthenticatedSelftestFixtures,
    row: RunnerJsonValue,
    numeric_mode: String,
) raises OperationFailure -> RunnerJsonValue:
    closed(
        row,
        ["fixture_id", "purpose", "contract_id", "input_sha256", "comparison"],
    )
    if (
        text(field(row, "fixture_id")) != "graph_case1a_forward_backward"
        or text(field(row, "purpose")) != "graph_case1a_forward_backward"
    ):
        raise _io("selftest_graph_row_identity_mismatch")
    var input = _json_value(
        fixtures.content(digest(field(row, "input_sha256")))
    )
    closed(
        input,
        ["contract_id", "fixture_id", "numeric_mode", "source_case_manifests"],
    )
    var sources = array(field(input, "source_case_manifests"))
    if text(field(input, "numeric_mode")) != numeric_mode or len(sources) != 1:
        raise _io("selftest_graph_source_inventory_mismatch")
    var manifest = _json_value(fixtures.referenced_content(sources[0]))
    if (
        text(field(manifest, "numeric_mode")) != numeric_mode
        or text(field(manifest, "roster_id")) != "1a"
    ):
        raise _io("selftest_graph_case_identity_mismatch")
    return manifest^


def _select_max_graph_selftest_row(
    fixtures: _AuthenticatedSelftestFixtures, numeric_mode: String
) raises OperationFailure -> RunnerJsonValue:
    return _selftest_template_row(
        fixtures.route_templates(),
        numeric_mode,
        "graph_case1a_forward_backward",
        duplicate_refusal="selftest_max_graph_route_duplicate",
        missing_refusal="selftest_max_graph_route_missing",
    )


def _select_graph_selftest_row(
    templates: List[RunnerJsonValue], numeric_mode: String
) raises OperationFailure -> RunnerJsonValue:
    return _selftest_template_row(
        templates,
        numeric_mode,
        "graph_case1a_forward_backward",
        duplicate_refusal="selftest_graph_route_duplicate",
        missing_refusal="selftest_graph_route_missing",
    )


@fieldwise_init
struct _ModelGraphSelftestInputs(Movable):
    var configuration: ConfigurationRecord
    var source: InitializedEngine
    var input_values: List[Float32]
    var target_values: List[Float32]
    var target_classes: List[UInt32]


def _prepare_model_graph_selftest_inputs(
    repository_root: String,
    manifest: RunnerJsonValue,
    numeric_mode: String,
    refusal: String,
) raises OperationFailure -> _ModelGraphSelftestInputs:
    var cfg = _fixture_configuration(repository_root, manifest, numeric_mode)
    var params = _fixture_payload(
        repository_root, manifest, "initial_parameters"
    )
    var source: InitializedEngine
    try:
        source = capture_parameters(
            cfg.model_configuration(),
            params.bytes(),
            UInt64(len(params.bytes())),
            params.reference().sha256(),
        )
    except _:
        raise _io(refusal)
    var model = cfg.model_configuration()
    var workload = cfg._workload.value()
    var input = decode_tensor_view(
        _fixture_payload(repository_root, manifest, "logical_input"),
        "input",
        [UInt64(workload.batch_size()), UInt64(model.input_width())],
        "fp32",
    )
    var target = _target(
        cfg, _fixture_payload(repository_root, manifest, "logical_target")
    )
    var input_values = List[Float32]()
    var target_values = List[Float32]()
    var target_classes = List[UInt32]()
    for bits in input.storage_bits():
        input_values.append(bitcast[DType.float32](UInt32(bits)))
    var is_mse = workload.matches_loss_identity("mean_squared_error")
    for bits in target.storage_bits():
        if is_mse:
            target_values.append(bitcast[DType.float32](UInt32(bits)))
        else:
            target_classes.append(UInt32(bits))
    return _ModelGraphSelftestInputs(
        cfg^, source^, input_values^, target_values^, target_classes^
    )


def _execute_model_graph_selftest[
    Backend: ComputeBackend
](
    var backend: Backend,
    prepared: _ModelGraphSelftestInputs,
    numeric_mode: String,
    batch: String,
    refusal: String,
) raises OperationFailure -> _ModelGraphSelftestEvidence:
    try:
        return execute_model_graph_evidence(
            backend^,
            prepared.source,
            prepared.configuration.model_configuration(),
            prepared.configuration._workload.value(),
            prepared.input_values,
            prepared.target_values,
            prepared.target_classes,
            "prediction",
            numeric_mode,
            batch,
            capture_model_selftest_residual_records[Backend],
        )
    except _:
        raise _io(refusal)


def _graph_comparison_counts(
    row: RunnerJsonValue, unknown_refusal: String
) raises OperationFailure -> Tuple[UInt64, UInt64]:
    var forward_count = UInt64(0)
    var backward_count = UInt64(0)
    for comparison in array(field(field(row, "comparison"), "comparisons")):
        var phase = text(field(comparison, "phase"))
        if phase == "canonical_forward_v1":
            forward_count += 1
        elif phase == "canonical_backward_v1":
            backward_count += 1
        else:
            raise _io(unknown_refusal)
    return (forward_count, backward_count)


def _run_graph_selftest_phase(
    repository_root: String,
    manifest: RunnerJsonValue,
    row: RunnerJsonValue,
    numeric_mode: String,
    evidence: _ModelGraphSelftestEvidence,
    unknown_refusal: String,
    mut results: List[_NumericSelftestResult],
) raises OperationFailure:
    var counts = _graph_comparison_counts(row, unknown_refusal)
    results.append(
        _collect_numeric_phase(
            repository_root,
            manifest,
            "graph_case1a_forward_backward",
            numeric_mode,
            "canonical_forward_v1",
            "phase01_expected_forward",
            "phase01_forward_tolerance",
            evidence.forward_bytes,
            counts[0],
        )
    )
    results.append(
        _collect_numeric_phase(
            repository_root,
            manifest,
            "graph_case1a_forward_backward",
            numeric_mode,
            "canonical_backward_v1",
            "phase01_expected_backward",
            "phase01_backward_tolerance",
            evidence.backward_bytes,
            counts[1],
        )
    )


def execute_graph_selftests(
    repository_root: String,
    fixtures: _AuthenticatedSelftestFixtures,
    selected_mode: String = "",
) raises OperationFailure -> List[_NumericSelftestResult]:
    var results = List[_NumericSelftestResult]()
    var modes = _selftest_numeric_modes(
        selected_mode, "selftest_graph_route_missing"
    )
    var templates = fixtures.route_templates()
    for numeric_mode in modes:
        var row = _select_graph_selftest_row(templates, numeric_mode)
        var manifest = _graph_manifest(fixtures, row, numeric_mode)
        var prepared = _prepare_model_graph_selftest_inputs(
            repository_root,
            manifest,
            numeric_mode,
            "selftest_graph_parameters_refused",
        )
        var model = prepared.configuration.model_configuration()
        var workload = prepared.configuration._workload.value()
        var batch = "private-selftest-graph-" + numeric_mode
        var evidence = _execute_model_graph_selftest(
            CpuComputeBackend[DType.bfloat16](model, workload),
            prepared,
            numeric_mode,
            batch,
            "selftest_graph_execution_refused",
        ) if numeric_mode == "bf16" else _execute_model_graph_selftest(
            CpuComputeBackend[DType.float32](model, workload),
            prepared,
            numeric_mode,
            batch,
            "selftest_graph_execution_refused",
        )
        _run_graph_selftest_phase(
            repository_root,
            manifest,
            row,
            numeric_mode,
            evidence,
            "selftest_graph_phase_unknown",
            results,
        )
    return results^


def _open_selftest_gpu_backend[
    dtype: DType
](
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    native_ordinal: Int,
    native_api: String,
) raises OperationFailure -> MaxGpuComputeBackend[dtype]:
    try:
        return MaxGpuComputeBackend[dtype](
            model, workload, native_ordinal, native_api
        )
    except _:
        raise _io("selftest_max_graph_execution_refused")


def execute_max_gpu_graph_selftests(
    repository_root: String,
    fixtures: _AuthenticatedSelftestFixtures,
    numeric_mode: String,
    native_ordinal: Int = 0,
    native_api: String = "hip",
) raises OperationFailure -> List[_NumericSelftestResult]:
    if numeric_mode != "fp32" and numeric_mode != "bf16":
        raise _io("selftest_max_graph_mode_not_selected")
    comptime if has_accelerator():
        var row = _select_max_graph_selftest_row(fixtures, numeric_mode)
        var manifest = _graph_manifest(fixtures, row, numeric_mode)
        var prepared = _prepare_model_graph_selftest_inputs(
            repository_root,
            manifest,
            numeric_mode,
            "selftest_max_graph_parameters_refused",
        )
        var model = prepared.configuration.model_configuration()
        var workload = prepared.configuration._workload.value()
        var batch = "private-max-selftest-graph-" + numeric_mode
        var evidence = _execute_model_graph_selftest(
            _open_selftest_gpu_backend[DType.bfloat16](
                model, workload, native_ordinal, native_api
            ),
            prepared,
            numeric_mode,
            batch,
            "selftest_max_graph_execution_refused",
        ) if numeric_mode == "bf16" else _execute_model_graph_selftest(
            _open_selftest_gpu_backend[DType.float32](
                model, workload, native_ordinal, native_api
            ),
            prepared,
            numeric_mode,
            batch,
            "selftest_max_graph_execution_refused",
        )
        var results = List[_NumericSelftestResult]()
        _run_graph_selftest_phase(
            repository_root,
            manifest,
            row,
            numeric_mode,
            evidence,
            "selftest_max_graph_phase_unknown",
            results,
        )
        return results^
    else:
        raise _unimplemented("max_gpu_accelerator_unavailable")
