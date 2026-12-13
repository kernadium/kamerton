"""CPU and MAX GPU native engine process and CLI entry point."""

from std.collections import List
from std.sys import argv, exit, has_accelerator

from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.dispatch.operation_dispatch import (
    prepare_operation_artifacts,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.capability.max_gpu_capability_authority import (
    PrivateMaxGpuCapabilityAuthority,
)
from kamerton_mojo.runner.capability.max_gpu_capability_preparation import (
    query_private_mapped_max_gpu_capabilities,
)
from kamerton_mojo.runner.capability.max_gpu_capability_publication import (
    PreparedMaxCapabilities,
    prepare_max_capability_publication,
)
from kamerton_mojo.runner.capability.max_gpu_current_producer import (
    authenticate_actual_max_capability_producer,
)
from kamerton_mojo.runner.capability.max_gpu_query_binding import (
    PrivateMaxGpuQueryBinding,
    bind_private_max_gpu_query,
)
from kamerton_mojo.runner.device.route_selection import (
    admit_private_max_gpu_execution_shape,
)
from kamerton_mojo.runner.device.visibility_mapping import (
    capture_private_max_gpu_visibility_mapping,
)
from kamerton_mojo.runner.native.cpu_capability_publication import (
    run_cpu_capabilities_process,
)
from kamerton_mojo.runner.native.native_files import read_file
from kamerton_mojo.runner.native.native_paths import (
    absolute_path,
    apply_default_max_gpu_memory_manager_env,
    build_repository_root,
    native_cwd,
    parent_path,
)
from kamerton_mojo.runner.native.native_publication import (
    NativeArtifactWriter,
    _UnregisteredCandidateCapabilities,
    _capture_inputs,
    _normalize_native_failure,
    _publish_native_capability_failure,
    _publish_native_operation,
    _run_native_capability_process,
)
from kamerton_mojo.runner.native.native_snapshot_context import (
    _executed_application_sha256,
    actual_consumed_versions,
    actual_snapshot_producer,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _admit_training_recipe_dtype,
    _unimplemented,
)
from kamerton_mojo.runner.optimizer.optimizer_request import (
    admit_optimizer_request,
)
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.runner.request.request_parsing import parse_request
from kamerton_mojo.runner.reset.reset_request import admit_reset_request
from kamerton_mojo.runner.selftest.selftest_max_gpu_build_inputs import (
    capture_private_max_build_inputs,
)
from kamerton_mojo.runner.session.process import run_session
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
)
from kamerton_mojo.runner.train.train_request import admit_train
from kamerton_mojo.runner.train.training_request import admit_training_step
from kamerton_mojo.runner.types import EngineRequest, RunnerJsonValue


def _operation_requires_producer(request: EngineRequest) -> Bool:
    var verb = request.verb()
    if (
        verb == "backward"
        or verb == "backward-from-cache"
        or verb == "dump-activations"
        or verb == "train-step"
        or verb == "apply-optimizer"
    ):
        return True
    if verb == "forward":
        for output in request.expected_outputs():
            if output.name() == "activation_cache":
                return True
    return False


def _admit_state_consuming_request(
    request: EngineRequest,
) raises OperationFailure:
    """Admit state-consuming request grammar before opening declared inputs."""
    if request.verb() == "train-step":
        _ = admit_training_step(request)
    elif request.verb() == "apply-optimizer":
        _ = admit_optimizer_request(request)
    elif request.verb() == "train":
        _ = admit_train(request)
    elif request.verb() == "reset-neurons":
        _ = admit_reset_request(request)


def _prepare_native_operation(
    request: EngineRequest, directory: String
) raises OperationFailure -> PreparedGraphArtifacts:
    _admit_training_recipe_dtype(request)
    _admit_state_consuming_request(request)
    var inputs = _capture_inputs(request, directory)
    var producer = Optional[MojoSnapshotProducerIdentity]()
    if _operation_requires_producer(request):
        producer = Optional(actual_snapshot_producer())
    return prepare_operation_artifacts(
        request, inputs, producer^, actual_consumed_versions()
    )


def _prepare_max_capabilities(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    arguments: List[String],
) raises OperationFailure -> PrivateMaxGpuQueryBinding:
    _admit_training_recipe_dtype(request)
    var build = capture_private_max_build_inputs(
        build_repository_root("max_build_packaging_locator_unavailable")
    )
    var producer = actual_snapshot_producer()
    var selected = authenticate_actual_max_capability_producer(producer)
    var mapping = capture_private_max_gpu_visibility_mapping(request)
    var assessment = query_private_mapped_max_gpu_capabilities(
        request, inputs, mapping
    )
    return bind_private_max_gpu_query(
        assessment.facts,
        assessment.topology,
        assessment.target_tuple_bytes,
        request.requested_execution(),
        mapping.selection,
        producer,
        _executed_application_sha256(),
        arguments,
        build.roster,
        build.routes,
        selected,
    )


def _prepare_max_capabilities_process(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    arguments: List[String],
) raises OperationFailure -> PreparedMaxCapabilities:
    admit_private_max_gpu_execution_shape(request.requested_execution())
    var binding = _prepare_max_capabilities(request, inputs, arguments)
    return prepare_max_capability_publication(request, binding^)


def _run_max_capabilities_process(
    request: EngineRequest,
    request_sha: String,
    directory: String,
    report_path: String,
    arguments: List[String],
    mut writer: NativeArtifactWriter,
) raises OperationFailure -> Int32:
    return _run_native_capability_process[
        PrivateMaxGpuCapabilityAuthority,
        _prepare_max_capabilities_process,
        admit_training_recipe_dtype=True,
    ](request, request_sha, directory, report_path, arguments, writer)


def _run_capabilities_process(
    request: EngineRequest,
    request_sha: String,
    directory: String,
    report_path: String,
    arguments: List[String],
    mut writer: NativeArtifactWriter,
) raises OperationFailure -> Int32:
    var target: ExecutionTarget
    try:
        target = ExecutionTarget.from_request(request)
    except error:
        return _publish_native_capability_failure(
            request, request_sha, report_path, writer, error
        )
    if target.is_cpu():
        return run_cpu_capabilities_process(
            request, request_sha, directory, report_path, arguments, writer
        )
    comptime if has_accelerator():
        return _run_max_capabilities_process(
            request, request_sha, directory, report_path, arguments, writer
        )
    else:
        return _publish_native_capability_failure(
            request,
            request_sha,
            report_path,
            writer,
            _unimplemented("max_gpu_accelerator_unavailable"),
        )


def run_native_engine_cli():
    """Single CLI argv and exit boundary for CPU and MAX GPU native processes."""
    var raw = argv()
    var arguments = List[String]()
    for index in range(len(raw)):
        arguments.append(String(raw[index]))
    try:
        exit(run_native_engine_process(arguments))
    except error:
        exit(error.exit_code())


def run_native_engine_process(
    arguments: List[String],
) raises OperationFailure -> Int32:
    apply_default_max_gpu_memory_manager_env()
    if len(arguments) > 2 and arguments[2] == "--session":
        return run_session(arguments)
    if (
        len(arguments) != 6
        or arguments[2] != "--request"
        or arguments[4] != "--report"
    ):
        return 2
    var cwd = native_cwd()
    var request_path = absolute_path(cwd, arguments[3])
    var report_path = absolute_path(cwd, arguments[5])
    var directory = parent_path(request_path)
    var request_bytes = read_file(request_path, 16 * 1024 * 1024)
    var request: EngineRequest
    try:
        request = parse_request(request_bytes)
    except error:
        return error.exit_code()
    if request.verb() != arguments[1]:
        return 2
    var request_sha: String
    try:
        request_sha = _authenticate_request_identity(request).sha256()
    except error:
        return error.exit_code()
    var writer = NativeArtifactWriter(directory, request.output_directory())
    if request.verb() == "capabilities":
        return _run_capabilities_process(
            request, request_sha, directory, report_path, arguments, writer
        )
    var outputs = List[RunnerOutputPayload]()
    var provenance = Optional[RunnerJsonValue]()
    var failure = Optional[OperationFailure]()
    try:
        var prepared = _prepare_native_operation(request, directory)
        outputs = prepared.outputs()
        provenance = prepared.provenance()
    except error:
        failure = Optional(_normalize_native_failure(request.verb(), error))
    return _publish_native_operation(
        request,
        request_sha,
        report_path,
        writer,
        outputs^,
        provenance,
        failure,
        Optional[RunnerJsonValue](),
        _UnregisteredCandidateCapabilities(),
    )
