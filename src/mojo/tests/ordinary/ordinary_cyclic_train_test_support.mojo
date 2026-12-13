"""Cyclic and unrolled training fixtures for CPU and MAX GPU tests."""

from std.collections import List

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    ExecutionRoute,
    ModelConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.configuration.validation import (
    _validate_configuration_records,
)
from kamerton_mojo.runner.canonical_json import _append_ascii
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.initialization.initialization import (
    prepare_initialization,
)
from kamerton_mojo.runner.request.request_identity import (
    _canonical_request_bytes,
)
from kamerton_mojo.runner.train.train_request import ordinal_text
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
)
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.graph.graph_forward_support import _model, _workload
from tests.max_gpu.native.max_gpu_native_artifact_support import (
    _NativeArtifactFixture,
    _add,
    _append_initialized_artifacts,
)
from tests.max_gpu.native.max_gpu_native_train_support import (
    _append_train_output_declarations,
)
from tests.max_gpu.training.max_gpu_training_phase_support import (
    _phase_configuration,
    _phase_tensor,
)
from tests.max_gpu.training.max_gpu_training_reference_support import (
    _hybrid_configuration,
)
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
)
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.ordinary.ordinary_initialization_tests import (
    _init_request,
    _outputs as _init_outputs,
)
from tests.runner.runner_dispatch_test_support import _parse
from tests.runner.runner_snapshot_producer_identity_tests import _value
from tests.runner.runner_tensor_artifacts_tests import _encode
from tests.tensor_view_support import _contiguous, _data_type


@fieldwise_init
struct CyclicTrainRecipe(Copyable, Equatable, ImplicitlyCopyable, Movable):
    """Closed training recipe variants for cyclic train-session tests."""

    var _value: UInt8
    comptime adamw32_mse = Self(0)
    comptime adamw32_ce = Self(1)
    comptime hybrid_q8_mse = Self(2)
    comptime all_frozen_mse = Self(3)

    def __eq__(self, other: Self) -> Bool:
        return self._value == other._value

    def __ne__(self, other: Self) -> Bool:
        return self._value != other._value


def ascii_bytes(text_value: String) -> List[UInt8]:
    var out = List[UInt8]()
    _append_ascii(out, text_value)
    return out^


def cyclic_control_json(step_count: Int) -> String:
    return (
        '{"schema":"kamerton.train-sequence-control/v1","step_count":'
        + String(step_count)
        + "}"
    )


def _recipe_model(recipe: CyclicTrainRecipe) raises -> ModelConfiguration:
    if recipe == CyclicTrainRecipe.hybrid_q8_mse:
        return _model(True, 8, 1, 8, 8, 8)
    return _model()


def _recipe_workload(recipe: CyclicTrainRecipe) raises -> WorkloadConfiguration:
    if recipe == CyclicTrainRecipe.adamw32_ce:
        return _workload(1, "softmax_cross_entropy")
    return _workload(1, "mean_squared_error")


def _recipe_optimizer(
    recipe: CyclicTrainRecipe,
) raises -> OptimizerConfiguration:
    if recipe == CyclicTrainRecipe.hybrid_q8_mse:
        return _hybrid_configuration()
    return _optimizer_configuration("adamw32")


def _recipe_freeze_json(recipe: CyclicTrainRecipe) -> String:
    if recipe == CyclicTrainRecipe.all_frozen_mse:
        return '{"frozen_cohort_ordinals":["0","1","2","3","4","5","6","7","8","9","10"]}'
    return '{"frozen_cohort_ordinals":[]}'


def _recipe_initial_artifacts(
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
) raises -> List[RunnerOutputPayload]:
    var exec_cfg = _execution("fp32")
    var init_cfg: ConfigurationRecord
    try:
        init_cfg = _validate_configuration_records(
            "kamerton:configuration:1.0",
            model,
            Optional[WorkloadConfiguration](),
            Optional(optimizer),
            exec_cfg^,
        )
    except _:
        raise Error("cyclic_init_configuration_refused")
    var outputs = _init_outputs(True)
    try:
        return prepare_initialization(
            init_cfg, AuthenticatedInitializationInput(7), outputs
        )
    except _:
        raise Error("cyclic_init_preparation_refused")


def _pair_input_payload(
    model: ModelConfiguration,
    pair_index: Int,
) raises -> RunnerInputPayload:
    var width = Int(model.input_width())
    var values = List[Float32](capacity=width)
    for col in range(width):
        var delta = Float32(pair_index + 1) * Float32(0.125)
        var base = Float32(col + 1) * Float32(0.25)
        values.append(base + delta if col % 2 == 0 else -base - delta)
    return _phase_tensor("input", values, [UInt64(1), UInt64(width)])


def _pair_target_payload(
    model: ModelConfiguration,
    recipe: CyclicTrainRecipe,
    pair_index: Int,
) raises -> RunnerInputPayload:
    var width = Int(model.output_width())
    if recipe == CyclicTrainRecipe.adamw32_ce:
        var cls = UInt64(pair_index % width)
        var view = _contiguous([cls], [UInt64(1)], _data_type("uint32"))
        var bytes = _encode("target", view)
        var ref_art = ArtifactReference(
            "target",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "target.stpk",
            String(len(bytes)),
            _hash(bytes),
        )
        return RunnerInputPayload(ref_art, bytes^)
    var values = List[Float32](capacity=width)
    for col in range(width):
        var sign = Float32(1.0) if col % 2 == 0 else Float32(-1.0)
        values.append(sign * Float32(pair_index + 1) * Float32(0.0625))
    return _phase_tensor("target", values, [UInt64(1), UInt64(width)])


def _overflow_target_payload(
    model: ModelConfiguration,
) raises -> RunnerInputPayload:
    var width = Int(model.output_width())
    var values = List[Float32](length=width, fill=Float32.MAX)
    return _phase_tensor("target", values, [UInt64(1), UInt64(width)])


def _append_step_pair(
    mut request: EngineRequest,
    mut inputs: List[RunnerInputPayload],
    ordinal: Int,
    inp: RunnerInputPayload,
    tgt: RunnerInputPayload,
) raises:
    var spelling = ordinal_text(ordinal)
    _add(
        request,
        inputs,
        "step_" + spelling + "_input",
        inp.bytes(),
        inp.reference().contract_id(),
        inp.reference().media_type(),
    )
    _add(
        request,
        inputs,
        "step_" + spelling + "_target",
        tgt.bytes(),
        tgt.reference().contract_id(),
        tgt.reference().media_type(),
    )


@fieldwise_init
struct _BaseTrainFixture(Movable):
    var request: EngineRequest
    var inputs: List[RunnerInputPayload]
    var model: ModelConfiguration

    def finalize(deinit self) raises -> _NativeArtifactFixture:
        var req = self.request^
        var inp = self.inputs^
        return _finalize_fixture(req, inp^)


def _target_train_configuration(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    optimizer: OptimizerConfiguration,
    compute: String,
    target: ExecutionTarget,
) raises -> ConfigurationRecord:
    if target.is_cpu():
        return _phase_configuration(model, workload, optimizer, compute)
    var exec_cfg = _execution(
        compute,
        backend_id="gpu_max",
        provider_id="project_owned_max",
        configuration_id="mojo_gpu_max_" + compute,
        target_id="gpu",
        device_id="hip_gpu0",
    )
    try:
        return _validate_configuration_records(
            "kamerton:configuration:1.0",
            model,
            Optional(workload),
            Optional(optimizer),
            exec_cfg^,
        )
    except _:
        raise Error("cyclic_train_gpu_cfg_refused")


def _build_base_train_fixture(
    compute: String,
    recipe: CyclicTrainRecipe,
    target: ExecutionTarget,
) raises -> _BaseTrainFixture:
    var model = _recipe_model(recipe)
    var workload = _recipe_workload(recipe)
    var optimizer = _recipe_optimizer(recipe)
    var configuration = _target_train_configuration(
        model, workload, optimizer, compute, target
    )
    var config_bytes: List[UInt8]
    try:
        config_bytes = serialize_configuration(configuration)
    except _:
        raise Error("cyclic_train_cfg_serialization_refused")
    var request = _parse(_init_request(True))
    request._configuration = _value(String(from_utf8=config_bytes))
    if not target.is_cpu():
        request._requested_execution._route = ExecutionRoute(
            "mojo",
            "gpu_max",
            "project_owned_max",
            "mojo_gpu_max_" + compute,
            "gpu",
            "hip_gpu0",
        )
    request._requested_execution._compute_dtype = compute
    request._requested_execution._storage_dtype = compute
    request._verb = "train"
    request._request_id = (
        "cyclic-cpu-train" if target.is_cpu() else "cyclic-max-gpu-train"
    )
    request._inputs = List[ArtifactReference]()
    request._expected_outputs = List[OutputDeclaration]()
    var inputs = List[RunnerInputPayload]()
    var initial = _recipe_initial_artifacts(model, optimizer)
    _append_initialized_artifacts(request, inputs, initial)
    _add(
        request,
        inputs,
        "freeze_selection",
        ascii_bytes(_recipe_freeze_json(recipe)),
        "kamerton:engine_protocol:1.0",
        "application/json",
    )
    return _BaseTrainFixture(request^, inputs^, model)


def _finalize_base(
    var base: _BaseTrainFixture,
) raises -> _NativeArtifactFixture:
    return base^.finalize()


def reparse_canonical_request(request: EngineRequest) raises -> EngineRequest:
    """Re-canonicalize a mutated test request so its authenticated digest stays valid."""
    var req_bytes: List[UInt8]
    try:
        req_bytes = _canonical_request_bytes(request)
    except _:
        raise Error("cyclic_train_request_canonicalization_refused")
    return _parse(String(from_utf8=req_bytes))


def _finalize_fixture(
    mut request: EngineRequest,
    var inputs: List[RunnerInputPayload],
) raises -> _NativeArtifactFixture:
    _append_train_output_declarations(request)
    return _NativeArtifactFixture(reparse_canonical_request(request), inputs^)


def _append_control(
    mut request: EngineRequest,
    mut inputs: List[RunnerInputPayload],
    control_document: String,
) raises:
    _add(
        request,
        inputs,
        "train_sequence_control",
        ascii_bytes(control_document),
        "kamerton:engine_protocol:1.0",
        "application/json",
    )


def build_cyclic_train_fixture(
    compute: String,
    control_document: String,
    pair_count: Int,
    recipe: CyclicTrainRecipe,
    target: ExecutionTarget,
) raises -> _NativeArtifactFixture:
    """Build a cyclic train fixture with K distinct (input, target) pairs."""
    var base = _build_base_train_fixture(compute, recipe, target)
    for idx in range(pair_count):
        _append_step_pair(
            base.request,
            base.inputs,
            idx,
            _pair_input_payload(base.model, idx),
            _pair_target_payload(base.model, recipe, idx),
        )
    _append_control(base.request, base.inputs, control_document)
    return _finalize_base(base^)


def build_unrolled_train_fixture(
    compute: String,
    total_steps: Int,
    pair_count: Int,
    recipe: CyclicTrainRecipe,
    target: ExecutionTarget,
) raises -> _NativeArtifactFixture:
    """Build an ordinary contiguous train fixture unrolling K cyclic pairs."""
    var base = _build_base_train_fixture(compute, recipe, target)
    for step_idx in range(total_steps):
        var pair_idx = step_idx % pair_count
        _append_step_pair(
            base.request,
            base.inputs,
            step_idx,
            _pair_input_payload(base.model, pair_idx),
            _pair_target_payload(base.model, recipe, pair_idx),
        )
    return _finalize_base(base^)


def build_cyclic_overflow_fixture(
    compute: String,
    control_document: String,
    target: ExecutionTarget,
) raises -> _NativeArtifactFixture:
    """Build a K=2 cyclic fixture whose pair 1 target overflows MSE loss."""
    var recipe = CyclicTrainRecipe.adamw32_mse
    var base = _build_base_train_fixture(compute, recipe, target)
    _append_step_pair(
        base.request,
        base.inputs,
        0,
        _pair_input_payload(base.model, 0),
        _pair_target_payload(base.model, recipe, 0),
    )
    _append_step_pair(
        base.request,
        base.inputs,
        1,
        _pair_input_payload(base.model, 1),
        _overflow_target_payload(base.model),
    )
    _append_control(base.request, base.inputs, control_document)
    return _finalize_base(base^)


def build_duplicate_pair_cyclic_fixture(
    compute: String,
    control_document: String,
) raises -> _NativeArtifactFixture:
    """Build a K=2 cyclic fixture whose pair 1 repeats pair 0 identity."""
    var recipe = CyclicTrainRecipe.adamw32_mse
    var base = _build_base_train_fixture(compute, recipe, ExecutionTarget.cpu())
    var inp = _pair_input_payload(base.model, 0)
    var tgt = _pair_target_payload(base.model, recipe, 0)
    _append_step_pair(base.request, base.inputs, 0, inp, tgt)
    _append_step_pair(base.request, base.inputs, 1, inp, tgt)
    _append_control(base.request, base.inputs, control_document)
    return _finalize_base(base^)


def build_downstream_resume_fixture(
    prior: _NativeArtifactFixture,
    next_outputs: List[List[UInt8]],
    report_bytes: List[UInt8],
) raises -> _NativeArtifactFixture:
    """Build a 1-step train request resuming from a cyclic checkpoint + report."""
    var request = prior.request.copy()
    request._request_id = "cyclic-downstream-resume"
    request._inputs = List[ArtifactReference]()
    request._expected_outputs = List[OutputDeclaration]()
    var inputs = List[RunnerInputPayload]()
    var out_decls = prior.request.expected_outputs()
    for idx in range(len(out_decls)):
        var name = out_decls[idx].name()
        var role = String(name[byte=5:])
        _add(
            request,
            inputs,
            role,
            next_outputs[idx],
            out_decls[idx].contract_id(),
            out_decls[idx].media_type(),
        )
    for idx in range(len(prior.inputs)):
        ref item = prior.inputs[idx]
        var name = item.reference().name()
        if (
            name == "initialization_record"
            or name == "freeze_selection"
            or name == "step_00000000_input"
            or name == "step_00000000_target"
        ):
            _add(
                request,
                inputs,
                name,
                item.bytes(),
                item.reference().contract_id(),
                item.reference().media_type(),
            )
    _add(
        request,
        inputs,
        "parameter_state_report",
        report_bytes,
        "kamerton:engine_protocol:1.0",
        "application/json",
    )
    return _finalize_fixture(request, inputs^)
