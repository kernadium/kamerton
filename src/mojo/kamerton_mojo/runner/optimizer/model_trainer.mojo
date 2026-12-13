"""Single device-generic ModelTrainer shared across CPU and MAX GPU."""

from std.collections import List

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    WorkloadConfiguration,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerBuffers,
    ModelOptimizerOps,
)
from kamerton_mojo.engine.device_backend import ModelExecutionFailure
from kamerton_mojo.engine.model_backward_result import (
    ModelBackwardResult,
    ModelGradientBuffer,
    download_f32_checked,
)
from kamerton_mojo.engine.model_engine import (
    ForwardOutputCapture,
    ModelEngine,
    ModelLossInput,
)
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceContinuity,
    _OptimizerDeviceResetAuthority,
)
from kamerton_mojo.optimizer.device.device_update_authority import (
    _OptimizerDeviceUpdateAuthority,
)
from kamerton_mojo.optimizer.persistence_types import OptimizerStateAndLedger
from kamerton_mojo.optimizer.reset.reset_material_types import (
    OptimizerResetMaterialResult,
)
from kamerton_mojo.optimizer.resident.resident_reset_ports import (
    _ResidentResetRequest,
    _resident_accept_reset,
    _resident_reset_request,
)
from kamerton_mojo.optimizer.resident.resident_state_ports import (
    _OptimizerResidentState,
    _ResidentUpdateRequest,
    _resident_accept_update,
    _resident_update_continuity,
    _resident_update_request,
)
from kamerton_mojo.runner.operation_failure import OperationFailure
from kamerton_mojo.runner.optimizer.model_checkpoint import (
    ModelCheckpointPublication,
    load_model_optimizer_checkpoint,
    publish_model_checkpoint,
)
from kamerton_mojo.runner.optimizer.optimizer_gradient_source import (
    upload_supplied_gradients,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from kamerton_mojo.tensorpack import TensorRecord


@fieldwise_init
struct ModelTrainStepResult(Movable):
    """Completed resident train step generations and stored scalar loss."""

    var before_generation: String
    var after_generation: String
    var loss_bits: List[UInt64]


@fieldwise_init
struct ModelTerminalTrainStep(Movable):
    """Terminal train-step output, backward observations, and step identity."""

    var output_bits: List[UInt64]
    var backward: ModelBackwardResult
    var before_generation: String
    var after_generation: String


def model_trainer_failure(error: ModelExecutionFailure) -> OperationFailure:
    return OperationFailure(error.exit_code(), False, error.message())


def model_trainer_error(error: Error) -> OperationFailure:
    return OperationFailure(1, False, String(error))


def loss_input_from_authority(
    workload: WorkloadConfiguration,
    authority: _OptimizerDeviceUpdateAuthority,
) raises ModelExecutionFailure -> ModelLossInput:
    """Build one reusable ModelLossInput from a validated pair authority."""
    var loss_id: String
    try:
        loss_id = workload.loss_identity().identifier()
    except _:
        raise ModelExecutionFailure.execution("trainer:loss_identity_refused")
    if loss_id == "mean_squared_error":
        return ModelLossInput.mse(authority.target_f32.copy())
    return ModelLossInput.cross_entropy(authority.target_bits.copy())


def _prepare_model_reset_request[
    Ops: ModelOptimizerOps
](
    mut engine: ModelEngine[Ops.Backend],
    mut ops: Ops,
    resident_state: _OptimizerResidentState,
    mut fingerprint_template: Ops.U8,
    fingerprint_offsets: List[Int],
    observed: UInt64,
    authority: _OptimizerDeviceResetAuthority,
    material: OptimizerResetMaterialResult,
) raises ModelExecutionFailure -> _ResidentResetRequest:
    var next_cont: _OptimizerDeviceContinuity
    var variant = resident_state.configuration.optimizer_variant().identifier()
    try:
        var cur = authority.source(resident_state.continuity, observed)
        authority.require_binding(
            cur,
            engine.model_configuration(),
            resident_state.configuration,
            engine.parameter_generation_id(),
            engine.parameter_seed(),
            observed,
        )
        authority.require_material(material)
        next_cont = authority.next_continuity(cur)
    except error:
        raise ModelExecutionFailure.execution("trainer:" + error.identifier())
    try:
        var actual_fp = ops.compute_parameter_fingerprint(
            engine._backend,
            engine._masters,
            fingerprint_template,
            fingerprint_offsets,
        )
        if engine.has_parameter_fingerprint():
            if actual_fp != engine.parameter_fingerprint_sha256():
                raise Error("trainer:parameter_fingerprint_mismatch")
        else:
            engine.set_parameter_fingerprint_sha256(actual_fp)
        var init_sha = next_cont.initialization_sha256
        return _resident_reset_request(
            engine.model_configuration(),
            resident_state,
            engine.parameter_generation_id(),
            engine.parameter_seed(),
            authority.configuration_sha256,
            init_sha,
            authority.material_request(),
            material,
            variant,
            next_cont^,
        )
    except error:
        raise ModelExecutionFailure.execution(String(error))


def _require_model_update_authority[
    Ops: ModelOptimizerOps
](
    engine: ModelEngine[Ops.Backend],
    resident_state: _OptimizerResidentState,
    authority: _OptimizerDeviceUpdateAuthority,
) raises ModelExecutionFailure:
    if (
        not engine.has_parameter_seed()
        or resident_state.generation != engine.parameter_generation_id()
    ):
        raise ModelExecutionFailure.execution(
            "trainer:optimizer_authority_state_mismatch"
        )
    var expected_var: String
    try:
        expected_var = (
            authority.configuration.optimizer_configuration()
            .optimizer_variant()
            .identifier()
        )
    except _:
        raise ModelExecutionFailure.execution(
            "trainer:optimizer_configuration_refused"
        )
    if (
        resident_state.configuration.optimizer_variant().identifier()
        != expected_var
    ):
        raise ModelExecutionFailure.execution(
            "trainer:optimizer_variant_mismatch"
        )
    try:
        authority.require_binding(
            engine.model_configuration(),
            engine.workload_configuration(),
            resident_state.configuration,
            engine.parameter_generation_id(),
            engine.parameter_seed(),
            engine.storage_dtype_identifier(),
        )
    except error:
        raise ModelExecutionFailure.execution("trainer:" + error.identifier())


struct ModelTrainer[Ops: ModelOptimizerOps](Movable):
    """Single resident training, optimizer, and reset owner for CPU and GPU."""

    var engine: ModelEngine[Self.Ops.Backend]
    var ops: Self.Ops
    var resident_state: _OptimizerResidentState
    var buffers: ModelOptimizerBuffers[
        Self.Ops.Backend.F32, Self.Ops.U8, Self.Ops.U64
    ]
    var fingerprint_template: Self.Ops.U8
    var fingerprint_offsets: List[Int]
    var update_count: UInt64
    var _status: Self.Ops.Backend.I32
    var _last_loss: Optional[Self.Ops.Backend.F32]

    def __init__(
        out self,
        var engine: ModelEngine[Self.Ops.Backend],
        var ops: Self.Ops,
        source: _EngineParameterSource,
        configuration: ConfigurationRecord,
        candidate: OptimizerStateAndLedger,
        continuity: _OptimizerDeviceContinuity,
    ) raises:
        var loaded = load_model_optimizer_checkpoint(
            engine, ops, source, configuration, candidate, continuity
        )
        var status = engine._backend.alloc_i32(1)
        engine._backend.reset_status(status)
        self.engine = engine^
        self.ops = ops^
        self.resident_state = loaded.resident_state.take()
        self.buffers = loaded.buffers.take()
        self.fingerprint_template = loaded.fingerprint_template.take()
        self.fingerprint_offsets = loaded.fingerprint_offsets.copy()
        self.update_count = loaded.update_count
        self._status = status^
        self._last_loss = Optional[Self.Ops.Backend.F32]()

    def parameter_generation_id(self) -> String:
        return self.engine.parameter_generation_id()

    def parameter_fingerprint_sha256(
        mut self,
    ) raises ModelExecutionFailure -> String:
        if self.engine.has_parameter_fingerprint():
            return self.engine.parameter_fingerprint_sha256()
        var computed: String
        try:
            computed = self.ops.compute_parameter_fingerprint(
                self.engine._backend,
                self.engine._masters,
                self.fingerprint_template,
                self.fingerprint_offsets,
            )
        except error:
            raise ModelExecutionFailure.execution(String(error))
        self.engine.set_parameter_fingerprint_sha256(computed)
        return computed

    def has_forward_cache(self) -> Bool:
        return self.engine.has_forward_cache()

    def current_update_count(self) -> UInt64:
        return self.update_count

    def storage_dtype_identifier(self) -> String:
        return self.engine.storage_dtype_identifier()

    def _observe_update_count(mut self) raises ModelExecutionFailure -> UInt64:
        var counts: List[UInt64]
        try:
            counts = self.ops.download_u64(
                self.engine._backend, self.buffers.update_count
            )
        except error:
            raise ModelExecutionFailure.execution(String(error))
        if len(counts) != 1:
            raise ModelExecutionFailure.execution(
                "trainer:update_count_observation_refused"
            )
        return counts[0]

    def _commit_update(
        mut self,
        mut gradients: List[ModelGradientBuffer[Self.Ops.Backend]],
        authority: _OptimizerDeviceUpdateAuthority,
    ) raises ModelExecutionFailure -> Tuple[String, String]:
        var observed = self._observe_update_count()
        var request: _ResidentUpdateRequest
        try:
            var continuity = _resident_update_continuity(
                self.resident_state, authority, observed
            )
            request = _resident_update_request(
                self.engine.model_configuration(),
                self.resident_state,
                authority,
                continuity^,
            )
        except error:
            raise ModelExecutionFailure.execution(
                "trainer:" + error.identifier()
            )
        var step_out = self.ops.apply_update(
            self.engine._backend,
            self.engine._masters,
            gradients,
            self.buffers,
            request.numerical,
            self._status,
        )
        var before = self.engine.parameter_generation_id()
        var next_gen: String
        try:
            next_gen = authority.derive_generation()
        except error:
            raise ModelExecutionFailure.execution(
                "trainer:" + error.identifier()
            )
        # Keep adopt_updated_masters ahead of resident_state mutation so BF16
        # cast overflow leaves engine, buffers, resident_state, and count intact.
        self.engine.adopt_updated_masters(
            step_out.next_masters.take(),
            next_gen,
        )
        try:
            _ = _resident_accept_update(
                self.resident_state,
                request^.take_continuity(),
                authority,
            )
        except error:
            raise ModelExecutionFailure.execution(
                "trainer:" + error.identifier()
            )
        self.buffers.parameter_states = step_out.next_states.take()
        self.buffers.first_beta_products = step_out.next_first_products.take()
        self.buffers.second_beta_products = step_out.next_second_products.take()
        self.buffers.update_count = step_out.next_update_count.take()
        self.update_count += UInt64(1)
        return (before, next_gen)

    def apply_supplied_gradients(
        mut self,
        authority: _OptimizerDeviceUpdateAuthority,
        records: List[TensorRecord],
        expected_gradient_sha256: String,
    ) raises ModelExecutionFailure -> Tuple[String, String]:
        if self.engine.has_forward_cache():
            raise ModelExecutionFailure.execution(
                "trainer:gradient_ingress_state_refused"
            )
        _require_model_update_authority[Self.Ops](
            self.engine, self.resident_state, authority
        )
        var gradients = upload_supplied_gradients(
            self.ops,
            self.engine._backend,
            self.engine.model_configuration(),
            records,
        )
        var actual_sha: String
        try:
            actual_sha = self.ops.compute_gradient_digest(
                self.engine._backend, gradients, self.buffers
            )
        except error:
            raise ModelExecutionFailure.execution(String(error))
        if actual_sha != expected_gradient_sha256:
            raise ModelExecutionFailure.execution(
                "trainer:gradient_identity_mismatch"
            )
        return self._commit_update(gradients, authority)

    def apply_reset(
        mut self,
        authority: _OptimizerDeviceResetAuthority,
        material: OptimizerResetMaterialResult,
    ) raises ModelExecutionFailure -> String:
        if (
            not self.engine.has_parameter_seed()
            or self.engine.has_forward_cache()
        ):
            raise ModelExecutionFailure.execution("trainer:reset_state_refused")
        var observed = self._observe_update_count()
        var selected = _prepare_model_reset_request(
            self.engine,
            self.ops,
            self.resident_state,
            self.fingerprint_template,
            self.fingerprint_offsets,
            observed,
            authority,
            material,
        )
        var reset_out = self.ops.apply_reset(
            self.engine._backend,
            self.engine._masters,
            self.buffers,
            self.fingerprint_template,
            self.fingerprint_offsets,
            selected.numerical,
            self._status,
        )
        var next_gen = authority.next_generation
        self.engine.adopt_updated_masters(
            reset_out.next_masters.take(),
            next_gen,
            reset_out.next_fingerprint_sha256,
        )
        self.buffers.parameter_states = reset_out.next_states.take()
        self.buffers.first_beta_products = reset_out.next_first_products.take()
        self.buffers.second_beta_products = (
            reset_out.next_second_products.take()
        )
        _resident_accept_reset(
            self.resident_state, selected^.take_continuity(), next_gen
        )
        return next_gen

    def execute_resident_train_step(
        mut self,
        authority: _OptimizerDeviceUpdateAuthority,
        loss_input: ModelLossInput,
        batch_identity: String,
        output_capture: ForwardOutputCapture,
    ) raises ModelExecutionFailure -> ModelTrainStepResult:
        _require_model_update_authority[Self.Ops](
            self.engine, self.resident_state, authority
        )
        var fwd = self.engine.execute_forward(
            authority.input_f32, batch_identity, loss_input, output_capture
        )
        var backward_out = self.engine.execute_backward_buffers(batch_identity)
        var before, after = self._commit_update(
            backward_out.buffers.parameter_gradients, authority
        )
        self._last_loss = Optional[Self.Ops.Backend.F32]()
        if not output_capture.capture_loss():
            if backward_out.cache.loss_cache.loss:
                self._last_loss = Optional(
                    backward_out.cache.loss_cache.loss.take()
                )
        _ = backward_out^
        return ModelTrainStepResult(before, after, fwd.loss_bits.copy())

    def download_last_loss_bits(
        mut self,
    ) raises ModelExecutionFailure -> List[UInt64]:
        if not self._last_loss:
            raise ModelExecutionFailure.execution("trainer:last_loss_absent")
        return download_f32_checked(
            self.engine._backend, self._last_loss.value()
        )

    def execute_train_step_with_artifacts(
        mut self,
        authority: _OptimizerDeviceUpdateAuthority,
        batch_identity: String,
    ) raises ModelExecutionFailure -> ModelTerminalTrainStep:
        _require_model_update_authority[Self.Ops](
            self.engine, self.resident_state, authority
        )
        var loss_in = loss_input_from_authority(
            self.engine.workload_configuration(), authority
        )
        var fwd = self.engine.execute_forward(
            authority.input_f32,
            batch_identity,
            loss_in,
            ForwardOutputCapture.capture(),
        )
        var backward_out = self.engine.execute_backward_buffers(batch_identity)
        var reverse = self.engine.materialize_backward(
            backward_out.cache, backward_out.buffers
        )
        var before, after = self._commit_update(
            backward_out.buffers.parameter_gradients, authority
        )
        return ModelTerminalTrainStep(
            fwd.output_bits.copy(), reverse^, before, after
        )

    def publish_checkpoint(
        mut self, configuration: ConfigurationRecord
    ) raises -> ModelCheckpointPublication:
        return publish_model_checkpoint(
            self.engine,
            self.ops,
            self.resident_state,
            self.buffers,
            self.fingerprint_template,
            self.fingerprint_offsets,
            configuration,
        )
