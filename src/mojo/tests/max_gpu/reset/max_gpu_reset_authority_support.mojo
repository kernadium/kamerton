"""Authenticated reset material, continuity, authority and trained resident fixtures."""

from std.collections import List

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ModelConfiguration,
)
from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.optimizer import (
    OptimizerResetCoordinate,
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    OptimizerResetSelection,
)
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceContinuity,
    _OptimizerDeviceResetAuthority,
)
from kamerton_mojo.optimizer.reset.reset_authority_types import (
    OptimizerResetAuthorityValues,
    OptimizerResetRequest,
)
from kamerton_mojo.optimizer.reset.reset_event_encoding import (
    _encode_reset_generation_projection,
)
from kamerton_mojo.optimizer.state_support.state_dump import (
    _encode_neuron_reset_ledger,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import _hash
from kamerton_mojo.runner.optimizer.model_trainer import ModelTrainer
from kamerton_mojo.runner.optimizer.optimizer_parameter_transaction import (
    _admit_device_reset_authority,
)
from tests.graph.graph_forward_support import _initialize, _model, _workload
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_uint64,
)
from tests.max_gpu.training.max_gpu_training_phase_support import (
    _gpu_trainer,
    _phase_configuration,
    _trainer_step,
)
from tests.max_gpu.training.max_gpu_training_reference_support import (
    _hybrid_configuration,
    _hybrid_values,
)
from tests.optimizer.reset.optimizer_reset_material_support import _Provider
from tests.optimizer.reset.optimizer_reset_state_support import (
    _ACTION_SHA256,
    _FAULT_NONE,
    _PRNG_SEMANTICS_ID,
    _reset_versions,
)
from tests.optimizer.step.optimizer_step_support import _configuration


def _reset_model() raises -> ModelConfiguration:
    return _model(
        block_count=1,
        input_width=64,
        model_width=64,
        intermediate_width=64,
        output_width=64,
        output_bias=True,
    )


def _selection(intermediate_index: UInt64) -> OptimizerResetSelection:
    return OptimizerResetSelection(
        _coordinate=OptimizerResetCoordinate(
            _block_number=0,
            _intermediate_index=intermediate_index,
        ),
        _update_cohort_ordinal=UInt64(128) + intermediate_index,
        _neuron_reset_generation=UInt32(1),
    )


def _selections() -> List[OptimizerResetSelection]:
    var result = List[OptimizerResetSelection](capacity=2)
    result.append(_selection(1))
    result.append(_selection(2))
    return result^


def _reset_continuity(
    trainer: ModelTrainer[MaxGpuOptimizerOps[DType.float32]],
) raises -> _OptimizerDeviceContinuity:
    try:
        return trainer.resident_state.continuity.value().copy()
    except error:
        raise Error("unexpected_reset_continuity_refusal:" + error.identifier())


def _material_request(
    trainer: ModelTrainer[MaxGpuOptimizerOps[DType.float32]],
    selections: List[OptimizerResetSelection],
) raises -> OptimizerResetMaterialRequest:
    var current = _reset_continuity(trainer)
    return OptimizerResetMaterialRequest(
        "kamerton:configuration:1.0",
        current.configuration_sha256,
        trainer.parameter_generation_id(),
        "0x0000000000000123",
        current.initialization_sha256,
        selections,
        _PRNG_SEMANTICS_ID,
        _reset_versions(),
    )


def _reset_authority(
    mut trainer: ModelTrainer[MaxGpuOptimizerOps[DType.float32]],
    request: OptimizerResetMaterialRequest,
    result: OptimizerResetMaterialResult,
) raises -> _OptimizerDeviceResetAuthority:
    var current = _reset_continuity(trainer)
    var configuration = _phase_configuration(
        trainer.engine.model_configuration(),
        trainer.engine.workload_configuration(),
        trainer.resident_state.configuration,
        "fp32",
    )
    var coordinates = List[OptimizerResetCoordinate]()
    var count = _device_uint64(
        trainer.engine._backend._state.context, trainer.buffers.update_count.buf
    )
    try:
        var ledger_payload = _encode_neuron_reset_ledger(
            trainer.engine.model_configuration(), current.ledger
        )
        for index in range(Int(request.selection_count())):
            coordinates.append(request.selection_at(UInt64(index)).coordinate())
        var authorities = OptimizerResetAuthorityValues(
            request.configuration_identity(),
            request.configuration_sha256(),
            request.current_parameter_generation_id(),
            request.parameter_seed_identity(),
            _hash(ledger_payload),
            request.initialization_lineage_identity_sha256(),
            _ACTION_SHA256,
            "",
            request.prng_semantics_id(),
            request.record_versions(),
        )
        var reset = OptimizerResetRequest(
            coordinates, ledger_payload, authorities^
        )
        return _admit_device_reset_authority(
            configuration^, current, count, reset, result
        )
    except error:
        raise Error("trainer:" + error.identifier())


def _expected_reset_generation(
    authority: _OptimizerDeviceResetAuthority,
) raises -> String:
    var bytes = List[UInt8]()
    for byte in String("kamerton-mojo-reset-generation-v1").as_bytes():
        bytes.append(byte)
    bytes.append(UInt8(0))
    try:
        var projection = _encode_reset_generation_projection(authority.prepared)
        for byte in projection:
            bytes.append(byte)
        return _hash(bytes)
    except error:
        raise Error("unexpected_reset_generation_refusal:" + error.identifier())


def _material_result(
    model: ModelConfiguration,
    request: OptimizerResetMaterialRequest,
    fault: UInt8 = _FAULT_NONE,
) raises -> OptimizerResetMaterialResult:
    var provider = _Provider(
        _model=model,
        _initialization_input=AuthenticatedInitializationInput(UInt64(0x123)),
        _fault=fault,
    )
    try:
        return provider.materialize_reset_material(request)
    except error:
        raise Error("unexpected_reset_material_refusal:" + error.identifier())


def _trained_optimizer_trainer[
    hybrid: Bool
](model: ModelConfiguration) raises -> ModelTrainer[
    MaxGpuOptimizerOps[DType.float32]
]:
    var opt = _hybrid_configuration() if hybrid else _configuration()
    var trainer = _gpu_trainer[DType.float32](
        _initialize(model, UInt64(0x123)), _workload(1), opt
    )
    _ = _trainer_step(
        trainer,
        _hybrid_values(64, 0),
        _hybrid_values(64, 5),
        "reset-prior-step",
    )
    return trainer^


def _trained_hybrid_trainer(
    model: ModelConfiguration,
) raises -> ModelTrainer[MaxGpuOptimizerOps[DType.float32]]:
    return _trained_optimizer_trainer[True](model)
