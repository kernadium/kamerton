"""Exact authenticated parameter-state fixtures and typed load assertions."""

from std.collections import List

from kamerton_mojo.configuration import ModelConfiguration
from kamerton_mojo.data_type import ElementDataType, TensorView
from kamerton_mojo.engine import (
    capture_parameters,
    load_state,
    EngineStateArtifact,
    EngineStateError,
    InitializedEngine,
)
from kamerton_mojo import tensorpack
from tests.byte_support import _u32_le_payload
from tests.graph.graph_forward_support import _model
from tests.tensor_view_support import _data_type


def _state_model() raises -> ModelConfiguration:
    return _model(
        output_width=1,
        input_width=1,
        model_width=1,
        intermediate_width=1,
    )


def _record(
    name: String,
    data_type: ElementDataType,
    shape: List[UInt64],
    payload: List[UInt8],
) raises -> tensorpack.TensorRecord:
    try:
        return tensorpack.TensorRecord(name, data_type, shape, payload)
    except error:
        raise Error("unexpected_state_record_refusal:" + error.identifier())


def _state_records(
    engine: InitializedEngine,
    wrong_first_data_type: Bool = False,
    nonfinite_first_value: Bool = False,
    extra_record: Bool = False,
) raises -> List[tensorpack.TensorRecord]:
    var records = List[tensorpack.TensorRecord](
        capacity=Int(engine.parameter_count())
    )
    var fp32 = _data_type("fp32")
    var uint32 = _data_type("uint32")
    for parameter_index in range(Int(engine.parameter_count())):
        var logical_index = UInt64(parameter_index)
        var storage_bits: List[UInt64]
        try:
            storage_bits = engine.parameter_storage_bits_at(logical_index)
        except error:
            raise Error("unexpected_state_value_refusal:" + error.identifier())
        if parameter_index == 0 and nonfinite_first_value:
            storage_bits[0] = UInt64(0x7F800000)
        var name: String
        var shape: List[UInt64]
        try:
            name = engine.parameter_name_at(logical_index)
            shape = engine.parameter_shape_at(logical_index)
        except error:
            raise Error(
                "unexpected_state_descriptor_refusal:" + error.identifier()
            )
        records.append(
            _record(
                name,
                uint32 if parameter_index == 0
                and wrong_first_data_type else fp32,
                shape,
                _u32_le_payload(storage_bits),
            )
        )
    if extra_record:
        records.append(
            _record(
                "unexpected.parameter",
                fp32,
                [UInt64(1)],
                _u32_le_payload([UInt64(0)]),
            )
        )
    return records^


def _state_bytes(
    engine: InitializedEngine,
    wrong_first_data_type: Bool = False,
    nonfinite_first_value: Bool = False,
    extra_record: Bool = False,
) raises -> List[UInt8]:
    var budget = tensorpack.ResourceBudget(UInt64.MAX, UInt32.MAX, UInt64.MAX)
    var records = _state_records(
        engine,
        wrong_first_data_type,
        nonfinite_first_value,
        extra_record,
    )
    try:
        return tensorpack.write_tensor_pack(records, budget)
    except error:
        raise Error("unexpected_state_encode_refusal:" + error.identifier())


def _hash(bytes: List[UInt8]) raises -> String:
    try:
        return tensorpack.hash_tensor_pack(bytes)
    except error:
        raise Error("unexpected_state_hash_refusal:" + error.identifier())


def _artifact(
    bytes: List[UInt8], parameter_generation_id: String
) raises -> EngineStateArtifact:
    var identity = _hash(bytes)
    try:
        return EngineStateArtifact(
            UInt64(len(bytes)),
            identity,
            parameter_generation_id,
            parameter_generation_id,
        )
    except error:
        raise Error("unexpected_state_artifact_refusal:" + error.identifier())


def _load(
    mut engine: InitializedEngine,
    bytes: List[UInt8],
    artifact: EngineStateArtifact,
) raises:
    try:
        load_state(engine, bytes, artifact)
    except error:
        raise Error("unexpected_state_load_refusal:" + error.identifier())


def _load_refusal(
    mut engine: InitializedEngine,
    bytes: List[UInt8],
    artifact: EngineStateArtifact,
) -> String:
    try:
        load_state(engine, bytes, artifact)
    except error:
        return error.identifier()
    return "not_refused"


def _zeros(count: Int) -> String:
    var result = String()
    for _ in range(count):
        result += "0"
    return result


def _artifact_with(
    byte_count: UInt64, sha256: String, parameter_generation_id: String
) raises -> EngineStateArtifact:
    try:
        return EngineStateArtifact(
            byte_count, sha256, parameter_generation_id, parameter_generation_id
        )
    except error:
        raise Error("unexpected_state_artifact_refusal:" + error.identifier())


def _parameter_bits(
    engine: InitializedEngine, logical_index: UInt64
) raises -> List[UInt64]:
    try:
        return engine.parameter_storage_bits_at(logical_index)
    except error:
        raise Error("unexpected_parameter_bits_refusal:" + error.identifier())
