"""Deterministic diagnostic registries, reductions, and identities."""

from std.collections import List
from std.memory import bitcast

from kamerton_mojo.configuration import (
    ModelConfiguration,
    ParameterKind,
    ParameterShapeDescriptor,
    ParameterShapePlan,
)
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.diagnostics.errors import DiagnosticError
from kamerton_mojo.diagnostics.types import (
    DIAGNOSTIC_FIELD_CONTRACT_ID,
    DiagnosticEvidenceDisposition,
    DiagnosticField,
    DiagnosticLevel,
    DiagnosticNumericKind,
    DiagnosticProvenanceClass,
    DiagnosticUnavailableReason,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.diagnostics.metric_values import (
    DiagnosticMetric,
    DiagnosticRawValue,
)
from kamerton_mojo.diagnostics.numeric_storage import (
    DiagnosticNumericMatrix,
    DiagnosticNumericSeries,
    DiagnosticSubject,
)


# Contract: the raw-v1 registry selects the DIAGNOSTICS section
# 2 exactly. Changing any threshold, block extent, or resource bound changes
# that registry's subjects or observed raw values.
comptime _MAXIMUM_SUBJECT_COUNT = UInt64(1000000)
comptime _WEIGHT_BLOCK_ELEMENT_COUNT = UInt64(256)
comptime _ZERO_ABSOLUTE = 1.0e-8
comptime _NEAR_ZERO_ABSOLUTE = 1.0e-4
comptime _DEAD_ZERO_FRACTION = 0.99
comptime _HIGH_ERROR_CORRELATION = 0.5
comptime _SATURATED_OPEN_MEAN = 0.99
comptime _SATURATED_CLOSED_MEAN = 0.01
comptime _WEIGHT_RATIO_EPSILON = 1.0e-12


def _append_text(mut destination: List[UInt8], value: String):
    destination.extend(value.as_bytes())
    destination.append(0)


def _append_raw_u64(mut destination: List[UInt8], value: UInt64):
    for index in range(8):
        destination.append(UInt8(value >> UInt64(index * 8)))


def _hash(bytes: List[UInt8]) raises DiagnosticError -> String:
    try:
        return _sha256_hex(bytes)
    except _:
        raise DiagnosticError.invalid_formula_result


def _snapshot_identity(
    configuration_sha256: String,
    engine_identity_sha256: String,
    optimizer_identity_sha256: String,
    optimizer_present: Bool,
) raises DiagnosticError -> String:
    var bytes = List[UInt8]()
    _append_text(bytes, "kamerton.diagnostic-snapshot/v1")
    _append_text(bytes, configuration_sha256)
    _append_text(bytes, engine_identity_sha256)
    _append_text(
        bytes,
        optimizer_identity_sha256 if optimizer_present else "no_optimizer_snapshot",
    )
    return _hash(bytes)


def _descriptor(
    plan: ParameterShapePlan, parameter_index: Int32
) raises DiagnosticError -> ParameterShapeDescriptor:
    try:
        return plan.descriptor_at(Int64(parameter_index))
    except _:
        raise DiagnosticError.parameter_plan_mismatch


def _parameter_extent(
    plan: ParameterShapePlan, parameter_index: Int32
) raises DiagnosticError -> UInt64:
    try:
        return (
            plan.descriptor_at(Int64(parameter_index))
            .shape()
            .checked_element_count()
        )
    except _:
        raise DiagnosticError.parameter_plan_mismatch


def _weight_block_count(
    descriptor: ParameterShapeDescriptor,
) raises DiagnosticError -> UInt64:
    if descriptor.kind() != ParameterKind.matrix_weight:
        return 1
    var element_count: UInt64
    try:
        element_count = descriptor.shape().checked_element_count()
    except _:
        raise DiagnosticError.parameter_plan_mismatch
    if element_count > UInt64.MAX - (_WEIGHT_BLOCK_ELEMENT_COUNT - 1):
        raise DiagnosticError.subject_resource_bound
    return (
        element_count + _WEIGHT_BLOCK_ELEMENT_COUNT - 1
    ) // _WEIGHT_BLOCK_ELEMENT_COUNT


def _subject_registry_count(
    model: ModelConfiguration, plan: ParameterShapePlan
) raises DiagnosticError -> UInt64:
    var count = UInt64(model.block_count()) * UInt64(model.intermediate_width())
    if count > UInt64.MAX - UInt64(model.block_count()) - 1:
        raise DiagnosticError.subject_resource_bound
    count += UInt64(model.block_count()) + 1
    if count > _MAXIMUM_SUBJECT_COUNT or count > UInt64(Int.MAX):
        raise DiagnosticError.subject_resource_bound
    for parameter_index in range(Int(plan.descriptor_count())):
        var descriptor = _descriptor(plan, Int32(parameter_index))
        var block_count = _weight_block_count(descriptor)
        if count > UInt64.MAX - block_count:
            raise DiagnosticError.subject_resource_bound
        count += block_count
        if count > _MAXIMUM_SUBJECT_COUNT or count > UInt64(Int.MAX):
            raise DiagnosticError.subject_resource_bound

    return count


def _subject_registry(
    model: ModelConfiguration, plan: ParameterShapePlan
) raises DiagnosticError -> List[DiagnosticSubject]:
    var count = _subject_registry_count(model, plan)

    var subjects = List[DiagnosticSubject](capacity=Int(count))
    for block_number in range(Int(model.block_count())):
        for neuron_index in range(Int(model.intermediate_width())):
            subjects.append(
                DiagnosticSubject.neuron(
                    Int32(block_number), Int32(neuron_index)
                )
            )
    for parameter_index in range(Int(plan.descriptor_count())):
        var descriptor = _descriptor(plan, Int32(parameter_index))
        var block_count = _weight_block_count(descriptor)
        for block_ordinal in range(Int(block_count)):
            subjects.append(
                DiagnosticSubject.weight_block(
                    Int32(parameter_index), Int32(block_ordinal)
                )
            )
    for layer_ordinal in range(Int(model.block_count()) + 1):
        subjects.append(DiagnosticSubject.layer(Int32(layer_ordinal)))
    if UInt64(len(subjects)) != count:
        raise DiagnosticError.parameter_plan_mismatch
    return subjects^


def _weight_block_range(
    plan: ParameterShapePlan, subject: DiagnosticSubject
) raises DiagnosticError -> Tuple[UInt64, UInt64]:
    var parameter_index = subject.primary_ordinal()
    var block_ordinal = subject.member_ordinal()
    var descriptor = _descriptor(plan, parameter_index)
    var block_count = _weight_block_count(descriptor)
    if block_ordinal < 0 or UInt64(block_ordinal) >= block_count:
        raise DiagnosticError.parameter_plan_mismatch
    var element_count = _parameter_extent(plan, parameter_index)
    if descriptor.kind() != ParameterKind.matrix_weight:
        return (0, element_count)
    var start = UInt64(block_ordinal) * _WEIGHT_BLOCK_ELEMENT_COUNT
    var remaining = element_count - start
    return (
        start,
        _WEIGHT_BLOCK_ELEMENT_COUNT if remaining
        > _WEIGHT_BLOCK_ELEMENT_COUNT else remaining,
    )


struct _Evaluation(Movable):
    var disposition: DiagnosticEvidenceDisposition
    var values: List[DiagnosticRawValue]
    var provenance_identity_sha256: String
    var unavailable_reason: DiagnosticUnavailableReason

    def __init__(
        out self,
        disposition: DiagnosticEvidenceDisposition,
        values: List[DiagnosticRawValue],
        provenance_identity_sha256: String,
        unavailable_reason: DiagnosticUnavailableReason,
    ):
        self.disposition = disposition
        self.values = values.copy()
        self.provenance_identity_sha256 = provenance_identity_sha256
        self.unavailable_reason = unavailable_reason

    def values_copy(self) -> List[DiagnosticRawValue]:
        return self.values.copy()


def _observed(
    field: DiagnosticField,
    values: List[DiagnosticRawValue],
    provenance_identity_sha256: String,
) raises DiagnosticError -> _Evaluation:
    if UInt8(
        len(values)
    ) != field.component_count() or not _is_lowercase_sha256(
        provenance_identity_sha256
    ):
        raise DiagnosticError.invalid_formula_result
    for index in range(len(values)):
        if values[index].numeric_kind() != field.component_kind(UInt8(index)):
            raise DiagnosticError.invalid_formula_result
    return _Evaluation(
        DiagnosticEvidenceDisposition.observed,
        values,
        provenance_identity_sha256,
        DiagnosticUnavailableReason.activation_source_unavailable,
    )


def _no_evidence(reason: DiagnosticUnavailableReason) -> _Evaluation:
    var values = List[DiagnosticRawValue]()
    return _Evaluation(
        DiagnosticEvidenceDisposition.no_evidence, values, "", reason
    )


def _evaluation_identity(
    configuration_sha256: String,
    snapshot_identity_sha256: String,
    subject: DiagnosticSubject,
    field: DiagnosticField,
    evaluation: _Evaluation,
) raises DiagnosticError -> String:
    var bytes = List[UInt8]()
    _append_text(bytes, "kamerton.diagnostic-formula-evaluation/v1")
    _append_text(bytes, configuration_sha256)
    _append_text(bytes, snapshot_identity_sha256)
    _append_text(bytes, subject.canonical_identity())
    _append_text(bytes, field.field_id())
    _append_text(bytes, field.formula_id())
    _append_text(bytes, evaluation.disposition.identifier())
    _append_text(
        bytes,
        evaluation.provenance_identity_sha256 if evaluation.disposition
        == DiagnosticEvidenceDisposition.observed else "no_evidence",
    )
    _append_text(
        bytes,
        evaluation.unavailable_reason.identifier() if evaluation.disposition
        == DiagnosticEvidenceDisposition.no_evidence else "evidence_available",
    )
    _append_text(
        bytes,
        evaluation.unavailable_reason.message() if evaluation.disposition
        == DiagnosticEvidenceDisposition.no_evidence else "evidence_available",
    )
    for component_index in range(Int(field.component_count())):
        var logical_index = UInt8(component_index)
        _append_text(bytes, field.component_identity(logical_index))
        _append_text(bytes, field.component_kind(logical_index).identifier())
        if evaluation.disposition == DiagnosticEvidenceDisposition.observed:
            var value = evaluation.values[component_index]
            if value.numeric_kind() == DiagnosticNumericKind.unsigned_count:
                _append_raw_u64(bytes, value.count())
            else:
                _append_raw_u64(bytes, bitcast[DType.uint64](value.number()))
    return _hash(bytes)


def _inspection_identity(
    configuration_sha256: String,
    snapshot_identity_sha256: String,
    metrics: List[DiagnosticMetric],
) raises DiagnosticError -> String:
    var bytes = List[UInt8]()
    _append_text(bytes, "kamerton.diagnostic-inspection/v1")
    _append_text(bytes, DIAGNOSTIC_FIELD_CONTRACT_ID)
    _append_text(bytes, configuration_sha256)
    _append_text(bytes, snapshot_identity_sha256)
    for metric_index in range(len(metrics)):
        _append_text(
            bytes, metrics[metric_index].subject().canonical_identity()
        )
        _append_text(bytes, metrics[metric_index].field().field_id())
        _append_text(bytes, metrics[metric_index].evaluation_identity_sha256())
    return _hash(bytes)
