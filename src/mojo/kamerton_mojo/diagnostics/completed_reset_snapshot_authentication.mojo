"""Authenticate completed-reset snapshot inventory and selected coordinates."""

from std.collections import List
from kamerton_mojo.configuration import (
    ConfigurationRecord,
    GraphParameterRole,
    ParameterShapeDescriptor,
    ParameterShapePlan,
)
from kamerton_mojo.diagnostics.completed_reset_types import (
    COMPLETED_RESET_SNAPSHOT_SCHEMA,
    CompletedResetValidationError,
    CompletedResetValidationRule,
)
from kamerton_mojo.diagnostics.completed_reset_snapshot_types import (
    CompletedResetEventSliceSnapshot,
    CompletedResetStateSnapshot,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.diagnostics.completed_reset_primitives import (
    _failure,
    _require_binary32_payload,
    _require_finite_bits,
    _expected_representation,
    _require_moment,
    _expected_cohort_count,
    _require_product_domain,
    _require_ledger,
    _hash_bytes,
    _BINARY32_REPRESENTATION,
)


def _authenticate_snapshot_cohort_and_event(
    configuration: ConfigurationRecord,
    snapshot: CompletedResetStateSnapshot,
) raises CompletedResetValidationError:
    var cohorts = snapshot.cohorts()
    var first_product = cohorts.first_beta_product()
    var second_product = cohorts.second_beta_product()
    var expected_cohorts = _expected_cohort_count(
        configuration.model_configuration()
    )
    _require_binary32_payload(
        first_product,
        expected_cohorts,
        CompletedResetValidationRule.snapshot_payload,
    )
    _require_binary32_payload(
        second_product,
        expected_cohorts,
        CompletedResetValidationRule.snapshot_payload,
    )
    _require_product_domain(first_product)
    _require_product_domain(second_product)
    _require_ledger(configuration.model_configuration(), snapshot.ledger())
    if snapshot.has_last_reset_event():
        var event = snapshot.last_reset_event()
        if (
            _hash_bytes(
                event.canonical_payload(),
                CompletedResetValidationRule.snapshot_payload,
            )
            != event.payload_sha256()
        ):
            raise _failure(CompletedResetValidationRule.snapshot_payload)


def _mark_selected_slice(
    role: GraphParameterRole,
    dimensions: List[UInt64],
    intermediate_index: Int32,
    mut selected: List[Bool],
):
    if (
        role == GraphParameterRole.block_up_projection_weight
        or role == GraphParameterRole.block_gate_projection_weight
    ):
        var width = dimensions[1]
        var start = UInt64(intermediate_index) * width
        for offset in range(Int(width)):
            selected[Int(start) + offset] = True
    elif role == GraphParameterRole.block_down_projection_weight:
        var rows = dimensions[0]
        var columns = dimensions[1]
        for row in range(Int(rows)):
            selected[row * Int(columns) + Int(intermediate_index)] = True


def _authenticate_snapshot(
    configuration: ConfigurationRecord,
    configuration_sha256: String,
    plan: ParameterShapePlan,
    snapshot: CompletedResetStateSnapshot,
) raises CompletedResetValidationError:
    if not configuration.has_optimizer_configuration():
        raise _failure(CompletedResetValidationRule.input_authentication)
    var optimizer_variant_id: String
    try:
        optimizer_variant_id = (
            configuration.optimizer_configuration()
            .optimizer_variant()
            .identifier()
        )
    except _:
        raise _failure(CompletedResetValidationRule.input_authentication)
    if (
        snapshot.schema() != COMPLETED_RESET_SNAPSHOT_SCHEMA
        or snapshot.configuration_sha256() != configuration_sha256
        or snapshot.optimizer_variant_id() != optimizer_variant_id
        or not _is_lowercase_sha256(snapshot.parameter_generation_id())
        or snapshot.parameter_count() != UInt64(plan.descriptor_count())
    ):
        raise _failure(CompletedResetValidationRule.snapshot_authority)
    for parameter_index in range(Int(plan.descriptor_count())):
        var descriptor: ParameterShapeDescriptor
        var expected_dimensions: List[UInt64]
        var element_count: UInt64
        try:
            descriptor = plan.descriptor_at(Int64(parameter_index))
            var shape = descriptor.shape()
            expected_dimensions = shape.dimensions()
            element_count = shape.checked_element_count()
        except _:
            raise _failure(CompletedResetValidationRule.input_authentication)
        var parameter = snapshot.parameter_at(UInt64(parameter_index))
        if (
            parameter.canonical_name() != descriptor.canonical_name()
            or parameter.dimensions() != expected_dimensions
        ):
            raise _failure(CompletedResetValidationRule.snapshot_inventory)
        var parameter_payload = parameter.parameter()
        _require_binary32_payload(
            parameter_payload,
            element_count,
            CompletedResetValidationRule.snapshot_payload,
        )
        _require_finite_bits(parameter_payload.bits(), False)
        var expected = _expected_representation(
            optimizer_variant_id, descriptor
        )
        var first = parameter.first_moment()
        var second = parameter.second_moment()
        _require_moment(first, expected, element_count)
        _require_moment(second, expected, element_count)
        if expected == _BINARY32_REPRESENTATION:
            _require_finite_bits(first.binary32_payload().bits(), False)
            _require_finite_bits(second.binary32_payload().bits(), True)
    _authenticate_snapshot_cohort_and_event(configuration, snapshot)


def _selected_elements(
    descriptor: ParameterShapeDescriptor,
    slices: List[CompletedResetEventSliceSnapshot],
) raises CompletedResetValidationError -> List[Bool]:
    var dimensions: List[UInt64]
    var element_count: UInt64
    try:
        dimensions = descriptor.shape().dimensions()
        element_count = descriptor.shape().checked_element_count()
    except _:
        raise _failure(CompletedResetValidationRule.input_authentication)
    var selected = List[Bool](length=Int(element_count), fill=False)
    if not descriptor.has_block_ordinal():
        return selected^
    var block_ordinal: Int32
    try:
        block_ordinal = descriptor.block_ordinal()
    except _:
        raise _failure(CompletedResetValidationRule.input_authentication)
    for slice in slices:
        if slice.block_number() != block_ordinal:
            continue
        _mark_selected_slice(
            descriptor.graph_role(),
            dimensions,
            slice.intermediate_index(),
            selected,
        )
    return selected^
