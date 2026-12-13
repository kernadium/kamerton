"""Independent current-case1a diagnostics, not calibrated route qualification.

The scalar concrete floors are read from the CURRENT authenticated per-role
assets. Twice the whole-tensor L2 error must fit that floor.
This diagnostic does not implement all TOL predicates or confer
accuracy PASS: current row calibration remains absent/NoEvidence. No alternative floor,
golden digest, or same-route replica supplies an expected value here.
"""

from std.math import isfinite, sqrt
from std.memory import bitcast
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.snapshot.snapshot_json import array, field, text
from kamerton_mojo.runner.types import (
    RunnerJsonToken,
    RunnerJsonTokenKind,
    RunnerJsonValue,
)
from kamerton_mojo.tensorpack import TensorPack, TensorRecord
from tests.tensorpack.tensorpack_support import _records_admitted
from tests.max_gpu.full_graph.result_storage_support import (
    _record,
    _wide_bits,
    _bfloat16_storage_bits,
)
from tests.max_gpu.full_graph.finite_error_norm import (
    _accumulate_finite_squared_error,
)


@fieldwise_init
struct _Case1aDiagnosticFloor(ImplicitlyCopyable):
    var comparison_id: String
    var numeric_mode: String
    var absolute_floor: Float64


def _case1a_diagnostic_rows(
    bytes: List[UInt8],
) raises -> List[RunnerJsonValue]:
    var document: RunnerJsonValue
    var contract: String
    try:
        document = _json_value(bytes)
        contract = text(field(document, "contract_id"))
    except error:
        raise Error("case1a_diagnostic_document_refused:" + error.message())
    if contract != "kamerton:tolerance:1.0":
        raise Error("case1a_diagnostic_tolerance_contract_mismatch")
    var rows: List[RunnerJsonValue]
    try:
        rows = array(field(field(document, "payload"), "comparisons"))
    except error:
        raise Error("case1a_diagnostic_rows_refused:" + error.message())
    return rows^


def _current_case1a_diagnostic_floors(
    bytes: List[UInt8], mode: String
) raises -> List[_Case1aDiagnosticFloor]:
    # Test-only materialization of the complete authenticated tolerance asset;
    # the runtime collector continues to retain its opaque NoEvidence payload.
    var rows = _case1a_diagnostic_rows(bytes)
    if mode != "fp32" and mode != "bf16":
        raise Error("case1a_diagnostic_case_mode_invalid")
    var result = List[_Case1aDiagnosticFloor]()
    for index in range(len(rows)):
        var row = rows[index].copy()
        var name: String
        var row_mode: String
        try:
            name = text(field(row, "comparison_id"))
            row_mode = text(field(row, "numeric_mode"))
        except error:
            raise Error("case1a_diagnostic_row_refused:" + error.message())
        # A bf16 CASE still stores loss and master parameter gradients in fp32.
        # Retain every row's own mode; match it to the reference tensor below,
        # never filter away fp32 rows or substitute the enclosing case mode.
        if row_mode != "fp32" and row_mode != "bf16":
            raise Error("case1a_diagnostic_row_mode_invalid:" + name)
        for earlier in result:
            if earlier.comparison_id == name:
                raise Error("case1a_diagnostic_floor_duplicate:" + name)
        var tokens: List[RunnerJsonToken]
        try:
            tokens = field(row, "concrete_absolute_floor").tokens()
        except error:
            raise Error("case1a_diagnostic_floor_refused:" + error.message())
        if len(tokens) != 1 or tokens[0].kind() != RunnerJsonTokenKind.number:
            raise Error("case1a_diagnostic_floor_not_number:" + name)
        var limit = Float64(tokens[0].text())
        if not isfinite(limit) or limit < 0:
            raise Error("case1a_diagnostic_floor_invalid:" + name)
        result.append(_Case1aDiagnosticFloor(name, row_mode, limit))
    return result^


def _comparison_id(role: String) -> String:
    if role == "loss":
        return "loss"
    if role == "input_gradient":
        return "input_projection.input_gradient"
    if role == "final_normalization.normalization_scale":
        return "final_normalization.scale_gradient"
    if role.endswith(".normalization_scale"):
        return role.replace(
            ".normalization_scale", ".normalization.scale_gradient"
        )
    return role + "_gradient"


def _floor_for_role(
    floors: List[_Case1aDiagnosticFloor], role: String, reference_dtype: String
) raises -> Float64:
    var comparison = _comparison_id(role)
    for row in floors:
        if row.comparison_id == comparison:
            if row.numeric_mode != reference_dtype:
                raise Error("case1a_diagnostic_mode_mismatch:" + role)
            return row.absolute_floor
    raise Error("case1a_diagnostic_floor_missing:" + role)


def _fp32_values(record: TensorRecord) raises -> List[Float64]:
    var dtype = record.element_data_type().identifier()
    var bits: List[UInt64]
    var shift = UInt32(0)
    if dtype == "bf16":
        bits = _bfloat16_storage_bits(record)
        shift = 16
    elif dtype == "fp32":
        bits = _wide_bits(record)
    else:
        raise Error("case1a_diagnostic_dtype_invalid:" + record.name())
    var values = List[Float64](capacity=len(bits))
    for word in bits:
        var value = Float64(bitcast[DType.float32](UInt32(word) << shift))
        if not isfinite(value):
            raise Error("case1a_diagnostic_nonfinite:" + record.name())
        values.append(value)
    return values^


def _require_current_case1a_role_error(
    role: String,
    candidate: List[Float64],
    reference: List[Float64],
    floor: Float64,
) raises:
    if len(candidate) != len(reference) or len(candidate) == 0:
        raise Error("case1a_diagnostic_shape_mismatch:" + role)
    var sum_squares = Float64(0)
    for index in range(len(reference)):
        sum_squares = _accumulate_finite_squared_error[DType.float64](
            sum_squares,
            candidate[index],
            reference[index],
            "case1a_diagnostic_nonfinite:" + role,
        )
    var twice_l2 = Float64(2) * sqrt(sum_squares)
    if not isfinite(twice_l2) or twice_l2 > floor:
        raise Error("case1a_diagnostic_floor_exceeded:" + role)


def _require_current_case1a_backward_diagnostic(
    observed: TensorPack,
    expected: TensorPack,
    floors: List[_Case1aDiagnosticFloor],
) raises:
    var actual = _records_admitted(observed)
    var references = _records_admitted(expected)
    if len(actual) != len(references):
        raise Error("case1a_diagnostic_inventory_mismatch")
    var failures = List[String]()
    # Collect ALL roles; a large early floor cannot hide later head/bias errors.
    for index in range(len(references)):
        var role = references[index].name()
        try:
            var candidate = _record(observed, role)
            if (
                candidate.shape() != references[index].shape()
                or candidate.element_data_type().identifier()
                != references[index].element_data_type().identifier()
            ):
                raise Error("case1a_diagnostic_shape_or_dtype_mismatch:" + role)
            _require_current_case1a_role_error(
                role,
                _fp32_values(candidate),
                _fp32_values(references[index]),
                _floor_for_role(
                    floors,
                    role,
                    references[index].element_data_type().identifier(),
                ),
            )
        except error:
            failures.append(String(error))
    if len(failures) != 0:
        var message = failures[0]
        for index in range(1, len(failures)):
            message += "\n" + failures[index]
        raise Error(message)
