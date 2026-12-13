"""Exact prospective mojo row bindings; never a selected registration authority."""

from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.types import RunnerJsonValue


comptime PRIVATE_MAX_PROVIDER_ROUTE = "mojo.gpu_max.project_owned_max"


def private_max_false_reason(kind: String) raises OperationFailure -> String:
    if kind == "type_present":
        return "dtype_not_present"
    if kind == "library_accelerated":
        return "library_acceleration_not_supported"
    if kind == "native_matrix_core_on_this_device":
        return "native_matrix_core_not_supported_on_this_device"
    if kind == "target_identity_observed":
        return "target_identity_not_observed"
    raise _usage("max_capability_kind_invalid")


@fieldwise_init
struct PrivateMaxGpuProspectivePredicateRegistration(ImplicitlyCopyable):
    var dtype: Optional[String]
    var kind: String
    var predicate_id: String
    var query_id: String
    var unsupported_reason: String

    def evaluation_classification(self) -> String:
        # Prospective route-relative native non-use uses actual
        # emitted-code/link-closure proof, not a hardware-support verdict.
        if self.kind == "native_matrix_core_on_this_device":
            return "compile_target"
        return "runtime_query"

    def canonical_row(self) raises OperationFailure -> RunnerJsonValue:
        var expected = private_max_registration(self.dtype, self.kind)
        if (
            self.predicate_id != expected.predicate_id
            or self.query_id != expected.query_id
            or self.unsupported_reason != expected.unsupported_reason
        ):
            raise _usage("max_prospective_registration_changed")
        var bytes = List[UInt8]()
        _append_ascii(bytes, '{"dtype":')
        if self.dtype:
            _append_json_string(bytes, self.dtype.value())
        else:
            _append_ascii(bytes, "null")
        _append_ascii(bytes, ',"evaluation_classification":')
        _append_json_string(bytes, self.evaluation_classification())
        _append_ascii(bytes, ',"predicate_id":')
        _append_json_string(bytes, self.predicate_id)
        _append_ascii(bytes, ',"predicate_kind":')
        _append_json_string(bytes, self.kind)
        _append_ascii(bytes, ',"provider_route_id":')
        _append_json_string(bytes, String(PRIVATE_MAX_PROVIDER_ROUTE))
        _append_ascii(bytes, ',"unsupported_reason_code":')
        _append_json_string(bytes, self.unsupported_reason)
        _append_ascii(bytes, "}")
        return _json_value(bytes)


def private_max_registration(
    dtype: Optional[String], kind: String
) raises OperationFailure -> PrivateMaxGpuProspectivePredicateRegistration:
    var segment = String("")
    if dtype:
        if (
            dtype.value() != "bf16"
            and dtype.value() != "fp16"
            and dtype.value() != "fp32"
            or kind == "target_identity_observed"
        ):
            raise _usage("max_prospective_registration_dtype_invalid")
        segment = "." + dtype.value()
    elif kind != "target_identity_observed":
        raise _usage("max_prospective_registration_dtype_required")
    return PrivateMaxGpuProspectivePredicateRegistration(
        dtype,
        kind,
        String(PRIVATE_MAX_PROVIDER_ROUTE) + segment + "." + kind,
        String(PRIVATE_MAX_PROVIDER_ROUTE)
        + ".runtime_query"
        + segment
        + "."
        + kind,
        private_max_false_reason(kind),
    )


def private_max_registration_rows() raises OperationFailure -> (
    List[PrivateMaxGpuProspectivePredicateRegistration]
):
    var rows = List[PrivateMaxGpuProspectivePredicateRegistration]()
    # Canonical predicate-ID order, distinct from the provider's query order.
    for dtype in ["bf16", "fp32"]:
        for kind in [
            "library_accelerated",
            "native_matrix_core_on_this_device",
            "type_present",
        ]:
            rows.append(private_max_registration(Optional(dtype), kind))
    rows.append(
        private_max_registration(Optional[String](), "target_identity_observed")
    )
    return rows^
