"""Runner-owned composition of authenticated data-type consumer ports."""

from __future__ import annotations

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type.binding import (
    _FINITE_VALIDATION_RULE_REFERENCE,
    _FP16_FINITE_VALIDATION_DEFERRED_REASON,
    _FP16_FINITE_VALIDATION_DEFERRED_REFERENCE,
    _IMPLEMENTATION_CAPABILITY_FALSE_REASON,
    _admit_finite_validation_binding_result,
    _authenticate_finite_validation_binding_request,
    _DataTypeCapabilityRefusal,
    _FiniteValidationBindingRequest,
    _FiniteValidationBindingResolution,
    _FiniteValidationBindingResult,
    _issue_finite_validation_provider_capability,
    _register_finite_validation_binding_request,
)
from kamerton_triton.data_type.conversion_binding import (
    _admit_conversion_binding_result,
    _authenticate_conversion_binding_request,
    _conversion_tuple_is_supported,
    _ConversionBindingRequest,
    _ConversionBindingResolution,
    _ConversionBindingResult,
    _implementation_refusal_resolution,
    _issue_conversion_provider_capability,
    _register_conversion_binding_request,
    _resolved_conversion_route_identity,
    _unsupported_conversion_resolution,
)
from kamerton_triton.data_type.element_data_type import ElementDataType
from kamerton_triton.data_type.errors import DataTypeBindingAuthenticationError
from kamerton_triton.data_type.tensor_view import TensorView
from kamerton_triton.kernels.conversion._tensor_conversion_provider import (
    convert_binary64_tensor,
)

_PROVIDER_IDENTITY = "kamerton_triton.torch"
_FINITE_VALIDATION_CONSUMER_OPERATIONS = {
    "edge.optimizer_state_to_finite_validation": frozenset(("create_state",)),
    "edge.optimizer_state_codec_to_finite_validation": frozenset(("load_state", "dump_state")),
    "edge.adamw_step_to_finite_validation": frozenset(("apply_step",)),
    "edge.blockwise_q8_codec_to_finite_validation": frozenset(
        ("create_state", "load_state", "dump_state", "reset_state", "apply_step")
    ),
    "edge.cohort_transition_to_finite_validation": frozenset(("reset_state", "apply_step")),
}


def _execute_tensor_conversion(
    source: TensorView,
    destination_dtype: ElementDataType,
) -> TensorView:
    return convert_binary64_tensor(source, destination_dtype)


def resolve_conversion_binding(
    request: object,
    *,
    implementation_capability: object = True,
) -> _ConversionBindingResolution:
    """Resolve one runner-derived tuple into an opaque project-owned provider route."""

    authenticated_request = _authenticate_conversion_binding_request(request)
    if type(implementation_capability) is not bool:
        raise DataTypeBindingAuthenticationError(
            "conversion implementation capability must be boolean"
        )
    if not _conversion_tuple_is_supported(authenticated_request):
        return _unsupported_conversion_resolution()
    if not implementation_capability:
        return _implementation_refusal_resolution()
    provider_capability = _issue_conversion_provider_capability(_execute_tensor_conversion)
    provider_result = _ConversionBindingResult(
        exact_immutable_request_echo=authenticated_request,
        provider_identity=_PROVIDER_IDENTITY,
        resolved_route_identity=_resolved_conversion_route_identity(
            authenticated_request.destination_dtype
        ),
        opaque_zero_identity_conversion_binding=provider_capability,
    )
    return _admit_conversion_binding_result(
        request,
        _PROVIDER_IDENTITY,
        provider_result,
    )


def derive_conversion_request(
    source_dtype: ElementDataType,
    destination_dtype: ElementDataType,
) -> _ConversionBindingRequest:
    """Model future runner derivation without accepting route or asset identities."""

    return _register_conversion_binding_request(
        _ConversionBindingRequest(
            source_dtype,
            destination_dtype,
        )
    )


def _require_live_consumer_pair(request: object) -> _FiniteValidationBindingRequest:
    if type(request) is not _FiniteValidationBindingRequest:
        raise DataTypeBindingAuthenticationError(
            "finite-validation binding request is missing or partial"
        )
    admitted_operations = _FINITE_VALIDATION_CONSUMER_OPERATIONS.get(request.consumer_edge_id)
    if admitted_operations is None or request.operation_id not in admitted_operations:
        raise DataTypeBindingAuthenticationError(
            "finite-validation consumer edge and operation tuple is unknown or mismatched"
        )
    return request


def resolve_finite_validation_binding(
    request: object,
    *,
    implementation_capability: object = True,
) -> _FiniteValidationBindingResolution:
    """Resolve one already-derived request; callers never supply identities to validation."""

    authenticated_request = _require_live_consumer_pair(
        _authenticate_finite_validation_binding_request(request)
    )
    if type(implementation_capability) is not bool:
        raise DataTypeBindingAuthenticationError(
            "finite-validation implementation capability must be boolean"
        )
    if authenticated_request.dtype is ElementDataType.FP16:
        return _FiniteValidationBindingResolution(
            value=None,
            refusal=_DataTypeCapabilityRefusal(
                _FP16_FINITE_VALIDATION_DEFERRED_REASON,
                _FP16_FINITE_VALIDATION_DEFERRED_REFERENCE,
            ),
        )
    if not implementation_capability:
        return _FiniteValidationBindingResolution(
            value=None,
            refusal=_DataTypeCapabilityRefusal(
                _IMPLEMENTATION_CAPABILITY_FALSE_REASON,
                None,
            ),
        )
    provider_capability = _issue_finite_validation_provider_capability(
        torch_backend.iter_tensor_payload_bits
    )
    provider_result = _FiniteValidationBindingResult(
        exact_immutable_request_echo=authenticated_request,
        provider_identity=_PROVIDER_IDENTITY,
        resolved_rule_reference=_FINITE_VALIDATION_RULE_REFERENCE,
        opaque_zero_identity_finite_validation_capability=provider_capability,
    )
    return _admit_finite_validation_binding_result(
        request,
        _PROVIDER_IDENTITY,
        provider_result,
    )


def derive_finite_validation_request(
    dtype: ElementDataType,
    consumer_edge_id: str,
    operation_id: str,
) -> _FiniteValidationBindingRequest:
    """Model the future runner derivation from authenticated outer material."""

    request = _require_live_consumer_pair(
        _FiniteValidationBindingRequest(
            dtype=dtype,
            consumer_edge_id=consumer_edge_id,
            operation_id=operation_id,
        )
    )
    return _register_finite_validation_binding_request(request)
