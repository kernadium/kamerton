"""Authenticated direct-RNE conversion authority for scalar and tensor consumers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .binding import (
    _IMPLEMENTATION_CAPABILITY_FALSE_REASON,
    _authenticate_provider_envelope,
    _BindingAdmissionSpec,
    _DataTypeCapabilityRefusal,
    _LockedCapabilityRegistry,
    _LockedRequestRegistry,
)
from .element_data_type import ElementDataType
from .errors import DataTypeBindingAuthenticationError

if TYPE_CHECKING:
    from .tensor_view import TensorView

_FP64_TO_FP32_ROUTE_ID = "fp64_to_fp32_direct_rne_v1"
_FP64_TO_BF16_ROUTE_ID = "fp64_to_bf16_direct_rne_v1"
_ROUND_TO_NEAREST_TIES_TO_EVEN = "round_to_nearest_ties_to_even"
# Contract: SHA-256 of each route object's exact bytes inside the KAT asset declared below; they
# change only if a regeneration changes the vectors, and the asset identity test binds both.
_FP64_TO_FP32_ROUTE_PAYLOAD_SHA256 = (
    "6977e5ad11c4890af4db18366f3d7ab8f957b7a03e476bf53cf34dfa1fd31b67"
)
_FP64_TO_BF16_ROUTE_PAYLOAD_SHA256 = (
    "e7b17aa1e85f6b32c426569848bb4510615f5c7e38fad23c3f1e03e5c3009a48"
)
_CONVERSION_TUPLE_UNSUPPORTED_REASON = "conversion_tuple_unsupported"
_BINDING_ADMISSION_TOKEN = object()
_PROVIDER_CAPABILITY_ADMISSION_TOKEN = object()

_TensorConverter = Callable[["TensorView", ElementDataType], "TensorView"]


@dataclass(eq=False, frozen=True, slots=True, weakref_slot=True)
class _ConversionBindingRequest:
    """Complete runner-derived conversion tuple with no caller-authored route."""

    source_dtype: ElementDataType
    destination_dtype: ElementDataType

    def __post_init__(self) -> None:
        if type(self.source_dtype) is not ElementDataType:
            raise DataTypeBindingAuthenticationError(
                "conversion source dtype must be a closed ElementDataType"
            )
        if type(self.destination_dtype) is not ElementDataType:
            raise DataTypeBindingAuthenticationError(
                "conversion destination dtype must be a closed ElementDataType"
            )


@dataclass(frozen=True, slots=True)
class _ScalarConversionAssetIdentity:
    source_path: str


# This path locates the source. The two independently authored route payload hashes
# above identify the numerical known answers.
_SCALAR_CONVERSION_KAT_ASSET = _ScalarConversionAssetIdentity(
    source_path="spec/assets/conversion-kat/scalar-conversion-kat.v1.json",
)


@dataclass(frozen=True, slots=True)
class _ScalarConversionRouteIdentity:
    route_id: str
    source_dtype: ElementDataType
    destination_dtype: ElementDataType
    rounding: str
    payload_sha256: str


@dataclass(frozen=True, slots=True)
class ResolvedConversionRouteIdentity:
    """Exact immutable asset-plus-route disclosure for an executed conversion."""

    asset_identity: _ScalarConversionAssetIdentity
    route_identity: _ScalarConversionRouteIdentity


class _ConversionBinding:
    """Opaque zero-identity authority admitted only after complete evidence checks."""

    __slots__ = ("__weakref__",)

    def __init__(self, admission_token: object) -> None:
        if admission_token is not _BINDING_ADMISSION_TOKEN:
            raise DataTypeBindingAuthenticationError(
                "conversion binding construction is internal and authenticated"
            )


class _ConversionProviderCapability:
    """Opaque provider callback authenticated before a consumer binding is minted."""

    __slots__ = ("__weakref__",)

    def __init__(self, admission_token: object) -> None:
        if admission_token is not _PROVIDER_CAPABILITY_ADMISSION_TOKEN:
            raise DataTypeBindingAuthenticationError(
                "conversion provider capability is forged or unauthenticated"
            )


@dataclass(frozen=True, slots=True)
class _ConversionAuthority:
    destination_dtype: ElementDataType
    resolved_route_identity: ResolvedConversionRouteIdentity
    tensor_converter: _TensorConverter


@dataclass(frozen=True, slots=True)
class _ConversionBindingResult:
    exact_immutable_request_echo: _ConversionBindingRequest
    provider_identity: str
    resolved_route_identity: ResolvedConversionRouteIdentity
    opaque_zero_identity_conversion_binding: object


@dataclass(frozen=True, slots=True)
class _ConversionBindingResolution:
    value: _ConversionBindingResult | None
    refusal: _DataTypeCapabilityRefusal | None

    def __post_init__(self) -> None:
        if (self.value is None) == (self.refusal is None):
            raise DataTypeBindingAuthenticationError(
                "conversion resolution requires exactly one value or refusal"
            )


def _resolved_conversion_route_identity(
    destination_dtype: ElementDataType,
) -> ResolvedConversionRouteIdentity:
    if destination_dtype is ElementDataType.FP32:
        route_id = _FP64_TO_FP32_ROUTE_ID
        payload_sha256 = _FP64_TO_FP32_ROUTE_PAYLOAD_SHA256
    elif destination_dtype is ElementDataType.BF16:
        route_id = _FP64_TO_BF16_ROUTE_ID
        payload_sha256 = _FP64_TO_BF16_ROUTE_PAYLOAD_SHA256
    else:
        raise DataTypeBindingAuthenticationError(
            "conversion destination dtype has no admitted direct route"
        )
    return ResolvedConversionRouteIdentity(
        _SCALAR_CONVERSION_KAT_ASSET,
        _ScalarConversionRouteIdentity(
            route_id,
            ElementDataType.FP64,
            destination_dtype,
            _ROUND_TO_NEAREST_TIES_TO_EVEN,
            payload_sha256,
        ),
    )


def _conversion_tuple_is_supported(request: _ConversionBindingRequest) -> bool:
    return request.source_dtype is ElementDataType.FP64 and request.destination_dtype in (
        ElementDataType.FP32,
        ElementDataType.BF16,
    )


def _requests_match(
    expected: _ConversionBindingRequest,
    actual: _ConversionBindingRequest,
) -> bool:
    return (
        expected.source_dtype is actual.source_dtype
        and expected.destination_dtype is actual.destination_dtype
    )


_REQUEST_REGISTRY = _LockedRequestRegistry(
    _ConversionBindingRequest,
    missing_message="conversion binding request is missing or partial",
    forged_message="conversion binding request is forged or not runner-derived",
)
_PROVIDER_CAPABILITY_REGISTRY: _LockedCapabilityRegistry[
    _ConversionProviderCapability,
    _TensorConverter,
] = _LockedCapabilityRegistry(
    _ConversionProviderCapability,
    lambda: _ConversionProviderCapability(_PROVIDER_CAPABILITY_ADMISSION_TOKEN),
    malformed_message=(
        "conversion provider capability is missing, malformed, or the wrong variant"
    ),
    forged_message="conversion provider capability is forged or unauthenticated",
)
_BINDING_REGISTRY: _LockedCapabilityRegistry[
    _ConversionBinding,
    _ConversionAuthority,
] = _LockedCapabilityRegistry(
    _ConversionBinding,
    lambda: _ConversionBinding(_BINDING_ADMISSION_TOKEN),
    malformed_message="conversion binding is missing, malformed, or the wrong variant",
    forged_message="conversion binding is forged or unauthenticated",
)
_CONVERSION_ADMISSION_SPEC = _BindingAdmissionSpec(
    request_registry=_REQUEST_REGISTRY,
    request_type=_ConversionBindingRequest,
    result_type=_ConversionBindingResult,
    requests_match=_requests_match,
    role="conversion",
)


def _register_conversion_binding_request(
    request: _ConversionBindingRequest,
) -> _ConversionBindingRequest:
    return _REQUEST_REGISTRY.register(request)


def _authenticate_conversion_binding_request(
    request: object,
) -> _ConversionBindingRequest:
    return _REQUEST_REGISTRY.authenticate(request)


def _issue_conversion_provider_capability(
    tensor_converter: object,
) -> _ConversionProviderCapability:
    if not callable(tensor_converter):
        raise DataTypeBindingAuthenticationError("conversion tensor provider is missing")
    return _PROVIDER_CAPABILITY_REGISTRY.register(tensor_converter)


def _admit_conversion_binding_result(
    expected_request: object,
    expected_provider_identity: object,
    provider_result: object,
) -> _ConversionBindingResolution:
    """Authenticate complete provider evidence before exposing conversion authority."""

    authenticated_request, exact_request_echo, actual_provider, result = (
        _authenticate_provider_envelope(
            expected_request,
            expected_provider_identity,
            provider_result,
            _CONVERSION_ADMISSION_SPEC,
        )
    )
    if not _conversion_tuple_is_supported(authenticated_request):
        raise DataTypeBindingAuthenticationError(
            "an unsupported conversion tuple returned a successful route"
        )
    expected_route = _resolved_conversion_route_identity(authenticated_request.destination_dtype)
    if type(result.resolved_route_identity) is not ResolvedConversionRouteIdentity:
        raise DataTypeBindingAuthenticationError(
            "resolved conversion route identity is missing or partial"
        )
    if result.resolved_route_identity != expected_route:
        raise DataTypeBindingAuthenticationError(
            "resolved conversion asset or route identity is not exact"
        )
    tensor_converter = _PROVIDER_CAPABILITY_REGISTRY.authenticate(
        result.opaque_zero_identity_conversion_binding
    )
    binding = _BINDING_REGISTRY.register(
        _ConversionAuthority(
            authenticated_request.destination_dtype,
            expected_route,
            tensor_converter,
        )
    )
    return _ConversionBindingResolution(
        value=_ConversionBindingResult(
            exact_request_echo,
            actual_provider,
            expected_route,
            binding,
        ),
        refusal=None,
    )


def _authenticate_conversion_binding(binding: object) -> _ConversionAuthority:
    return _BINDING_REGISTRY.authenticate(binding)


def _unsupported_conversion_resolution() -> _ConversionBindingResolution:
    return _ConversionBindingResolution(
        value=None,
        refusal=_DataTypeCapabilityRefusal(
            _CONVERSION_TUPLE_UNSUPPORTED_REASON,
            None,
        ),
    )


def _implementation_refusal_resolution() -> _ConversionBindingResolution:
    return _ConversionBindingResolution(
        value=None,
        refusal=_DataTypeCapabilityRefusal(
            _IMPLEMENTATION_CAPABILITY_FALSE_REASON,
            None,
        ),
    )
