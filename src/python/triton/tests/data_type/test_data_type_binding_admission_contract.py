"""Given/When/Then refusals at the authenticated data-type binding admission boundary."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import pytest

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    DataTypeBindingAuthenticationError,
    ElementDataType,
    TensorView,
)
from kamerton_triton.data_type.binding import (
    _admit_finite_validation_binding_result,
    _DataTypeCapabilityRefusal,
    _FiniteValidationBinding,
    _FiniteValidationBindingResolution,
    _FiniteValidationProviderCapability,
    _issue_finite_validation_provider_capability,
)
from kamerton_triton.data_type.conversion_binding import (
    ResolvedConversionRouteIdentity,
    _admit_conversion_binding_result,
    _ConversionBinding,
    _ConversionBindingRequest,
    _ConversionBindingResolution,
    _ConversionBindingResult,
    _ConversionProviderCapability,
    _issue_conversion_provider_capability,
    _resolved_conversion_route_identity,
)
from kamerton_triton.runner.data_type_binding import (
    derive_conversion_request,
    derive_finite_validation_request,
    resolve_conversion_binding,
    resolve_finite_validation_binding,
)

_PROVIDER_IDENTITY = "kamerton_triton.torch"
_CONSUMER_EDGE = "edge.adamw_step_to_finite_validation"
_CONSUMER_OPERATION = "apply_step"
_RESOLUTION_MESSAGE = "resolution requires exactly one value or refusal"


def _unused_converter(source: TensorView, _destination: ElementDataType) -> TensorView:
    return source


def _fp32_request() -> _ConversionBindingRequest:
    return derive_conversion_request(ElementDataType.FP64, ElementDataType.FP32)


def _conversion_result(
    request_echo: object,
    route_identity: object,
    capability: object,
) -> _ConversionBindingResult:
    return _ConversionBindingResult(
        cast("_ConversionBindingRequest", request_echo),
        _PROVIDER_IDENTITY,
        cast("ResolvedConversionRouteIdentity", route_identity),
        capability,
    )


class WhenARunnerDerivedRequestHasAnOpenField:
    @pytest.mark.parametrize(
        ("dtype", "message"),
        (
            pytest.param(
                "fp64",
                "finite-validation dtype must be a closed ElementDataType",
                id="identifier-string-dtype",
            ),
        ),
    )
    def should_refuse_the_finite_validation_request(
        self,
        dtype: object,
        message: str,
    ) -> None:
        # Given: a live consumer pair with one open dtype field
        open_dtype = cast("ElementDataType", dtype)

        # When: the runner derives the finite-validation request
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            derive_finite_validation_request(
                open_dtype,
                _CONSUMER_EDGE,
                _CONSUMER_OPERATION,
            )

        # Then: derivation refuses before any request is registered
        assert str(error.value) == message

    @pytest.mark.parametrize(
        ("source_dtype", "destination_dtype", "message"),
        (
            pytest.param(
                "fp64",
                ElementDataType.FP32,
                "conversion source dtype must be a closed ElementDataType",
                id="identifier-string-source",
            ),
            pytest.param(
                ElementDataType.FP64,
                "fp32",
                "conversion destination dtype must be a closed ElementDataType",
                id="identifier-string-destination",
            ),
        ),
    )
    def should_refuse_the_conversion_request(
        self,
        source_dtype: object,
        destination_dtype: object,
        message: str,
    ) -> None:
        # Given: one conversion tuple with a single open field
        source = cast("ElementDataType", source_dtype)
        destination = cast("ElementDataType", destination_dtype)

        # When: the runner derives the conversion request
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            derive_conversion_request(source, destination)

        # Then: derivation refuses before any request is registered
        assert str(error.value) == message


class WhenAnOpaqueAuthorityIsConstructedDirectly:
    @pytest.mark.parametrize(
        ("opaque_type", "message"),
        (
            pytest.param(
                _FiniteValidationBinding,
                "finite-validation binding construction is internal and authenticated",
                id="finite-validation-binding",
            ),
            pytest.param(
                _FiniteValidationProviderCapability,
                "finite-validation provider capability is forged or unauthenticated",
                id="finite-validation-provider-capability",
            ),
            pytest.param(
                _ConversionBinding,
                "conversion binding construction is internal and authenticated",
                id="conversion-binding",
            ),
            pytest.param(
                _ConversionProviderCapability,
                "conversion provider capability is forged or unauthenticated",
                id="conversion-provider-capability",
            ),
        ),
    )
    def should_refuse_a_token_that_is_not_the_admission_token(
        self,
        opaque_type: Callable[[object], object],
        message: str,
    ) -> None:
        # Given: a fresh object standing in for the private admission token
        forged_token = object()

        # When: the opaque authority is constructed with it
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            opaque_type(forged_token)

        # Then: construction outside authenticated admission is refused
        assert str(error.value) == message


class WhenAResolutionIsNotExactlyOneOutcome:
    @pytest.mark.parametrize(
        ("resolution_type", "message"),
        (
            pytest.param(
                _FiniteValidationBindingResolution,
                f"finite-validation {_RESOLUTION_MESSAGE}",
                id="finite-validation",
            ),
            pytest.param(
                _ConversionBindingResolution,
                f"conversion {_RESOLUTION_MESSAGE}",
                id="conversion",
            ),
        ),
    )
    def should_refuse_an_empty_resolution(
        self,
        resolution_type: Callable[[None, None], object],
        message: str,
    ) -> None:
        # Given: neither a value nor a capability refusal
        value = None

        # When: the closed resolution is constructed
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            resolution_type(value, None)

        # Then: a resolution with no outcome is refused
        assert str(error.value) == message

    def should_refuse_a_finite_validation_value_paired_with_a_refusal(self) -> None:
        # Given: one authenticated value and one typed capability refusal
        request = derive_finite_validation_request(
            ElementDataType.FP32,
            _CONSUMER_EDGE,
            _CONSUMER_OPERATION,
        )
        value = resolve_finite_validation_binding(request).value
        refusal = _DataTypeCapabilityRefusal("implementation_capability_false", None)

        # When: both outcomes are placed in one finite-validation resolution
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            _FiniteValidationBindingResolution(value, refusal)

        # Then: a resolution with two outcomes is refused
        assert str(error.value) == f"finite-validation {_RESOLUTION_MESSAGE}"

    def should_refuse_a_conversion_value_paired_with_a_refusal(self) -> None:
        # Given: one authenticated conversion value and one typed capability refusal
        value = resolve_conversion_binding(_fp32_request()).value
        refusal = _DataTypeCapabilityRefusal("conversion_tuple_unsupported", None)

        # When: both outcomes are placed in one conversion resolution
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            _ConversionBindingResolution(value, refusal)

        # Then: a resolution with two outcomes is refused
        assert str(error.value) == f"conversion {_RESOLUTION_MESSAGE}"


class WhenAProviderCapabilityHasNoCallable:
    @pytest.mark.parametrize(
        ("issue", "message"),
        (
            pytest.param(
                _issue_finite_validation_provider_capability,
                "finite-validation tensor payload reader is missing",
                id="finite-validation-reader",
            ),
            pytest.param(
                _issue_conversion_provider_capability,
                "conversion tensor provider is missing",
                id="conversion-provider",
            ),
        ),
    )
    def should_refuse_to_issue_the_capability(
        self,
        issue: Callable[[object], object],
        message: str,
    ) -> None:
        # Given: the payload iterator a reader would return, instead of the reader itself
        not_callable = iter((0,))

        # When: the provider capability is issued for it
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            issue(not_callable)

        # Then: no capability exists without a callable provider
        assert str(error.value) == message


class WhenProviderEvidenceIsIncomplete:
    def should_refuse_a_missing_finite_validation_result(self) -> None:
        # Given: one runner-derived finite-validation request and no provider result
        request = derive_finite_validation_request(
            ElementDataType.FP32,
            _CONSUMER_EDGE,
            _CONSUMER_OPERATION,
        )

        # When: the provider result is admitted
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            _admit_finite_validation_binding_result(request, _PROVIDER_IDENTITY, None)

        # Then: admission refuses before any binding is minted
        assert str(error.value) == "finite-validation provider result is missing or partial"

    def should_refuse_a_missing_conversion_result(self) -> None:
        # Given: one runner-derived conversion request and no provider result
        request = _fp32_request()

        # When: the provider result is admitted
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            _admit_conversion_binding_result(request, _PROVIDER_IDENTITY, None)

        # Then: admission refuses before any binding is minted
        assert str(error.value) == "conversion provider result is missing or partial"

    def should_refuse_a_conversion_result_without_its_request_echo(self) -> None:
        # Given: a complete conversion result except for its request echo
        request = _fp32_request()
        result = _conversion_result(
            None,
            _resolved_conversion_route_identity(ElementDataType.FP32),
            _issue_conversion_provider_capability(_unused_converter),
        )

        # When: the provider result is admitted
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            _admit_conversion_binding_result(request, _PROVIDER_IDENTITY, result)

        # Then: the missing echo is refused before identities are compared
        assert str(error.value) == "conversion binding request echo is missing or partial"

    def should_refuse_a_successful_route_for_an_unsupported_tuple(self) -> None:
        # Given: a registered fp32-to-fp32 request whose provider claims a successful route
        request = derive_conversion_request(ElementDataType.FP32, ElementDataType.FP32)
        result = _conversion_result(
            request,
            _resolved_conversion_route_identity(ElementDataType.FP32),
            _issue_conversion_provider_capability(_unused_converter),
        )

        # When: the provider result is admitted
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            _admit_conversion_binding_result(request, _PROVIDER_IDENTITY, result)

        # Then: only the two retained strict direct tuples can receive a route
        assert str(error.value) == "an unsupported conversion tuple returned a successful route"

    def should_refuse_a_conversion_result_without_a_typed_route_identity(self) -> None:
        # Given: a supported request whose result carries the bare route identifier string
        request = _fp32_request()
        result = _conversion_result(
            request,
            "fp64_to_fp32_direct_rne_v1",
            _issue_conversion_provider_capability(_unused_converter),
        )

        # When: the provider result is admitted
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            _admit_conversion_binding_result(request, _PROVIDER_IDENTITY, result)

        # Then: an untyped route disclosure is refused
        assert str(error.value) == "resolved conversion route identity is missing or partial"

    def should_refuse_a_finite_validation_capability_in_a_conversion_result(self) -> None:
        # Given: a supported request whose result carries the other binding variant's capability
        request = _fp32_request()
        result = _conversion_result(
            request,
            _resolved_conversion_route_identity(ElementDataType.FP32),
            _issue_finite_validation_provider_capability(torch_backend.iter_tensor_payload_bits),
        )

        # When: the provider result is admitted
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            _admit_conversion_binding_result(request, _PROVIDER_IDENTITY, result)

        # Then: the wrong capability variant never becomes a conversion binding
        assert str(error.value) == (
            "conversion provider capability is missing, malformed, or the wrong variant"
        )


class WhenConversionAuthorityIsRequestedOutsideTheDirectRoutes:
    @pytest.mark.parametrize(
        "destination_dtype",
        (
            pytest.param(ElementDataType.FP16, id="fp16-destination"),
            pytest.param(ElementDataType.FP64, id="fp64-destination"),
        ),
    )
    def should_refuse_to_name_a_route(self, destination_dtype: ElementDataType) -> None:
        # Given: a destination with no retained direct round-to-nearest-even route
        destination = destination_dtype

        # When: the resolved route identity is derived for it
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            _resolved_conversion_route_identity(destination)

        # Then: no asset or route identity is invented
        assert str(error.value) == "conversion destination dtype has no admitted direct route"

    def should_refuse_a_finite_validation_request_as_a_conversion_request(self) -> None:
        # Given: a runner-derived request of the other binding variant
        request = derive_finite_validation_request(
            ElementDataType.FP64,
            _CONSUMER_EDGE,
            _CONSUMER_OPERATION,
        )

        # When: conversion authority is resolved for it
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            resolve_conversion_binding(request)

        # Then: the wrong request variant is refused before any capability is issued
        assert str(error.value) == "conversion binding request is missing or partial"
