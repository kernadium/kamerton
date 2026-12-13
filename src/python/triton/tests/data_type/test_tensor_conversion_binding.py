"""Given/When/Then authentication tests for direct tensor-conversion authority."""

from __future__ import annotations

from dataclasses import fields, replace
from typing import cast

import pytest

from kamerton_triton.data_type import (
    DataTypeBindingAuthenticationError,
    ElementDataType,
    TensorView,
)
from kamerton_triton.data_type.conversion_binding import (
    _SCALAR_CONVERSION_KAT_ASSET,
    ResolvedConversionRouteIdentity,
    _admit_conversion_binding_result,
    _ConversionBinding,
    _ConversionBindingRequest,
    _ConversionBindingResult,
    _ConversionProviderCapability,
    _issue_conversion_provider_capability,
    _resolved_conversion_route_identity,
)
from kamerton_triton.runner.data_type_binding import (
    derive_conversion_request,
    resolve_conversion_binding,
)

_PROVIDER_IDENTITY = "kamerton_triton.torch"


def _request(
    destination_dtype: ElementDataType = ElementDataType.FP32,
) -> _ConversionBindingRequest:
    return derive_conversion_request(
        ElementDataType.FP64,
        destination_dtype,
    )


def _unused_converter(source: TensorView, _destination: ElementDataType) -> TensorView:
    return source


def _provider_result(
    request_echo: object,
    *,
    provider_identity: object = _PROVIDER_IDENTITY,
    route_identity: object | None = None,
    capability: object | None = None,
) -> _ConversionBindingResult:
    typed_echo = cast(_ConversionBindingRequest, request_echo)
    if route_identity is None:
        route_identity = _resolved_conversion_route_identity(typed_echo.destination_dtype)
    if capability is None:
        capability = _issue_conversion_provider_capability(_unused_converter)
    return _ConversionBindingResult(
        typed_echo,
        cast(str, provider_identity),
        cast(ResolvedConversionRouteIdentity, route_identity),
        capability,
    )


class WhenTensorConversionAuthorityIsResolved:
    @pytest.mark.parametrize(
        "destination_dtype",
        (
            pytest.param(ElementDataType.FP32, id="fp64_to_fp32_direct"),
            pytest.param(ElementDataType.BF16, id="fp64_to_bf16_direct"),
        ),
    )
    def should_expose_only_exact_asset_derived_route_evidence(
        self,
        destination_dtype: ElementDataType,
    ) -> None:
        # Given: one runner-derived strict request for a retained direct-RNE tuple
        request = _request(destination_dtype)

        # When: provider identity, route asset, and opaque capability authenticate together
        resolution = resolve_conversion_binding(request)

        # Then: only the complete echoed result and a zero-identity binding are exposed
        assert resolution.refusal is None
        assert resolution.value is not None
        result = resolution.value
        assert tuple(field.name for field in fields(request)) == (
            "source_dtype",
            "destination_dtype",
        )
        assert tuple(field.name for field in fields(result)) == (
            "exact_immutable_request_echo",
            "provider_identity",
            "resolved_route_identity",
            "opaque_zero_identity_conversion_binding",
        )
        assert result.exact_immutable_request_echo is request
        assert result.provider_identity == _PROVIDER_IDENTITY
        assert type(result.opaque_zero_identity_conversion_binding) is _ConversionBinding
        assert not hasattr(result.opaque_zero_identity_conversion_binding, "__dict__")
        route = result.resolved_route_identity
        # One source locator; test_scalar_conversion_kat_identity binds the authored route bytes.
        assert route.asset_identity is _SCALAR_CONVERSION_KAT_ASSET
        assert route.route_identity.source_dtype is ElementDataType.FP64
        assert route.route_identity.destination_dtype is destination_dtype
        assert route.route_identity.rounding == "round_to_nearest_ties_to_even"

    @pytest.mark.parametrize(
        ("source_dtype", "destination_dtype"),
        (
            pytest.param(
                ElementDataType.FP32,
                ElementDataType.FP32,
                id="wrong_source",
            ),
            pytest.param(
                ElementDataType.FP64,
                ElementDataType.FP64,
                id="wrong_destination",
            ),
        ),
    )
    def should_return_typed_refusal_for_every_unnamed_tuple(
        self,
        source_dtype: ElementDataType,
        destination_dtype: ElementDataType,
    ) -> None:
        # Given: one complete request outside the two retained strict routes
        request = derive_conversion_request(
            source_dtype,
            destination_dtype,
        )

        # When: the composition root resolves without inventing an alternate route
        resolution = resolve_conversion_binding(request)

        # Then: capability refusal is complete and no provider result is exposed
        assert resolution.value is None
        assert resolution.refusal is not None
        assert resolution.refusal.reason_code == "conversion_tuple_unsupported"

    def should_return_typed_refusal_when_stable_capability_is_false(self) -> None:
        # Given: one supported request and a stable false implementation capability
        request = _request()

        # When: resolution evaluates capability before provider authority is issued
        resolution = resolve_conversion_binding(request, implementation_capability=False)

        # Then: the existing stable refusal identity is returned without a binding
        assert resolution.value is None
        assert resolution.refusal is not None
        assert resolution.refusal.reason_code == "implementation_capability_false"


class WhenTensorConversionEvidenceIsMutated:
    def should_refuse_a_directly_forged_request(self) -> None:
        # Given: a complete-looking request without runner derivation authority
        forged = _ConversionBindingRequest(
            ElementDataType.FP64,
            ElementDataType.FP32,
        )

        # When: provider resolution reauthenticates the request registry
        def resolve() -> object:
            return resolve_conversion_binding(forged)

        # Then: no route or provider capability can be minted
        with pytest.raises(DataTypeBindingAuthenticationError, match="not runner-derived"):
            resolve()

    @pytest.mark.parametrize(
        "field_name",
        (
            pytest.param("source_dtype", id="source_dtype"),
            pytest.param("destination_dtype", id="destination_dtype"),
        ),
    )
    def should_refuse_each_request_echo_mismatch(self, field_name: str) -> None:
        # Given: one authenticated request and an echo with one consumed field changed
        request = _request()
        if field_name == "source_dtype":
            echo = replace(request, source_dtype=ElementDataType.FP32)
        else:
            echo = replace(request, destination_dtype=ElementDataType.BF16)

        # When: complete provider-result admission compares every request field
        def admit() -> object:
            return _admit_conversion_binding_result(
                request,
                _PROVIDER_IDENTITY,
                _provider_result(echo),
            )

        # Then: mismatch refuses before an operation-visible binding exists
        with pytest.raises(DataTypeBindingAuthenticationError, match="echo mismatch"):
            admit()

    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("provider", id="provider_identity"),
            pytest.param("asset", id="asset_digest"),
            pytest.param("route", id="route_payload_digest"),
            pytest.param("capability", id="provider_capability"),
        ),
    )
    def should_refuse_each_provider_owned_evidence_mutation(self, mutation: str) -> None:
        # Given: one request paired with exactly one mutated provider-owned field
        request = _request()
        route = _resolved_conversion_route_identity(ElementDataType.FP32)
        provider: object = _PROVIDER_IDENTITY
        capability: object | None = None
        if mutation == "provider":
            provider = "substituted.provider"
        elif mutation == "asset":
            route = replace(
                route,
                asset_identity=replace(route.asset_identity, source_path="foreign-kat.json"),
            )
        elif mutation == "route":
            route = replace(
                route,
                route_identity=replace(route.route_identity, payload_sha256="0" * 64),
            )
        else:
            capability = _ConversionProviderCapability.__new__(_ConversionProviderCapability)
        result = _provider_result(
            request,
            provider_identity=provider,
            route_identity=route,
            capability=capability,
        )

        # When: the dtypes boundary admits the result as one atomic composite
        def admit() -> object:
            return _admit_conversion_binding_result(
                request,
                _PROVIDER_IDENTITY,
                result,
            )

        # Then: no partially trusted route or callback reaches tensor conversion
        with pytest.raises(DataTypeBindingAuthenticationError):
            admit()
