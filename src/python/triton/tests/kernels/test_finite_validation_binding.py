"""Candidate-G authentication tests for finite-validation bindings."""

from __future__ import annotations

from dataclasses import fields, replace
from typing import cast

import pytest

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    DataTypeBindingAuthenticationError,
    ElementDataType,
)
from kamerton_triton.data_type.binding import (
    _FINITE_VALIDATION_RULE_REFERENCE,
    _FP16_FINITE_VALIDATION_DEFERRED_REASON,
    _FP16_FINITE_VALIDATION_DEFERRED_REFERENCE,
    _admit_finite_validation_binding_result,
    _DataTypeCapabilityRefusal,
    _FiniteValidationBinding,
    _FiniteValidationBindingRequest,
    _FiniteValidationBindingResult,
    _FiniteValidationProviderCapability,
    _issue_finite_validation_provider_capability,
)
from kamerton_triton.runner.data_type_binding import (
    derive_finite_validation_request,
    resolve_finite_validation_binding,
)

_PROVIDER_IDENTITY = "kamerton_triton.torch"
_USE_AUTHENTIC_CAPABILITY = object()


def _request(
    dtype: ElementDataType,
    *,
    consumer_edge_id: str = "edge.adamw_step_to_finite_validation",
    operation_id: str = "apply_step",
) -> _FiniteValidationBindingRequest:
    return derive_finite_validation_request(
        dtype,
        consumer_edge_id,
        operation_id,
    )


def _provider_result(
    exact_request_echo: object,
    *,
    provider_identity: object = _PROVIDER_IDENTITY,
    resolved_rule_reference: object = _FINITE_VALIDATION_RULE_REFERENCE,
    capability: object = _USE_AUTHENTIC_CAPABILITY,
) -> _FiniteValidationBindingResult:
    if capability is _USE_AUTHENTIC_CAPABILITY:
        capability = _issue_finite_validation_provider_capability(
            torch_backend.iter_tensor_payload_bits
        )
    return _FiniteValidationBindingResult(
        exact_immutable_request_echo=cast(
            _FiniteValidationBindingRequest,
            exact_request_echo,
        ),
        provider_identity=cast(str, provider_identity),
        resolved_rule_reference=cast(str, resolved_rule_reference),
        opaque_zero_identity_finite_validation_capability=capability,
    )


def _mutated_request_echo(
    request: _FiniteValidationBindingRequest,
    field_name: str,
) -> _FiniteValidationBindingRequest:
    if field_name == "dtype":
        return replace(request, dtype=ElementDataType.BF16)
    if field_name == "consumer_edge_id":
        return replace(request, consumer_edge_id="edge.substituted")
    if field_name == "operation_id":
        return replace(request, operation_id="substituted_operation")
    raise AssertionError(f"unrecognized finite-validation request field: {field_name}")


class WhenFiniteValidationBindingEvidenceIsAuthenticated:
    @pytest.mark.parametrize(
        ("consumer_edge_id", "operation_id"),
        (
            pytest.param(
                "edge.optimizer_state_to_finite_validation",
                "create_state",
                id="optimizer_state_create_state",
            ),
            pytest.param(
                "edge.optimizer_state_codec_to_finite_validation",
                "load_state",
                id="optimizer_state_codec_load_state",
            ),
            pytest.param(
                "edge.optimizer_state_codec_to_finite_validation",
                "dump_state",
                id="optimizer_state_codec_dump_state",
            ),
            pytest.param(
                "edge.adamw_step_to_finite_validation",
                "apply_step",
                id="adamw_step_apply_step",
            ),
            pytest.param(
                "edge.blockwise_q8_codec_to_finite_validation",
                "create_state",
                id="blockwise_q8_codec_create_state",
            ),
            pytest.param(
                "edge.blockwise_q8_codec_to_finite_validation",
                "load_state",
                id="blockwise_q8_codec_load_state",
            ),
            pytest.param(
                "edge.blockwise_q8_codec_to_finite_validation",
                "dump_state",
                id="blockwise_q8_codec_dump_state",
            ),
            pytest.param(
                "edge.blockwise_q8_codec_to_finite_validation",
                "reset_state",
                id="blockwise_q8_codec_reset_state",
            ),
            pytest.param(
                "edge.blockwise_q8_codec_to_finite_validation",
                "apply_step",
                id="blockwise_q8_codec_apply_step",
            ),
            pytest.param(
                "edge.cohort_transition_to_finite_validation",
                "reset_state",
                id="cohort_transition_reset_state",
            ),
            pytest.param(
                "edge.cohort_transition_to_finite_validation",
                "apply_step",
                id="cohort_transition_apply_step",
            ),
        ),
    )
    def should_expose_only_the_candidate_g_result_when_each_live_consumer_is_derived(
        self,
        consumer_edge_id: str,
        operation_id: str,
    ) -> None:
        # Given: a runner-derived request for one existing finite-validation consumer pair
        request = _request(
            ElementDataType.FP32,
            consumer_edge_id=consumer_edge_id,
            operation_id=operation_id,
        )

        # When: provider result echo, rule, capability, and identity authenticate together
        resolution = resolve_finite_validation_binding(request)

        # Then: the exact inline-schema result exposes only one opaque registered capability
        assert resolution.refusal is None
        assert resolution.value is not None
        result = resolution.value
        assert tuple(field.name for field in fields(request)) == (
            "dtype",
            "consumer_edge_id",
            "operation_id",
        )
        assert tuple(field.name for field in fields(result)) == (
            "exact_immutable_request_echo",
            "provider_identity",
            "resolved_rule_reference",
            "opaque_zero_identity_finite_validation_capability",
        )
        assert result.exact_immutable_request_echo is request
        assert result.provider_identity == _PROVIDER_IDENTITY
        assert result.resolved_rule_reference == "NUMERICS-001:invariant-eight"
        assert type(result.opaque_zero_identity_finite_validation_capability) is (
            _FiniteValidationBinding
        )
        assert not hasattr(result.opaque_zero_identity_finite_validation_capability, "__dict__")

    @pytest.mark.parametrize(
        ("consumer_edge_id", "operation_id"),
        (
            pytest.param("edge.unknown", "create_state", id="unknown_edge"),
            pytest.param(
                "edge.optimizer_state_to_finite_validation",
                "apply_step",
                id="known_edge_wrong_operation",
            ),
        ),
    )
    def should_refuse_when_runner_derivation_receives_an_unknown_or_mismatched_pair(
        self,
        consumer_edge_id: str,
        operation_id: str,
    ) -> None:
        # Given: an edge/operation pair outside the exact Candidate-G live registry rows

        # When: runner-owned request derivation authenticates the pair
        def derive() -> object:
            return derive_finite_validation_request(
                ElementDataType.FP32,
                consumer_edge_id,
                operation_id,
            )

        # Then: no request or opaque capability is created
        with pytest.raises(DataTypeBindingAuthenticationError, match="unknown or mismatched"):
            derive()

    def should_bind_the_finite_rule_without_an_execution_mode(self) -> None:
        # Given: one otherwise live consumer pair, without a mode selector.
        request = derive_finite_validation_request(
            ElementDataType.FP32,
            "edge.adamw_step_to_finite_validation",
            "apply_step",
        )
        # When: the unchanged finite-validation policy resolves this live request.
        resolution = resolve_finite_validation_binding(request)
        # Then: no mode can disable the required check.
        assert resolution.refusal is None and resolution.value is not None

    def should_refuse_when_a_directly_forged_request_bypasses_runner_derivation(self) -> None:
        # Given: a well-typed request with a live pair but no runner derivation authority
        forged_request = _FiniteValidationBindingRequest(
            ElementDataType.FP32,
            "edge.optimizer_state_to_finite_validation",
            "create_state",
        )

        # When: provider resolution reauthenticates the live pair before minting capability
        def resolve() -> object:
            return resolve_finite_validation_binding(forged_request)

        # Then: direct construction cannot bypass runner-owned derivation
        with pytest.raises(DataTypeBindingAuthenticationError, match="not runner-derived"):
            resolve()

    @pytest.mark.parametrize(
        "field_name",
        (
            pytest.param("dtype", id="request_dtype"),
            pytest.param("consumer_edge_id", id="request_consumer_edge"),
            pytest.param("operation_id", id="request_operation"),
        ),
    )
    def should_refuse_before_exposing_capability_when_request_echo_is_mutated(
        self,
        field_name: str,
    ) -> None:
        # Given: one complete expected request and an echo with exactly one consumed field changed
        request = _request(ElementDataType.FP32)
        provider_result = _provider_result(_mutated_request_echo(request, field_name))

        # When: the data-type boundary attempts complete result admission
        def admit() -> object:
            return _admit_finite_validation_binding_result(
                request,
                _PROVIDER_IDENTITY,
                provider_result,
            )

        # Then: exact request-echo authentication fails before authority is minted
        with pytest.raises(DataTypeBindingAuthenticationError, match="echo mismatch"):
            admit()

    @pytest.mark.parametrize(
        ("actual_provider", "resolved_rule"),
        (
            pytest.param("substituted.provider", _FINITE_VALIDATION_RULE_REFERENCE, id="provider"),
            pytest.param(_PROVIDER_IDENTITY, "NUMERICS-001:substituted", id="rule_reference"),
            pytest.param(None, _FINITE_VALIDATION_RULE_REFERENCE, id="missing_provider"),
            pytest.param(_PROVIDER_IDENTITY, None, id="missing_rule_reference"),
        ),
    )
    def should_refuse_before_exposing_capability_when_provider_evidence_is_mutated(
        self,
        actual_provider: object,
        resolved_rule: object,
    ) -> None:
        # Given: one exact request paired with a mutated provider result field
        request = _request(ElementDataType.FP32)
        provider_result = _provider_result(
            request,
            provider_identity=actual_provider,
            resolved_rule_reference=resolved_rule,
        )

        # When: result admission authenticates the complete provider evidence
        def admit() -> object:
            return _admit_finite_validation_binding_result(
                request,
                _PROVIDER_IDENTITY,
                provider_result,
            )

        # Then: the mismatch is an authentication failure, never capability refusal
        with pytest.raises(DataTypeBindingAuthenticationError):
            admit()

    @pytest.mark.parametrize(
        ("expected_request", "request_echo"),
        (
            pytest.param(None, "valid", id="missing_request"),
            pytest.param("valid", None, id="missing_echo"),
        ),
    )
    def should_refuse_before_exposing_capability_when_request_material_is_missing(
        self,
        expected_request: str | None,
        request_echo: str | None,
    ) -> None:
        # Given: one valid request and a marker selecting which required copy is absent
        request = _request(ElementDataType.FP32)
        expected = request if expected_request == "valid" else None
        echo = request if request_echo == "valid" else None
        provider_result = _provider_result(echo)

        # When: the provider result is admitted
        def admit() -> object:
            return _admit_finite_validation_binding_result(
                expected,
                _PROVIDER_IDENTITY,
                provider_result,
            )

        # Then: partial material fails without returning a capability
        with pytest.raises(DataTypeBindingAuthenticationError, match="missing or partial"):
            admit()

    @pytest.mark.parametrize(
        "capability",
        (
            pytest.param(None, id="missing"),
            pytest.param(object(), id="wrong_variant"),
            pytest.param(
                object.__new__(_FiniteValidationProviderCapability),
                id="forged_exact_variant",
            ),
        ),
    )
    def should_refuse_before_exposing_binding_when_opaque_capability_is_not_authentic(
        self,
        capability: object,
    ) -> None:
        # Given: an otherwise exact provider result with absent or foreign opaque capability
        request = _request(ElementDataType.FP32)
        provider_result = _provider_result(request, capability=capability)

        # When: complete provider-result authentication reaches the opaque capability
        def admit() -> object:
            return _admit_finite_validation_binding_result(
                request,
                _PROVIDER_IDENTITY,
                provider_result,
            )

        # Then: no consumer binding is exposed for malformed capability evidence
        with pytest.raises(DataTypeBindingAuthenticationError, match="provider capability"):
            admit()


class WhenFiniteValidationCapabilityIsUnavailable:
    @pytest.mark.parametrize(
        ("dtype", "implementation_capability", "reason_code", "authority_reference"),
        (
            pytest.param(
                ElementDataType.FP32,
                False,
                "implementation_capability_false",
                None,
                id="stable_false_implementation_capability",
            ),
            pytest.param(
                ElementDataType.FP16,
                True,
                _FP16_FINITE_VALIDATION_DEFERRED_REASON,
                _FP16_FINITE_VALIDATION_DEFERRED_REFERENCE,
                id="fp16_loss_scaling_deferred",
            ),
        ),
    )
    def should_return_a_typed_capability_refusal_when_a_valid_request_cannot_execute(
        self,
        dtype: ElementDataType,
        implementation_capability: bool,
        reason_code: str,
        authority_reference: str | None,
    ) -> None:
        # Given: one structurally valid derived request with an unavailable implementation route
        request = _request(dtype)

        # When: provider resolution completes without minting validation authority
        resolution = resolve_finite_validation_binding(
            request,
            implementation_capability=implementation_capability,
        )

        # Then: value is absent and the distinct refusal retains stable reason and authority
        assert resolution.value is None
        assert type(resolution.refusal) is _DataTypeCapabilityRefusal
        assert resolution.refusal.reason_code == reason_code
        assert resolution.refusal.authority_reference == authority_reference

    def should_refuse_as_authentication_failure_when_capability_predicate_is_not_boolean(
        self,
    ) -> None:
        # Given: one valid request paired with a truthy integer instead of a boolean predicate
        request = _request(ElementDataType.FP32)

        # When: provider resolution authenticates the capability value
        def resolve() -> object:
            return resolve_finite_validation_binding(request, implementation_capability=1)

        # Then: malformed evidence cannot become supported or capability-refused authority
        with pytest.raises(DataTypeBindingAuthenticationError, match="must be boolean"):
            resolve()
