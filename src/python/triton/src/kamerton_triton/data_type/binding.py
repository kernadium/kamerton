"""Authenticated Candidate-G ``data_type_binding_v1_inline`` finite capability."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from threading import RLock
from typing import TYPE_CHECKING, Protocol
from weakref import WeakKeyDictionary

from .element_data_type import ElementDataType
from .errors import DataTypeBindingAuthenticationError

if TYPE_CHECKING:
    from .tensor_view import TensorView

_FINITE_VALIDATION_RULE_REFERENCE = "NUMERICS-001:invariant-eight"
_FP16_FINITE_VALIDATION_DEFERRED_REFERENCE = "NUMERICS-001:fp16_loss_scaling_and_overflow_skip"
_FP16_FINITE_VALIDATION_DEFERRED_REASON = "fp16_finite_validation_deferred"
_IMPLEMENTATION_CAPABILITY_FALSE_REASON = "implementation_capability_false"
_BINDING_ADMISSION_TOKEN = object()
_PROVIDER_CAPABILITY_ADMISSION_TOKEN = object()

_TensorPayloadReader = Callable[["TensorView"], Iterator[int]]


def _require_identity(value: object, role: str) -> str:
    if (
        type(value) is not str
        or not value
        or any(not character.isprintable() or character.isspace() for character in value)
    ):
        raise DataTypeBindingAuthenticationError(
            f"{role} must be a nonempty printable token without whitespace"
        )
    return value


@dataclass(eq=False, frozen=True, slots=True, weakref_slot=True)
class _FiniteValidationBindingRequest:
    """Complete runner-derived request consumed by the finite provider boundary."""

    dtype: ElementDataType
    consumer_edge_id: str
    operation_id: str

    def __post_init__(self) -> None:
        if type(self.dtype) is not ElementDataType:
            raise DataTypeBindingAuthenticationError(
                "finite-validation dtype must be a closed ElementDataType"
            )
        object.__setattr__(
            self,
            "consumer_edge_id",
            _require_identity(self.consumer_edge_id, "consumer edge identity"),
        )
        object.__setattr__(
            self,
            "operation_id",
            _require_identity(self.operation_id, "operation identity"),
        )


@dataclass(frozen=True, slots=True)
class _DataTypeCapabilityRefusal:
    """Typed capability-refused result; never an authentication or arithmetic failure."""

    reason_code: str
    authority_reference: str | None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "reason_code",
            _require_identity(self.reason_code, "capability-refusal reason code"),
        )
        if self.authority_reference is not None:
            object.__setattr__(
                self,
                "authority_reference",
                _require_identity(
                    self.authority_reference,
                    "capability-refusal authority reference",
                ),
            )


class _FiniteValidationBinding:
    """Opaque zero-identity capability admitted only after complete evidence authentication."""

    __slots__ = ("__weakref__",)

    def __init__(self, admission_token: object) -> None:
        if admission_token is not _BINDING_ADMISSION_TOKEN:
            raise DataTypeBindingAuthenticationError(
                "finite-validation binding construction is internal and authenticated"
            )


class _FiniteValidationProviderCapability:
    """Opaque provider capability authenticated before a consumer binding is minted."""

    __slots__ = ("__weakref__",)

    def __init__(self, admission_token: object) -> None:
        if admission_token is not _PROVIDER_CAPABILITY_ADMISSION_TOKEN:
            raise DataTypeBindingAuthenticationError(
                "finite-validation provider capability is forged or unauthenticated"
            )


@dataclass(frozen=True, slots=True)
class _FiniteValidationAuthority:
    dtype: ElementDataType
    tensor_payload_reader: _TensorPayloadReader


@dataclass(frozen=True, slots=True)
class _FiniteValidationBindingResult:
    """Exact Candidate-G result fields returned only after complete admission."""

    exact_immutable_request_echo: _FiniteValidationBindingRequest
    provider_identity: str
    resolved_rule_reference: str
    opaque_zero_identity_finite_validation_capability: object


@dataclass(frozen=True, slots=True)
class _FiniteValidationBindingResolution:
    """Closed supported-or-capability-refused result with no partial state."""

    value: _FiniteValidationBindingResult | None
    refusal: _DataTypeCapabilityRefusal | None

    def __post_init__(self) -> None:
        if (self.value is None) == (self.refusal is None):
            raise DataTypeBindingAuthenticationError(
                "finite-validation resolution requires exactly one value or refusal"
            )


class _LockedRequestRegistry[Request]:
    """Mutex-guarded weak registry authenticating runner-derived binding requests."""

    __slots__ = ("_entries", "_forged_message", "_lock", "_missing_message", "_request_type")

    def __init__(
        self,
        request_type: type[Request],
        *,
        missing_message: str,
        forged_message: str,
    ) -> None:
        self._request_type = request_type
        self._missing_message = missing_message
        self._forged_message = forged_message
        self._entries: WeakKeyDictionary[Request, None] = WeakKeyDictionary()
        self._lock = RLock()

    def register(self, request: Request) -> Request:
        with self._lock:
            self._entries[request] = None
        return request

    def authenticate(self, request: object) -> Request:
        if type(request) is not self._request_type:
            raise DataTypeBindingAuthenticationError(self._missing_message)
        with self._lock:
            authenticated = request in self._entries
        if not authenticated:
            raise DataTypeBindingAuthenticationError(self._forged_message)
        return request


class _LockedCapabilityRegistry[Handle, Authority]:
    """Mutex-guarded weak registry minting and authenticating sealed opaque handles."""

    __slots__ = (
        "_entries",
        "_forged_message",
        "_handle_type",
        "_lock",
        "_malformed_message",
        "_mint",
    )

    def __init__(
        self,
        handle_type: type[Handle],
        mint: Callable[[], Handle],
        *,
        malformed_message: str,
        forged_message: str,
    ) -> None:
        self._handle_type = handle_type
        self._mint = mint
        self._malformed_message = malformed_message
        self._forged_message = forged_message
        self._entries: WeakKeyDictionary[Handle, Authority] = WeakKeyDictionary()
        self._lock = RLock()

    def register(self, authority: Authority) -> Handle:
        handle = self._mint()
        with self._lock:
            self._entries[handle] = authority
        return handle

    def authenticate(self, handle: object) -> Authority:
        if type(handle) is not self._handle_type:
            raise DataTypeBindingAuthenticationError(self._malformed_message)
        with self._lock:
            authority = self._entries.get(handle)
        if authority is None:
            raise DataTypeBindingAuthenticationError(self._forged_message)
        return authority


class _ProviderBindingResult(Protocol):
    @property
    def exact_immutable_request_echo(self) -> object: ...

    @property
    def provider_identity(self) -> str: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class _BindingAdmissionSpec[Request, Result: _ProviderBindingResult]:
    """Named request/result verification rules shared by Triton data-type binding boundaries."""

    request_registry: _LockedRequestRegistry[Request]
    request_type: type[Request]
    result_type: type[Result]
    requests_match: Callable[[Request, Request], bool]
    role: str


def _authenticate_provider_envelope[Request, Result: _ProviderBindingResult](
    expected_request: object,
    expected_provider_identity: object,
    provider_result: object,
    spec: _BindingAdmissionSpec[Request, Result],
) -> tuple[Request, Request, str, Result]:
    authenticated_request = spec.request_registry.authenticate(expected_request)
    if type(provider_result) is not spec.result_type:
        raise DataTypeBindingAuthenticationError(
            f"{spec.role} provider result is missing or partial"
        )
    exact_request_echo = provider_result.exact_immutable_request_echo
    if type(exact_request_echo) is not spec.request_type:
        raise DataTypeBindingAuthenticationError(
            f"{spec.role} binding request echo is missing or partial"
        )
    expected_provider = _require_identity(
        expected_provider_identity,
        "expected provider identity",
    )
    actual_provider = _require_identity(
        provider_result.provider_identity,
        "actual provider identity",
    )
    if not spec.requests_match(authenticated_request, exact_request_echo):
        raise DataTypeBindingAuthenticationError(f"{spec.role} binding request echo mismatch")
    if expected_provider != actual_provider:
        raise DataTypeBindingAuthenticationError("data-type binding provider identity mismatch")
    return authenticated_request, exact_request_echo, actual_provider, provider_result


def _requests_match(
    expected: _FiniteValidationBindingRequest,
    actual: _FiniteValidationBindingRequest,
) -> bool:
    return (
        expected.dtype is actual.dtype
        and expected.consumer_edge_id == actual.consumer_edge_id
        and expected.operation_id == actual.operation_id
    )


_REQUEST_REGISTRY = _LockedRequestRegistry(
    _FiniteValidationBindingRequest,
    missing_message="finite-validation binding request is missing or partial",
    forged_message="finite-validation binding request is forged or not runner-derived",
)
_PROVIDER_CAPABILITY_REGISTRY: _LockedCapabilityRegistry[
    _FiniteValidationProviderCapability,
    _TensorPayloadReader,
] = _LockedCapabilityRegistry(
    _FiniteValidationProviderCapability,
    lambda: _FiniteValidationProviderCapability(_PROVIDER_CAPABILITY_ADMISSION_TOKEN),
    malformed_message=(
        "finite-validation provider capability is missing, malformed, or the wrong variant"
    ),
    forged_message="finite-validation provider capability is forged or unauthenticated",
)
_BINDING_REGISTRY: _LockedCapabilityRegistry[
    _FiniteValidationBinding,
    _FiniteValidationAuthority,
] = _LockedCapabilityRegistry(
    _FiniteValidationBinding,
    lambda: _FiniteValidationBinding(_BINDING_ADMISSION_TOKEN),
    malformed_message="finite-validation binding is missing, malformed, or the wrong variant",
    forged_message="finite-validation binding is forged or unauthenticated",
)
_FINITE_ADMISSION_SPEC = _BindingAdmissionSpec(
    request_registry=_REQUEST_REGISTRY,
    request_type=_FiniteValidationBindingRequest,
    result_type=_FiniteValidationBindingResult,
    requests_match=_requests_match,
    role="finite-validation",
)


def _register_finite_validation_binding_request(
    request: _FiniteValidationBindingRequest,
) -> _FiniteValidationBindingRequest:
    return _REQUEST_REGISTRY.register(request)


def _authenticate_finite_validation_binding_request(
    request: object,
) -> _FiniteValidationBindingRequest:
    return _REQUEST_REGISTRY.authenticate(request)


def _issue_finite_validation_provider_capability(
    tensor_payload_reader: object,
) -> _FiniteValidationProviderCapability:
    if not callable(tensor_payload_reader):
        raise DataTypeBindingAuthenticationError(
            "finite-validation tensor payload reader is missing"
        )
    return _PROVIDER_CAPABILITY_REGISTRY.register(tensor_payload_reader)


def _admit_finite_validation_binding_result(
    expected_request: object,
    expected_provider_identity: object,
    provider_result: object,
) -> _FiniteValidationBindingResolution:
    """Authenticate the complete result before exposing its opaque capability."""

    authenticated_request, exact_request_echo, actual_provider, result = (
        _authenticate_provider_envelope(
            expected_request,
            expected_provider_identity,
            provider_result,
            _FINITE_ADMISSION_SPEC,
        )
    )
    resolved_rule_reference = result.resolved_rule_reference
    if type(resolved_rule_reference) is not str:
        raise DataTypeBindingAuthenticationError(
            "finite-validation resolved rule reference is missing"
        )
    if resolved_rule_reference != _FINITE_VALIDATION_RULE_REFERENCE:
        raise DataTypeBindingAuthenticationError(
            "finite-validation resolved rule reference mismatch"
        )
    tensor_payload_reader = _PROVIDER_CAPABILITY_REGISTRY.authenticate(
        result.opaque_zero_identity_finite_validation_capability
    )
    binding = _BINDING_REGISTRY.register(
        _FiniteValidationAuthority(authenticated_request.dtype, tensor_payload_reader)
    )
    return _FiniteValidationBindingResolution(
        value=_FiniteValidationBindingResult(
            exact_immutable_request_echo=exact_request_echo,
            provider_identity=actual_provider,
            resolved_rule_reference=resolved_rule_reference,
            opaque_zero_identity_finite_validation_capability=binding,
        ),
        refusal=None,
    )


def _authenticate_finite_validation_binding(
    binding: object,
) -> _FiniteValidationAuthority:
    """Return authenticated authority without exposing request identities to the operation."""

    return _BINDING_REGISTRY.authenticate(binding)
