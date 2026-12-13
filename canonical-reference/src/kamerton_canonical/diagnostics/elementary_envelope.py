"""Authenticated TOL-001 elementary-function envelope catalog records."""

import re
from dataclasses import dataclass
from typing import Final, Literal, final

from ..configuration.json_fields import require_nonempty_string, require_nonnegative_finite
from ..errors import CanonicalReferenceError
from .norm2 import upper_bound_product

type ElementaryFunctionFamily = Literal["division", "exp", "log", "reciprocal", "sqrt"]
type ElementaryEvaluationDtype = Literal["binary32", "binary64"]

ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID: Final = "tol001_elementary_envelopes_v1"
CANONICAL_STRICT_MATH_ROUTE_ID: Final = "canonical_strict_math_v1"
CANONICAL_STRICT_MATH_IMPLEMENTATION_ID: Final = "mpmath_1_3_0_dual_256_512_binary32_rne_v1"
ELEMENTARY_ROUTE_REASON_ID: Final = "elementary_function_route_envelope"

_CATALOG_VERSION: Final = "tol001_elementary_envelope_catalog_v1"
_IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9_.-]*\Z", flags=re.ASCII)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_FUNCTION_FAMILIES: Final = ("division", "exp", "log", "reciprocal", "sqrt")
_EVALUATION_DTYPES: Final = ("binary32", "binary64")


def _identifier(value: object, role: str) -> str:
    if type(value) is not str or _IDENTIFIER.fullmatch(value) is None:
        raise CanonicalReferenceError(f"{role} must be a canonical ASCII identifier")
    return value


def _require_sha256(value: object, role: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise CanonicalReferenceError(f"{role} must be lowercase SHA-256")
    return value


_string = require_nonempty_string
_finite_nonnegative = require_nonnegative_finite


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class EnvelopeReviewEvidence:
    """Authenticate one route-admission review record."""

    evidence_id: str
    evidence_sha256: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class AdmittedFunctionEnvelope:
    """Freeze one function's finite ULP envelope for one implementation route."""

    function_family: ElementaryFunctionFamily
    evaluation_dtype: ElementaryEvaluationDtype
    maximum_error_ulps: float


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class AdmittedElementaryRoute:
    """Bind reviewed per-function envelopes to one frozen implementation route."""

    catalog_route_id: str
    implementation_identity: str
    function_envelopes: tuple[AdmittedFunctionEnvelope, ...]
    review_evidence: tuple[EnvelopeReviewEvidence, ...]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ElementaryEnvelopeCatalog:
    """Carry one immutable authenticated snapshot of the append-only route catalog."""

    asset_version: str
    catalog_series_id: str
    tolerance_decision_id: str
    predecessor_catalog_sha256: str | None
    routes: tuple[AdmittedElementaryRoute, ...]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ElementaryUlpCoefficient:
    """Freeze the directed-up conversion from one ULP to a propagated absolute floor."""

    evaluation_dtype: ElementaryEvaluationDtype
    result_quantum_norm: float
    propagation_coefficient: float
    absolute_contribution_per_ulp: float


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ElementaryRouteEnvelopeRequirement:
    """Carry a complete generated route function with a to-be-bound catalog route ID."""

    requirement_id: str
    route_id: str
    function_family: ElementaryFunctionFamily
    target_comparison_id: str
    ulp_coefficients: tuple[ElementaryUlpCoefficient, ...]
    catalog_series_id: str
    physical_reason_id: str
    base_floor_overlap_reason_id: str | None


def derive_elementary_ulp_coefficient(
    evaluation_dtype: ElementaryEvaluationDtype,
    result_quantum_norm: object,
    propagation_coefficient: object,
) -> ElementaryUlpCoefficient:
    """Freeze one per-ULP contribution with directed-up binary64 multiplication."""

    if evaluation_dtype not in _EVALUATION_DTYPES:
        raise CanonicalReferenceError("elementary coefficient evaluation dtype is unsupported")
    quantum = _finite_nonnegative(result_quantum_norm, "elementary result quantum")
    propagation = _finite_nonnegative(propagation_coefficient, "elementary propagation coefficient")
    return ElementaryUlpCoefficient(
        evaluation_dtype=evaluation_dtype,
        result_quantum_norm=quantum,
        propagation_coefficient=propagation,
        absolute_contribution_per_ulp=upper_bound_product(
            quantum, propagation, "elementary absolute contribution per ULP"
        ),
    )


def _validate_ulp_coefficient(
    coefficient: ElementaryUlpCoefficient,
) -> ElementaryEvaluationDtype:
    if type(coefficient) is not ElementaryUlpCoefficient:
        raise CanonicalReferenceError("elementary ULP coefficient must use its exact record type")
    if coefficient.evaluation_dtype not in _EVALUATION_DTYPES:
        raise CanonicalReferenceError("elementary coefficient evaluation dtype is unsupported")
    quantum = _finite_nonnegative(coefficient.result_quantum_norm, "elementary result quantum")
    propagation = _finite_nonnegative(
        coefficient.propagation_coefficient,
        "elementary propagation coefficient",
    )
    contribution = _finite_nonnegative(
        coefficient.absolute_contribution_per_ulp,
        "elementary absolute contribution per ULP",
    )
    expected = upper_bound_product(quantum, propagation, "elementary absolute contribution per ULP")
    if contribution != expected:
        raise CanonicalReferenceError("elementary per-ULP contribution is not directed-up exact")
    return coefficient.evaluation_dtype


def validate_elementary_route_requirement(
    requirement: ElementaryRouteEnvelopeRequirement,
) -> None:
    """Validate one generated open route function independently of an engine binding."""

    if type(requirement) is not ElementaryRouteEnvelopeRequirement:
        raise CanonicalReferenceError("elementary route requirement must use its exact record type")
    _string(requirement.requirement_id, "elementary requirement ID")
    _identifier(requirement.route_id, "elementary occurrence route ID")
    if requirement.function_family not in _FUNCTION_FAMILIES:
        raise CanonicalReferenceError("elementary route function family is unsupported")
    _identifier(requirement.target_comparison_id, "elementary target comparison ID")
    if requirement.catalog_series_id != ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID:
        raise CanonicalReferenceError("elementary route catalog series is unsupported")
    if requirement.physical_reason_id != ELEMENTARY_ROUTE_REASON_ID:
        raise CanonicalReferenceError("elementary route physical reason is invalid")
    if requirement.base_floor_overlap_reason_id is not None:
        _identifier(
            requirement.base_floor_overlap_reason_id,
            "elementary base-floor overlap reason",
        )
    coefficients = requirement.ulp_coefficients
    if type(coefficients) is not tuple or not coefficients:
        raise CanonicalReferenceError("elementary ULP coefficients must be a nonempty tuple")
    dtypes = [_validate_ulp_coefficient(coefficient) for coefficient in coefficients]
    if dtypes != sorted(set(dtypes), key=str.encode):
        raise CanonicalReferenceError(
            "elementary coefficient dtypes must be bytewise sorted and unique"
        )


def _validate_evidence(evidence: EnvelopeReviewEvidence) -> None:
    if type(evidence) is not EnvelopeReviewEvidence:
        raise CanonicalReferenceError("envelope review evidence must use its exact record type")
    _string(evidence.evidence_id, "envelope review evidence ID")
    _require_sha256(evidence.evidence_sha256, "envelope review evidence")


def _validate_function_envelope(envelope: AdmittedFunctionEnvelope) -> str:
    if type(envelope) is not AdmittedFunctionEnvelope:
        raise CanonicalReferenceError("function envelope must use its exact record type")
    if envelope.function_family not in _FUNCTION_FAMILIES:
        raise CanonicalReferenceError("function envelope family is unsupported")
    if envelope.evaluation_dtype not in _EVALUATION_DTYPES:
        raise CanonicalReferenceError("function envelope evaluation dtype is unsupported")
    _finite_nonnegative(envelope.maximum_error_ulps, "function maximum error ULPs")
    return envelope.function_family


def _validate_route(route: AdmittedElementaryRoute) -> None:
    if type(route) is not AdmittedElementaryRoute:
        raise CanonicalReferenceError("admitted elementary route must use its exact record type")
    _identifier(route.catalog_route_id, "catalog route ID")
    _identifier(route.implementation_identity, "route implementation identity")
    if type(route.function_envelopes) is not tuple or not route.function_envelopes:
        raise CanonicalReferenceError("route function envelopes must be a nonempty tuple")
    families = [_validate_function_envelope(envelope) for envelope in route.function_envelopes]
    if families != sorted(set(families), key=str.encode):
        raise CanonicalReferenceError("route function families must be bytewise sorted and unique")
    if type(route.review_evidence) is not tuple or not route.review_evidence:
        raise CanonicalReferenceError("route review evidence must be a nonempty tuple")
    for evidence in route.review_evidence:
        _validate_evidence(evidence)
    evidence_ids = tuple(item.evidence_id for item in route.review_evidence)
    if evidence_ids != tuple(sorted(set(evidence_ids), key=str.encode)):
        raise CanonicalReferenceError("route review evidence must be bytewise sorted and unique")


def canonical_strict_math_route() -> AdmittedElementaryRoute:
    """Return the sole route admitted in the elementary-route seed catalog."""

    return AdmittedElementaryRoute(
        catalog_route_id=CANONICAL_STRICT_MATH_ROUTE_ID,
        implementation_identity=CANONICAL_STRICT_MATH_IMPLEMENTATION_ID,
        function_envelopes=tuple(
            AdmittedFunctionEnvelope(
                function_family=family,
                evaluation_dtype="binary32",
                maximum_error_ulps=0.5,
            )
            for family in ("division", "log", "sqrt")
        ),
        # Each record pins the exact bytes of a public statement in
        # spec/assets/tolerance/strict-math/, which names the test that proves its construction.
        review_evidence=(
            EnvelopeReviewEvidence(
                evidence_id="binary32-division-and-square-root-correctly-rounded",
                evidence_sha256=(
                    "70597e761485c0ded664a92d20d61507912a3efe8d97a30342df4853ed0981f4"
                ),
            ),
            EnvelopeReviewEvidence(
                evidence_id="binary32-log-checked-at-two-precisions",
                evidence_sha256=(
                    "d4b25fd8970ba65f1ccc5f568d23b20ed15196a9c1d56dd8fa68584f7f4f62b1"
                ),
            ),
        ),
    )


def canonical_elementary_envelope_catalog() -> ElementaryEnvelopeCatalog:
    """Return the exact one-route elementary catalog required at bundle generation."""

    return ElementaryEnvelopeCatalog(
        asset_version=_CATALOG_VERSION,
        catalog_series_id=ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID,
        tolerance_decision_id="TOL-001",
        predecessor_catalog_sha256=None,
        routes=(canonical_strict_math_route(),),
    )


def _validate_catalog_header(catalog: ElementaryEnvelopeCatalog) -> None:
    if type(catalog) is not ElementaryEnvelopeCatalog:
        raise CanonicalReferenceError("elementary envelope catalog must use its exact record type")
    if catalog.asset_version != _CATALOG_VERSION:
        raise CanonicalReferenceError("elementary envelope catalog version is unsupported")
    if catalog.catalog_series_id != ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID:
        raise CanonicalReferenceError("elementary envelope catalog series is unsupported")
    if catalog.tolerance_decision_id != "TOL-001":
        raise CanonicalReferenceError("elementary envelope decision binding is invalid")
    if catalog.predecessor_catalog_sha256 is not None:
        _require_sha256(catalog.predecessor_catalog_sha256, "predecessor catalog")


def validate_elementary_envelope_catalog(
    catalog: ElementaryEnvelopeCatalog,
) -> None:
    """Validate one complete catalog snapshot without trusting its external authentication."""

    _validate_catalog_header(catalog)
    if type(catalog.routes) is not tuple or not catalog.routes:
        raise CanonicalReferenceError("elementary envelope routes must be a nonempty tuple")
    for route in catalog.routes:
        _validate_route(route)
    route_ids = tuple(route.catalog_route_id for route in catalog.routes)
    if len(route_ids) != len(set(route_ids)):
        raise CanonicalReferenceError("elementary envelope catalog route IDs must be unique")
    seed = canonical_strict_math_route()
    if catalog.routes[0] != seed:
        raise CanonicalReferenceError(
            "elementary envelope catalog must retain the canonical seed route"
        )
    if catalog.predecessor_catalog_sha256 is None and catalog.routes != (seed,):
        raise CanonicalReferenceError(
            "root elementary envelope catalog must contain only its seed route"
        )


def validate_catalog_extension(
    previous: ElementaryEnvelopeCatalog,
    proposed: ElementaryEnvelopeCatalog,
    *,
    previous_catalog_sha256: str,
) -> None:
    """Require one authenticated admission to append exactly one immutable route."""

    validate_elementary_envelope_catalog(previous)
    validate_elementary_envelope_catalog(proposed)
    digest = _require_sha256(previous_catalog_sha256, "previous catalog")
    if proposed.predecessor_catalog_sha256 != digest:
        raise CanonicalReferenceError("catalog extension predecessor identity does not match")
    if len(proposed.routes) != len(previous.routes) + 1:
        raise CanonicalReferenceError("catalog admission must append exactly one route")
    if proposed.routes[:-1] != previous.routes:
        raise CanonicalReferenceError("catalog admission mutated or reordered an existing route")


__all__ = [
    "CANONICAL_STRICT_MATH_IMPLEMENTATION_ID",
    "CANONICAL_STRICT_MATH_ROUTE_ID",
    "ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID",
    "ELEMENTARY_ROUTE_REASON_ID",
    "AdmittedElementaryRoute",
    "AdmittedFunctionEnvelope",
    "ElementaryEnvelopeCatalog",
    "ElementaryEvaluationDtype",
    "ElementaryFunctionFamily",
    "ElementaryRouteEnvelopeRequirement",
    "ElementaryUlpCoefficient",
    "EnvelopeReviewEvidence",
    "canonical_elementary_envelope_catalog",
    "canonical_strict_math_route",
    "derive_elementary_ulp_coefficient",
    "validate_catalog_extension",
    "validate_elementary_envelope_catalog",
    "validate_elementary_route_requirement",
]
