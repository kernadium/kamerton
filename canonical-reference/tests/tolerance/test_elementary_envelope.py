"""Strict catalog wire and append-only admission tests for TOL-001 envelopes."""

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785

import kamerton_canonical.configuration.json_fields as json_fields_module
import kamerton_canonical.diagnostics.elementary_envelope as envelope_module
import kamerton_canonical.diagnostics.elementary_envelope_codec as codec_module
from kamerton_canonical.diagnostics.elementary_envelope import (
    CANONICAL_STRICT_MATH_IMPLEMENTATION_ID,
    CANONICAL_STRICT_MATH_ROUTE_ID,
    AdmittedElementaryRoute,
    AdmittedFunctionEnvelope,
    ElementaryEnvelopeCatalog,
    EnvelopeReviewEvidence,
    canonical_elementary_envelope_catalog,
    validate_catalog_extension,
)
from kamerton_canonical.diagnostics.elementary_envelope_codec import (
    decode_elementary_envelope_catalog,
    elementary_envelope_catalog_sha256,
    encode_elementary_envelope_catalog,
)
from kamerton_canonical.diagnostics.tolerance_contract import (
    ELEMENTARY_ENVELOPE_CATALOG_KIND,
    TOLERANCE_CONTRACT_ID,
)
from kamerton_canonical.errors import CanonicalReferenceError

# Independent authenticated known-answer payload (excluding policy SHA metadata).
_KAT_BYTE_COUNT = 996
_KAT_SHA256 = "a09863a997fd72ee78da26e4e9f3b1e9ec875af545f5686c22b8776ed2de079e"
_CANONICAL_ULPS = 0.5


def _decode_self_authenticated(payload: bytes) -> ElementaryEnvelopeCatalog:
    return decode_elementary_envelope_catalog(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=elementary_envelope_catalog_sha256(payload),
    )


def _admitted_engine_route(route_id: str = "engine_strict_binary32_v1") -> AdmittedElementaryRoute:
    return AdmittedElementaryRoute(
        catalog_route_id=route_id,
        implementation_identity="engine_libm_build_1",
        function_envelopes=(
            AdmittedFunctionEnvelope(
                function_family="division",
                evaluation_dtype="binary32",
                maximum_error_ulps=1.0,
            ),
        ),
        review_evidence=(
            EnvelopeReviewEvidence(
                evidence_id="ENGINE-REVIEW-001",
                evidence_sha256="a" * 64,
            ),
        ),
    )


def _extension(previous: ElementaryEnvelopeCatalog) -> ElementaryEnvelopeCatalog:
    payload = encode_elementary_envelope_catalog(previous)
    return replace(
        previous,
        predecessor_catalog_sha256=elementary_envelope_catalog_sha256(payload),
        routes=(*previous.routes, _admitted_engine_route()),
    )


def _route_requirement() -> envelope_module.ElementaryRouteEnvelopeRequirement:
    coefficients = tuple(
        envelope_module.derive_elementary_ulp_coefficient(dtype, 1.0, 1.0)
        for dtype in ("binary32", "binary64")
    )
    return envelope_module.ElementaryRouteEnvelopeRequirement(
        requirement_id="edge-requirement",
        route_id="edge.route",
        function_family="division",
        target_comparison_id="tensor",
        ulp_coefficients=coefficients,
        catalog_series_id=envelope_module.ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID,
        physical_reason_id=envelope_module.ELEMENTARY_ROUTE_REASON_ID,
        base_floor_overlap_reason_id=None,
    )


class WhenTheCanonicalEnvelopeCatalogIsEncoded:
    def should_freeze_the_single_reviewed_strict_math_route(self) -> None:
        # Given: the mandatory elementary-route seed catalog
        catalog = canonical_elementary_envelope_catalog()

        # When: it crosses the shared authenticated tolerance wire
        payload = encode_elementary_envelope_catalog(catalog)
        decoded = _decode_self_authenticated(payload)
        document = cast(dict[str, object], json.loads(payload))

        # Then: identity, review evidence, finite envelopes, and bytes are closed
        assert document["contract_id"] == TOLERANCE_CONTRACT_ID
        assert document["artifact_kind"] == ELEMENTARY_ENVELOPE_CATALOG_KIND
        expected = Path(__file__).parents[1] / "fixtures/tolerance/elementary-envelope-catalog.json"
        assert document == json.loads(expected.read_bytes())
        assert len(decoded.routes) == 1
        route = decoded.routes[0]
        assert route.catalog_route_id == CANONICAL_STRICT_MATH_ROUTE_ID
        assert route.implementation_identity == CANONICAL_STRICT_MATH_IMPLEMENTATION_ID
        assert tuple(item.function_family for item in route.function_envelopes) == (
            "division",
            "log",
            "sqrt",
        )
        assert all(item.maximum_error_ulps == _CANONICAL_ULPS for item in route.function_envelopes)
        assert len(payload) == _KAT_BYTE_COUNT
        assert elementary_envelope_catalog_sha256(payload) == _KAT_SHA256
        assert encode_elementary_envelope_catalog(decoded) == payload

    def should_refuse_untrusted_or_nonclosed_catalog_bytes(self) -> None:
        # Given: valid catalog bytes plus authenticated boundary mutations
        valid = encode_elementary_envelope_catalog(canonical_elementary_envelope_catalog())
        unknown = cast(dict[str, object], json.loads(valid))
        cast(dict[str, object], unknown["payload"])["unknown"] = 0

        # When: each mutation crosses its authenticated reader boundary
        # Then: external authentication and the closed payload both refuse
        with pytest.raises(CanonicalReferenceError, match="SHA-256 mismatch"):
            decode_elementary_envelope_catalog(
                valid,
                expected_byte_count=len(valid),
                expected_sha256="0" * 64,
            )
        malformed = rfc8785.dumps(cast(Any, unknown))
        with pytest.raises(CanonicalReferenceError, match="fields are incomplete or unknown"):
            _decode_self_authenticated(malformed)


class WhenAnEnvelopeRouteIsAdmitted:
    def should_accept_exactly_one_prefix_preserving_append(self) -> None:
        # Given: an authenticated seed snapshot and one reviewed engine route
        previous = canonical_elementary_envelope_catalog()
        previous_payload = encode_elementary_envelope_catalog(previous)
        proposed = _extension(previous)

        # When: the proposed catalog is checked as the immediate successor
        validate_catalog_extension(
            previous,
            proposed,
            previous_catalog_sha256=elementary_envelope_catalog_sha256(previous_payload),
        )

        # Then: admission preserves every prior route byte-for-value and appends one
        assert _decode_self_authenticated(encode_elementary_envelope_catalog(proposed)) == proposed

    def should_refuse_predecessor_mismatch_mutation_or_multiappend(self) -> None:
        # Given: three non-append-only variants of a lawful extension
        previous = _extension(canonical_elementary_envelope_catalog())
        prior_digest = elementary_envelope_catalog_sha256(
            encode_elementary_envelope_catalog(previous)
        )
        proposed = replace(
            previous,
            predecessor_catalog_sha256=prior_digest,
            routes=(*previous.routes, _admitted_engine_route("third_engine_route_v1")),
        )
        wrong_predecessor = replace(proposed, predecessor_catalog_sha256="b" * 64)
        mutated_prefix = replace(
            proposed,
            routes=(
                previous.routes[0],
                replace(previous.routes[1], implementation_identity="changed"),
                proposed.routes[2],
            ),
        )
        multiappend = replace(
            proposed,
            routes=(*proposed.routes, _admitted_engine_route("second_engine_route_v1")),
        )

        # When: every non-append-only candidate is submitted for admission
        # Then: no admission can rewrite history or batch unreviewed routes
        for candidate, match in (
            (wrong_predecessor, "predecessor identity"),
            (mutated_prefix, "mutated or reordered"),
            (multiappend, "append exactly one route"),
        ):
            with pytest.raises(CanonicalReferenceError, match=match):
                validate_catalog_extension(
                    previous,
                    candidate,
                    previous_catalog_sha256=prior_digest,
                )

    def should_refuse_nonfinite_or_negative_ulp_envelopes(self) -> None:
        # Given: a typed seed whose reviewed finite bound was replaced by a negative value
        catalog = canonical_elementary_envelope_catalog()
        route = catalog.routes[0]
        invalid = replace(
            catalog,
            routes=(
                replace(
                    route,
                    function_envelopes=(
                        replace(route.function_envelopes[0], maximum_error_ulps=-1.0),
                        *route.function_envelopes[1:],
                    ),
                ),
            ),
        )

        # When: encoding validates the mutated route envelope
        # Then: bytes cannot be emitted without a finite nonnegative N
        with pytest.raises(CanonicalReferenceError, match="finite and nonnegative"):
            encode_elementary_envelope_catalog(invalid)


@pytest.mark.parametrize(
    "action",
    (
        pytest.param(lambda: envelope_module._identifier("BAD ID", "edge"), id="identifier"),
        pytest.param(lambda: envelope_module._string("", "edge"), id="string"),
        pytest.param(lambda: envelope_module._finite_nonnegative(True, "edge"), id="number_type"),
        pytest.param(
            lambda: envelope_module.derive_elementary_ulp_coefficient(
                cast(envelope_module.ElementaryEvaluationDtype, "binary16"), 1.0, 1.0
            ),
            id="coefficient_dtype",
        ),
        pytest.param(
            lambda: envelope_module.validate_elementary_route_requirement(
                cast(envelope_module.ElementaryRouteEnvelopeRequirement, object())
            ),
            id="requirement_type",
        ),
        pytest.param(
            lambda: envelope_module.validate_elementary_route_requirement(
                replace(
                    _route_requirement(),
                    function_family=cast(envelope_module.ElementaryFunctionFamily, "sin"),
                )
            ),
            id="requirement_family",
        ),
        pytest.param(
            lambda: envelope_module.validate_elementary_route_requirement(
                replace(_route_requirement(), physical_reason_id="wrong")
            ),
            id="requirement_reason",
        ),
        pytest.param(
            lambda: envelope_module.validate_elementary_route_requirement(
                replace(_route_requirement(), ulp_coefficients=())
            ),
            id="requirement_coefficients",
        ),
        pytest.param(
            lambda: envelope_module.validate_elementary_route_requirement(
                replace(
                    _route_requirement(),
                    ulp_coefficients=(cast(envelope_module.ElementaryUlpCoefficient, object()),),
                )
            ),
            id="coefficient_type",
        ),
        pytest.param(
            lambda: envelope_module.validate_elementary_route_requirement(
                replace(
                    _route_requirement(),
                    ulp_coefficients=(_route_requirement().ulp_coefficients[0],) * 2,
                )
            ),
            id="coefficient_unique",
        ),
        pytest.param(
            lambda: envelope_module.validate_elementary_route_requirement(
                replace(
                    _route_requirement(),
                    ulp_coefficients=(
                        replace(
                            _route_requirement().ulp_coefficients[0],
                            evaluation_dtype=cast(
                                envelope_module.ElementaryEvaluationDtype, "binary16"
                            ),
                        ),
                    ),
                )
            ),
            id="coefficient_record_dtype",
        ),
        pytest.param(
            lambda: envelope_module._validate_evidence(
                cast(envelope_module.EnvelopeReviewEvidence, object())
            ),
            id="evidence_type",
        ),
        pytest.param(
            lambda: envelope_module._validate_function_envelope(
                cast(envelope_module.AdmittedFunctionEnvelope, object())
            ),
            id="envelope_type",
        ),
        pytest.param(
            lambda: envelope_module._validate_function_envelope(
                replace(
                    envelope_module.canonical_strict_math_route().function_envelopes[0],
                    function_family=cast(envelope_module.ElementaryFunctionFamily, "sin"),
                )
            ),
            id="envelope_family",
        ),
        pytest.param(
            lambda: envelope_module._validate_function_envelope(
                replace(
                    envelope_module.canonical_strict_math_route().function_envelopes[0],
                    evaluation_dtype=cast(envelope_module.ElementaryEvaluationDtype, "binary16"),
                )
            ),
            id="envelope_dtype",
        ),
        pytest.param(
            lambda: envelope_module._validate_route(
                cast(envelope_module.AdmittedElementaryRoute, object())
            ),
            id="route_type",
        ),
        pytest.param(
            lambda: envelope_module._validate_route(
                replace(envelope_module.canonical_strict_math_route(), function_envelopes=())
            ),
            id="route_envelopes",
        ),
        pytest.param(
            lambda: envelope_module._validate_route(
                replace(envelope_module.canonical_strict_math_route(), review_evidence=())
            ),
            id="route_evidence",
        ),
        pytest.param(
            lambda: envelope_module._validate_route(
                replace(
                    envelope_module.canonical_strict_math_route(),
                    function_envelopes=(
                        envelope_module.canonical_strict_math_route().function_envelopes[0],
                    )
                    * 2,
                )
            ),
            id="route_envelope_unique",
        ),
        pytest.param(
            lambda: envelope_module._validate_route(
                replace(
                    envelope_module.canonical_strict_math_route(),
                    review_evidence=(
                        envelope_module.canonical_strict_math_route().review_evidence[0],
                    )
                    * 2,
                )
            ),
            id="route_evidence_unique",
        ),
        pytest.param(
            lambda: envelope_module._validate_catalog_header(
                cast(envelope_module.ElementaryEnvelopeCatalog, object())
            ),
            id="catalog_type",
        ),
        pytest.param(
            lambda: envelope_module._validate_catalog_header(
                replace(canonical_elementary_envelope_catalog(), asset_version="wrong")
            ),
            id="catalog_version",
        ),
        pytest.param(
            lambda: envelope_module._validate_catalog_header(
                replace(canonical_elementary_envelope_catalog(), catalog_series_id="wrong")
            ),
            id="catalog_series",
        ),
        pytest.param(
            lambda: envelope_module._validate_catalog_header(
                replace(canonical_elementary_envelope_catalog(), tolerance_decision_id="wrong")
            ),
            id="catalog_decision",
        ),
        pytest.param(
            lambda: envelope_module.validate_elementary_envelope_catalog(
                replace(canonical_elementary_envelope_catalog(), routes=())
            ),
            id="catalog_routes",
        ),
        pytest.param(
            lambda: envelope_module.validate_elementary_envelope_catalog(
                replace(
                    canonical_elementary_envelope_catalog(),
                    routes=(envelope_module.canonical_strict_math_route(),) * 2,
                )
            ),
            id="catalog_route_ids",
        ),
        pytest.param(
            lambda: envelope_module.validate_elementary_envelope_catalog(
                replace(
                    canonical_elementary_envelope_catalog(),
                    routes=(
                        envelope_module.canonical_strict_math_route(),
                        _admitted_engine_route(),
                    ),
                )
            ),
            id="catalog_root_extension",
        ),
        pytest.param(lambda: codec_module._canonical_bytes(float("nan")), id="codec_nan"),
        pytest.param(
            lambda: elementary_envelope_catalog_sha256(cast(bytes, bytearray())),
            id="codec_payload_type",
        ),
        pytest.param(
            lambda: json_fields_module.require_nonempty_string("", "edge"), id="codec_string"
        ),
        pytest.param(lambda: codec_module._optional_sha256("wrong"), id="codec_digest"),
        pytest.param(
            lambda: json_fields_module.require_nonnegative_finite(True, "edge"),
            id="codec_number",
        ),
        pytest.param(
            lambda: json_fields_module.require_nonnegative_finite(10**1000, "edge"),
            id="codec_overflow",
        ),
        pytest.param(lambda: json_fields_module.require_array((), "edge"), id="codec_array"),
        pytest.param(lambda: codec_module._family("sin"), id="codec_family"),
        pytest.param(lambda: codec_module._dtype("binary16"), id="codec_dtype"),
        pytest.param(
            lambda: _decode_self_authenticated(b'{"field":1,"field":2}'),
            id="codec_duplicate",
        ),
        pytest.param(lambda: _decode_self_authenticated(b'{"field":NaN}'), id="codec_nonfinite"),
        pytest.param(lambda: _decode_self_authenticated(b"\xef\xbb\xbf{}"), id="codec_bom"),
        pytest.param(lambda: _decode_self_authenticated(b"\xff"), id="codec_utf8"),
        pytest.param(lambda: _decode_self_authenticated(b"{"), id="codec_json"),
        pytest.param(lambda: _decode_self_authenticated(b"{ }"), id="codec_canonical"),
    ),
)
def test_should_refuse_catalog_edge_when_closed_contract_is_crossed(
    action: Callable[[], object],
) -> None:
    # Given: one malformed catalog record, scalar, or authenticated payload
    # When: the catalog boundary validates that isolated malformed value
    # Then: no malformed value enters the append-only catalog
    with pytest.raises(CanonicalReferenceError):
        action()
