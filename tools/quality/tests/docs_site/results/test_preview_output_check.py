"""Readable numbers, output-check wording, table note, and forbidden-phrase page guards."""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.reference.asset_refusal import (
    BF16_NONDISCRIMINATING_REASON,
    UNTRACED_BATCH_REASON,
)
from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes
from kamerton_benchmark.publication.public_rows.output_check import (
    REPEATABILITY_FULL_STATE,
    REPEATABILITY_WEIGHTS_ONLY,
    SmokeMetrics,
    forward_output_check,
    training_output_check,
)
from kamerton_benchmark.publication.public_rows.routes import (
    public_route_document,
    resolve_public_route,
)
from kamerton_quality.docs_site.render import render_markdown
from kamerton_quality.docs_site.results import read_preview_results
from kamerton_quality.docs_site.results.formatting import (
    OUTPUT_CHECK_NOTE,
    TRAINING_CONFORMANCE_NOTE,
    format_duration,
    format_percent,
    format_preview_measurement,
)

from tools.quality.tests.docs_site.results.test_preview_results import (
    ROOT,
    _document,
    _pin,
    _put,
    checkout,
)

__all__ = ["checkout"]

_FORBIDDEN_PHRASES = ("unqualified", "not eligible for publication")


def _metrics(share: str, *, lower_bound: bool = False) -> SmokeMetrics:
    return SmokeMetrics(share, "0.1", 251, lower_bound)


@dataclass(frozen=True, slots=True)
class _PreviewRowSpec:
    plan_id: str
    profile_id: str
    operation: str
    median: str
    spread: str
    output_check: JsonObject


@pytest.mark.parametrize(
    ("median_ns", "expected"),
    [
        pytest.param(Decimal("230900000"), "230.9 ms", id="hundreds-of-milliseconds"),
        pytest.param(Decimal("999940000"), "999.9 ms", id="just-under-one-second"),
        pytest.param(Decimal("999950000"), "1.00 s", id="rounds-up-to-one-second"),
        pytest.param(Decimal("6601754450"), "6.60 s", id="single-digit-seconds"),
        pytest.param(Decimal("9995000000"), "10.0 s", id="rounds-up-to-ten-seconds"),
        pytest.param(Decimal("46424442671.5"), "46.4 s", id="tens-of-seconds"),
        pytest.param(Decimal("9995000"), "10.0 ms", id="rounds-up-to-ten-ms"),
        pytest.param(Decimal("1850000"), "1.85 ms", id="single-digit-ms"),
        pytest.param(Decimal("999500"), "1.00 ms", id="rounds-up-to-one-ms"),
        pytest.param(Decimal("350000"), "0.350 ms", id="sub-millisecond"),
        pytest.param(Decimal("2500"), "2.50 µs", id="microseconds"),
        pytest.param(Decimal("122.5"), "122.5 ns", id="nanoseconds"),
    ],
)
def test_should_format_readable_durations_with_smooth_boundaries_when_magnitudes_vary(
    median_ns: Decimal, expected: str
) -> None:
    # Given: nanosecond timing medians across ns, µs, sub-ms, ms, and s boundaries.
    # When: formatting each median duration for public preview rows.
    rendered = format_duration(median_ns)
    # Then: every duration renders in readable units without awkward boundary jumps.
    assert rendered == expected


def test_should_format_readable_preview_measurements_and_spreads_when_inputs_vary() -> None:
    # Given: forward and training preview measurements including 28-digit spreads and edge ratios.
    forward_values: JsonObject = {
        "median": "230900000",
        "unit": "ns/forward",
        "repeat_count": 8,
        "spread_range_over_median": "0.0591234567890123456789012345",
    }
    single_run: JsonObject = {
        "median": "350000",
        "unit": "ns/forward",
        "repeat_count": 1,
        "spread_range_over_median": "0",
    }
    training_values: JsonObject = {
        "median": "46424442671.5",
        "unit": "ns/training-step",
        "repeat_count": 8,
        "spread_range_over_median": "0.016859251234567890123456789",
    }
    # When: formatting measurements and both-sided threshold-edge percentages.
    forward_text = format_preview_measurement(forward_values)
    single_text = format_preview_measurement(single_run)
    training_text = format_preview_measurement(training_values)
    # Then: readable units render and neither side of a threshold rounds onto the boundary.
    assert forward_text == "230.9 ms per forward pass · 8 runs, spread 5.9%"
    assert single_text == "0.350 ms per forward pass · 1 run, spread 0.0%"
    assert training_text == "46.4 s per training step · 8 runs, spread 1.7%"
    assert format_percent(Decimal("0.0003")) == "<0.1%"
    assert format_percent(Decimal("0.09996"), threshold=Decimal("0.1")) == "9.99%"
    assert format_percent(Decimal("0.10004"), threshold=Decimal("0.1")) == "10.01%"


def _route_document(spec: _PreviewRowSpec) -> JsonObject:
    route = resolve_public_route(ROOT, spec.plan_id)
    document = _document()
    document["profile_id"] = spec.profile_id
    document["operation"] = spec.operation
    document["route"] = public_route_document(route)
    document["measurements"] = {
        "median": spec.median,
        "unit": "ns/training-step" if spec.operation != "forward" else "ns/forward",
        "repeat_count": 8,
        "spread_range_over_median": spec.spread,
    }
    document["output_check"] = spec.output_check
    if not route.ranked and spec.operation != "forward":
        document["training_label"] = "trained weights, not complete optimizer state"
    return document


def _forward_preview_specs() -> tuple[_PreviewRowSpec, ...]:
    return (
        _PreviewRowSpec(
            plan_id="cpp-hip-forward-session",
            profile_id="diagnostic_network_2_batch1_existing_2a_streams",
            operation="forward",
            median="350000",
            spread="0.012",
            output_check=forward_output_check(
                outcome="passed",
                metrics=_metrics("0.032"),
                tolerance_status="no_evidence",
                tolerance_reason=BF16_NONDISCRIMINATING_REASON,
            ),
        ),
        _PreviewRowSpec(
            plan_id="cpp-hip-forward-session",
            profile_id="diagnostic_network_2_batch16384_existing_2a_streams",
            operation="forward",
            median="230900000",
            spread="0.059",
            output_check=forward_output_check(
                outcome="passed",
                metrics=_metrics("0.056"),
                tolerance_status="no_evidence",
                tolerance_reason=UNTRACED_BATCH_REASON,
            ),
        ),
        _PreviewRowSpec(
            plan_id="julia-gpu-forward-session",
            profile_id="diagnostic_network_2_batch1_existing_2a_streams",
            operation="forward",
            median="420000",
            spread="0.014",
            output_check=forward_output_check(
                outcome="passed",
                metrics=_metrics("0.012"),
                tolerance_status="passed",
            ),
        ),
        _PreviewRowSpec(
            plan_id="cpp-kokkos-forward-session",
            profile_id="diagnostic_network_2_batch1_existing_2a_streams",
            operation="forward",
            median="410000",
            spread="0.021",
            output_check=forward_output_check(
                outcome="failed",
                reason_code="smoke_line_exceeded",
                metrics=_metrics("0.142"),
                tolerance_status="no_evidence",
                tolerance_reason=BF16_NONDISCRIMINATING_REASON,
            ),
        ),
        _PreviewRowSpec(
            plan_id="cpp-kokkos-forward-session",
            profile_id="diagnostic_network_2_batch16384_existing_2a_streams",
            operation="forward",
            median="260000000",
            spread="0.031",
            output_check=forward_output_check(
                outcome="failed",
                reason_code="nonfinite_output",
                tolerance_status=None,
            ),
        ),
        _PreviewRowSpec(
            plan_id="rust-educational-forward-session",
            profile_id="diagnostic_network_2_batch1_existing_2a_streams",
            operation="forward",
            median="18500000",
            spread="0.015",
            output_check=forward_output_check(
                outcome="not_checked",
                reason_code="no_reference_answer_for_this_plan",
                tolerance_status=None,
            ),
        ),
    )


def _training_preview_specs() -> tuple[_PreviewRowSpec, ...]:
    return (
        _PreviewRowSpec(
            plan_id="cpp-hip-forward-session",
            profile_id="network_2_batch16384_adamw32",
            operation="ordinary_train_session_completed_work_v1",
            median="46424442671.5",
            spread="0.01685925",
            output_check=training_output_check(
                repeatability={
                    "status": "matched",
                    "scope": REPEATABILITY_FULL_STATE,
                    "repeat_count": 8,
                }
            ),
        ),
        _PreviewRowSpec(
            plan_id="pytorch_rocm_bf16",
            profile_id="network_2_batch16384_adamw32",
            operation="ordinary_train_session_completed_work_v1",
            median="12340000000",
            spread="0.021",
            output_check=training_output_check(
                repeatability={
                    "status": "matched",
                    "scope": REPEATABILITY_WEIGHTS_ONLY,
                    "repeat_count": 8,
                }
            ),
        ),
        _PreviewRowSpec(
            plan_id="cpp-kokkos-forward-session",
            profile_id="network_2_batch16384_adamw32",
            operation="ordinary_train_session_completed_work_v1",
            median="51200000000",
            spread="0.025",
            output_check=training_output_check(),
        ),
    )


def _populate_representative_results(checkout: Path) -> list[bytes]:
    payloads: list[bytes] = []
    for spec in (*_forward_preview_specs(), *_training_preview_specs()):
        payload = canonical_json_bytes(_route_document(spec))
        _put(checkout, payload)
        payloads.append(payload)
    return payloads


def test_should_render_output_check_row_words_and_table_note_when_results_are_projected(
    checkout: Path, v010_root: Path
) -> None:
    # Given: pinned forward (passed with/without derived TOL-001, failed, unchecked) and training.
    _populate_representative_results(checkout)
    pin = _pin(checkout)
    # When: rendering docs-site Markdown, HTML, and repository front-page Markdown.
    projected = read_preview_results(v010_root, pin)
    docs_md = projected.markdown()
    readme_md = projected.markdown(repository_front_page=True)
    html, _ = render_markdown(docs_md)
    # Then: every row shows readable speeds, separate 10% and TOL-001 statements, and table notes.
    expected_fragments = (
        "Preview: 230.9 ms per forward pass · 8 runs, spread 5.9%",
        "Preview: 0.410 ms per forward pass · 8 runs, spread 2.1%",
        "Preview: 18.5 ms per forward pass · 8 runs, spread 1.5%",
        "Preview: 46.4 s per training step · 8 runs, spread 1.7%",
        "Output check passed: largest difference from the reference 3.2% of the median reference "
        "output (limit 10%); retained final forward outputs of checked sessions. "
        "TOL-001 sets no tolerance at this network size in BF16.",
        "Output check passed: largest difference from the reference 5.6% of the median reference "
        "output (limit 10%); retained final forward outputs of checked sessions. "
        "TOL-001 tolerance has not been derived at this batch size because that computation is "
        "too large.",
        "Output check passed: largest difference from the reference 1.2% of the median reference "
        "output (limit 10%); retained final forward outputs of checked sessions. "
        "Derived TOL-001 comparison: passed.",
        "Output check failed: largest difference exceeded the 10% limit "
        "(14.2% of the median reference output; limit 10%). "
        "TOL-001 sets no tolerance at this network size in BF16.",
        "Output check failed: non-finite output.",
        "Output not checked: no reference answer for this plan.",
        "Training output was not compared with a numerical reference. "
        "Final training state matched across 8 repeats.",
        "Training output was not compared with a numerical reference. "
        "Final trained weights matched across 8 repeats; optimizer state was not compared.",
        "| Training output was not compared with a numerical reference. |",
        OUTPUT_CHECK_NOTE,
        TRAINING_CONFORMANCE_NOTE,
    )
    for page in (docs_md, readme_md):
        for fragment in expected_fragments:
            assert fragment in page
        assert "Output check passed (TOL-001)" not in page
        assert "smoke line" not in page.casefold()
    assert "Output check passed (TOL-001)" not in html
    assert "smoke line" not in html.casefold()
    assert "At batch 16,384 the tolerance is not derived" in html
    assert "retained final forward outputs of checked timed sessions" in html
    assert TRAINING_CONFORMANCE_NOTE in html


def test_should_never_render_forbidden_publication_phrases_when_exports_and_pages_render(
    checkout: Path, v010_root: Path
) -> None:
    # Given: representative passed, failed, unchecked, training, did_not_run, and ran_unusable rows.
    payloads = _populate_representative_results(checkout)
    rust_route = public_route_document(
        resolve_public_route(ROOT, "rust-educational-forward-session")
    )
    did_not_run = _document()
    did_not_run["route"] = rust_route
    did_not_run["profile_id"] = "diagnostic_network_2_batch16384_existing_2a_streams"
    did_not_run["outcome"] = "did_not_run"
    did_not_run["measurements"] = {"reason_code": "out_of_memory"}
    did_not_run["output_check"] = forward_output_check(
        outcome="not_checked", reason_code="did_not_run", tolerance_status=None
    )
    payloads.append(canonical_json_bytes(did_not_run))
    _put(checkout, payloads[-1])
    unusable = _document()
    unusable["route"] = rust_route
    unusable["profile_id"] = "network_2_batch16384_adamw32"
    unusable["operation"] = "ordinary_train_session_completed_work_v1"
    unusable["outcome"] = "ran_unusable"
    unusable["measurements"] = {
        "reason_code": "did_not_finish_within_time_budget",
        "budget_seconds": 3600,
    }
    unusable["output_check"] = training_output_check()
    payloads.append(canonical_json_bytes(unusable))
    _put(checkout, payloads[-1])
    pin = _pin(checkout)
    # When: projecting rows to docs-site Markdown, rendered HTML, README, and results JSON.
    projected = read_preview_results(v010_root, pin)
    docs_md = projected.markdown()
    html, _ = render_markdown(docs_md)
    artifacts = [
        *(payload.decode("utf-8") for payload in payloads),
        docs_md,
        projected.markdown(repository_front_page=True),
        html,
        json.dumps(projected.record(), sort_keys=True),
    ]
    # Then: neither forbidden phrase appears anywhere in exports or rendered results pages.
    for artifact in artifacts:
        lowered = artifact.casefold()
        for phrase in _FORBIDDEN_PHRASES:
            assert phrase not in lowered
    for page in (docs_md, projected.markdown(repository_front_page=True), html):
        assert "smoke line" not in page.casefold()


@pytest.mark.parametrize(
    ("mutation", "expected_error"),
    [
        pytest.param("missing", "unexpected or missing public result field", id="missing-field"),
        pytest.param("extra-key", "unexpected or missing public result field", id="extra-key"),
        pytest.param("bad-pass", "invalid public result file", id="passed-exceeds-limit"),
        pytest.param("pass-no-metrics", "invalid public result file", id="passed-without-metrics"),
    ],
)
def test_should_refuse_malformed_output_check_when_docs_reader_loads_results(
    checkout: Path, v010_root: Path, mutation: str, expected_error: str
) -> None:
    # Given: a pinned commit whose public result row has a missing or malformed output_check.
    document = _document()
    if mutation == "missing":
        del document["output_check"]
    elif mutation == "extra-key":
        document["output_check"] = {
            **forward_output_check(
                outcome="passed",
                metrics=_metrics("0.032"),
                tolerance_status="no_evidence",
                tolerance_reason=BF16_NONDISCRIMINATING_REASON,
            ),
            "undeclared": True,
        }
    elif mutation == "bad-pass":
        document["output_check"] = forward_output_check(
            outcome="passed",
            metrics=_metrics("0.25"),
            tolerance_status="no_evidence",
            tolerance_reason=BF16_NONDISCRIMINATING_REASON,
        )
    else:
        document["output_check"] = forward_output_check(
            outcome="passed",
            tolerance_status="passed",
        )
    _put(checkout, canonical_json_bytes(document))
    pin = _pin(checkout)
    # When: the docs-site results reader imports the pinned commit.
    # Then: import fails closed with the exact expected validation error.
    with pytest.raises(ValueError, match=expected_error):
        read_preview_results(v010_root, pin)


def test_should_render_not_assessable_scaling_and_warmup_notes_when_projected(
    checkout: Path, v010_root: Path
) -> None:
    # Given: pinned single-forward (4.16% spread) and slow-training (1.69% spread) preview rows.
    fwd = _document()
    fwd["profile_id"] = "diagnostic_network_2_batch16384_existing_2a_streams"
    fwd["measurements"] = {
        "median": "6601754450",
        "unit": "ns/forward",
        "repeat_count": 8,
        "spread_range_over_median": "0.04163684",
        "check_note": {"code": "scaling_check_not_assessed"},
    }
    fwd["output_check"] = forward_output_check(
        outcome="passed",
        metrics=_metrics("0.056"),
        tolerance_status="no_evidence",
        tolerance_reason=UNTRACED_BATCH_REASON,
    )
    trn = _document()
    trn["profile_id"] = "network_2_batch16384_adamw32"
    trn["operation"] = "ordinary_train_session_completed_work_v1"
    trn["measurements"] = {
        "median": "46424442671.5",
        "unit": "ns/training-step",
        "repeat_count": 8,
        "spread_range_over_median": "0.01685925",
        "check_note": {
            "code": "warmup_stability_not_assessed",
            "warm_threshold_seconds": 30,
            "discarded_warm_steps": 1,
        },
    }
    trn["output_check"] = training_output_check(
        repeatability={
            "status": "matched",
            "scope": REPEATABILITY_FULL_STATE,
            "repeat_count": 8,
        }
    )
    _put(checkout, canonical_json_bytes(fwd))
    _put(checkout, canonical_json_bytes(trn))
    # When: both rows render to docs-site and repository front-page Markdown.
    projected = read_preview_results(v010_root, _pin(checkout))
    # Then: exact doubling and warm-up notes appear beside each row's interval count and spread.
    expected_scaling = (
        "doubling check not assessed: one forward exceeds the 10-second target; "
        "8 intervals within 4.2%"
    )
    expected_warmup = (
        "warm-up stability not assessable: one step exceeds 30 s; "
        "timed after 1 discarded step; 8 intervals within 1.7%"
    )
    for page in (projected.markdown(), projected.markdown(repository_front_page=True)):
        assert expected_scaling in page
        assert expected_warmup in page
