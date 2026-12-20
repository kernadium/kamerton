"""Edge-case output-check rendering: failed derived tolerance, huge shares, missing 10% line."""

from __future__ import annotations

from pathlib import Path

from kamerton_benchmark.forward_session.reference.asset_refusal import UNTRACED_BATCH_REASON
from kamerton_benchmark.jsonio import canonical_json_bytes
from kamerton_benchmark.publication.public_rows.output_check import (
    MAX_REPRESENTABLE_SHARE,
    forward_output_check,
)
from kamerton_quality.docs_site.render import render_markdown
from kamerton_quality.docs_site.results import read_preview_results

from tools.quality.tests.docs_site.results.test_preview_output_check import (
    _metrics,
    _PreviewRowSpec,
    _route_document,
)
from tools.quality.tests.docs_site.results.test_preview_results import (
    _pin,
    _put,
    checkout,
)

__all__ = ["checkout"]


def test_should_render_failed_tolerance_inside_ten_percent_and_huge_errors_when_projected(
    checkout: Path, v010_root: Path
) -> None:
    # Given: failed derived tolerance inside 10%, a 1e30 error, and an overflow-bounded error.
    specs = (
        _PreviewRowSpec(
            plan_id="cpp-hip-forward-session",
            profile_id="diagnostic_network_2_batch1_existing_2a_streams",
            operation="forward",
            median="350000",
            spread="0.012",
            output_check=forward_output_check(
                outcome="failed",
                reason_code="outside_derived_tolerance",
                metrics=_metrics("0.01"),
                tolerance_status="failed",
            ),
        ),
        _PreviewRowSpec(
            plan_id="cpp-kokkos-forward-session",
            profile_id="diagnostic_network_2_batch16384_existing_2a_streams",
            operation="forward",
            median="230900000",
            spread="0.059",
            output_check=forward_output_check(
                outcome="failed",
                reason_code="smoke_line_exceeded",
                metrics=_metrics("1000000000000000000000000000000"),
                tolerance_status="no_evidence",
                tolerance_reason=UNTRACED_BATCH_REASON,
            ),
        ),
        _PreviewRowSpec(
            plan_id="rust-educational-forward-session",
            profile_id="diagnostic_network_2_batch16384_existing_2a_streams",
            operation="forward",
            median="18500000",
            spread="0.015",
            output_check=forward_output_check(
                outcome="failed",
                reason_code="smoke_line_exceeded",
                metrics=_metrics(MAX_REPRESENTABLE_SHARE, lower_bound=True),
                tolerance_status="no_evidence",
                tolerance_reason=UNTRACED_BATCH_REASON,
            ),
        ),
    )
    for spec in specs:
        _put(checkout, canonical_json_bytes(_route_document(spec)))
    # When: projecting to docs-site Markdown, HTML, and repository front-page Markdown.
    projected = read_preview_results(v010_root, _pin(checkout))
    docs_md = projected.markdown()
    readme_md = projected.markdown(repository_front_page=True)
    html, _ = render_markdown(docs_md)
    # Then: speeds remain visible, no scientific notation or "smoke line" appears.
    for page in (docs_md, readme_md, html):
        assert "Output check passed (TOL-001)" not in page
        assert "smoke line" not in page.casefold()
        assert "e+" not in page.casefold()
        assert (
            "Output check failed: outside TOL-001 tolerance. "
            "Within the 10% line: largest difference 1.0% of the median reference output "
            "(limit 10%)." in page
        )
        assert (
            "Output check failed: largest difference exceeded the 10% limit "
            "(more than 1,000,000% of the median reference output; limit 10%)." in page
        )
    for page in (docs_md, readme_md):
        assert "Preview: 0.350 ms per forward pass · 8 runs, spread 1.2%" in page
        assert "Preview: 230.9 ms per forward pass · 8 runs, spread 5.9%" in page
        assert "Preview: 18.5 ms per forward pass · 8 runs, spread 1.5%" in page


def test_should_render_missing_ten_percent_threshold_with_derived_tolerance_when_projected(
    checkout: Path, v010_root: Path
) -> None:
    # Given: missing 251-example threshold rows carrying separate derived tolerance outcomes.
    profile = "diagnostic_network_2_batch1_existing_2a_streams"
    passed_check = forward_output_check(
        outcome="not_checked",
        reason_code="no_network_smoke_threshold",
        tolerance_status="passed",
    )
    failed_check = forward_output_check(
        outcome="failed",
        reason_code="outside_derived_tolerance_no_smoke_threshold",
        tolerance_status="failed",
    )
    for spec in (
        _PreviewRowSpec(
            "cpp-hip-forward-session", profile, "forward", "350000", "0.012", passed_check
        ),
        _PreviewRowSpec(
            "cpp-kokkos-forward-session", profile, "forward", "410000", "0.021", failed_check
        ),
    ):
        _put(checkout, canonical_json_bytes(_route_document(spec)))
    # When: projecting to docs-site Markdown, HTML, and repository front-page Markdown.
    projected = read_preview_results(v010_root, _pin(checkout))
    docs_md = projected.markdown()
    readme_md = projected.markdown(repository_front_page=True)
    html, _ = render_markdown(docs_md)
    # Then: both measured speeds stay visible alongside the missing-check and derived verdicts.
    expected_passed = (
        "Output not checked: no 251-example network reference answer is stored for the 10% check. "
        "Derived TOL-001 comparison: passed."
    )
    expected_failed = (
        "Output check failed: outside TOL-001 tolerance. "
        "10% check not run: no 251-example network reference answer is stored for the 10% check."
    )
    for page in (docs_md, readme_md, html):
        assert "Preview: 0.350 ms per forward pass · 8 runs, spread 1.2%" in page
        assert "Preview: 0.410 ms per forward pass · 8 runs, spread 2.1%" in page
        assert expected_passed in page
        assert expected_failed in page
