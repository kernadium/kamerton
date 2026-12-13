"""HTML rendering, link/anchor/metadata checks, and live spec-derived docs-site counts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.pages import Engine, Page, content_pages, current_engines
from kamerton_quality.docs_site.render import check_links, render_markdown

from tools.quality.tests.docs_site.build_test_support import (
    REPO_ROOT,
    create_docs_repository,
    registered_data,
    wrote_nothing,
)


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    return create_docs_repository(tmp_path)


@pytest.mark.parametrize(
    "link",
    [
        pytest.param("missing.html", id="missing-page"),
        pytest.param("#missing", id="missing-anchor"),
        pytest.param("../outside", id="traversal"),
        pytest.param("%2e%2e/outside", id="encoded-traversal"),
        pytest.param("//example.invalid/", id="protocol-relative"),
        pytest.param("javascript:alert(1)", id="executable-scheme"),
    ],
)
def test_should_refuse_bad_link_when_a_page_has_an_unresolvable_reference(link: str) -> None:
    # Given: a small page with one hostile or dangling reference.
    document = '<h1 id="title">Title</h1><a href="' + link + '">link</a>'
    # When: the actual post-render link checker consumes it.
    with pytest.raises(ValueError):
        check_links({"index.html": document}, ())
    # Then: the checker did not silently publish a broken reference.
    assert link


def test_should_refuse_remote_resource_when_a_page_would_need_external_requests() -> None:
    # Given: an otherwise valid page with a remote image.
    document = '<img src="https://example.invalid/image.png">'
    # When: resource links are checked separately from optional external hyperlinks.
    with pytest.raises(ValueError):
        check_links({"index.html": document}, ())
    # Then: ordinary external hyperlinks remain permitted without loading a remote resource.
    check_links({"index.html": '<a href="https://example.invalid/">reference</a>'}, ())


def test_should_keep_distinct_anchors_when_heading_text_is_repeated() -> None:
    # Given: ordinary repeated headings plus untrusted raw HTML.
    markdown = "# Title\n\n## Repeated\n\n## Repeated\n\n<script>alert(1)</script>"
    # When: the real Markdown renderer assigns stable anchors.
    document, headings = render_markdown(markdown)
    # Then: anchors are unique and raw scripts are escaped, not made executable.
    assert [heading.anchor for heading in headings] == ["title", "repeated", "repeated-1"]
    assert "<script>" not in document
    assert "&lt;script&gt;" in document


def test_should_refuse_repeated_anchor_when_rendered_html_is_ambiguous() -> None:
    # Given: two elements claiming the same identifier.
    document = '<h1 id="same">One</h1><h2 id="same">Two</h2>'
    # When: the HTML parser collects link targets.
    with pytest.raises(ValueError, match="repeats anchor"):
        check_links({"index.html": document}, ())
    # Then: ambiguity is not treated as a resolved link.
    assert document


@pytest.mark.parametrize(
    "identity",
    [
        pytest.param("../escape", id="path-escape"),
        pytest.param("bad id", id="space"),
        pytest.param("bad;command", id="shell-syntax"),
    ],
)
def test_should_refuse_unsafe_identity_when_an_engine_page_is_constructed(identity: str) -> None:
    # Given: an identity outside the current engine identifier grammar.
    # When: typed engine/page admission runs before rendering.
    with pytest.raises(ValueError):
        Engine(identity, "preview")
    with pytest.raises(ValueError):
        Page(identity, "title", "section", "summary", "# title")
    # Then: neither route construction nor displayed commands accept it.
    assert identity


def test_should_refuse_empty_registry_when_no_current_engine_rows_are_present(
    repository: Path,
) -> None:
    # Given: an empty engine registry with no fallback roster.
    (repository / "spec/engines.json").write_text('{"engines":[]}', encoding="utf-8")
    # When: the current roster is loaded.
    with pytest.raises(ValueError, match="empty"):
        current_engines(repository)
    # Then: no fallback roster is rendered.
    assert wrote_nothing(repository)


def test_should_refuse_bad_metadata_when_a_content_page_lacks_required_fields(
    tmp_path: Path,
) -> None:
    # Given: one malformed source page.
    (tmp_path / "page.md").write_text("{}\n---\n# Title", encoding="utf-8")
    # When: the closed content metadata is decoded.
    with pytest.raises(ValueError, match="metadata"):
        content_pages(tmp_path)
    # Then: no blank title/section default is invented.
    assert len(tuple(tmp_path.iterdir())) == 1


def _assert_calibration_rows(limitations_html: str) -> None:
    expected_rows = (
        ("1a", "2", "17", "10 (3 / 7)", "7"),
        ("1b", "2", "16", "16 (4 / 12)", "0"),
        ("1-adv", "2", "56", "56 (9 / 47)", "0"),
        ("2a", "3", "272", "225 (15 / 210)", "47"),
        ("2b", "2", "220", "220 (16 / 204)", "0"),
        ("3", "2", "220", "220 (16 / 204)", "0"),
    )
    for scenario, blocks, total, checked, not_met in expected_rows:
        cells = (
            f'<td style="text-align:right">{blocks}</td>\n'
            f'<td style="text-align:right">{total}</td>\n'
            f'<td style="text-align:right">{checked}</td>\n'
            f'<td style="text-align:right">{not_met}</td>'
        )
        row_match = re.search(
            rf"<tr>\s*<td>{re.escape(scenario)}</td>\s*<td>[^<]+</td>\s*{re.escape(cells)}\s*</tr>",
            limitations_html,
        )
        assert row_match is not None, scenario


def _assert_live_search_and_labs(built: dict[str, bytes]) -> None:
    search_rows = cast(list[dict[str, str]], registered_data(built, "search"))
    for row in search_rows:
        assert ":::" not in row["text"], row["url"]
        if row["url"].startswith("engine-"):
            lowered = row["text"].lower()
            assert "guided" not in lowered and "expert" not in lowered, row["url"]
    julia_html = built["engine-julia.html"].decode("utf-8")
    rust_ed_html = built["engine-rust-educational.html"].decode("utf-8")
    assert "<td>Optional optimizers</td>\n<td>none</td>" in julia_html
    assert "mandatory AdamW32" not in julia_html
    assert "<td>—</td>" in rust_ed_html and "<code>declared by route</code>" not in rust_ed_html
    calculator_html = built["model-calculator.html"].decode("utf-8")
    declarations_doc = cast(dict[str, list[object]], registered_data(built, "declarations.json"))
    assert declarations_doc["implemented_compute_dtypes"] == ["bf16", "fp32"]
    assert len(declarations_doc["network_profiles"]) == len(("network_1", "network_2"))
    assert 'data-figure="nn-config"' in calculator_html
    assert registered_data(built, "configurator-rules.json")
    assert not {"lab-model.html", "model-size.html"} & set(built)


def test_should_render_spec_derived_counts_when_site_is_built_from_repository() -> None:
    # Given: the live repository specs, benchmark settings and documentation pages.
    # When: products renders the full static site and build manifest.
    built = products(REPO_ROOT)
    inputs = cast(dict[str, str], json.loads(built["build-manifest.json"])["inputs"])
    limitations_html = built["limitations.html"].decode("utf-8")
    # Then: every spec input is authenticated, zero unresolved tokens remain, and counts match.
    for relative in (
        "benchmarks/route-names.json",
        "benchmarks/learning-task-settings.json",
        "benchmarks/benchmark-definition.json",
        "benchmarks/tuning-choice-roots.json",
        "benchmarks/plans/cpp-hip-forward-session.json",
        "spec/assets/tolerance/calibration.json",
        "spec/decisions/PROTOCOL-001.json",
        "spec/decisions/TOL-001.json",
        "spec/quality-gates.json",
        "tools/docs-site/data/engine-lineage.json",
    ):
        assert relative in inputs
    assert all(
        "{{" not in data.decode("utf-8") for name, data in built.items() if name.endswith(".html")
    )
    _assert_calibration_rows(limitations_html)
    limitations_text = re.sub(r"<[^>]+>", "", limitations_html)
    for phrase in (
        "BF16 claims cover forward and backward passes only, not training.",
        "1-adv, only if its six gaps under the scenario rule",
        "The training scenarios 2a, 2b and 3 are unverified.",
        "of the 747 checked rows",
        "63 compare BF16-stored tensors and 684 compare",
        "54 of the 801 BF16-mode calibrated comparisons",
        "11 of the 48 FP32-mode master comparisons",
        "architecture_edges",
    ):
        assert phrase in limitations_text, phrase
    assert "not machine-checked" not in limitations_html
    page_phrases = {
        "learning.html": ("19 routes", "8,192", "1,024", "Run one route", "KAMERTON_GPU_AUTHORITY"),
        "install.html": ("26.14.0", "&gt;=157", "23.1.6", "24.0.0git", "1.2.0", "26.7.0"),
        "engines.html": (
            "13 engines",
            "6 language families",
            "19 forward-session timing plans",
            "8,473,600",
            "75,535,872",
            'data-level="simple"',
            'data-level="expert"',
        ),
    }
    for page_name, expected in page_phrases.items():
        assert all(text in built[page_name].decode("utf-8") for text in expected), page_name
    _assert_live_search_and_labs(built)


def test_should_refuse_unresolved_placeholder_when_content_uses_unknown_token(
    repository: Path,
) -> None:
    # Given: a content page containing an uppercase/hyphenated unresolved placeholder typo.
    page = repository / "tools/docs-site/content/install.md"
    page.write_text(page.read_text(encoding="utf-8") + "\n{{Route-Count}}\n", encoding="utf-8")
    # When: the site builder substitutes declared registry tokens.
    # Then: the build refuses the unresolved placeholder instead of emitting literal braces.
    with pytest.raises(ValueError, match="unresolved token"):
        products(repository)
