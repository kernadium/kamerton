"""Build-time Guided reading-ease gate and unified level-parity tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_quality.docs_site.build import _check_guided_sources, products
from kamerton_quality.docs_site.checks import (
    check_glossary_readability,
    check_guided_readability,
    check_level_parity,
    check_rendered_guided_readability,
    check_rendered_number_parity,
    load_readability_policy,
    page_differences,
    score_guided_page,
)
from kamerton_quality.docs_site.digit_scan import hand_typed
from kamerton_quality.docs_site.facts.engine_catalog import EngineCatalog, load_engine_catalog
from kamerton_quality.docs_site.facts.fact_sets import _check_loop_counters, fact_table
from kamerton_quality.docs_site.glossary import load_glossary
from kamerton_quality.docs_site.navigation import table_of_contents
from kamerton_quality.docs_site.pages import Page, current_engines
from kamerton_quality.docs_site.shell import strip_tags

_ROOT = Path(__file__).resolve().parents[5]
_DOCS_SOURCE = _ROOT / "tools/docs-site"
_CONTENT = _DOCS_SOURCE / "content"
_MIN_BILINGUAL_PAGES = 19
_READING_TRACK_COUNT = 2


def test_should_pass_readability_gate_when_guided_prose_uses_short_plain_sentences() -> None:
    # Given: a Guided section with short everyday sentences and the live readability policy.
    policy = load_readability_policy(_DOCS_SOURCE)
    source = (
        '<h2 id="demo">Demo</h2>'
        '<div data-level="simple">'
        "<p>Think of a row of light switches. Each switch is either off or on.</p>"
        '<details class="maths-disclosure"><summary>Show me the maths</summary>'
        '<div class="tex-display">y = x + 1</div>'
        "<p>In plain words: take the input number and add one to get the answer.</p></details>"
        "</div>"
    )
    # When: the reading-ease gate scores the page.
    summary, findings = score_guided_page("demo", source, policy=policy, markdown=False)
    # Then: zero findings are raised and all readability metrics stay below the policy thresholds.
    assert findings == []
    assert summary is not None
    assert summary.page_fk_grade <= policy.max_page_fk_grade
    assert summary.max_paragraph_fk_grade <= policy.max_paragraph_fk_grade
    assert summary.max_paragraph_avg_sentence_words <= policy.max_paragraph_avg_sentence_words
    assert summary.max_sentence_words <= policy.max_sentence_words


@pytest.mark.parametrize(
    ("guided_body", "markdown", "expected_match"),
    [
        pytest.param(
            "<p>The simultaneous orthogonalization of multidimensional epistemological "
            "representations necessitates computationally prohibitive characterization "
            "methodology throughout heterogeneous architectural implementations.</p>",
            False,
            "FK grade",
            id="academic-jargon-exceeds-fk-threshold",
        ),
        pytest.param(
            "<p>This single long sentence keeps adding one extra clause after another clause "
            "with simple short words, e.g. extra examples, so a reader runs out of breath "
            "before the very end ever arrives.</p>",
            False,
            "words",
            id="abbreviation-does-not-hide-run-on-sentence",
        ),
        pytest.param(
            '<p>The step uses <span class="tex">w - \\eta g</span> directly.</p>',
            False,
            "formula outside maths-disclosure",
            id="inline-tex-formula-in-guided",
        ),
        pytest.param(
            "<p>Update the weight: w = w - lr * g after the step.</p>",
            False,
            "inline arithmetic equation",
            id="subtraction-and-multiply-equation-in-guided",
        ),
        pytest.param(
            "<p>Compute <code>m = beta1 * m + (1 - beta1) * g</code> now.</p>",
            False,
            "inline arithmetic equation",
            id="equation-inside-code-tag-in-guided",
        ),
        pytest.param(
            "<p>The curve uses x^2 + 3x or 10\u207b\u2078 without hiding it.</p>",
            False,
            "bare math",
            id="bare-math-or-scientific-notation-in-guided",
        ),
        pytest.param(
            "<p>Start from seed 0x00000123 and check the bits.</p>",
            False,
            "bare math",
            id="raw-hex-literal-in-guided",
        ),
        pytest.param(
            '<p>Short intro.</p><details class="maths-disclosure">'
            '<summary>Show me the maths</summary><div class="tex-display">x = 1</div>'
            "<p></p></details>",
            False,
            "non-empty plain-English",
            id="maths-disclosure-with-empty-paragraph",
        ),
        pytest.param(
            ":::guided\nThe rule is $w = w - g$ right in prose.\n:::\n",
            True,
            "Markdown math",
            id="markdown-dollar-math-in-guided",
        ),
    ],
)
def test_should_fail_closed_when_guided_prose_breaks_reading_ease_or_formula_rules(
    guided_body: str, markdown: bool, expected_match: str
) -> None:
    # Given: a Guided section violating one reading-ease, formula, or disclosure rule.
    # When: the build-time reading-ease gate checks it.
    refusal = pytest.raises(ValueError, match=expected_match)
    # Then: the gate fails closed with a clear diagnostic naming the failure.
    with refusal:
        if markdown:
            check_guided_readability({}, {"bad-md": guided_body}, _DOCS_SOURCE)
        else:
            check_guided_readability(
                {"bad-page": f'<div data-level="simple">{guided_body}</div>'}, {}, _DOCS_SOURCE
            )


def test_should_catch_jargon_in_expanded_rendered_guided_blocks_when_checked() -> None:
    # Given: a rendered HTML page containing an expanded Guided lineage card with a run-on sentence.
    rendered = (
        '<div data-level="simple"><p>'
        "Engines that lower or dispatch the shared network through compiled graph or library "
        "stacks pairing project-owned code with library matrix kernels and framework runtimes "
        "across many heterogeneous compiler backends every single run."
        "</p></div>"
    )
    # When: the post-expansion rendered readability gate checks the output HTML.
    # Then: it refuses the expanded Guided block just like authored prose.
    with pytest.raises(ValueError, match="rendered guided reading-ease gate"):
        check_rendered_guided_readability({"engines": rendered}, _DOCS_SOURCE)


def test_should_pair_maths_disclosure_equations_when_checking_level_parity() -> None:
    # Given: a page where Guided puts Expert's display equation inside maths-disclosure.
    matched = Page(
        "demo",
        "Demo",
        "Learn",
        "s",
        "",
        fragment=(
            '<div data-level="simple"><p>Plain words.</p>'
            '<details class="maths-disclosure"><summary>Show me the maths</summary>'
            '<div class="tex-display">y = x + 1</div>'
            "<p>In plain words: add one to the input number.</p></details></div>"
            '<div data-level="expert"><p>Formal.</p>'
            '<div class="tex-display">y = x + 1</div></div>'
        ),
    )
    missing_eq = Page(
        "demo",
        "Demo",
        "Learn",
        "s",
        "",
        fragment=(
            '<div data-level="simple"><p>Plain words without equation.</p></div>'
            '<div data-level="expert"><p>Formal.</p><div class="tex-display">y = x + 1</div></div>'
        ),
    )
    # When: unified level parity compares Guided and Expert items.
    # Then: matching display equations pass while a missing display equation is flagged.
    assert page_differences(matched) == {}
    assert "display equation" in page_differences(missing_eq)


def test_should_pass_readability_and_parity_gates_when_checking_all_live_docs_pages() -> None:
    # Given: every authored HTML fragment and Markdown page in the repository.
    html_pages = {
        path.stem: path.read_text(encoding="utf-8")
        for path in sorted((_CONTENT / "pages").glob("*.html"))
    }
    markdown_pages = {
        path.stem: path.read_text(encoding="utf-8") for path in sorted(_CONTENT.glob("*.md"))
    }
    for path in sorted((_CONTENT / "include").glob("*.md")):
        markdown_pages[f"include/{path.stem}"] = path.read_text(encoding="utf-8")
    # When: both build-time gates check the live documentation sources.
    policy = load_readability_policy(_DOCS_SOURCE)
    summaries = check_guided_readability(html_pages, markdown_pages, _DOCS_SOURCE)
    pages = [
        Page(slug, slug, "Learn", "s", "", fragment=frag) for slug, frag in html_pages.items()
    ] + [
        Page(slug, slug, "Learn", "s", text)
        for slug, text in markdown_pages.items()
        if not slug.startswith("include/")
    ]
    check_level_parity(pages, _DOCS_SOURCE)
    # Then: every bilingual page is scored and satisfies both gates.
    assert len(summaries) >= _MIN_BILINGUAL_PAGES
    assert all(item.page_fk_grade <= policy.max_page_fk_grade for item in summaries.values())


def test_should_place_and_render_how_to_read_this_project_from_settings_when_built() -> None:
    # Given: the live repository with VOCAB-001 and engine lineage settings, plus a subset with no
    # optimized engines registered.
    catalog = load_engine_catalog(_ROOT, current_engines(_ROOT))
    no_optimized_catalog = type(catalog)(
        family_order=catalog.family_order,
        lineage_groups=catalog.lineage_groups,
        engines=tuple(
            profile for profile in catalog.engines if profile.lineage_group != "optimized-native"
        ),
        network_profiles=catalog.network_profiles,
    )
    # When: the table of contents, built page HTML, and subset facts are inspected.
    start_slugs = [place.slug for place in table_of_contents(()) if place.group == "Start"]
    page_source = (_CONTENT / "pages/how-to-read-this-project.html").read_text(encoding="utf-8")
    built = products(_ROOT)
    built_html = built["how-to-read-this-project.html"].decode("utf-8")
    glossary_html = built["glossary.html"].decode("utf-8")
    subset_facts = fact_table(_ROOT, no_optimized_catalog)["kp"]
    assert isinstance(subset_facts, dict)

    # Then: the page sits right after start-here, has zero typed numbers, expands live facts,
    # links the glossary symbol map, and reports later-release phrasing when no optimized engine
    # is registered.
    assert start_slugs[start_slugs.index("start-here") + 1] == "how-to-read-this-project"
    assert hand_typed(page_source) == []
    built_plain = strip_tags(built_html)
    for expected in (
        "Why two reading levels",
        "Why Educational and Optimized engines",
        "Why long, full-word names",
        "The reference implementation is the check.",
        "the same answers within the published",
        ".NET educational and Rust educational",
        ".NET optimized and Rust optimized",
        "85 concepts",
        "92",
        "inverse_root_mean_square",
    ):
        assert expected in built_plain
    for expected_href in (
        'href="glossary.html#maths-symbols"',
        'href="decisions.html#vocab-001"',
    ):
        assert expected_href in built_html
    assert 'id="maths-symbols"' in glossary_html
    assert "weight_gradient" in glossary_html
    assert "batch_index" in glossary_html
    assert subset_facts["optimized_engines_clause"] == "Optimized engines come in later releases."
    assert "optimized" not in str(subset_facts["educational_engines_clause"]).lower()
    for term_id in (
        "engine",
        "reference-implementation",
        "single-threaded",
        "tiling",
        "cpu-core",
        "canonical-stem",
        "semantic-alias",
        "casing-surface",
        "debugger",
    ):
        assert f'data-term-id="{term_id}"' in built_html


def test_should_catch_number_drops_and_shared_jargon_when_checked(tmp_path: Path) -> None:
    # Given: live policy + glossary, plus planted defects for number parity, shared-text jargon,
    # missing readability policy, exact formula-leak quoting, and forged loop-counter vocabulary.
    source = _DOCS_SOURCE
    planted_bits = (
        "<h2>Rule</h2>"
        '<div data-level="simple"><p>Computed to 64 bits first.</p></div>'
        '<div data-level="expert"><p>Computed to at least 256 bits first.</p></div>'
    )
    planted_version = (
        "<h2>Kokkos</h2>"
        '<div data-level="simple"><p>C++23 build using Kokkos on AMD GPUs.</p></div>'
        '<div data-level="expert"><p>C++23 engine over Kokkos 5.2.2 on AMD GPUs.</p></div>'
    )
    shared_jargon = (
        '<div data-level="simple"><p>Short guided intro here.</p></div>'
        "<p>The simultaneous orthogonalization of multidimensional epistemological "
        "representations necessitates computationally prohibitive characterization "
        "methodology throughout heterogeneous architectural implementations.</p>"
    )
    third_para_formula = (
        '<div data-level="simple">'
        "<p>Paragraph one is plain words.</p>"
        "<p>Paragraph two is also plain.</p>"
        '<p>Paragraph three leaks <span class="tex">x + y</span> right here.</p>'
        "</div>"
    )
    # When: the live policy, glossary, and planted formula defect are evaluated.
    policy = load_readability_policy(source)
    glossary = load_glossary(_ROOT)
    check_glossary_readability(glossary, source)
    _, findings = score_guided_page("demo", third_para_formula, policy=policy)
    # Then: missing policy fails closed, formula quoting cites paragraph 3, and defects refuse.
    with pytest.raises(FileNotFoundError, match=r"readability-policy\.json"):
        check_guided_readability({}, {}, tmp_path)
    with pytest.raises(FileNotFoundError, match=r"readability-policy\.json"):
        check_glossary_readability(glossary, tmp_path)
    with pytest.raises(FileNotFoundError, match=r"readability-policy\.json"):
        check_rendered_guided_readability({}, tmp_path)
    with pytest.raises(ValueError, match="'256' missing from guided"):
        check_rendered_number_parity({"demo": planted_bits})
    with pytest.raises(ValueError, match=r"'5\.2\.2' missing from guided"):
        check_rendered_number_parity({"demo": planted_version})
    with pytest.raises(ValueError, match="Shared Guided-visible paragraph FK grade"):
        check_rendered_guided_readability({"demo": shared_jargon}, source)
    assert findings and "Paragraph three leaks" in findings[0].excerpt
    assert "Paragraph one" not in findings[0].excerpt
    with pytest.raises(ValueError, match="VOCAB-001"):
        _check_loop_counters({"identifier_rules": [], "known_forbidden_semantic_aliases": []})


def test_should_score_generated_engine_markdown_pages_when_checking_guided_sources() -> None:
    # Given: a readable engine-* Markdown page and one with unreadable Guided jargon.
    source = _ROOT / "tools/docs-site"
    clean_engine_page = Page(
        "engine-demo",
        "Demo engine",
        "Engines",
        "Summary",
        ":::guided\nThis engine runs each block in plain steps on the CPU.\n:::\n",
    )
    bad_engine_page = Page(
        "engine-demo",
        "Demo engine",
        "Engines",
        "Summary",
        (
            ":::guided\n"
            "The simultaneous orthogonalization of multidimensional epistemological "
            "representations necessitates computationally prohibitive characterization "
            "methodology throughout heterogeneous architectural implementations.\n"
            ":::\n"
        ),
    )
    # When: build-time source readability checks run over both generated engine-* pages.
    _check_guided_sources(source, (clean_engine_page,))
    # Then: the clean engine-* page passes while the failing one fails closed naming the slug.
    with pytest.raises(ValueError, match="engine-demo: Guided paragraph FK grade"):
        _check_guided_sources(source, (bad_engine_page,))


def _catalog_with_statuses(statuses: tuple[str, ...]) -> EngineCatalog:
    catalog = load_engine_catalog(_ROOT, current_engines(_ROOT))
    template = catalog.engines[0]
    engines = tuple(
        replace(template, identity=f"synthetic_engine_{index}", status=status)
        for index, status in enumerate(statuses)
    )
    return replace(catalog, engines=engines)


@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        pytest.param(("preview", "preview"), "All 2 engines are registered previews.", id="all"),
        pytest.param(
            ("preview", "accepted", "preview"),
            "Two of the 3 engines are registered previews.",
            id="partial",
        ),
        pytest.param(
            ("preview", "accepted"), "One of the 2 engines is a registered preview.", id="single"
        ),
        pytest.param(("accepted", "accepted"), "All 2 registered engines are accepted.", id="none"),
    ],
)
def test_should_derive_preview_status_clause_from_engine_statuses_when_registry_changes(
    statuses: tuple[str, ...], expected: str
) -> None:
    # Given: a synthetic multi-engine catalog spanning all-preview, partial, single, and accepted.
    synthetic_catalog = _catalog_with_statuses(statuses)
    # When: fact_table computes project facts for that catalog.
    project_facts = fact_table(_ROOT, synthetic_catalog)["kp"]
    # Then: preview_status_clause matches the expected status phrasing.
    assert isinstance(project_facts, dict)
    assert project_facts["preview_status_clause"] == expected


@pytest.mark.parametrize(
    ("statuses", "expected_match"),
    [
        pytest.param((), "at least one engine", id="empty-catalog"),
        pytest.param(
            ("preview", "supported"),
            r"unknown engine registry status: synthetic_engine_1='supported'",
            id="unknown-status",
        ),
    ],
)
def test_should_refuse_empty_catalog_or_unknown_status_when_building_preview_clause(
    statuses: tuple[str, ...], expected_match: str
) -> None:
    # Given: a synthetic catalog that is either empty or carries an unlisted registry status.
    synthetic_catalog = _catalog_with_statuses(statuses)
    # When: fact_table builds project facts for the invalid catalog.
    # Then: it fails closed naming the empty catalog or offending engine/status.
    with pytest.raises(ValueError, match=expected_match):
        fact_table(_ROOT, synthetic_catalog)


def test_should_render_live_preview_status_clause_when_method_and_random_pages_build() -> None:
    # Given: the raw spec/engines.json registry (independent of fact_table) and both page sources.
    rows = json.loads((_ROOT / "spec/engines.json").read_bytes())["engines"]
    total = len(rows)
    previews = sum(row["status"] == "preview" for row in rows)
    assert all(row["status"] in {"preview", "accepted"} for row in rows)
    cardinals = (
        "Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten",
        "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen",
        "Nineteen", "Twenty",
    )  # fmt: skip
    expected_clause = (
        f"All {total} engines are registered previews."
        if previews == total
        else f"All {total} registered engines are accepted."
        if previews == 0
        else f"One of the {total} engines is a registered preview."
        if previews == 1
        else f"{cardinals[previews]} of the {total} engines are registered previews."
    )
    # When: both pages are inspected and rendered by the production docs builder.
    method_source = (_CONTENT / "pages/method.html").read_text(encoding="utf-8")
    random_source = (_CONTENT / "pages/random-numbers.html").read_text(encoding="utf-8")
    built = products(_ROOT)
    # Then: both pages source status from kp.preview_status_clause and render it in both tracks.
    assert "{{fact:kp.preview_status_clause}}" in method_source
    assert "{{fact:kp.preview_status_clause}}" in random_source
    assert "All {{fact:kp.engine_count" not in random_source
    for page_name in ("method.html", "random-numbers.html"):
        plain = strip_tags(built[page_name].decode("utf-8"))
        assert plain.count(expected_clause) == _READING_TRACK_COUNT, page_name
