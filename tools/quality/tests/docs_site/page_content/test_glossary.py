"""Fail-closed single-source glossary validation, rendering, search and inline tooltip checks."""

from __future__ import annotations

import json
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.glossary import (
    annotate_glossary_terms,
    glossary_search_records,
    load_glossary,
    normalize_term_key,
)
from kamerton_quality.docs_site.render import render_markdown

_ROOT = Path(__file__).resolve().parents[5]
_EXPECTED_TERM_COUNT = 65
_EXPECTED_CATEGORY_IDS = ("model", "numerics", "optimizers", "systems")
_EXPECTED_TERM_IDS = frozenset(
    {
        "adamw",
        "backward-pass",
        "batch",
        "bf16",
        "blas",
        "canonical-stem",
        "casing-surface",
        "codebook",
        "conformance",
        "cpu-core",
        "debugger",
        "engine",
        "execution-route",
        "fan-in",
        "fma",
        "forward-pass",
        "forward-session",
        "fp16",
        "fp32",
        "fp8",
        "ftz-daz",
        "gpu-kernel",
        "gpu-thread",
        "gradient",
        "int8-int4-ternary",
        "iree",
        "learning-rate",
        "loss",
        "master-weights",
        "matrix-core",
        "muon",
        "neuron-reset",
        "no-evidence",
        "optimizer-state-q8",
        "output-bias",
        "philox",
        "projection",
        "random-seed",
        "reference-implementation",
        "residual-block",
        "residual-stream",
        "retained-activations",
        "rmsnorm",
        "roofline",
        "round-to-nearest-even",
        "saved-tuning",
        "semantic-alias",
        "silu",
        "simd",
        "single-threaded",
        "softmax",
        "subnormal",
        "swiglu",
        "tensorpack",
        "tf32",
        "tiling",
        "train-session",
        "ulp",
        "update-cohort",
        "wave",
        "weight-decay",
        "workgroup",
        "working-weights",
        "wrong-answer-control",
        "xla",
    }
)
_DEFINITION_CONTENT_EXPECTATIONS: tuple[tuple[str, str, str], ...] = (
    ("residual-stream", "expert", "GRAPH-001"),
    ("swiglu", "expert", "SiLU(h W_gate^T)"),
    ("forward-pass", "expert", "neither NUMERICS-001 nor PROTOCOL-001 requires"),
    ("backward-pass", "expert", "about 2x the forward matmul FLOPs"),
    ("backward-pass", "expert", "about 3x the forward matmul FLOPs"),
    ("working-weights", "expert", "2 bytes/param"),
    ("retained-activations", "expert", "batch size B"),
    ("fp32", "expert", "23 explicit fraction bits"),
    ("bf16", "expert", "7 explicit fraction bits"),
    ("fp16", "guided", "for parameters, activations and training"),
    ("fp16", "expert", "fp16_refusal"),
    ("tf32", "expert", "round-to-nearest-even"),
    ("tf32", "expert", "gfx1151"),
    ("fp8", "expert", "not implemented"),
    ("int8-int4-ternary", "expert", "log2(3)"),
    ("int8-int4-ternary", "expert", "5-trits/byte"),
    ("round-to-nearest-even", "expert", "LSB = 0"),
    ("subnormal", "expert", "1.18e-38"),
    ("ftz-daz", "expert", "Flush-To-Zero"),
    ("ulp", "expert", "2^-7"),
    ("fma", "expert", "TOL-001"),
    ("adamw", "expert", "8 bytes/param"),
    ("adamw", "expert", "never to output bias"),
    ("optimizer-state-q8", "expert", "4,096"),
    ("optimizer-state-q8", "expert", "256-element"),
    ("codebook", "expert", "255-level uniform linear codebook"),
    ("muon", "expert", "canonical-reference and dotnet_educational"),
    ("update-cohort", "expert", "first_beta_product"),
    ("update-cohort", "expert", "second_beta_product"),
    ("neuron-reset", "guided", "drawn afresh"),
    ("neuron-reset", "expert", "not zeroed"),
    ("simd", "expert", "project_owned_simd"),
    ("simd", "expert", "pulp::Simd"),
    ("blas", "expert", "OpenBLAS"),
    ("blas", "expert", "hipBLASLt"),
    ("xla", "expert", "one XLA finding"),
    ("xla", "expert", "conditional limitation"),
    ("xla", "expert", "gfx1151; tuning is enabled on supported chips"),
    ("iree", "expert", "VMFB"),
    ("philox", "expert", "16,777,216"),
    ("tensorpack", "expert", "64-byte-aligned"),
    ("roofline", "expert", "arithmetic intensity"),
    ("wrong-answer-control", "expert", "control_screen_met"),
    ("no-evidence", "expert", "passed, failed, refused, no evidence"),
    ("saved-tuning", "expert", "tuning-choice-roots.json"),
    ("forward-session", "expert", "ordinary_forward_session_completed_work_v1"),
    ("train-session", "expert", "ordinary_train_session_completed_work_v1"),
    ("train-session", "expert", "kamerton.train-sequence-control/v1"),
)


def _write_glossary(root: Path, document: dict[str, object]) -> None:
    target = root / "tools/docs-site/data/glossary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document), encoding="utf-8")


def _minimal_glossary_doc() -> dict[str, object]:
    return {
        "schema": "kamerton.docs-glossary/v1",
        "categories": [
            {"id": "optimizers", "title": "Optimizers", "description": "Optimizer terms."},
            {"id": "numerics", "title": "Numerics", "description": "Number format terms."},
        ],
        "terms": [
            {
                "id": "optimizer-state-q8",
                "term": "8-bit optimizer state",
                "category": "optimizers",
                "synonyms": ["q8 state", "quantised moments", "quantized moments"],
                "abbreviations": ["q8"],
                "guided": "Stores optimizer moments in 8-bit blocks.",
                "expert": "OPT-STATE-001 blockwise 8-bit codec.",
                "related": ["bf16"],
                "links": [{"label": "Optimizers", "href": "optimizers.html"}],
            },
            {
                "id": "bf16",
                "term": "BF16",
                "category": "numerics",
                "synonyms": ["bfloat16"],
                "abbreviations": [],
                "guided": "16-bit brain floating-point format.",
                "expert": "1 sign, 8 exponent, 7 fraction bits.",
                "related": ["optimizer-state-q8"],
                "links": [{"label": "Numerics", "href": "numerics.html"}],
            },
        ],
    }


def _mutate_term_field(terms: list[dict[str, object]], mutation: str) -> None:
    if mutation == "local_dup_synonym":
        cast(list[str], terms[0]["synonyms"]).append("Q8-State")
    elif mutation == "cross_synonym_collision":
        cast(list[str], terms[1]["synonyms"]).append("Quantised-Moments")
    elif mutation == "canonical_collision":
        cast(list[str], terms[1]["synonyms"]).append("8-bit optimizer state")
    elif mutation == "unknown_category":
        terms[0]["category"] = "nonexistent"
    elif mutation == "self_related":
        terms[0]["related"] = ["optimizer-state-q8"]
    elif mutation == "unknown_related":
        terms[0]["related"] = ["missing-term"]
    elif mutation == "dup_related":
        terms[0]["related"] = ["bf16", "bf16"]
    elif mutation == "blank_guided":
        terms[0]["guided"] = "   "
    elif mutation == "empty_links":
        terms[0]["links"] = []
    else:
        terms[0]["links"] = [{"label": "Escape", "href": "../escape.html"}]


def _mutate_glossary_doc(document: dict[str, object], mutation: str) -> None:
    terms = cast(list[dict[str, object]], document["terms"])
    categories = cast(list[dict[str, object]], document["categories"])
    if mutation == "bad_schema":
        document["schema"] = "kamerton.docs-glossary/v999"
    elif mutation == "dup_category":
        categories.append(dict(categories[0]))
    elif mutation == "dup_term_id":
        second = dict(terms[0])
        second.update({"term": "Other term", "synonyms": ["other alias"], "abbreviations": []})
        terms.append(second)
    elif mutation == "unused_category":
        categories.append({"id": "unused", "title": "Unused", "description": "No terms here."})
    elif mutation == "foreign_inline_flag":
        terms[0]["inline_never"] = ["bfloat16"]
    else:
        _mutate_term_field(terms, mutation)


def test_should_load_live_glossary_with_exact_terms_content_and_aliases_when_validated() -> None:
    # Given: the live repository tools/docs-site/data/glossary.json.
    # When: load_glossary parses and validates every term, category, synonym and relation.
    glossary = load_glossary(_ROOT)
    by_id = {term.identity: term for term in glossary.terms}
    # Then: exact 42 terms, verified definition content, and clean aliases are enforced.
    assert tuple(category.identity for category in glossary.categories) == _EXPECTED_CATEGORY_IDS
    assert len(glossary.terms) == _EXPECTED_TERM_COUNT
    assert set(by_id) == _EXPECTED_TERM_IDS
    assert normalize_term_key("Q8-State") == "q8 state"
    assert normalize_term_key("8-bit optimizer state") == "8 bit optimizer state"
    assert normalize_term_key("C++") == "c++"

    q8_term = by_id["optimizer-state-q8"]
    assert q8_term.term == "8-bit optimizer state"
    for alias in ("q8 state", "quantised moments", "quantized moments", "8-bit moments"):
        assert alias in q8_term.synonyms, alias
    assert "q8" in q8_term.abbreviations
    assert "roughly doubling" not in by_id["backward-pass"].expert
    assert "everywhere" not in by_id["fp16"].guided
    assert "two Kamerton findings" not in by_id["xla"].expert
    assert "PRNG" not in by_id["philox"].all_aliases
    assert "OpenBLAS" not in by_id["blas"].all_aliases
    assert "hipBLASLt" not in by_id["blas"].all_aliases
    assert "gated linear unit" not in by_id["swiglu"].all_aliases
    assert "skip connection" not in by_id["residual-stream"].all_aliases

    for term_id, field, expected_fragment in _DEFINITION_CONTENT_EXPECTATIONS:
        text = by_id[term_id].guided if field == "guided" else by_id[term_id].expert
        assert expected_fragment in text, f"{term_id}.{field} missing {expected_fragment!r}"
    for term in glossary.terms:
        assert term.guided and term.expert


@pytest.mark.parametrize(
    ("mutation", "pattern"),
    [
        pytest.param("bad_schema", "unknown schema", id="unknown-schema"),
        pytest.param("dup_category", "repeats category id", id="duplicate-category"),
        pytest.param("unused_category", "unused category", id="unused-category"),
        pytest.param("dup_term_id", "repeats a term id", id="duplicate-term-id"),
        pytest.param("local_dup_synonym", "repeats normalized phrase", id="local-dup-synonym"),
        pytest.param("cross_synonym_collision", "synonym collision", id="cross-synonym-collision"),
        pytest.param("canonical_collision", "synonym collision", id="canonical-collision"),
        pytest.param("unknown_category", "unknown category", id="unknown-category"),
        pytest.param("self_related", "invalid related id", id="self-related"),
        pytest.param("unknown_related", "invalid related id", id="unknown-related"),
        pytest.param("dup_related", "repeats related id", id="duplicate-related"),
        pytest.param("blank_guided", "missing string field guided", id="blank-guided"),
        pytest.param("empty_links", "non-empty links list", id="empty-links"),
        pytest.param("foreign_inline_flag", "does not own", id="foreign-inline-flag"),
        pytest.param("unsafe_href", "unsafe link href", id="unsafe-link-href"),
    ],
)
def test_should_fail_closed_when_glossary_has_collisions_or_malformed_fields(
    tmp_path: Path, mutation: str, pattern: str
) -> None:
    # Given: a synthetic glossary mutated with a collision, unknown reference or invalid field.
    document = _minimal_glossary_doc()
    _mutate_glossary_doc(document, mutation)
    _write_glossary(tmp_path, document)
    # When: load_glossary validates the file.
    # Then: every malformed or colliding glossary fails closed with ValueError.
    with pytest.raises(ValueError, match=pattern):
        load_glossary(tmp_path)


def test_should_annotate_prose_safely_when_html_contains_code_links_headings_and_escapes() -> None:
    # Given: rendered Markdown mixing prose, headings, tables, links, code, tracks and raw HTML.
    glossary = load_glossary(_ROOT)
    markdown = (
        "# BF16 and AdamW\n\n"
        "## About BF16\n\n"
        "| Format | Optimizer |\n"
        "| --- | --- |\n"
        "| BF16 | AdamW |\n\n"
        "Use `BF16` or [BF16 link](numerics.html) and BF16-stored tensors.\n\n"
        "First prose mention of BF16 and second mention of BF16.\n\n"
        "```text\nBF16 and 8-bit optimizer state inside fenced code\n```\n\n"
        ":::guided\nGuided mentions 8-bit optimizer state once, then q8 state again.\n:::\n\n"
        ":::expert\nExpert mentions quantised moments once, then q8 state again.\n:::\n\n"
        "Common prose later repeats 8-bit optimizer state without duplicating tooltips.\n\n"
        '<script>alert("BF16")</script>\n'
    )
    rendered, _ = render_markdown(markdown)
    # When: annotate_glossary_terms processes the rendered HTML.
    annotated = annotate_glossary_terms(rendered, glossary)
    skipped = annotate_glossary_terms(rendered, glossary, skip=True)
    # Then: headings/tables/code/links/compounds stay untouched, tracks annotate independently.
    assert skipped == rendered
    assert '<h1 id="bf16-and-adamw">BF16 and AdamW</h1>' in annotated
    assert '<h2 id="about-bf16">About BF16</h2>' in annotated
    assert "<td>BF16</td>\n<td>AdamW</td>" in annotated
    assert "<code>BF16</code>" in annotated
    assert '<a href="numerics.html">BF16 link</a>' in annotated
    assert "and BF16-stored tensors." in annotated
    assert '<pre><code class="language-text">BF16 and 8-bit optimizer state' in annotated
    assert annotated.count('data-term-id="bf16"') == 1
    assert annotated.count('data-term-id="optimizer-state-q8"') == len(("simple", "expert"))
    assert "<script>" not in annotated
    assert "&lt;script&gt;" in annotated


class _TrackTermCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._levels: list[tuple[str, str | None]] = []
        self.counts: dict[str, Counter[str]] = {
            "common": Counter(),
            "simple": Counter(),
            "expert": Counter(),
        }

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        level = attr_map.get("data-level")
        self._levels.append((tag, level if level in {"simple", "expert"} else None))
        if tag == "span" and attr_map.get("class") == "term":
            term_id = attr_map.get("data-term-id")
            if term_id is not None:
                active = next(
                    (lvl for _, lvl in reversed(self._levels) if lvl is not None), "common"
                )
                self.counts[active][term_id] += 1

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self._levels) - 1, -1, -1):
            if self._levels[index][0] == tag:
                self._levels.pop(index)
                break


def test_should_never_duplicate_visible_term_tooltips_on_either_track_when_site_builds() -> None:
    # Given: every rendered HTML page in the live built documentation site.
    built = products(_ROOT)
    # When: every inline term span is tallied per visibility scope (common, simple, expert).
    duplicates: list[tuple[str, str, str, int]] = []
    for name, payload in built.items():
        if not name.endswith(".html"):
            continue
        collector = _TrackTermCollector()
        collector.feed(payload.decode("utf-8"))
        for track in ("simple", "expert"):
            visible = collector.counts["common"] + collector.counts[track]
            duplicates.extend(
                (name, track, term_id, total) for term_id, total in visible.items() if total > 1
            )
    # Then: neither Guided nor Expert readers ever see duplicate tooltips for the same term.
    assert duplicates == []


def _registered_data(built: dict[str, bytes], name: str) -> object:
    prefix = f"window.KAMERTON.data[{json.dumps(name)}] = "
    for path, payload in built.items():
        text = payload.decode("utf-8") if path.startswith("assets/data/") else ""
        if text.startswith(prefix):
            return json.loads(text.removeprefix(prefix).rstrip().removesuffix(";"))
    raise AssertionError("no data script registers " + name)


def test_should_skip_generic_words_and_removed_aliases_when_annotating_prose() -> None:
    # Given: prose containing generic words, broad descriptive phrases, removed aliases and jargon.
    glossary = load_glossary(_ROOT)
    markdown = (
        "A raw-to-report projection, a conformance network, a gradient check, a running vector, "
        "matrix multiplication, ties to even, OpenBLAS, hipBLASLt, PRNG, gated linear unit, "
        "skip connection and a not yet verifiable state with no evidence should stay plain.\n\n"
        "Technical terms like BF16, SwiGLU, Philox4x32-10, TensorPack and BLAS stay annotated.\n"
    )
    rendered, _ = render_markdown(markdown)
    # When: annotate_glossary_terms runs on the rendered HTML.
    annotated = annotate_glossary_terms(rendered, glossary)
    # Then: generic words and removed aliases receive zero tooltips while technical terms match.
    for unexpected_id in (
        "projection",
        "conformance",
        "gradient",
        "no-evidence",
        "residual-stream",
    ):
        assert f'data-term-id="{unexpected_id}"' not in annotated, unexpected_id
    for unexpected_text in (">OpenBLAS<", ">hipBLASLt<", ">PRNG<", ">ties to even<"):
        assert unexpected_text not in annotated, unexpected_text
    for expected_id in ("bf16", "swiglu", "philox", "tensorpack", "blas"):
        assert f'data-term-id="{expected_id}"' in annotated, expected_id


def test_should_publish_glossary_page_search_records_and_inline_tooltips_when_site_builds() -> None:
    # Given: the live repository docs site with tools/docs-site/data/glossary.json.
    # When: products renders the full documentation site.
    built = products(_ROOT)
    glossary = load_glossary(_ROOT)
    manifest = json.loads(built["build-manifest.json"])
    inputs = cast(dict[str, str], manifest["inputs"])
    glossary_html = built["glossary.html"].decode("utf-8")
    optimizers_html = built["optimizers.html"].decode("utf-8")
    numerics_html = built["number-formats.html"].decode("utf-8")
    verification_html = built["verification.html"].decode("utf-8")
    results_html = built["results.html"].decode("utf-8")
    search_rows = cast(list[dict[str, object]], _registered_data(built, "search"))
    # Then: glossary.html, search aliases, init.js, manifest hashes and tooltips are intact.
    assert "tools/docs-site/data/glossary.json" in inputs
    assert "tools/docs-site/assets/init.js" in inputs
    assert _registered_data(built, "glossary") == json.loads(
        (_ROOT / "tools/docs-site/data/glossary.json").read_bytes()
    )
    assert re.search(r'<script src="assets/init\.[0-9a-f]{16}\.js"></script>', glossary_html)
    assert re.search(r"<script(?![^>]*\bsrc=)", glossary_html) is None
    assert "data-glossary-controls" in glossary_html
    assert 'id="optimizer-state-q8"' in glossary_html
    assert 'id="category-optimizers"' in glossary_html
    assert 'class="term"' not in glossary_html

    expected_records = glossary_search_records(glossary)
    glossary_hits = [row for row in search_rows if row.get("kind") == "glossary"]
    assert len(glossary_hits) == _EXPECTED_TERM_COUNT
    assert len(glossary_hits) == len(expected_records)
    q8_record = next(
        row for row in glossary_hits if row["url"] == "glossary.html#optimizer-state-q8"
    )
    assert q8_record["title"] == "8-bit optimizer state"
    assert "q8 state" in cast(list[str], q8_record["aliases"])
    assert "quantised moments" in cast(list[str], q8_record["aliases"])
    assert "quantized moments" in cast(list[str], q8_record["aliases"])

    assert 'data-term-id="bf16"' in numerics_html
    assert 'data-term-id="adamw"' in optimizers_html or 'data-term-id="muon"' in optimizers_html
    assert 'data-term-id="projection"' not in verification_html
    assert 'data-term-id="conformance"' not in results_html
    assert all(":::" not in cast(str, row["text"]) for row in search_rows)


def test_should_follow_the_terms_own_inline_flags_when_annotating_prose() -> None:
    # Given: prose with a never-inline alias, an always-inline lowercase alias and a plain term.
    glossary = load_glossary(_ROOT)
    flagged = {term.identity: term for term in glossary.terms}
    rendered, _ = render_markdown("Fast inference needs backprop only for training in BF16.\n")
    # When: annotate_glossary_terms runs on the rendered HTML.
    annotated = annotate_glossary_terms(rendered, glossary)
    # Then: the flags in glossary.json decide, not a list in the code.
    assert "inference" in flagged["forward-pass"].inline_never
    assert "backprop" in flagged["backward-pass"].inline_always
    assert 'data-term-id="forward-pass"' not in annotated
    assert 'data-term-id="backward-pass"' in annotated and 'data-term-id="bf16"' in annotated


def test_should_annotate_guided_only_terms_inside_guided_prose_when_skipped_in_expert() -> None:
    # Given: Guided and Expert tracks both naming gradient, loss, kernel and ternary.
    glossary = load_glossary(_ROOT)
    html_text = (
        '<div data-level="simple">'
        "<p>Each gradient lowers the loss in a GPU kernel with ternary weights.</p></div>"
        '<div data-level="expert">'
        "<p>Each gradient lowers the loss in a kernel with ternary weights.</p></div>"
    )
    # When: annotate_glossary_terms runs on the bilingual HTML.
    annotated = annotate_glossary_terms(html_text, glossary)
    guided_part, expert_part = annotated.split('<div data-level="expert">', 1)
    # Then: Guided prose receives tooltips for all four terms while Expert stays uncluttered.
    for term_id in ("gradient", "loss", "gpu-kernel", "int8-int4-ternary"):
        assert f'data-term-id="{term_id}"' in guided_part, term_id
        assert f'data-term-id="{term_id}"' not in expert_part, term_id
