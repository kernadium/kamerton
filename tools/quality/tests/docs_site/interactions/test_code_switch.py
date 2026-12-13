"""Site-wide language and engine code switch generation and fail-closed excerpt tests."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.code_switch import (
    code_catalog_data,
    code_switch_header,
    expand_code_examples,
    load_code_examples,
    validate_code_examples,
)
from kamerton_quality.docs_site.code_switch.examples import CodeConcept, CodeVariant
from kamerton_quality.docs_site.code_switch.ownership import UsageProof
from kamerton_quality.docs_site.facts.engine_catalog import load_engine_catalog
from kamerton_quality.docs_site.pages import current_engines

_ROOT = Path(__file__).resolve().parents[5]
_EXPECTED_LANGUAGES = ("python", "csharp", "rust", "cpp", "julia", "mojo")


def test_should_generate_header_and_catalog_from_active_engines_when_built() -> None:
    # Given: the live repository engine catalog.
    catalog = load_engine_catalog(_ROOT, current_engines(_ROOT))
    # When: the code-switch catalog data and header control are generated from it.
    data = code_catalog_data(catalog)
    header = code_switch_header(catalog)
    languages = cast(list[dict[str, object]], data["languages"])
    engines = cast(dict[str, dict[str, str]], data["engines"])
    # Then: every active language and all registered engines appear with zero hardcoding.
    assert tuple(str(item["id"]) for item in languages) == _EXPECTED_LANGUAGES
    assert set(engines) == {profile.identity for profile in catalog.engines}
    for profile in catalog.engines:
        assert f'data-code-engine-choice="{profile.identity}"' in header


def test_should_reflect_only_registered_engines_when_catalog_is_filtered(
    tmp_path: Path,
) -> None:
    # Given: a smaller catalog containing only two engines across two languages.
    full = load_engine_catalog(_ROOT, current_engines(_ROOT))
    subset = type(full)(
        family_order=full.family_order,
        lineage_groups=full.lineage_groups,
        engines=tuple(
            profile
            for profile in full.engines
            if profile.identity in {"python_jax", "rust_educational"}
        ),
        network_profiles=full.network_profiles,
    )
    # When: the header switcher and a concept block are rendered for that subset.
    header = code_switch_header(subset)
    examples = load_code_examples(_ROOT)
    rendered = expand_code_examples("<!-- engine-code:swiglu_forward -->", subset, examples, "test")
    # Then: only the two active engines and their two languages appear.
    assert 'data-code-engine-choice="python_jax"' in header
    assert 'data-code-engine-choice="rust_educational"' in header
    assert 'data-code-engine-choice="cpp_hip"' not in header
    assert 'data-code-lang-choice="mojo"' not in header
    assert 'data-engine="python_jax"' in rendered
    assert 'data-engine="rust_educational"' in rendered
    assert 'data-engine="cpp_hip"' not in rendered
    assert tmp_path.is_dir()


def test_should_fail_closed_when_a_page_names_an_unknown_code_example_concept() -> None:
    # Given: the live engine catalog and validated code-examples manifest.
    catalog = load_engine_catalog(_ROOT, current_engines(_ROOT))
    examples = load_code_examples(_ROOT)
    # When: a page asks for a concept that does not exist.
    refusal = pytest.raises(ValueError, match="unknown code-example concept")
    # Then: expansion stops rather than leaving a broken placeholder.
    with refusal:
        expand_code_examples("<!-- engine-code:no_such_concept -->", catalog, examples, "demo")


def test_should_render_multi_engine_code_switches_and_classic_catalog_when_site_is_built() -> None:
    # Given: the live repository.
    # When: the complete static documentation site is built.
    built = products(_ROOT)
    block_html = built["how-one-block-works.html"].decode("utf-8")
    adamw_html = built["adamw.html"].decode("utf-8")
    rng_html = built["random-numbers.html"].decode("utf-8")
    rounding_html = built["rounding.html"].decode("utf-8")
    gpu_html = built["gpu-basics.html"].decode("utf-8")
    catalog_scripts = [
        payload.decode("utf-8")
        for path, payload in built.items()
        if path.startswith("assets/data/code-catalog.") and path.endswith(".js")
    ]
    # Then: all four concept blocks, single-engine tags, and the classic code-catalog script exist.
    assert len(catalog_scripts) == 1
    prefix = 'window.KAMERTON.data["code-catalog"] = '
    assert catalog_scripts[0].startswith(prefix)
    catalog_doc = json.loads(catalog_scripts[0].removeprefix(prefix).rstrip().removesuffix(";"))
    assert len(catalog_doc["engines"]) == len(current_engines(_ROOT))
    for page_html, concept in (
        (block_html, "swiglu_forward"),
        (adamw_html, "adamw_update"),
        (rng_html, "philox_rounds"),
        (rounding_html, "bf16_round"),
    ):
        assert f'data-concept="{concept}"' in page_html
        assert 'class="codeblock hl-shiki"' in page_html
        assert "data-code-switch-menu" in page_html
    assert len(re.findall(r"data-code-panel\b", rng_html)) == len(_EXPECTED_LANGUAGES)
    assert 'data-engine="cpp_hip"' in gpu_html
    assert 'data-engine-label="C++ HIP"' in gpu_html


def test_should_validate_live_excerpts_and_refuse_malformed_variants_when_checked(
    tmp_path: Path,
) -> None:
    # Given: the live code-examples manifest plus planted unknown-engine and truncated fixtures.
    catalog = load_engine_catalog(_ROOT, current_engines(_ROOT))
    engine_roots = {profile.identity: profile.code_root for profile in catalog.engines}
    known = tuple(engine_roots)
    examples = load_code_examples(_ROOT)
    # When: live examples are validated strictly, and malformed variants are checked on a temp file.
    validate_code_examples(_ROOT, examples, known, engine_roots=engine_roots, strict_engines=True)
    validate_code_examples(
        _ROOT,
        examples,
        ("python_jax", "rust_educational"),
        engine_roots={key: engine_roots[key] for key in ("python_jax", "rust_educational")},
        strict_engines=False,
    )
    (tmp_path / "src/python/jax").mkdir(parents=True)
    sample = tmp_path / "src/python/jax/sample.py"
    sample.write_text(
        "def demo(value):\n    return (\n        value + 1\n    )\n", encoding="utf-8"
    )
    unknown_concept = {
        "bad": CodeConcept(
            "bad",
            "Bad",
            "Summary",
            (
                CodeVariant(
                    "python",
                    "typo_engine",
                    ("typo_engine",),
                    "src/python/jax/sample.py",
                    "def demo",
                    4,
                    "demo",
                    "note",
                ),
            ),
        )
    }
    truncated_concept = {
        "bad": CodeConcept(
            "bad",
            "Bad",
            "Summary",
            (
                CodeVariant(
                    "python",
                    "python_jax",
                    ("python_jax",),
                    "src/python/jax/sample.py",
                    "def demo",
                    2,
                    "demo",
                    "note",
                ),
            ),
        )
    }
    # Then: unknown engines, empty engine_roots, and truncated excerpts fail closed with ValueError.
    with pytest.raises(ValueError, match="non-empty engine_roots"):
        validate_code_examples(_ROOT, examples, known, engine_roots={})
    with pytest.raises(ValueError, match="unknown engine id"):
        validate_code_examples(
            tmp_path, unknown_concept, known, engine_roots=engine_roots, strict_engines=True
        )
    with pytest.raises(ValueError, match=r"mid-statement|unbalanced"):
        validate_code_examples(tmp_path, truncated_concept, known, engine_roots=engine_roots)


def test_should_refuse_planted_ownership_symbol_and_comment_violations_when_validated(
    tmp_path: Path,
) -> None:
    # Given: a temporary engine tree with planted symbol, ownership, reference, and comment bugs.
    catalog = load_engine_catalog(_ROOT, current_engines(_ROOT))
    engine_roots = {profile.identity: profile.code_root for profile in catalog.engines}
    known = tuple(engine_roots)
    examples = load_code_examples(_ROOT)
    # When: live examples are validated strictly and planted-violation fixtures are checked.
    validate_code_examples(_ROOT, examples, known, strict_engines=True, engine_roots=engine_roots)

    (tmp_path / "src/python/jax").mkdir(parents=True)
    (tmp_path / "src/python/jax/demo.py").write_text(
        "def real_fn(value):\n    return value + 1\n", encoding="utf-8"
    )
    (tmp_path / "src/python/jax/bad_comment.py").write_text(
        "// The exact optimizer bytes (OPT-STATE-001)\ndef real_fn(value):\n    return value\n",
        encoding="utf-8",
    )
    (tmp_path / "canonical-reference").mkdir(parents=True)
    (tmp_path / "canonical-reference/ref.py").write_text(
        "def ref_fn(value):\n    return value\n", encoding="utf-8"
    )

    def _concept(
        engine: str, rel_file: str, anchor: str, count: int, symbol: str
    ) -> dict[str, CodeConcept]:
        variant = CodeVariant("python", engine, (engine,), rel_file, anchor, count, symbol, "note")
        return {"concept": CodeConcept("concept", "Title", "Summary", (variant,))}

    # Then: each planted violation fails closed with a descriptive ValueError.
    with pytest.raises(ValueError, match="symbol"):
        validate_code_examples(
            tmp_path,
            _concept("python_jax", "src/python/jax/demo.py", "def real_fn", 2, "invented_name"),
            known,
            engine_roots=engine_roots,
        )
    with pytest.raises(ValueError, match="outside"):
        validate_code_examples(
            tmp_path,
            _concept("python_iree", "src/python/jax/demo.py", "def real_fn", 2, "real_fn"),
            known,
            engine_roots=engine_roots,
        )
    with pytest.raises(ValueError, match=r"verified_by|reference"):
        validate_code_examples(
            tmp_path,
            _concept("python_jax", "canonical-reference/ref.py", "def ref_fn", 2, "ref_fn"),
            known,
            engine_roots=engine_roots,
        )
    with pytest.raises(ValueError, match=r"prohibited phrase|prohibited comment"):
        validate_code_examples(
            tmp_path,
            _concept(
                "python_jax",
                "src/python/jax/bad_comment.py",
                "// The exact optimizer",
                3,
                "real_fn",
            ),
            known,
            engine_roots=engine_roots,
        )
    with pytest.raises(ValueError, match="demo: leftover unexpanded engine-code placeholder"):
        expand_code_examples("<!-- engine-code: future placeholder -->", catalog, examples, "demo")
    with pytest.raises(ValueError, match="demo: leftover unexpanded engine-code placeholder"):
        expand_code_examples(
            '<div class="engine-code" data-concept="bf16_round"></div>', catalog, examples, "demo"
        )


def test_should_refuse_csharp_and_cpp_call_only_excerpts_when_symbol_is_not_defined(
    tmp_path: Path,
) -> None:
    # Given: C# and C++ source files that only call a symbol without defining it.
    catalog = load_engine_catalog(_ROOT, current_engines(_ROOT))
    engine_roots = {profile.identity: profile.code_root for profile in catalog.engines}
    known = tuple(engine_roots)
    cs_file = tmp_path / "src/dotnet/Kamerton.Educational/Demo.cs"
    cs_file.parent.mkdir(parents=True)
    cs_file.write_text(
        "internal static class Demo {\n"
        "    internal static void Caller(int value) {\n"
        "        Target(value);\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    cpp_file = tmp_path / "src/cpp/hip/demo.cpp"
    cpp_file.parent.mkdir(parents=True)
    cpp_file.write_text(
        "int caller(int value) {\n"
        "    if (target(value)) {\n"
        "        return target(value);\n"
        "    }\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    cs_concept = {
        "cs": CodeConcept(
            "cs",
            "CS",
            "Summary",
            (
                CodeVariant(
                    "csharp",
                    "dotnet_educational",
                    ("dotnet_educational",),
                    "src/dotnet/Kamerton.Educational/Demo.cs",
                    "Target(value);",
                    1,
                    "Demo.Target",
                    "note",
                ),
            ),
        )
    }
    cpp_concept = {
        "cpp": CodeConcept(
            "cpp",
            "CPP",
            "Summary",
            (
                CodeVariant(
                    "cpp",
                    "cpp_hip",
                    ("cpp_hip",),
                    "src/cpp/hip/demo.cpp",
                    "return target(value);",
                    1,
                    "target",
                    "note",
                ),
            ),
        )
    }
    # When: validate_code_examples checks both call-only files.
    # Then: both C# and C++ call-only excerpts fail closed instead of mistaking a call for a def.
    with pytest.raises(ValueError, match=r"symbol 'Demo\.Target' is not defined"):
        validate_code_examples(tmp_path, cs_concept, known, engine_roots=engine_roots)
    with pytest.raises(ValueError, match=r"symbol 'target' is not defined"):
        validate_code_examples(tmp_path, cpp_concept, known, engine_roots=engine_roots)


def test_should_require_verified_by_for_every_engine_when_variant_is_shared(
    tmp_path: Path,
) -> None:
    # Given: a shared multi-engine variant whose source lives under one engine's code_root.
    catalog = load_engine_catalog(_ROOT, current_engines(_ROOT))
    engine_roots = {profile.identity: profile.code_root for profile in catalog.engines}
    known = tuple(engine_roots)
    source = "src/python/jax/src/kamerton_jax/rng.py"
    jax_entry = "src/python/jax/src/kamerton_jax/entry.py"
    iree_entry = "src/python/iree/src/kamerton_iree/entry.py"
    for entry in (jax_entry, iree_entry):
        (tmp_path / entry).parent.mkdir(parents=True)
    (tmp_path / source).write_text("def demo_rng(value):\n    return value\n", encoding="utf-8")
    import_line = "from kamerton_jax.rng import demo_rng"
    for entry in (jax_entry, iree_entry):
        (tmp_path / entry).write_text(import_line + "\n", encoding="utf-8")
    iree_proof = (UsageProof(iree_entry, import_line),)
    jax_proof = (UsageProof(jax_entry, import_line),)

    def _shared(proofs: dict[str, tuple[UsageProof, ...]]) -> dict[str, CodeConcept]:
        variant = CodeVariant(
            "python",
            None,
            ("python_iree", "python_jax"),
            source,
            "def demo_rng",
            2,
            "demo_rng",
            "note",
            verified_by=proofs,
        )
        return {"shared": CodeConcept("shared", "Shared", "Summary", (variant,))}

    clean = _shared({"python_iree": iree_proof, "python_jax": jax_proof})
    missing_jax = _shared({"python_iree": iree_proof})
    broken_jax = _shared(
        {
            "python_iree": iree_proof,
            "python_jax": (UsageProof(jax_entry, "not_present_call("),),
        }
    )
    extra_proof = _shared(
        {
            "python_iree": iree_proof,
            "python_jax": jax_proof,
            "python_triton": jax_proof,
        }
    )
    partial_roots = {"python_iree": engine_roots["python_iree"]}
    # When: valid proofs, missing/broken/extra proofs, and incomplete engine_roots are validated.
    validate_code_examples(tmp_path, clean, known, engine_roots=engine_roots)
    # Then: the clean fixture passes while every planted defect fails closed naming field and cause.
    with pytest.raises(ValueError, match=r"python_jax.*no verified_by"):
        validate_code_examples(tmp_path, missing_jax, known, engine_roots=engine_roots)
    with pytest.raises(ValueError, match=r"kamerton_jax/entry\.py.*lacks 'not_present_call\('"):
        validate_code_examples(tmp_path, broken_jax, known, engine_roots=engine_roots)
    with pytest.raises(ValueError, match=r"verified_by names unmapped engine\(s\): python_triton"):
        validate_code_examples(tmp_path, extra_proof, known, engine_roots=engine_roots)
    with pytest.raises(ValueError, match=r"engine 'python_jax' has no declared code root"):
        validate_code_examples(tmp_path, clean, known, engine_roots=partial_roots)


def test_should_render_reference_labels_aria_and_fallback_css_when_built() -> None:
    # Given: the live engine catalog, validated code-examples manifest, and site stylesheet.
    catalog = load_engine_catalog(_ROOT, current_engines(_ROOT))
    examples = load_code_examples(_ROOT)
    # When: reference variants, header markup, swiglu concept block, and CSS are inspected.
    adamw_refs = [variant for variant in examples["adamw_update"].variants if variant.reference]
    bf16_refs = [variant for variant in examples["bf16_round"].variants if variant.reference]
    header = code_switch_header(catalog)
    rendered = expand_code_examples(
        "<!-- engine-code:swiglu_forward -->", catalog, examples, "demo"
    )
    first_panel = re.search(r'<section class="code-panel"[^>]*>', rendered)
    css = (_ROOT / "tools/docs-site/assets/site.css").read_text(encoding="utf-8")
    # Then: references map to no engine, defaults align without flicker, ARIA and CSS hold.
    assert len(adamw_refs) == 1
    assert adamw_refs[0].engines == ()
    assert len(bf16_refs) == 1
    assert bf16_refs[0].engines == ()
    assert "Python IREE" in header
    assert 'aria-label="Code language and engine: Python IREE"' in header
    assert 'role="tabpanel"' in rendered
    assert 'id="cs-swiglu_forward-0"' in rendered
    assert first_panel is not None
    assert 'data-engine="python_iree"' in first_panel.group(0)
    assert ".code-switch:not(.is-ready) .code-panel" not in css
