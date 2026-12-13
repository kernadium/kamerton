"""Live spec-driven tolerances, engine-structure, route-map, and FAQ documentation checks."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.digit_scan import hand_typed
from kamerton_quality.docs_site.facts.architecture_facts import architecture_facts
from kamerton_quality.docs_site.facts.engine_catalog import load_engine_catalog
from kamerton_quality.docs_site.facts.engine_sections import engine_catalog_tokens
from kamerton_quality.docs_site.facts.tolerance_facts import tolerance_facts
from kamerton_quality.docs_site.pages import current_engines
from kamerton_quality.docs_site.shell import strip_tags

_ROOT = Path(__file__).resolve().parents[5]
_CONTENT = _ROOT / "tools/docs-site/content"
_ARCH_REL = Path("spec/decisions/ARCH-001.json")
_TOLERANCE_SPEC_PATH = Path("spec/decisions/TOL-001.json")


def _live_arch_counts() -> dict[str, int]:
    normative = json.loads((_ROOT / _ARCH_REL).read_bytes())["normative_value"]
    facades = normative["facades"]
    return {
        "facade_count": len(facades),
        "operation_count": sum(len(entry["public_operations"]) for entry in facades),
        "operator_count": len(normative["operators"]),
        "structure_count": len(normative["structures"]),
    }


def _normalized_text(payload: bytes) -> str:
    return " ".join(strip_tags(payload.decode("utf-8")).split())


def test_should_derive_architecture_facts_from_live_arch_spec_when_loaded() -> None:
    # Given: the live repository ARCH-001.json decision file.
    expected_counts = _live_arch_counts()
    # When: architecture_facts parses counts, concern areas, and operators.
    facts = architecture_facts(_ROOT)
    facade_table = str(facts["facade_table"])
    operator_table = str(facts["operator_table"])
    # Then: every count and table matches ARCH-001.json exactly.
    for key, expected in expected_counts.items():
        assert facts[key] == expected, key
    for facade_id in ("configuration", "kernels", "engine", "optimizer", "diagnostics", "runner"):
        assert f"`{facade_id}`" in facade_table
    for operator_id in ("matrix_multiplication", "rms_norm_forward", "swiglu_backward"):
        assert f"`{operator_id}`" in operator_table


@pytest.mark.parametrize(
    ("mutation", "expected_match"),
    [
        pytest.param("bad-facade-order", "facade_order does not match facades", id="facade-order"),
        pytest.param("bad-op-count", "total public_operations", id="operation-count"),
        pytest.param("bad-operator-count", "operator count does not match", id="operator-count"),
        pytest.param("bad-structure-count", "structure count does not match", id="structure-count"),
    ],
)
def test_should_refuse_inconsistent_arch_spec_when_counts_or_order_drift(
    tmp_path: Path, mutation: str, expected_match: str
) -> None:
    # Given: a temporary copy of ARCH-001.json with one planted count or ordering mismatch.
    target = tmp_path / _ARCH_REL
    target.parent.mkdir(parents=True)
    shutil.copy2(_ROOT / _ARCH_REL, target)
    document = json.loads(target.read_bytes())
    normative = document["normative_value"]
    if mutation == "bad-facade-order":
        normative["facade_order"] = normative["facade_order"][:-1]
    elif mutation == "bad-op-count":
        normative["counts"]["facade_operation_count"] += 1
    elif mutation == "bad-operator-count":
        normative["counts"]["operator_count"] += 1
    else:
        normative["counts"]["structure_count"] += 1
    target.write_text(json.dumps(document), encoding="utf-8")
    # When: architecture_facts validates the mutated spec.
    # Then: it fails closed with an explicit diagnostic naming the mismatch.
    with pytest.raises(ValueError, match=expected_match):
        architecture_facts(tmp_path)


def test_should_derive_tolerance_constants_from_live_tol_spec_when_loaded() -> None:
    # Given: the live repository TOL-001.json decision file.
    normative = json.loads((_ROOT / _TOLERANCE_SPEC_PATH).read_bytes())["normative_value"]
    agreement_text = normative["baseline"]["agreement"]
    formula_text = normative["comparison"]["formula"]
    inputs_text = normative["comparison"]["inputs"]
    legal_variants = normative["legal_variants"]
    expected_variant_ids = [
        key for key in ("A", "P", "F", "T") if isinstance(legal_variants.get(key), str)
    ]
    # When: tolerance_facts extracts numeric formula constants and variant count.
    facts = tolerance_facts(_ROOT)
    # Then: every derived constant appears verbatim in the live TOL-001 normative text.
    assert facts["legal_variant_count"] == len(expected_variant_ids)
    assert f"V={{{','.join(expected_variant_ids)}}}" in inputs_text
    assert f"RMS(H1-H2)<={facts['baseline_agreement_relative']}*RMS(H1)" in agreement_text
    assert f"m={facts['margin_fraction']}*d" in formula_text
    assert f"L=max({facts['margin_factor']}*d,F_dtype)" in formula_text
    assert (
        f"Use {facts['fp32_relative_floor']} for FP32 stored roles "
        f"and {facts['bf16_relative_floor']} for BF16 stored roles" in formula_text
    )
    assert f"L_inf=max({facts['elementwise_margin_factor']}*E_inf,elem_floor)" in formula_text
    assert f"elem_floor={facts['fp32_elementwise_floor']}*max|H| (FP32)" in formula_text
    assert f"or {facts['bf16_elementwise_ulp_factor']}*ULP_bf16(max|H|) (BF16)" in formula_text
    assert f"0<abs(H[i])<2^{facts['subnormal_bound_exponent']}" in formula_text


@pytest.mark.parametrize(
    ("mutation", "expected_match"),
    [
        pytest.param("missing-baseline", "baseline agreement criterion", id="missing-baseline"),
        pytest.param(
            "missing-variant-set", "preregistered legal variant set", id="missing-variants"
        ),
        pytest.param("unknown-variant", "missing string field Z", id="unknown-variant"),
        pytest.param("margin-mismatch", "margin factor", id="margin-mismatch"),
        pytest.param(
            "elementwise-margin-mismatch", "elementwise margin factor", id="elementwise-margin"
        ),
        pytest.param("subnormal-mismatch", "subnormal exponent", id="subnormal-mismatch"),
    ],
)
def test_should_refuse_inconsistent_tol_spec_when_formula_constants_drift(
    tmp_path: Path, mutation: str, expected_match: str
) -> None:
    # Given: a temporary copy of TOL-001.json with one planted formula defect.
    target = tmp_path / _TOLERANCE_SPEC_PATH
    target.parent.mkdir(parents=True)
    shutil.copy2(_ROOT / _TOLERANCE_SPEC_PATH, target)
    document = json.loads(target.read_bytes())
    normative = document["normative_value"]
    if mutation == "missing-baseline":
        normative["baseline"]["agreement"] = "No numeric criterion listed."
    elif mutation == "missing-variant-set":
        normative["comparison"]["inputs"] = "No variant set listed."
    elif mutation == "unknown-variant":
        normative["comparison"]["inputs"] = normative["comparison"]["inputs"].replace(
            "V={A,P,F,T}", "V={A,P,F,Z}"
        )
    elif mutation == "margin-mismatch":
        normative["comparison"]["formula"] = normative["comparison"]["formula"].replace(
            "L=max(1.10*d,F_dtype)", "L=max(1.25*d,F_dtype)"
        )
    elif mutation == "elementwise-margin-mismatch":
        normative["comparison"]["formula"] = normative["comparison"]["formula"].replace(
            "L_inf=max(1.10*E_inf,elem_floor)", "L_inf=max(1.25*E_inf,elem_floor)"
        )
    else:
        normative["comparison"]["formula"] = normative["comparison"]["formula"].replace(
            "2^-126", "2^-120"
        )
    target.write_text(json.dumps(document), encoding="utf-8")
    # When: tolerance_facts validates the mutated TOL-001 spec.
    # Then: it fails closed with an explicit diagnostic naming the drift.
    with pytest.raises(ValueError, match=expected_match):
        tolerance_facts(tmp_path)


def test_should_render_tolerances_and_engine_structure_when_built_from_live_specs() -> None:
    # Given: tolerances.md and engine-structure.md in the live documentation tree.
    tolerances_source = (_CONTENT / "tolerances.md").read_text(encoding="utf-8")
    structure_source = (_CONTENT / "engine-structure.md").read_text(encoding="utf-8")
    assert hand_typed(tolerances_source, markdown=True) == []
    assert hand_typed(structure_source, markdown=True) == []
    for forbidden_literal in (
        "1e-7",
        "1.10",
        "1.3e-6",
        "1.6e-2",
        "0.5",
        "-126",
        "ten-percent",
        "from three preregistered",
        "from four preregistered",
    ):
        assert forbidden_literal not in tolerances_source, forbidden_literal
    # When: the production site builder renders all pages and manifest inputs.
    built = products(_ROOT)
    manifest = json.loads(built["build-manifest.json"])
    tolerances_plain = _normalized_text(built["tolerances.html"])
    structure_plain = _normalized_text(built["engine-structure.html"])
    # Then: ARCH-001.json is tracked as a build input and both pages render live spec tables.
    assert "spec/decisions/ARCH-001.json" in manifest["inputs"]
    assert "spec/decisions/TOL-001.json" in manifest["inputs"]
    assert "Returning soon" not in tolerances_plain
    assert "Returning soon" not in structure_plain
    for expected in (
        "TOL-001",
        "four preregistered legal FP32 execution variants",
        "control_screen_met=true",
        "RMS(H1 - H2) <= 1e-7 * RMS(H1)",
        "carrying a 10% margin",
        "max_i |x_i - h_i| <= L_inf",
        "0.5 * ULP_bf16(max|H|)",
        "all-zero required canonical reference tensor",
        "0 < |h_i| < 2^-126",
        "1.3e-6",
        "1.6e-2",
    ):
        assert expected in tolerances_plain, expected
    expected_counts = _live_arch_counts()
    for expected in (
        "ARCH-001",
        f"{expected_counts['facade_count']} concern areas",
        f"{expected_counts['operator_count']} core operators",
        "matrix_multiplication",
        "softmax_cross_entropy_backward",
        "same-mechanism numerical evaluation code",
        "canonical reference never hosts shared numerical code",
        "architecture_edges",
    ):
        assert expected in structure_plain, expected


def test_should_render_route_map_and_faq_when_built_from_live_settings() -> None:
    # Given: route-map.md, faq.md, the live catalog, and a one-engine subset with a planted
    # second provider sharing the same backend and device_id.
    for filename in ("route-map.md", "faq.md"):
        source = (_CONTENT / filename).read_text(encoding="utf-8")
        assert hand_typed(source, markdown=True) == [], filename
    catalog = load_engine_catalog(_ROOT, current_engines(_ROOT))
    provider_engine = next(profile for profile in catalog.engines if profile.identity == "cpp_hip")
    other_engine = next(profile for profile in catalog.engines if profile.identity != "cpp_hip")
    planted_route = {**provider_engine.routes[0], "provider_id": "planted_second_provider"}
    subset_engine = replace(provider_engine, routes=(*provider_engine.routes, planted_route))
    subset_catalog = replace(catalog, engines=(subset_engine,))
    # When: the route-map token is generated for both catalogs and the full site is built.
    live_tokens = engine_catalog_tokens(catalog)
    subset_tokens = engine_catalog_tokens(subset_catalog)
    built = products(_ROOT)
    route_plain = _normalized_text(built["route-map.html"])
    faq_plain = _normalized_text(built["faq.html"])
    route_rows = live_tokens["engine_route_map_table"].splitlines()[2:]
    subset_rows = subset_tokens["engine_route_map_table"].splitlines()[2:]
    plan_sum = sum(int(row.split("|")[-2].strip()) for row in route_rows)
    # Then: route counts and plan totals match live settings and filter plans by provider.
    assert "Returning soon" not in route_plain
    assert "Returning soon" not in faq_plain
    assert plan_sum == int(live_tokens["forward_plan_count"])
    assert any(
        "`cpp_hip`" in row and "`hipblaslt`" in row and row.endswith("| 1 |") for row in route_rows
    )
    assert any(
        "`julia`" in row
        and "`reactant_project_owned_cpu_optimizer`" in row
        and "| CPU |" in row
        and row.endswith("| 1 |")
        for row in route_rows
    )
    assert int(live_tokens["declared_routes_both"]) + int(
        live_tokens["declared_routes_gpu_only"]
    ) + int(live_tokens["declared_routes_cpu_only"]) == len(catalog.engines)
    assert subset_engine.identity in subset_tokens["engine_route_map_table"]
    assert other_engine.identity not in subset_tokens["engine_route_map_table"]
    assert any("`hipblaslt`" in row and row.endswith("| 1 |") for row in subset_rows)
    assert any("`planted_second_provider`" in row and row.endswith("| 0 |") for row in subset_rows)
    assert sum(int(row.split("|")[-2].strip()) for row in subset_rows) == int(
        subset_tokens["forward_plan_count"]
    )
    for expected in (
        "rocm_hip",
        "cpu_scalar",
        "reactant_xla",
        "gpu_triton",
        "named benchmark routes",
    ):
        assert expected in route_plain, expected
    faq_source = (_CONTENT / "faq.md").read_text(encoding="utf-8")
    assert "seven explicit" not in faq_source
    assert "twenty-three" not in faq_source
    assert 'href="measuring-speed.html#energy"' in built["faq.html"].decode("utf-8")
    for expected in (
        "most pages",
        "VOCAB-001",
        "ordinary_train_session_completed_work_v1",
        "7 explicit fraction bits versus 23",
        "VmHWM",
        "fdinfo",
        "./kamerton build --family <family>",
        "./kamerton test --family <family>",
    ):
        assert expected in faq_plain, expected


def test_should_match_registered_engines_two_ways_when_root_readme_links_are_checked() -> None:
    # Given: root README.md and spec/engines.json.
    root_readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    engines = json.loads((_ROOT / "spec/engines.json").read_bytes())["engines"]
    expected_engines = {entry["engine_id"]: entry["documentation"]["hardware"] for entry in engines}
    # When: README relative links and the ## Engines table rows are parsed.
    link_targets = {
        target.split("#", 1)[0]
        for target in re.findall(r"\]\(([^)]+)\)", root_readme)
        if not target.startswith(("http://", "https://", "#"))
    }
    engines_section = root_readme.split("## Engines", 1)[1].split("## Read the documentation", 1)[0]
    table_entries = re.findall(r"\[`([^`]+)`\]\(([^)]+)\)", engines_section)
    # Then: every relative link exists on disk, the engine table matches spec/engines.json both
    # ways with no extras or duplicates, and all core doc links are present.
    assert link_targets
    for relative_target in link_targets:
        assert (_ROOT / relative_target).is_file(), relative_target
    assert len(table_entries) == len(dict(table_entries))
    assert dict(table_entries) == expected_engines
    for core_doc in (
        "tools/docs-site/content/install.md",
        "tools/docs-site/content/start.md",
        "tools/docs-site/content/decisions.md",
        "tools/docs-site/content/findings.md",
        "tools/docs-site/content/measuring-speed.md",
        "tools/docs-site/content/limitations.md",
        "tools/docs-site/content/results.md",
    ):
        assert core_doc in link_targets, core_doc


def test_should_list_every_scroll_check_viewport_width_when_docs_readme_is_checked() -> None:
    # Given: tools/docs-site/README.md and tools/docs-site/build-tools/scroll-check.mjs.
    docs_readme = (_ROOT / "tools/docs-site/README.md").read_text(encoding="utf-8")
    scroll_check = (_ROOT / "tools/docs-site/build-tools/scroll-check.mjs").read_text(
        encoding="utf-8"
    )
    # When: viewport widths are extracted from scroll-check.mjs and the README scroll sentence.
    views_line = next(line for line in scroll_check.splitlines() if line.startswith("const VIEWS"))
    scroll_widths = re.findall(r"\[(\d+),\s*\d+\]", views_line)
    scroll_line = next(
        line for line in docs_readme.splitlines() if line.startswith("The scroll check scrolls")
    )
    # Then: every scroll-check viewport width appears in the README sentence.
    assert scroll_widths
    for width in scroll_widths:
        assert width in scroll_line, width
