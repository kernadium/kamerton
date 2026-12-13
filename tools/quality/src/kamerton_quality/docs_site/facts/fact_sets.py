"""The fact table every page token reads, built from the repository's settings and readers."""

from __future__ import annotations

import html
import json
import re
from collections.abc import Sequence
from pathlib import Path

from .architecture_facts import architecture_facts, architecture_input_paths
from .concept_facts import concept_facts, concept_input_paths
from .engine_catalog import EngineCatalog, EngineProfile
from .engine_sections import engine_catalog_tokens, engine_slug
from .gpu_facts import gpu_facts, gpu_input_paths
from .hardware_settings import hardware_input_paths
from .measurement_facts import (
    machine_limits_facts,
    machine_limits_input_paths,
    measurement_facts,
    measurement_input_paths,
)
from .number_formats import number_format_facts
from .spec_views import implemented_compute_dtypes, route_records, template_tokens
from .story_facts import EXAMPLES, STORY, story_facts
from .tokens import count_word
from .tolerance_facts import tolerance_facts, tolerance_input_paths
from .toolchain_facts import toolchain_facts, toolchain_input_paths

_MUON = "muon_"
_OPT_STATE = "spec/decisions/OPT-STATE-001.json"
_VOCAB = "spec/decisions/VOCAB-001.json"
_Q8_BITS = 8
# Mirrors the closed engine-registry status allowlist in kamerton_smoke/envelope.py.
_ALLOWED_ENGINE_STATUSES = frozenset({"preview", "accepted"})


def _join_words(items: Sequence[str], empty: str = "none") -> str:
    if not items:
        return empty
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


_SYMBOL_ROWS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        (
            "input_projection",
            "up_projection",
            "gate_projection",
            "down_projection",
            "output_projection",
        ),
        r"W_{\mathrm{in}}, W_{\mathrm{up}}, W_{\mathrm{gate}}, W_{\mathrm{down}}, W_{\mathrm{out}}",
        "Weight matrices (usually written W)",
    ),
    (("output_bias",), r"b_{\mathrm{out}}", "Optional output bias vector"),
    (("normalization_scale",), r"\gamma \text{ or } g", "Learned RMSNorm gain"),
    (("residual_stream",), r"h_k", "Activation vector carried across blocks"),
    (("weight_gradient",), r"\partial L / \partial W", "Gradient with respect to a weight matrix"),
    (
        ("first_moment", "second_moment"),
        r"m,\; v",
        "AdamW running direction and squared-size averages",
    ),
    (("learning_rate",), r"\eta", "Optimizer step size"),
    (("weight_decay",), r"\lambda", "Decoupled weight-decay rate"),
    (
        ("rms_epsilon", "optimizer_epsilon"),
        r"\varepsilon_{\mathrm{rms}},\; \varepsilon",
        "Small stabilizers added before dividing",
    ),
    (
        ("batch_size", "model_width", "intermediate_width", "block_count"),
        r"B,\; D,\; F,\; K",
        "Batch size, residual width, block inner width and block count",
    ),
    (("loss",), r"L", "Scalar training loss"),
)


_LOOP_COUNTERS: tuple[str, ...] = ("batch_index", "output_row", "shared_index")


def _check_loop_counters(normative: dict[str, object]) -> None:
    """Validate glossary loop-counter examples against VOCAB-001 identifier_rules."""
    rules = normative.get("identifier_rules")
    if not isinstance(rules, list) or not all(isinstance(item, str) for item in rules):
        raise ValueError(f"{_VOCAB} does not list identifier_rules")
    joined = "\n".join(rules)
    if "single-character" not in joined.lower():
        raise ValueError(f"{_VOCAB} identifier_rules does not state the single-character rule")
    missing = [name for name in _LOOP_COUNTERS if not re.search(rf"\b{re.escape(name)}\b", joined)]
    if missing:
        raise ValueError(
            f"{_VOCAB} identifier_rules does not name loop counter(s): {', '.join(missing)}"
        )
    forbidden = normative.get("known_forbidden_semantic_aliases")
    if isinstance(forbidden, list):
        clashes = [name for name in _LOOP_COUNTERS if name in forbidden]
        if clashes:
            raise ValueError(f"{_VOCAB} forbids glossary loop counter(s): {', '.join(clashes)}")


def _vocab_symbol_table(normative: dict[str, object]) -> str:
    """Validated Kamerton names to usual maths and code symbols table for glossary.html."""
    concepts = normative.get("semantic_concepts")
    if not isinstance(concepts, list):
        raise ValueError(f"{_VOCAB} does not list semantic concepts")
    _check_loop_counters(normative)
    known_stems: set[str] = set()
    for row in concepts:
        if isinstance(row, dict) and isinstance(row.get("stems"), list):
            known_stems.update(stem for stem in row["stems"] if isinstance(stem, str))
    rows_html: list[str] = []
    for stems, tex_symbol, meaning in _SYMBOL_ROWS:
        missing = [stem for stem in stems if stem not in known_stems]
        if missing:
            raise ValueError(f"{_VOCAB} does not define canonical stem(s): {', '.join(missing)}")
        names = ", ".join(f"<code>{html.escape(stem)}</code>" for stem in stems)
        rows_html.append(
            f'<tr><td>{names}</td><td><span class="tex">{tex_symbol}</span></td>'
            f"<td>{html.escape(meaning)}</td></tr>"
        )
    loop_names = ", ".join(f"<code>{html.escape(name)}</code>" for name in _LOOP_COUNTERS)
    rows_html.append(
        f"<tr><td>{loop_names}</td>"
        "<td><code>b</code>, <code>i</code>, <code>k</code></td>"
        "<td>Loop counters (single-character loop names are forbidden by VOCAB-001)</td></tr>"
    )
    return (
        '<section class="glossary-symbols">'
        '<h2 id="maths-symbols">Kamerton names and usual maths symbols</h2>'
        "<p>Kamerton spells every concept out in full words across all languages "
        "(<code>VOCAB-001</code>). This table maps our names to the short "
        "maths symbols and loop letters used in papers and textbooks.</p>"
        '<div class="table-wrap"><table>'
        '<thead><tr><th scope="col">Kamerton name</th>'
        '<th scope="col">Usual symbol</th>'
        '<th scope="col">Meaning</th></tr></thead>'
        f"<tbody>{''.join(rows_html)}</tbody></table></div></section>\n"
    )


def _vocabulary(root: Path) -> tuple[dict[str, object], str]:
    """Vocabulary rule counts, example stem and symbol-mapping HTML from VOCAB-001."""
    normative = json.loads((root / _VOCAB).read_bytes())["normative_value"]
    surfaces = normative["casing_surfaces"]
    if not isinstance(surfaces, list) or not surfaces or not isinstance(surfaces[0], dict):
        raise ValueError(f"{_VOCAB} does not list casing surfaces")
    facts: dict[str, object] = {
        "concept_count": int(normative["semantic_concept_count"]),
        "stem_count": int(normative["canonical_semantic_stem_count"]),
        "casing_surface_count": int(normative["casing_surface_count"]),
        "alias_count": int(normative["alias_count"]),
        "forbidden_alias_count": len(normative["known_forbidden_semantic_aliases"]),
        "example_stem": str(surfaces[0]["example"]),
    }
    return facts, _vocab_symbol_table(normative)


def _optimizer_state(root: Path) -> dict[str, int]:
    """The 8-bit optimizer-state layout the pages describe, from OPT-STATE-001."""
    normative = json.loads((root / _OPT_STATE).read_bytes())["normative_value"]
    codec = normative["codec_format_layer_all_producers_and_consumers"]
    threshold = re.search(r"element_count at least (\d+)", codec["eligibility"])
    if threshold is None:
        raise ValueError(f"{_OPT_STATE} does not state the 8-bit eligibility threshold")
    return {
        "block_size": int(codec["block_layout"]["block_size"]),
        "q8_threshold": int(threshold.group(1)),
        "q8_codes": 1 << _Q8_BITS,
    }


def _route_groups(root: Path, catalog: EngineCatalog) -> dict[str, int]:
    """Engines by the devices their benchmark routes run on."""
    devices: dict[str, set[str]] = {profile.identity: set() for profile in catalog.engines}
    for row in route_records(root):
        devices.setdefault(row["engine_id"], set()).add(row["device"])
    return {
        "both": sum(found == {"CPU", "GPU"} for found in devices.values()),
        "gpu_only": sum(found == {"GPU"} for found in devices.values()),
        "cpu_only": sum(found == {"CPU"} for found in devices.values()),
        "none": sum(not found for found in devices.values()),
        "benchmark_routes": len(route_records(root)),
    }


def _preview_status_clause(engines: Sequence[EngineProfile]) -> str:
    if not engines:
        raise ValueError("engine catalog must list at least one engine")
    invalid = [
        f"{profile.identity}={profile.status!r}"
        for profile in engines
        if profile.status not in _ALLOWED_ENGINE_STATUSES
    ]
    if invalid:
        raise ValueError("unknown engine registry status: " + ", ".join(invalid))
    total_engines = len(engines)
    preview_count = sum(profile.status == "preview" for profile in engines)
    if preview_count == total_engines:
        return f"All {total_engines} engines are registered previews."
    if preview_count == 0:
        return f"All {total_engines} registered engines are accepted."
    if preview_count == 1:
        return f"One of the {total_engines} engines is a registered preview."
    return (
        f"{count_word(preview_count).capitalize()} of the {total_engines} engines "
        "are registered previews."
    )


def _project(root: Path, catalog: EngineCatalog) -> dict[str, object]:
    engines = catalog.engines
    active_families = {profile.family for profile in engines}
    ordered_families = [family for family in catalog.family_order if family in active_families]
    educational = [
        profile.display_name for profile in engines if profile.lineage_group == "educational"
    ]
    optimized = [
        profile.display_name for profile in engines if profile.lineage_group == "optimized-native"
    ]
    cpu_only_ids = [
        f"`{profile.identity}`"
        for profile in engines
        if {route["device"] for route in profile.routes} == {"CPU"}
    ]
    muon = [
        profile.display_name
        for profile in engines
        if any(name.startswith(_MUON) for name in profile.optional_optimizers)
    ]
    muon_variants = sorted(
        {
            name
            for profile in engines
            for name in profile.optional_optimizers
            if name.startswith(_MUON)
        }
    )
    educational_clause = (
        f"Plain teaching builds: {_join_words(educational)}."
        if educational
        else "No educational engine ships in this release."
    )
    optimized_clause = (
        f"Hand-tuned fast builds: {_join_words(optimized)}."
        if optimized
        else "Optimized engines come in later releases."
    )
    side_by_side_clause = (
        "Read an educational engine and an optimized partner side by side to see what speed "
        "costs in code."
        if educational and optimized
        else "Once optimized engines arrive in later releases, reading the two side by side "
        "shows what speed costs in code."
    )
    return {
        "engine_count": len(engines),
        "family_count": len(active_families),
        "family_list": _join_words(ordered_families),
        "educational_engine_count": len(educational),
        "educational_engine_list": _join_words(educational, "no educational engine yet"),
        "educational_engines_clause": educational_clause,
        "optimized_engine_count": len(optimized),
        "optimized_engine_list": _join_words(optimized, "no optimized engine yet"),
        "optimized_engines_clause": optimized_clause,
        "side_by_side_clause": side_by_side_clause,
        "preview_status_clause": _preview_status_clause(engines),
        "cpu_only_engine_list": ", ".join(cpu_only_ids) if cpu_only_ids else "none",
        "routes": _route_groups(root, catalog),
        "muon_engines": muon,
        "muon_engine_count": len(muon),
        "muon_engine_list": " and ".join(muon) if muon else "no engine yet",
        "muon_variants": muon_variants,
        "muon_variant_count": len(muon_variants),
        "dtypes": list(implemented_compute_dtypes(root)),
    }


_FAMILY_MARKS = {
    ".NET": "C#",
    "C++": "C++",
    "Julia": "Jl",
    "Mojo": "Mo",
    "Python": "Py",
    "Rust": "Rs",
}


def engine_strip(catalog: EngineCatalog) -> str:
    """One chip per registered engine, coloured by language family, in registry order."""
    chips = []
    for profile in catalog.engines:
        colour = catalog.family_order.index(profile.family) % len(_FAMILY_MARKS) + 1
        variant = profile.display_name.removeprefix(profile.family).strip() or profile.family
        mark = _FAMILY_MARKS.get(profile.family, profile.family[:2])
        chips.append(
            f'<a class="engine-chip" href="{engine_slug(profile.identity)}.html" '
            f'style="--c: var(--viz-{colour})"><span class="engine-dot" aria-hidden="true">'
            f"{html.escape(mark)}</span><span><b>{html.escape(profile.family)}</b>"
            f'<span class="fw">{html.escape(variant[:1].upper() + variant[1:])}</span></span></a>'
        )
    return '<div class="engine-strip">' + "".join(chips) + "</div>"


def fact_input_paths(root: Path) -> tuple[Path, ...]:
    """Files the facts and bundled data read beyond the base reader settings."""
    return (
        *toolchain_input_paths(root),
        *gpu_input_paths(root),
        *hardware_input_paths(root),
        *concept_input_paths(root),
        *architecture_input_paths(root),
        *measurement_input_paths(root),
        *machine_limits_input_paths(root),
        *tolerance_input_paths(root),
        root / EXAMPLES,
        root / STORY,
        root / _OPT_STATE,
        root / _VOCAB,
    )


def fact_table(root: Path, catalog: EngineCatalog) -> dict[str, object]:
    """Every fact a page may name, by key, including flat Markdown template tokens."""
    flat: dict[str, object] = {
        **template_tokens(root, len(catalog.engines)),
        **engine_catalog_tokens(catalog),
    }
    project = _project(root, catalog)
    vocab_facts, vocab_symbols = _vocabulary(root)
    story = story_facts(root)
    return {
        **flat,
        "arch": architecture_facts(root),
        "meas": measurement_facts(root),
        "machine_limits": machine_limits_facts(root, catalog),
        "tol": tolerance_facts(root),
        "kp": project,
        "tool": toolchain_facts(root),
        "nf": number_format_facts(implemented_compute_dtypes(root)),
        "story": story,
        "concept": concept_facts(root, catalog, story),
        "gpu": gpu_facts(root),
        "opt": _optimizer_state(root),
        "vocab": vocab_facts,
        "vocab_symbol_table": vocab_symbols,
        "engine_strip": engine_strip(catalog),
    }
