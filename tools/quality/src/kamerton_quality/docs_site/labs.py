"""Educational interaction inventory and bounded local page construction."""

import html
from dataclasses import dataclass
from pathlib import Path

from .facts.engine_catalog import EngineCatalog, load_engine_catalog
from .facts.spec_views import implemented_compute_dtypes
from .navigation import place_of_slug
from .pages import Page, current_engines


@dataclass(frozen=True)
class Lab:
    identity: str
    title: str
    family: str


LABS = (
    Lab("num-count", "How many numbers fit?", "number"),
    Lab("num-range", "Finite ranges and tiny values", "number"),
    Lab("num-gap", "The gaps between adjacent values", "number"),
    Lab("num-plusone", "When adding one stops changing a value", "number"),
    Lab("num-steps", "Stored steps around a chosen number", "number"),
    Lab("num-try", "Round a number and inspect its bits", "number"),
    Lab("num-ftz", "Gradual underflow versus illustrative flushing", "number"),
    Lab("gpu-bits", "Storage width and rounding", "number"),
    Lab("nn-block", "One block, store by store", "trace"),
    Lab("nn-train", "Forward, loss, backward and update", "trace"),
    Lab("nn-adamw", "Optimizer state after an actual reference update", "trace"),
    Lab("explainer-training", "Play the training trace", "trace"),
    Lab("explainer-inference", "Play the forward-only trace", "trace"),
    Lab("op-walk", "Follow the weight updates", "trace"),
    Lab("op-batch", "Inspect a batch and its prediction", "trace"),
    Lab("op-family", "Compare explicit optimizer variants", "trace"),
    Lab("gpu-matrix", "Matrix tiles and their edges", "hardware"),
    Lab("gpu-tail", "Groups, waves and the tail", "hardware"),
    Lab("gpu-stall", "Useful lanes and incomplete groups", "hardware"),
    Lab("spec-hw-profile", "Supply a hardware assumption explicitly", "hardware"),
    Lab("spec-hw-roofline", "Explore a user-supplied roofline", "hardware"),
    Lab("spec-rng-demo", "Philox and full24 in the browser", "random"),
    Lab("spec-rng-pipeline", "Follow a counter through the generator", "random"),
    Lab("spec-init-signal", "Inspect actual reference starting weights", "random"),
    Lab("spec-tol-band", "Explore an illustrative absolute band", "tolerance"),
    Lab("spec-tol-gap", "Stored rounding distances", "tolerance"),
    Lab("eng-session", "Completed-work session timing", "measurement"),
    Lab("route-map", "Current declared routes, not hardware claims", "inventory"),
    Lab("engine-size", "Code-size evidence availability", "inventory"),
    Lab("eng-glossary", "Find a term in the current documentation", "inventory"),
    Lab("eng-results", "Result availability without invented timings", "inventory"),
)
_FAMILIES = {
    "number": (
        "Number-format experiments",
        "Inspect representable counts, ranges, midpoint rounding, bits and underflow.",
    ),
    "trace": (
        "Network and optimizer player",
        "Actual tiny canonical traces; fictional examples, not engine or learning qualification.",
    ),
    "hardware": (
        "GPU and hardware illustrations",
        "Hypothetical geometry and user-supplied assumptions, never retained measurements.",
    ),
    "random": (
        "Random numbers and initialization",
        "Exact counter-based words and current canonical starting-weight examples.",
    ),
    "tolerance": (
        "Rounding and tolerance illustrations",
        "User-selected teaching bands do not select or change engine tolerance limits.",
    ),
    "measurement": (
        "Measurement illustrations",
        "Synthetic user inputs illustrate completed-work session timing, "
        "never engine timing or publication.",
    ),
    "inventory": (
        "Engine and evidence explorer",
        "Current declarations and explicit unavailable states.",
    ),
}


def lab_pages() -> tuple[Page, ...]:
    pages: list[Page] = []
    for family, (title, summary) in _FAMILIES.items():
        body = (
            f"# {title}\n\n{summary}\n\n"
            + "All calculations here are scoped educational illustrations. "
            "They do not qualify a device, engine, model or result.\n"
        )
        pages.append(
            Page(
                "lab-" + family,
                title,
                place_of_slug("lab-" + family),
                summary,
                body,
                tuple(lab.identity for lab in LABS if lab.family == family),
            )
        )
    return tuple(pages)


def lab_markup(page: Page) -> str:
    by_identity = {lab.identity: lab for lab in LABS}
    sections: list[str] = []
    for identity in page.lab_ids:
        lab = by_identity[identity]
        sections.append(
            f'<section class="lab" data-lab="{lab.identity}" data-family="{lab.family}">'
            f'<h2 id="{lab.identity}">{html.escape(lab.title)}</h2>'
            '<div class="lab-controls" data-lab-controls></div>'
            '<div class="lab-output" data-lab-output aria-live="polite">'
            "Loading the declared educational example…</div></section>"
        )
    return "".join(sections)


def declarations(root: Path, catalog: EngineCatalog | None = None) -> dict[str, object]:
    resolved = catalog if catalog is not None else load_engine_catalog(root, current_engines(root))
    return {
        "schema": "kamerton.docs-declarations/v1",
        "basis": "current_source_declarations_not_runtime_qualification",
        "implemented_compute_dtypes": list(implemented_compute_dtypes(root)),
        "network_profiles": [
            {
                "network_id": summary.network_id,
                "block_count": summary.block_count,
                "input_width": summary.input_width,
                "model_width": summary.model_width,
                "intermediate_width": summary.intermediate_width,
                "output_width": summary.output_width,
                "output_bias": summary.output_bias,
                "parameter_count": summary.parameter_count,
                "batch_sizes": list(summary.batch_sizes),
            }
            for summary in resolved.network_profiles
        ],
        "engines": [
            {
                "engine_id": profile.identity,
                "status": profile.status,
                "family": profile.family,
                "name": profile.display_name,
                "code_root": profile.code_root,
                "readme": profile.readme_path,
                "lineage_group": profile.lineage_group,
                "benchmark_plans": [plan.plan_id for plan in profile.benchmark_plans],
                "routes": list(profile.routes),
                "timing": {"status": "not_measured"},
                "code_metrics": {"status": "not_measured"},
                "unavailable_reason": "current_qualified_evidence_not_loaded",
            }
            for profile in resolved.engines
        ],
    }
