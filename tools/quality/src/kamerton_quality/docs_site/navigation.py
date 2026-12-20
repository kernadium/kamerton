"""The one table of contents: sidebar groups, their order and every page's place in them.

Every built page appears here exactly once and every entry here is built; the build stops on a
page without a place or a place without a page, so nothing is added or lost silently.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

# Sidebar groups in reading order, each with the icon drawn beside it.
GROUPS: tuple[tuple[str, str], ...] = (
    ("Start", "compass"),
    ("Learn", "network"),
    ("Numbers", "binary"),
    ("GPU and hardware", "cpu"),
    ("Engines", "boxes"),
    ("Verify and measure", "gauge"),
    ("Reference", "book"),
)


@dataclass(frozen=True)
class Place:
    slug: str
    group: str
    nav_title: str
    subgroup: str = ""


def _places(group: str, entries: Iterable[tuple[str, str] | tuple[str, str, str]]) -> list[Place]:
    return [Place(entry[0], group, entry[1], *entry[2:]) for entry in entries]


_FIXED_PLACES: tuple[Place, ...] = (
    *_places(
        "Start",
        (
            ("index", "Welcome"),
            ("start-here", "Start here"),
            ("how-to-read-this-project", "How to read this project"),
            ("method", "How Kamerton checks engines"),
            ("install", "Install"),
            ("start", "Run your first inference"),
        ),
    ),
    *_places(
        "Learn",
        (
            ("network-at-a-glance", "The network at a glance"),
            ("watch-inference", "Watch: inference"),
            ("how-one-block-works", "How one block works"),
            ("training-step", "One training step"),
            ("watch-training", "Watch: training"),
            ("photographic-memory", "Photographic Memory"),
            ("why-a-loss", "Why training needs a loss"),
            ("two-losses", "Why two losses, and how they differ"),
            ("adamw", "AdamW"),
            ("optimizers", "Muon and the optimizer family"),
            ("starting-weights", "Starting weights"),
            ("random-numbers", "Random numbers"),
            ("lab-random", "Random-number lab"),
            ("neuron-reset", "Neuron reset"),
            ("inference-vs-training", "Inference versus training"),
            ("what-backward-keeps", "What the backward pass keeps"),
            ("why-not-rebuild-backwards", "Why activations cannot be rebuilt backwards"),
            ("activation-checkpointing", "Activation checkpointing"),
            ("model-calculator", "Model calculator"),
            ("lab-trace", "Network and optimizer player"),
        ),
    ),
    *_places(
        "Numbers",
        (
            ("number-formats", "Number formats"),
            ("format-comparison", "Data types on one number line"),
            ("rounding", "Rounding"),
            ("lab-number", "Number-format lab"),
        ),
    ),
    *_places(
        "GPU and hardware",
        (
            ("gpu-basics", "How our kernels use the GPU"),
            ("tail-effect", "Rounds and the tail effect"),
            ("matrix-cores", "Matrix cores versus SIMD"),
            ("machine-limits", "The machine's limits"),
            ("lab-hardware", "Hardware lab"),
            ("findings", "What we found on real hardware"),
            ("how-we-benchmark-hardware", "How we benchmark hardware"),
            ("comparing-machines", "Comparing machines"),
        ),
    ),
    *_places(
        "Engines",
        (
            ("engines", "Choose an engine"),
            ("route-map", "How engines reach the hardware"),
            ("lab-inventory", "Route and evidence explorer"),
            ("engine-structure", "How the engine code is organized"),
        ),
    ),
    *_places(
        "Verify and measure",
        (
            ("tolerances", "Tolerances"),
            ("lab-tolerance", "Tolerance lab"),
            ("limitations", "What is verified, and known limits"),
            ("verification", "Verification and measurement scope"),
            ("measuring-speed", "How speed is measured"),
            ("lab-measurement", "Measurement lab"),
            ("results", "Results"),
            ("learning", "Explicit learning checks"),
            ("replay", "Saved tuning and replay"),
        ),
    ),
    *_places(
        "Reference",
        (
            ("decisions", "Decisions"),
            ("glossary", "Glossary"),
            ("faq", "Frequently asked questions"),
        ),
    ),
)


_ENGINES_AFTER = "lab-inventory"


def table_of_contents(engine_places: Iterable[Place]) -> tuple[Place, ...]:
    """The fixed places with the registry's engine pages after the engine explorer."""
    engines = tuple(engine_places)
    if any(place.group != "Engines" for place in engines):
        raise ValueError("an engine page must sit in the Engines group")
    places: list[Place] = []
    for place in _FIXED_PLACES:
        places.append(place)
        if place.slug == _ENGINES_AFTER:
            places.extend(engines)
    return tuple(places)


def check_table(table: tuple[Place, ...], slugs: Iterable[str]) -> None:
    """Every built page has exactly one place, and every place has a built page."""
    built = set(slugs)
    listed = [place.slug for place in table]
    if len(set(listed)) != len(listed):
        raise ValueError("the table of contents repeats a page")
    if {place.group for place in table} - {name for name, _ in GROUPS}:
        raise ValueError("the table of contents names an unknown group")
    missing = sorted(built - set(listed))
    unbuilt = sorted(set(listed) - built)
    if missing or unbuilt:
        raise ValueError(
            "table of contents and pages differ: unplaced "
            + ", ".join(missing or ["none"])
            + "; not built "
            + ", ".join(unbuilt or ["none"])
        )


def place_of_slug(slug: str) -> str:
    """The group of a page: its fixed place, or Engines for a registry-generated engine page."""
    for place in _FIXED_PLACES:
        if place.slug == slug:
            return place.group
    if slug.startswith("engine-"):
        return "Engines"
    raise ValueError("page has no place in the table of contents: " + slug)
