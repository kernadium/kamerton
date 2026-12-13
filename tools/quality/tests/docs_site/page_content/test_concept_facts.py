"""Spec-derived concept facts and interactive concept-figure checks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.digit_scan import hand_typed
from kamerton_quality.docs_site.facts.concept_facts import concept_facts
from kamerton_quality.docs_site.facts.engine_catalog import load_engine_catalog
from kamerton_quality.docs_site.pages import current_engines
from kamerton_quality.docs_site.shell import strip_tags

_ROOT = Path(__file__).resolve().parents[5]
_CONCEPT_PAGES: tuple[tuple[str, str], ...] = (
    ("why-a-loss", "concept-loss-cancel"),
    ("two-losses", "concept-two-losses"),
    ("what-backward-keeps", "concept-backward-cache"),
    ("why-not-rebuild-backwards", "concept-irreversible"),
    ("activation-checkpointing", "concept-checkpointing"),
)
_EXPECTED_CONCEPT_FIGURES = tuple(f"{figure}.js" for _, figure in _CONCEPT_PAGES)
_LOSS_COUNT = 2
_APPLY_COUNT = 4
_SCENARIO_2A_BLOCKS = 3
_SCENARIO_2B_OUTPUT_WIDTH = 63
_SCENARIO_2B_MODEL_WIDTH = 64
_SCENARIO_1A_PARAMS = 73_728
_SCENARIO_DROPPED_DIMS = 170 - 64
_NET1_DROPPED_DIMS = 1376 - 512
_NET2_BLOCKS = 16
_NET2_DROPPED_DIMS = 2048 - 768
_BF16_DROPPED_BITS = 16
_BF16_COLLAPSED_PATTERNS = 1 << _BF16_DROPPED_BITS
_MIN_P001_RATIO = 50.0
_SILU_MIN_SPLIT = -1.5
_TINY_ENGINE_CACHE_TOTAL = 28
_TOY_TRADE_MSE = 0.72
_P001_CE_GRAD_MAG = 0.99
_P001_MSE_GRAD_MAG = 0.019602


def test_should_derive_exact_scenario_and_math_facts_when_concept_facts_loads() -> None:
    # Given: the live repository specs and unified engine catalog.
    catalog = load_engine_catalog(_ROOT, current_engines(_ROOT))
    # When: concept_facts computes the numbers for the five concept pages.
    facts = concept_facts(_ROOT, catalog)
    scenarios = cast(dict[str, dict[str, object]], facts["scen"])
    loss = cast(dict[str, object], facts["loss"])
    cache = cast(dict[str, int], facts["cache"])
    probs = cast(dict[str, dict[str, float]], loss["probs"])
    nets = cast(dict[str, dict[str, object]], facts["net"])
    irrev = cast(dict[str, object], facts["irrev"])
    # Then: SCEN-001 scenarios, probability gradients, network caches and SiLU roots match exactly.
    assert facts["loss_count"] == _LOSS_COUNT
    assert facts["apply_count"] == _APPLY_COUNT
    assert scenarios["1a"]["loss_identity"] == "mean_squared_error"
    assert scenarios["1a"]["output_bias"] == "true"
    assert scenarios["2a"]["block_count"] == _SCENARIO_2A_BLOCKS
    assert scenarios["2a"]["output_bias"] == "false"
    assert scenarios["2b"]["output_width"] == _SCENARIO_2B_OUTPUT_WIDTH
    assert (
        scenarios["2b"]["output_matrix_elements"]
        == _SCENARIO_2B_OUTPUT_WIDTH * _SCENARIO_2B_MODEL_WIDTH
    )
    assert scenarios["3"]["loss_identity"] == "softmax_cross_entropy"
    assert scenarios["3"]["optimizer_variant"] == "hybrid_blockwise_adamw8bit"
    assert scenarios["1a"]["dropped_dimensions"] == _SCENARIO_DROPPED_DIMS
    assert scenarios["1a"]["parameter_count"] == _SCENARIO_1A_PARAMS
    assert loss["toy_err_sum"] == 0.0
    assert loss["toy_mse"] == 1.0
    assert loss["toy_trade_mse"] == _TOY_TRADE_MSE
    assert cache["tiny_engine_total"] == _TINY_ENGINE_CACHE_TOTAL
    assert probs["p001"]["ce_grad_mag"] == _P001_CE_GRAD_MAG
    assert probs["p001"]["mse_grad_mag"] == _P001_MSE_GRAD_MAG
    assert probs["p001"]["grad_ratio"] > _MIN_P001_RATIO
    assert nets["network_1"]["dropped_dimensions"] == _NET1_DROPPED_DIMS
    assert nets["network_2"]["dropped_dimensions"] == _NET2_DROPPED_DIMS
    assert nets["network_2"]["blocks"] == _NET2_BLOCKS
    assert irrev["bf16_dropped_bits"] == _BF16_DROPPED_BITS
    assert irrev["bf16_collapsed_patterns"] == _BF16_COLLAPSED_PATTERNS
    left_x = cast(float, irrev["silu_pair_left_x"])
    right_x = cast(float, irrev["silu_pair_right_x"])
    pair_y = cast(float, irrev["silu_pair_y"])
    assert left_x < _SILU_MIN_SPLIT < right_x < 0.0
    assert abs(left_x / (1.0 + math.exp(-left_x)) - pair_y) <= math.ulp(pair_y)
    assert right_x / (1.0 + math.exp(-right_x)) == pair_y


def test_should_keep_all_concept_figure_scripts_offline_when_inspected() -> None:
    # Given: the five concept-page figure modules under tools/docs-site/assets/figures/.
    figures_dir = _ROOT / "tools/docs-site/assets/figures"
    # When: their sources are inspected.
    # Then: every module exists, exports a default mount function, and never fetches.
    for filename in _EXPECTED_CONCEPT_FIGURES:
        source = (figures_dir / filename).read_text(encoding="utf-8")
        assert "export default function mount(" in source
        assert "fetch(" not in source


def test_should_build_all_five_concept_pages_without_typed_numbers_when_site_renders() -> None:
    # Given: the live repository with the five guided-and-reference concept pages.
    pages_dir = _ROOT / "tools/docs-site/content/pages"
    # When: each page source is scanned for typed numbers and the full site is built.
    for slug, _figure in _CONCEPT_PAGES:
        source = (pages_dir / f"{slug}.html").read_text(encoding="utf-8")
        assert hand_typed(source) == [], slug
    built = products(_ROOT)
    # Then: every concept page renders both reading levels, its figure mount and key invariants.
    for slug, figure in _CONCEPT_PAGES:
        page_html = built[f"{slug}.html"].decode("utf-8")
        assert 'data-level="simple"' in page_html, slug
        assert 'data-level="expert"' in page_html, slug
        assert f'data-figure="{figure}"' in page_html, slug
    checkpoint_plain = strip_tags(built["activation-checkpointing.html"].decode("utf-8")).lower()
    assert "no kamerton engine uses activation checkpointing to save memory." in checkpoint_plain
    assert "future work" not in checkpoint_plain
    assert "full_graph_rematerialization_not_backward_from_cache" in checkpoint_plain
    assert "fused or recompiled replay" in checkpoint_plain
    assert "agreed design" not in checkpoint_plain
    assert "not reversible" in checkpoint_plain
    assert "single undivided residual stream" in checkpoint_plain
    backward_plain = strip_tags(built["what-backward-keeps.html"].decode("utf-8"))
    assert "softmax_probability" in backward_plain
    assert "next_residual_stream" in backward_plain
    assert "mean_square" in backward_plain
    assert "Rust CubeCL" in backward_plain
    assert "Four native caches" in backward_plain
    assert "all three Julia routes" in backward_plain
    assert "[B, D] and [B, O]" in backward_plain
    assert "verified against" not in backward_plain.lower()
    assert "full_graph_rematerialization_not_backward_from_cache" in backward_plain
    assert "agreed design" not in backward_plain.lower()
    loss_plain = strip_tags(built["why-a-loss.html"].decode("utf-8"))
    assert "0.72" in loss_plain
    assert "defines what counts as better" in loss_plain.lower()
    assert "vector-Jacobian products" in loss_plain
    assert "requires one scalar root" not in loss_plain
    irrev_plain = strip_tags(built["why-not-rebuild-backwards.html"].decode("utf-8"))
    assert "about 65,536" in irrev_plain
    assert "most layers cannot be run backwards" in irrev_plain
    assert "injective on its inputs" in irrev_plain
    assert "bijective" not in irrev_plain
    assert "golden test scenarios" in irrev_plain
    assert "full_graph_rematerialization_not_backward_from_cache" in irrev_plain
    assert "agreed design" not in irrev_plain.lower()
    block_plain = strip_tags(built["how-one-block-works.html"].decode("utf-8"))
    assert "rounded and stored once" in block_plain
    assert "can learn a gentle adjustment" in block_plain
    hw_plain = strip_tags(built["how-we-benchmark-hardware.html"].decode("utf-8"))
    assert "is held to the exact same checks" in hw_plain
    two_losses_plain = strip_tags(built["two-losses.html"].decode("utf-8"))
    assert "Every golden case uses a batch" in two_losses_plain


def test_should_disclose_sampled_gpu_memory_and_runtime_pool_inclusion_when_checking_docs() -> None:
    # Given: the live repository docs describing ordinary_train_session_completed_work_v1 memory
    docs_root = _ROOT / "tools/docs-site/content"

    # When: reading decisions.md, results.md, verification.md, and measuring-speed.md
    decisions = (docs_root / "decisions.md").read_text(encoding="utf-8")
    results = (docs_root / "results.md").read_text(encoding="utf-8")
    verification = (docs_root / "verification.md").read_text(encoding="utf-8")
    measuring_speed = (docs_root / "measuring-speed.md").read_text(encoding="utf-8")

    # Then: every doc states GPU memory is sampled and includes runtime/allocator pool memory,
    # enforces both XLA preallocation flags in measured runs, and links per-engine pool details.
    for text in (decisions, verification):
        assert "/proc/<pid>/fdinfo" in text
        assert "drm-client-id" in text
        assert "sampled" in text
        assert "transient spikes between polls" in text
        assert "includes runtime/allocator pool memory" in text
        assert "/proc/<pid>/clear_refs" in text
        assert "VmHWM" in text
        assert "XLA_PYTHON_CLIENT_PREALLOCATE=false" in text
        assert "XLA_REACTANT_GPU_PREALLOCATE=false" in text
        assert "refuses an XLA GPU cell without both" in text
    assert "measuring-speed.html#per-engine-runtime-memory-pool-settings" in verification
    for engine_id in (
        "`mojo`",
        "`python_jax`",
        "`julia` (Reactant ROCm)",
        "`python_triton`",
        "`python_iree`",
        "`rust_cubecl`",
        "`rust_burn`",
    ):
        assert engine_id in measuring_speed, engine_id
    assert "refuses any XLA GPU cell" in measuring_speed
    assert "sampled per-process GPU memory including runtime/allocator pool memory" in results
