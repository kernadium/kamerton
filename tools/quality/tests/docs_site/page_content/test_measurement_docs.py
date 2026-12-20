"""Completed-work training session, memory disclosure, and energy-scope docs checks."""

from __future__ import annotations

import json
import re
import shutil
import tomllib
from collections import defaultdict
from dataclasses import replace
from functools import cache
from pathlib import Path

import pytest
from kamerton_benchmark.preview.preview_limits import LIMIT_RULE
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.digit_scan import hand_typed
from kamerton_quality.docs_site.facts.engine_catalog import load_engine_catalog
from kamerton_quality.docs_site.facts.fact_sets import fact_table
from kamerton_quality.docs_site.facts.measurement_facts import (
    machine_limits_facts,
    measurement_facts,
)
from kamerton_quality.docs_site.pages import current_engines
from kamerton_quality.docs_site.results.ceiling_formatting import MACHINE_REFERENCES_NOTE
from kamerton_quality.docs_site.shell import strip_tags

_ROOT = Path(__file__).resolve().parents[5]
_CONTENT = _ROOT / "tools/docs-site/content"
_MEASUREMENT_SPEC_PATH = Path("spec/decisions/MEAS-001.json")
_VERBATIM_ENERGY_RULE = (
    "If an energy reading is added, it is read from the sensors around a RUN in the same session, "
    "with a longer RUN if the sensors need it; no separate mechanism."
)
_FORWARD_ENERGY_RULE = (
    "When energy is measured, it uses one separate sustained, untraced run of at least 60 s on "
    "mains power after each point's timed samples"
)
_VERBATIM_TRAIN_INPUT_CAP_DISCLOSURE = (
    "The training inputs are capped at 32 MB so that input data stays a small, known part of "
    "every engine's memory figure; even at the largest batch size this gives 245,760 different "
    "examples."
)
_REQUIRED_MEASURING_SPEED_FACTS: tuple[str, ...] = (
    "ordinary_train_session_completed_work_v1",
    "kamerton.train-sequence-control/v1",
    "ordinary_forward_session_completed_work_v1",
    _VERBATIM_TRAIN_INPUT_CAP_DISCLOSURE,
    "Calibration freezes W and N",
    "Calibration freezes W, the warm-up round count R_warm, and N",
    "Repeatability (training)",
    "Slow forward passes and skipped training (Clauses 4a and 4b)",
    "Outcomes, labels, and ranking",
    "separate untimed run after timing finishes",
    "report no finish-growth value",
    "10 s",
    "load_to_ready",
    "600 s",
    "900 s",
    "5,400 s",
    "FINISH",
    "scored_unqualified",
    "scored_outside_plan_limits",
    "unmeasurable_within_plan_limits",
    "The range is the spread within that one run. A rerun on another day can fall outside it.",
    "observed_range_over_median <= 0.10",
    "chip power (CPU + GPU + NPU), reported by the chip, smoothed over about 1 s",
    "./kamerton bench run-benchmark",
    "/proc/<pid>/clear_refs",
    "VmHWM",
    "/proc/<pid>/fdinfo",
    "drm-memory-*",
    "drm-client-id",
    "nominal 100 ms or shorter cooperative polling",
    "event-loop scheduling jitter",
    "reports the memory the process holds, including what its runtime keeps in a pool",
    "two separate figures and never summed",
    "Engine standalone startup",
    "Measured benchmark runs",
    "refuses any XLA GPU cell",
    "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=0",
    "XLA_PYTHON_CLIENT_PREALLOCATE=false",
    "XLA_PYTHON_CLIENT_MEM_FRACTION=0.25",
    "XLA_REACTANT_GPU_PREALLOCATE=false",
    "XLA_REACTANT_GPU_MEM_FRACTION=0.25",
    "PYTORCH_HIP_ALLOC_CONF",
    "does not apply in benchmark runs",
    _FORWARD_ENERGY_RULE,
    _VERBATIM_ENERGY_RULE,
)
_ENERGY_LINK_PAGES: tuple[str, ...] = (
    "how-we-benchmark-hardware.html",
    "decisions.html",
    "limitations.html",
    "faq.html",
)
_SESSION_BASIS_PAGES: tuple[str, ...] = (
    "measuring-speed.html",
    "method.html",
    "decisions.html",
    "verification.html",
    "results.html",
    "glossary.html",
)


def test_should_refuse_an_empty_compute_list_when_only_batch_one_is_registered(
    tmp_path: Path,
) -> None:
    # Given: genuine forward and training profiles, both too small to be compute points.
    profiles = tmp_path / "benchmarks/profiles"
    profiles.mkdir(parents=True)
    for name in ("network-2-batch1.json", "training-network-2-batch1-adamw32.json"):
        shutil.copy2(_ROOT / "benchmarks/profiles" / name, profiles / name)
    catalog = load_engine_catalog(_ROOT, current_engines(_ROOT))
    # When: the page derives its batch list from this smaller roster.
    # Then: it refuses instead of emitting an empty or invented batch list.
    with pytest.raises(ValueError, match="registered profiles select zero compute points"):
        machine_limits_facts(tmp_path, catalog)


def test_should_derive_measurement_interval_count_from_live_meas_spec_when_loaded() -> None:
    # Given: the live repository MEAS-001.json decision file (forward and training sessions).
    normative = json.loads((_ROOT / _MEASUREMENT_SPEC_PATH).read_bytes())["normative_value"]
    forward = normative["ordinary_forward_session_completed_work"]
    training = normative["ordinary_train_session_completed_work"]
    expected_count = forward["selected_sampling"]["interval_count"]
    expected_starts = forward["selected_sampling"]["starts_per_point"]
    expected_per_start = forward["selected_sampling"]["interval_schedule"][0]
    assert training["selected_sampling"]["interval_count"] == expected_count
    assert training["selected_sampling"]["starts_per_point"] == expected_starts
    # When: measurement_facts reads the scored start and interval counts.
    facts = measurement_facts(_ROOT)
    # Then: interval_count, starts_per_point, and intervals_per_start match live MEAS-001 exactly.
    assert facts == {
        "interval_count": expected_count,
        "starts_per_point": expected_starts,
        "intervals_per_start": expected_per_start,
    }


@pytest.mark.parametrize(
    ("mutation", "expected_match"),
    [
        pytest.param("nonpositive", "must be positive", id="nonpositive-interval"),
        pytest.param("mismatch", "does not match selected_precision.estimate_count", id="mismatch"),
        pytest.param(
            "train-mismatch",
            "training session selected_sampling.interval_count.*estimate_count",
            id="train-mismatch",
        ),
        pytest.param(
            "workload-mismatch",
            r"forward .* and training .* selected_sampling counts differ",
            id="workload-mismatch",
        ),
    ],
)
def test_should_refuse_inconsistent_meas_spec_when_interval_count_drifts(
    tmp_path: Path, mutation: str, expected_match: str
) -> None:
    # Given: a temporary copy of MEAS-001.json with a planted sampling/precision mismatch.
    target = tmp_path / _MEASUREMENT_SPEC_PATH
    target.parent.mkdir(parents=True)
    shutil.copy2(_ROOT / _MEASUREMENT_SPEC_PATH, target)
    document = json.loads(target.read_bytes())
    normative = document["normative_value"]
    forward = normative["ordinary_forward_session_completed_work"]
    training = normative["ordinary_train_session_completed_work"]
    if mutation == "nonpositive":
        forward["selected_sampling"]["interval_count"] = 0
        forward["selected_precision"]["estimate_count"] = 0
    elif mutation == "mismatch":
        forward["selected_precision"]["estimate_count"] += 1
    elif mutation == "train-mismatch":
        training["selected_precision"]["estimate_count"] += 1
    else:
        training["selected_sampling"]["interval_count"] = 6
        training["selected_sampling"]["interval_schedule"] = [2, 2, 2]
        training["selected_precision"]["estimate_count"] = 6
    target.write_text(json.dumps(document), encoding="utf-8")
    # When: measurement_facts validates the mutated MEAS-001 spec.
    # Then: it fails closed with an explicit diagnostic naming the drift.
    with pytest.raises(ValueError, match=expected_match):
        measurement_facts(tmp_path)


def test_should_keep_generated_overview_pages_clean_and_install_flagged_when_scanned() -> None:
    # Given: generated overview/FAQ pages and install.md (whose runtime memory defaults are not
    # yet generated from engine sources, so its prose percentages stay un-spelled digits).
    clean_sources = (
        (_CONTENT / "faq.md", True),
        (_CONTENT / "pages/how-we-benchmark-hardware.html", False),
        (_CONTENT / "pages/method.html", False),
    )
    install_source = (_CONTENT / "install.md").read_text(encoding="utf-8")
    # When: each page source is scanned for bare hand-typed digits and spelled-out session counts.
    # Then: generated overview/FAQ pages stay clean and source interval_count from MEAS-001 while
    # install.md honestly reports its digits.
    for path, is_markdown in clean_sources:
        raw_source = path.read_text(encoding="utf-8")
        assert hand_typed(raw_source, markdown=is_markdown) == [], path.name
        assert "{{fact:meas.interval_count|count_word}}" in raw_source, path.name
        assert re.search(r"\beight\b", raw_source, flags=re.IGNORECASE) is None, path.name
    assert hand_typed(install_source, markdown=True)
    assert "90%" in install_source and "75%" in install_source
    assert "ninety percent" not in install_source and "three-quarters" not in install_source


def _normalized_text(payload: bytes) -> str:
    return " ".join(strip_tags(payload.decode("utf-8")).split())


@cache
def _live_products() -> dict[str, bytes]:
    return products(_ROOT)


def test_should_generate_cpu_only_engine_list_from_active_catalog_when_routes_change() -> None:
    # Given: synthetic catalogs built from independent explicit route tuples (CPU-only, mixed
    # CPU+GPU, and GPU-only) without copying fact_sets' filter rule.
    catalog = load_engine_catalog(_ROOT, current_engines(_ROOT))
    template = catalog.engines[0]
    cpu_alpha = replace(
        template,
        identity="synthetic_cpu_alpha",
        routes=({"backend_id": "cpu_scalar", "device": "CPU", "target_id": "cpu"},),
    )
    mixed_engine = replace(
        template,
        identity="synthetic_cpu_gpu",
        routes=(
            {"backend_id": "cpu_ref", "device": "CPU", "target_id": "cpu"},
            {"backend_id": "gpu_hip", "device": "GPU", "target_id": "gpu"},
        ),
    )
    gpu_only = replace(
        template,
        identity="synthetic_gpu_only",
        routes=({"backend_id": "gpu_hip", "device": "GPU", "target_id": "gpu"},),
    )
    cpu_beta = replace(
        template,
        identity="synthetic_cpu_beta",
        routes=({"backend_id": "cpu_simd", "device": "CPU", "target_id": "cpu"},),
    )
    mixed_catalog = replace(catalog, engines=(cpu_alpha, mixed_engine, gpu_only, cpu_beta))
    gpu_capable_catalog = replace(catalog, engines=(mixed_engine, gpu_only))
    # When: fact_table builds project facts for both synthetic catalogs.
    mixed_kp = fact_table(_ROOT, mixed_catalog)["kp"]
    gpu_only_kp = fact_table(_ROOT, gpu_capable_catalog)["kp"]
    # Then: only engines whose routes are exclusively CPU appear, in catalog order, or "none".
    assert isinstance(mixed_kp, dict)
    assert isinstance(gpu_only_kp, dict)
    assert mixed_kp["cpu_only_engine_list"] == "`synthetic_cpu_alpha`, `synthetic_cpu_beta`"
    assert gpu_only_kp["cpu_only_engine_list"] == "none"


def _route_names_cpu_only_engines() -> list[str]:
    engines = json.loads((_ROOT / "spec/engines.json").read_bytes())["engines"]
    routes = json.loads((_ROOT / "benchmarks/route-names.json").read_bytes())["routes"]
    devices_by_engine: dict[str, set[str]] = defaultdict(set)
    for row in routes:
        devices_by_engine[row["engine_id"]].add(row["device"])
    return [
        entry["engine_id"]
        for entry in engines
        if devices_by_engine.get(entry["engine_id"]) == {"CPU"}
    ]


def test_should_publish_completed_work_training_memory_and_energy_disclosures_when_built() -> None:
    # Given: the live repository built through the production docs builder.
    expected_cpu_only_phrase = f"CPU-only engines ({', '.join(_route_names_cpu_only_engines())})"
    built = _live_products()
    manifest = json.loads(built["build-manifest.json"])
    measuring_plain = _normalized_text(built["measuring-speed.html"])
    install_plain = _normalized_text(built["install.html"])
    results_plain = _normalized_text(built["results.html"])
    verification_plain = _normalized_text(built["verification.html"])
    limitations_plain = _normalized_text(built["limitations.html"])
    hardware_plain = _normalized_text(built["how-we-benchmark-hardware.html"])
    lab_html = built["lab-measurement.html"].decode("utf-8")
    lab_scripts = "\n".join(
        payload.decode("utf-8")
        for name, payload in built.items()
        if name.startswith("assets/") and name.endswith(".js")
    )
    # When: rendered measurement, install, results, hardware, and lab pages are inspected.
    # Then: per-workload timing, memory-pool defaults, CPU-only engines, and energy links hold.
    assert "spec/decisions/MEAS-001.json" in manifest["inputs"]
    assert "src/julia/Kamerton/environments/reactant/Manifest.toml" in manifest["inputs"]
    assert "Returning soon" not in measuring_plain
    for forbidden in ("Current gate status", "pending verification", "gate environment policy"):
        assert forbidden not in measuring_plain, forbidden
    for expected in _REQUIRED_MEASURING_SPEED_FACTS:
        assert expected in measuring_plain, expected
    for expected in (
        "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=0",
        "XLA_PYTHON_CLIENT_MEM_FRACTION=0.25",
        "XLA_REACTANT_GPU_MEM_FRACTION=0.25",
        "does not apply in benchmark runs",
        expected_cpu_only_phrase,
    ):
        assert expected in install_plain, expected
        assert expected in measuring_plain, expected
    assert (
        "score external elapsed_ns / completed_work by the median of the starts' medians, "
        "report load_to_ready and preparation_to_ready separately, and retain every attempt "
        "across all four outcomes" in results_plain
    )
    for expected in (
        "lie outside the measured RUN(N) window",
        "FINISH duration is recorded on every start",
        "Correctness binding, energy, and replay scope:",
        "refuses an XLA GPU cell without both",
    ):
        assert expected in verification_plain, expected
    assert "nominal 100 ms or shorter cooperative polling" in limitations_plain
    assert "event-loop scheduling jitter" in limitations_plain
    assert (
        "In the Rust Burn and Rust CubeCL engines on the GPU, we choose the kernel for the main "
        "BF16 matrix product ourselves instead of using the library's automatic choice."
        in limitations_plain
    )
    assert "KMP_AFFINITY=disabled" in limitations_plain
    assert (
        "Upfront memory reserves are turned off or capped first. The harness keeps the largest "
        "peak across all three starts (nine timed bursts)." in hardware_plain
    )
    assert "In those training runs, main memory is the highest peak" in hardware_plain
    for page_name in _ENERGY_LINK_PAGES:
        raw_html = built[page_name].decode("utf-8")
        plain = _normalized_text(built[page_name])
        assert 'href="measuring-speed.html#energy"' in raw_html, page_name
        assert _VERBATIM_ENERGY_RULE not in plain, page_name
    for page_name in _SESSION_BASIS_PAGES:
        plain = _normalized_text(built[page_name])
        assert "ordinary_train_session_completed_work_v1" in plain, page_name
    assert 'data-lab="eng-session"' in lab_html
    assert "ordinary_train_session_completed_work_v1" in lab_scripts
    assert "training reports finish-growth value" in lab_scripts


def _pinned_semver(relative_path: str, pattern: str) -> str:
    text = (_ROOT / relative_path).read_text(encoding="utf-8")
    match = re.search(pattern, text, re.MULTILINE)
    assert match is not None, relative_path
    version = match.group(1)
    assert re.fullmatch(r"\d+\.\d+\.\d+", version), version
    return version


def test_should_pin_reactant_autotune_and_telemetry_text_when_install_builds() -> None:
    # Given: independent Reactant/Reactant_jll pins and the live built install page.
    reactant_version = _pinned_semver(
        "src/julia/Kamerton/Project.toml", r'^Reactant\s*=\s*"=(\d+\.\d+\.\d+)"'
    )
    reactant_jll_version = tomllib.loads(
        (_ROOT / "src/julia/Kamerton/environments/reactant/Manifest.toml").read_text("utf-8")
    )["deps"]["Reactant_jll"][0]["version"]
    # When: rendered install.html plain text is inspected.
    install_plain = _normalized_text(_live_products()["install.html"])
    # Then: rendered text pins for Reactant_jll autotuning and telemetry boundaries hold.
    for expected in (
        f"Reactant.jl {reactant_version}",
        f"Reactant_jll {reactant_jll_version}",
        "autotuning switched off",
        "src/julia/Kamerton/src/reactant_backend.jl",
        "only passes your shell's values through",
        "sets DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE=true itself",
        "unconditionally forces both Modular switches",
    ):
        assert expected in install_plain, expected


def test_should_pin_iree_staging_readback_text_when_findings_builds() -> None:
    # Given: the live built findings page.
    # When: rendered findings.html plain text is inspected.
    findings_plain = _normalized_text(_live_products()["findings.html"])
    # Then: rendered text pins for the observed IREE staging-buffer readback finding hold.
    for expected in (
        "observed on IREE 3.13.0, ROCm 10.1.0, gfx1151",
        "DeviceArray.to_host()",
        "hipErrorHostMemoryAlreadyRegistered (712)",
        "read_device_array_to_host",
        "src/python/iree/src/kamerton_iree/_internal/iree_hal_api.py",
        "src/python/iree/tests/runtime/test_staging_host_read.py",
    ):
        assert expected in findings_plain, expected


def test_should_pin_comparison_plan_and_probe_status_text_when_hardware_pages_build() -> None:
    # Given: the live built comparing-machines and machine-limits pages.
    built = _live_products()
    # When: rendered plain text and energy link hrefs are inspected.
    comparing_plain = _normalized_text(built["comparing-machines.html"])
    comparing_html = built["comparing-machines.html"].decode("utf-8")
    machine_limits_plain = _normalized_text(built["machine-limits.html"])
    # Then: rendered text pins for within-machine MEAS-001 vs cross-machine plan and probes hold.
    assert "Returning soon" not in comparing_plain and "not decided yet" not in comparing_plain
    assert "still being built" not in machine_limits_plain
    assert "not on the main branch" not in machine_limits_plain
    assert "tools/test-harness/probes/hardware_limits/" in machine_limits_plain
    assert (
        "Kept results on the test machine run these probes and publish their measured references"
        in machine_limits_plain
    )
    assert LIMIT_RULE.removeprefix("- ") == MACHINE_REFERENCES_NOTE
    assert "proposal" not in MACHINE_REFERENCES_NOTE
    assert "proposal" not in machine_limits_plain.lower()
    assert "theoretical not measured" not in machine_limits_plain
    assert MACHINE_REFERENCES_NOTE in machine_limits_plain
    assert (
        "forward batches 256, 1024, 4096 and 16384 and training batch 16384" in machine_limits_plain
    )
    for forbidden in (
        "not built yet",
        "roof measurements",
        "still lie ahead",
        "How the roofs will be used",
        "We plan two",
        "Two views are planned",
        "Real roofs will be measured",
    ):
        assert forbidden not in machine_limits_plain, forbidden
    assert "nine unclosed roles" not in _normalized_text(built["limitations.html"])
    assert 'href="measuring-speed.html#energy"' in comparing_html
    for expected in (
        "describe comparison conventions outside MEAS-001",
        "Comparing across machines",
        "ordinary_train_session_completed_work_v1",
        "ordinary_forward_session_completed_work_v1",
        "publishable=false and refuses every bundle",
        "hardware-limit probes cover host CPU and AMD ROCm devices only",
    ):
        assert expected in comparing_plain, expected


def test_should_omit_internal_step_phrasing_when_placeholder_pages_are_read() -> None:
    # Given: the markdown and HTML page sources that previously carried plan notes.
    filenames = (
        "comparing-machines.md",
        "pages/watch-inference.html",
        "pages/watch-training.html",
    )
    # When: each page source is read.
    # Then: none contains internal "documentation step" phrasing.
    for filename in filenames:
        assert "documentation step" not in (_CONTENT / filename).read_text(encoding="utf-8")


def test_should_omit_removed_empty_pages_and_links_when_site_builds() -> None:
    # Given: the three empty pages removed from release documentation and the live built site.
    removed_files = ("code-size.html", "test-machine.html", "benchmark-results.html")
    removed_titles = (
        "How much code each engine needs",
        "The machine we test on",
        "Result charts",
    )
    built = _live_products()

    # When: inspecting built HTML outputs and the generated search data script.
    search_keys = [
        name for name in built if name.startswith("assets/data/search.") and name.endswith(".js")
    ]
    assert len(search_keys) == 1
    search_text = built[search_keys[0]].decode("utf-8")
    html_pages = {
        name: raw.decode("utf-8") for name, raw in built.items() if name.endswith(".html")
    }

    # Then: none of the removed pages is emitted, indexed in search, or linked from any built page.
    for filename, title in zip(removed_files, removed_titles, strict=True):
        assert filename not in built
        assert filename not in search_text
        assert title not in search_text
        for page_name, html_text in html_pages.items():
            assert f'href="{filename}"' not in html_text, f"{page_name} still links to {filename}"
    assert (
        '<p>Next: <a href="comparing-machines.html">comparing machines</a>.</p>'
        in html_pages["machine-limits.html"]
    )


def test_should_expand_live_pins_muon_and_batch_facts_when_included_and_concept_pages_build() -> (
    None
):
    # Given: independent live pins, network-2 batch64 profile, page sources, and built site.
    julia_version = _pinned_semver(
        "src/julia/Kamerton/Project.toml", r'^julia\s*=\s*"=(\d+\.\d+\.\d+)"'
    )
    iree_version = _pinned_semver(
        "requirements/python_iree-runtime.lock.txt", r"iree_base_compiler-(\d+\.\d+\.\d+)-"
    )
    rocm_version = _pinned_semver(
        "requirements/python_triton-rocm-runtime.lock.txt", r"^torch==[\d.]+\+rocm(\d+\.\d+\.\d+)"
    )
    profile = json.loads((_ROOT / "benchmarks/profiles/network-2-batch64.json").read_bytes())
    model_cfg = profile["model_configuration"]
    batch_size = int(profile["workload_configuration"]["batch_size"])
    per_row = int(model_cfg["block_count"]) * (
        3 * int(model_cfg["model_width"]) + 3 * int(model_cfg["intermediate_width"])
    )
    batch_total = batch_size * per_row
    numerics_source = (_CONTENT / "include/numerics.md").read_text(encoding="utf-8")
    optimizers_source = (_CONTENT / "include/optimizers.md").read_text(encoding="utf-8")
    findings_source = (_CONTENT / "findings.md").read_text(encoding="utf-8")
    ckpt_source = (_CONTENT / "pages/activation-checkpointing.html").read_text(encoding="utf-8")
    start_here_source = (_CONTENT / "pages/start-here.html").read_text(encoding="utf-8")
    learning_source = (_CONTENT / "learning.md").read_text(encoding="utf-8")
    built = _live_products()
    # When: rendered HTML pages are inspected against independent pins and profile arithmetic.
    findings_plain = _normalized_text(built["findings.html"])
    formats_plain = _normalized_text(built["number-formats.html"])
    optimizers_plain = _normalized_text(built["optimizers.html"])
    ckpt_plain = _normalized_text(built["activation-checkpointing.html"])
    start_here_plain = _normalized_text(built["start-here.html"])
    # Then: live tokens replace hardcoded versions/engine lists/spelled-out batch sizes cleanly.
    assert "{{fact:tool.julia}}" in findings_source
    assert f"Julia {julia_version}" not in findings_source
    assert f"On Julia {julia_version}" in findings_plain
    assert "{{fact:tool.iree}}" in numerics_source and "{{fact:tool.rocm}}" in numerics_source
    assert f"`{iree_version}`" not in numerics_source and f"`{rocm_version}`" not in numerics_source
    assert f"IREE {iree_version}" in formats_plain and f"ROCm {rocm_version}" in formats_plain
    assert "{{fact:kp.muon_engine_list}}" in optimizers_source
    assert ".NET educational engine" not in optimizers_source
    assert hand_typed(optimizers_source, markdown=True) == []
    assert ".NET educational" in optimizers_plain
    assert hand_typed(ckpt_source, markdown=False) == []
    assert "sixty-four" not in ckpt_source
    assert "{{fact:concept.net.network_2.example_batch_size|int}}" in ckpt_source
    assert f"At batch {batch_size}, that is {batch_total:,} values." in ckpt_plain
    assert f"({batch_total:,} values at batch {batch_size})." in ckpt_plain
    assert hand_typed(start_here_source, markdown=False) == []
    assert "What the probes recorded" not in start_here_plain
    assert "What building across chips, runtimes and tools showed" in start_here_plain
    assert "`60,000`" not in learning_source and "`10,000`" not in learning_source
