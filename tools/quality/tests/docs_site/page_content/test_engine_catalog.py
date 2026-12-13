"""Single-source engine catalog, settings-mutation and fail-closed lineage tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.facts.engine_catalog import catalog_input_paths, load_engine_catalog
from kamerton_quality.docs_site.facts.fact_sets import fact_input_paths
from kamerton_quality.docs_site.facts.spec_views import spec_input_paths
from kamerton_quality.docs_site.highlight import quoted_input_paths
from kamerton_quality.docs_site.node_tools import TOOLS_ROOT
from kamerton_quality.docs_site.pages import current_engines
from kamerton_quality.docs_site.render import render_markdown, strip_level_directives
from kamerton_quality.docs_site.shell import strip_tags

from tools.quality.tests.docs_site.code_examples_fixture import (
    filter_code_examples_file,
    stage_docs_test_tools,
)

_ROOT = Path(__file__).resolve().parents[5]
_LIVE_ENGINE_COUNT = 13
_REMOVED_ENGINE_COUNT = _LIVE_ENGINE_COUNT - 1
_ADDED_ENGINE_COUNT = _LIVE_ENGINE_COUNT + 1
_LIVE_PLAN_COUNT = 19
_NETWORK_1_PARAMS = 8_473_600
_NETWORK_2_PARAMS = 75_535_872
_TRAINING_PROFILES_PER_NETWORK = 4


def _copy_full_docs_repository(destination: Path) -> Path:
    shutil.copytree(_ROOT / "tools/docs-site", destination / "tools/docs-site")
    for name in ("LICENSE", "NOTICE"):
        shutil.copy2(_ROOT / name, destination / name)
    shutil.copytree(_ROOT / "requirements/docs-site", destination / "requirements/docs-site")
    locator = destination / TOOLS_ROOT
    locator.parent.mkdir(parents=True)
    locator.symlink_to((_ROOT / TOOLS_ROOT).readlink(), target_is_directory=True)
    stage_docs_test_tools(destination, _ROOT)
    paths = (
        _ROOT / "spec/engines.json",
        *spec_input_paths(_ROOT),
        *catalog_input_paths(_ROOT),
        *fact_input_paths(_ROOT),
        *quoted_input_paths(_ROOT),
        *sorted((_ROOT / "spec").glob("*-package-layout.json")),
    )
    for source in paths:
        target = destination / source.relative_to(_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return destination


def test_should_load_code_lineage_and_benchmarks_when_live_catalog_is_inspected() -> None:
    # Given: the live repository specs, benchmark plans, profiles and engine-lineage.json.
    engines = current_engines(_ROOT)
    # When: load_engine_catalog builds the catalog from the registered engines.
    catalog = load_engine_catalog(_ROOT, engines)
    by_id = {profile.identity: profile for profile in catalog.engines}
    networks = {summary.network_id: summary for summary in catalog.network_profiles}
    # Then: every code root, lineage track, optional optimizer, plan count and network matches.
    assert len(catalog.engines) == _LIVE_ENGINE_COUNT
    assert sum(len(profile.benchmark_plans) for profile in catalog.engines) == _LIVE_PLAN_COUNT
    expected_rows = {
        "cpp_hip": ("C++", "src/cpp/hip", "gpu-kernel", None),
        "cpp_kokkos": ("C++", "src/cpp/kokkos", "gpu-kernel", None),
        "dotnet_educational": (".NET", "src/dotnet/Kamerton.Educational", "educational", None),
        "dotnet_optimized": (
            ".NET",
            "src/dotnet/Kamerton.Optimized",
            "optimized-native",
            "dotnet_educational",
        ),
        "julia": ("Julia", "src/julia/Kamerton", "compiler-framework", None),
        "mojo": ("Mojo", "src/mojo", "compiler-framework", None),
        "python_iree": ("Python", "src/python/iree", "compiler-framework", "python_jax"),
        "python_jax": ("Python", "src/python/jax", "compiler-framework", None),
        "python_triton": ("Python", "src/python/triton", "gpu-kernel", None),
        "rust_burn": ("Rust", "src/rust/burn", "compiler-framework", None),
        "rust_cubecl": ("Rust", "src/rust/cubecl", "gpu-kernel", None),
        "rust_educational": ("Rust", "src/rust/educational", "educational", None),
        "rust_optimized": ("Rust", "src/rust/optimized", "optimized-native", "rust_educational"),
    }
    for engine_id, (family, code_root, group, parent) in expected_rows.items():
        profile = by_id[engine_id]
        assert (profile.family, profile.code_root, profile.lineage_group, profile.derived_from) == (
            family,
            code_root,
            group,
            parent,
        )
    assert by_id["dotnet_educational"].optional_optimizers == (
        "muon_hybrid32",
        "muon_hybrid_blockwise8bit",
    )
    assert by_id["python_jax"].tuning_roots == ("jax-autotune",)
    assert by_id["rust_burn"].tuning_roots == ()
    assert networks["network_1"].parameter_count == _NETWORK_1_PARAMS
    assert networks["network_1"].training_profile_count == _TRAINING_PROFILES_PER_NETWORK
    assert networks["network_2"].parameter_count == _NETWORK_2_PARAMS
    assert networks["network_2"].training_profile_count == _TRAINING_PROFILES_PER_NETWORK


def test_should_show_all_three_forward_plans_when_loading_the_julia_catalog() -> None:
    # Given: the registered shipping engines and public catalog.
    catalog = load_engine_catalog(_ROOT, current_engines(_ROOT))
    # When: select the public Julia profile.
    profile = next(engine for engine in catalog.engines if engine.identity == "julia")
    expected = {
        ("cpu_blas", "cpu", "julia_project_owned_blas"),
        ("reactant_xla", "cpu", "reactant_project_owned_cpu_optimizer"),
        ("reactant_xla", "gfx1151", "reactant_project_owned_optimizer"),
    }
    # Then: each distinct backend, provider and device has its own plan, and the unified engine name
    # stays family-scoped without route-only execution-mode labels.
    assert profile.display_name == "Julia"
    names = {engine.identity: engine.display_name for engine in catalog.engines}
    assert names["python_jax"] == "Python JAX"
    assert names["python_iree"] == "Python IREE"
    assert names["rust_burn"] == "Rust Burn"
    assert names["mojo"] == "Mojo MAX"
    assert len(profile.routes) == len(profile.benchmark_plans) == len(expected)
    routes = {(row["backend_id"], row["device_id"], row["provider_id"]) for row in profile.routes}
    plans = {
        (plan.backend_id, plan.device_id, plan.provider_id) for plan in profile.benchmark_plans
    }
    assert routes == expected
    assert plans == expected


def _remove_engine_from_settings(root: Path, removed: str) -> None:
    engines_path = root / "spec/engines.json"
    registry = json.loads(engines_path.read_bytes())
    registry["engines"] = [row for row in registry["engines"] if row["engine_id"] != removed]
    engines_path.write_text(json.dumps(registry), encoding="utf-8")
    for layout_path in sorted((root / "spec").glob("*-package-layout.json")):
        layout = json.loads(layout_path.read_bytes())
        layout["engines"] = [row for row in layout["engines"] if row["engine_id"] != removed]
        layout_path.write_text(json.dumps(layout), encoding="utf-8")
    routes_path = root / "benchmarks/route-names.json"
    routes_doc = json.loads(routes_path.read_bytes())
    routes_doc["routes"] = [row for row in routes_doc["routes"] if row["engine_id"] != removed]
    routes_path.write_text(json.dumps(routes_doc), encoding="utf-8")
    definition_path = root / "benchmarks/benchmark-definition.json"
    definition = json.loads(definition_path.read_bytes())
    definition["timing_plans"] = [
        entry
        for entry in definition["timing_plans"]
        if json.loads((root / entry["path"]).read_bytes())
        .get("requested_execution", {})
        .get("engine_id")
        != removed
    ]
    definition_path.write_text(json.dumps(definition), encoding="utf-8")
    lineage_path = root / "tools/docs-site/data/engine-lineage.json"
    lineage = json.loads(lineage_path.read_bytes())
    lineage["engines"].pop(removed)
    lineage_path.write_text(json.dumps(lineage), encoding="utf-8")
    filter_code_examples_file(root, lineage["engines"])


def test_should_update_generated_sections_without_page_edits_when_engine_is_removed(
    tmp_path: Path,
) -> None:
    # Given: a complete copy of the docs settings with cpp_kokkos removed from settings only.
    root = _copy_full_docs_repository(tmp_path / "repo")
    _remove_engine_from_settings(root, "cpp_kokkos")
    # When: the site builds with zero edits to Markdown pages or templates.
    built = products(root)
    manifest = json.loads(built["build-manifest.json"])
    prefix = 'window.KAMERTON.data["declarations.json"] = '
    script = next(
        payload.decode("utf-8")
        for path, payload in built.items()
        if path.startswith("assets/data/") and payload.decode("utf-8").startswith(prefix)
    )
    declarations = json.loads(script.removeprefix(prefix).rstrip().removesuffix(";"))
    engines_html = built["engines.html"].decode("utf-8")
    index_html = built["index.html"].decode("utf-8")
    limitations_html = built["limitations.html"].decode("utf-8")
    # Then: cpp_kokkos vanishes from generated pages, tables, plans and manifest counts.
    assert manifest["engine_count"] == _REMOVED_ENGINE_COUNT
    assert "engine-cpp-kokkos.html" not in built
    assert "engine-cpp-hip.html" in built
    assert "cpp_kokkos" not in engines_html
    assert "cpp_kokkos" not in limitations_html
    assert "cpp-kokkos-forward-session" not in engines_html
    assert f"{_REMOVED_ENGINE_COUNT} engines" in engines_html
    assert f"{_REMOVED_ENGINE_COUNT} engines" in index_html
    assert "18 forward-session timing plans" in engines_html
    assert "cpp_kokkos" not in {row["engine_id"] for row in declarations["engines"]}


def _register_synthetic_zig_engine(root: Path) -> None:
    engines_path = root / "spec/engines.json"
    registry = json.loads(engines_path.read_bytes())
    registry["engines"].append(
        {
            "engine_id": "zig_scalar",
            "status": "preview",
            "documentation": {"hardware": "src/zig/scalar/README.md"},
        }
    )
    engines_path.write_text(json.dumps(registry), encoding="utf-8")
    gates_path = root / "spec/quality-gates.json"
    gates = json.loads(gates_path.read_bytes())
    gates["components"].append(
        {"component_id": "zig_scalar", "kind": "compiled", "path": "src/zig/scalar"}
    )
    gates_path.write_text(json.dumps(gates), encoding="utf-8")
    routes_path = root / "benchmarks/route-names.json"
    routes = json.loads(routes_path.read_bytes())
    routes["family_order"].append("Zig")
    routes["routes"].append(
        {
            "engine_id": "zig_scalar",
            "backend_id": "cpu_scalar",
            "family": "Zig",
            "name": "Zig scalar",
            "device": "CPU",
        }
    )
    routes_path.write_text(json.dumps(routes), encoding="utf-8")
    plan_relative = "benchmarks/plans/zig-scalar-forward-session.json"
    (root / plan_relative).write_text(
        json.dumps(
            {
                "schema": "kamerton.forward-session-settings/v1",
                "plan_id": "zig-scalar-forward-session",
                "requested_execution": {
                    "engine_id": "zig_scalar",
                    "backend_id": "cpu_scalar",
                    "provider_id": "project_owned_zig",
                    "target_id": "cpu",
                    "device_id": "host_cpu",
                    "configuration_id": "zig_scalar_cpu_bf16",
                    "compute_dtype": "bf16",
                    "storage_dtype": "bf16",
                },
                "workload_case": {"roster_id": "2a", "numeric_mode": "bf16"},
            }
        ),
        encoding="utf-8",
    )
    definition_path = root / "benchmarks/benchmark-definition.json"
    definition = json.loads(definition_path.read_bytes())
    definition["timing_plans"].append({"path": plan_relative, "sha256": "0" * 64})
    definition_path.write_text(json.dumps(definition), encoding="utf-8")
    lineage_path = root / "tools/docs-site/data/engine-lineage.json"
    lineage = json.loads(lineage_path.read_bytes())
    lineage["engines"]["zig_scalar"] = {
        "lineage_group": "educational",
        "derived_from": None,
        "guided_summary": "Readable Zig CPU engine for step-by-step inspection.",
        "expert_summary": "Scalar Zig CPU reference route implementing GRAPH-001.",
        "optional_optimizers": [],
        "source_notes": ["Synthetic CPU route (`src/zig/scalar/README.md`)."],
    }
    lineage_path.write_text(json.dumps(lineage), encoding="utf-8")


def test_should_add_new_engine_everywhere_without_page_edits_when_settings_register_it(
    tmp_path: Path,
) -> None:
    # Given: a copy of the docs settings adding a synthetic zig_scalar engine in settings only.
    root = _copy_full_docs_repository(tmp_path / "repo")
    _register_synthetic_zig_engine(root)
    # When: the site builds with zero edits to any Markdown page or HTML template.
    built = products(root)
    manifest = json.loads(built["build-manifest.json"])
    zig_page = built["engine-zig-scalar.html"].decode("utf-8")
    engines_html = built["engines.html"].decode("utf-8")
    limitations_html = built["limitations.html"].decode("utf-8")
    # Then: zig_scalar appears across its own page, lineage, code, benchmark and device tables.
    assert manifest["engine_count"] == _ADDED_ENGINE_COUNT
    zig_plain = strip_tags(zig_page)
    for expected in (
        "src/zig/scalar",
        "src/zig/scalar/README.md",
        "zig-scalar-forward-session",
        "Readable Zig CPU engine",
        "Scalar Zig CPU reference route",
    ):
        assert expected in zig_plain, expected
    for expected in (
        f"{_ADDED_ENGINE_COUNT} engines",
        "7 language families",
        "20 forward-session timing plans",
        "engine-zig-scalar.html",
        "zig-scalar-forward-session",
    ):
        assert expected in engines_html, expected
    assert "engine-zig-scalar.html" in limitations_html


def _mutate_lineage(entries: dict[str, dict[str, object]], mutation: str) -> None:
    if mutation == "missing_lineage":
        entries.pop("cpp_hip")
    elif mutation == "extra_lineage":
        entries["phantom_engine"] = dict(entries["cpp_hip"])
    elif mutation == "unknown_group":
        entries["cpp_hip"]["lineage_group"] = "nonexistent-track"
    elif mutation == "self_derived":
        entries["cpp_hip"]["derived_from"] = "cpp_hip"
    elif mutation == "missing_derived":
        entries["cpp_hip"]["derived_from"] = "absent_engine"
    elif mutation == "derived_cycle":
        entries["cpp_hip"]["derived_from"] = "cpp_kokkos"
        entries["cpp_kokkos"]["derived_from"] = "cpp_hip"
    elif mutation == "empty_summary":
        entries["cpp_hip"]["guided_summary"] = ""
    elif mutation == "blank_summary":
        entries["cpp_hip"]["guided_summary"] = "   "
    elif mutation == "empty_source_notes":
        entries["cpp_hip"]["source_notes"] = []
    else:
        entries["cpp_hip"]["optional_optimizers"] = ["sgd_unknown"]


def _mutate_benchmark_or_registry(root: Path, mutation: str) -> None:
    if mutation == "missing_doc":
        path = root / "spec/engines.json"
        document = json.loads(path.read_bytes())
        document["engines"][0]["documentation"].pop("hardware")
    elif mutation == "duplicate_component":
        path = root / "spec/quality-gates.json"
        document = json.loads(path.read_bytes())
        document["components"].append(dict(document["components"][0]))
    elif mutation == "duplicate_plan_path":
        path = root / "benchmarks/benchmark-definition.json"
        document = json.loads(path.read_bytes())
        document["timing_plans"].append(dict(document["timing_plans"][0]))
    elif mutation == "duplicate_plan_id":
        path = root / "benchmarks/plans/cpp-kokkos-forward-session.json"
        document = json.loads(path.read_bytes())
        document["plan_id"] = "cpp-hip-forward-session"
    elif mutation == "duplicate_batch_size":
        path = root / "benchmarks/profiles/network-1-batch16.json"
        document = json.loads(path.read_bytes())
        document["workload_configuration"]["batch_size"] = 1
    elif mutation == "unregistered_plan":
        path = root / "benchmarks/plans/cpp-hip-forward-session.json"
        document = json.loads(path.read_bytes())
        document["requested_execution"]["engine_id"] = "phantom_engine"
    else:
        path = root / "benchmarks/tuning-choice-roots.json"
        document = json.loads(path.read_bytes())
        document["routes"][0]["engine_id"] = "phantom_engine"
    path.write_text(json.dumps(document), encoding="utf-8")


@pytest.mark.parametrize(
    ("mutation", "pattern"),
    [
        pytest.param("missing_lineage", "differs from spec/engines.json", id="missing-lineage"),
        pytest.param("extra_lineage", "differs from spec/engines.json", id="extra-lineage"),
        pytest.param("unknown_group", "unknown lineage_group", id="unknown-group"),
        pytest.param("self_derived", "invalid derived_from", id="self-derived"),
        pytest.param("missing_derived", "invalid derived_from", id="missing-derived"),
        pytest.param("derived_cycle", "derived_from cycle", id="two-node-derived-cycle"),
        pytest.param("empty_summary", "missing string field guided_summary", id="empty-summary"),
        pytest.param("blank_summary", "missing string field guided_summary", id="blank-summary"),
        pytest.param("empty_source_notes", "source_notes", id="empty-source-notes"),
        pytest.param("unknown_optimizer", "unknown optional optimizer", id="unknown-optimizer"),
    ],
)
def test_should_refuse_invalid_lineage_settings_when_catalog_loads(
    tmp_path: Path, mutation: str, pattern: str
) -> None:
    # Given: a copy of repository settings with one malformed lineage entry.
    root = _copy_full_docs_repository(tmp_path / "repo")
    lineage_path = root / "tools/docs-site/data/engine-lineage.json"
    lineage = json.loads(lineage_path.read_bytes())
    _mutate_lineage(cast(dict[str, dict[str, object]], lineage["engines"]), mutation)
    lineage_path.write_text(json.dumps(lineage), encoding="utf-8")
    # When: load_engine_catalog validates the mutated lineage data.
    # Then: every lineage drift, cycle or blank field fails closed with ValueError.
    with pytest.raises(ValueError, match=pattern):
        load_engine_catalog(root, current_engines(root))


@pytest.mark.parametrize(
    ("mutation", "pattern"),
    [
        pytest.param("missing_doc", "documentation.hardware", id="missing-documentation-path"),
        pytest.param("duplicate_component", "repeats component_id", id="duplicate-component-id"),
        pytest.param("duplicate_plan_path", "repeats timing plan path", id="duplicate-plan-path"),
        pytest.param("duplicate_plan_id", "repeats plan_id", id="duplicate-plan-id"),
        pytest.param("duplicate_batch_size", "duplicate batch_size", id="duplicate-batch-size"),
        pytest.param(
            "unregistered_plan", "references unregistered engine", id="unregistered-timing-plan"
        ),
        pytest.param(
            "unregistered_tuning",
            "tuning-choice-roots.json references unregistered engine",
            id="unregistered-tuning-root",
        ),
    ],
)
def test_should_refuse_invalid_registry_or_benchmark_settings_when_catalog_loads(
    tmp_path: Path, mutation: str, pattern: str
) -> None:
    # Given: a copy of repository settings with one duplicate or unregistered benchmark entry.
    root = _copy_full_docs_repository(tmp_path / "repo")
    _mutate_benchmark_or_registry(root, mutation)
    # When: load_engine_catalog validates the mutated registry and benchmark files.
    # Then: duplicate IDs, duplicate batch sizes and unregistered engines fail closed.
    with pytest.raises(ValueError, match=pattern):
        load_engine_catalog(root, current_engines(root))


@pytest.mark.parametrize(
    ("markdown", "pattern"),
    [
        pytest.param(":::guided\nunclosed", "unclosed explanation level block", id="unclosed"),
        pytest.param(":::guided\n:::expert\nnested\n:::\n:::", "nested explanation", id="nested"),
        pytest.param(":::unknown\ntext\n:::", "unknown documentation block", id="unknown"),
        pytest.param(":::\n", "unexpected closing", id="stray-close"),
    ],
)
def test_should_refuse_malformed_level_directives_when_rendering_markdown(
    markdown: str, pattern: str
) -> None:
    # Given: Markdown containing malformed or unknown explanation-level block fences.
    # When: render_markdown parses the document.
    # Then: malformed directives fail closed, while valid blocks still escape raw HTML.
    with pytest.raises(ValueError, match=pattern):
        render_markdown(markdown)
    rendered, _ = render_markdown(":::guided\n<script>alert(1)</script>\n:::\n")
    assert 'data-level="simple"' in rendered
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered


def test_should_obey_commonmark_fences_and_strip_level_markers_when_rendering() -> None:
    # Given: inline backticks, 4-space indented code, 4-backtick and tilde fences around directives.
    inline_then_block = "```foo``` inline\n:::guided\nhello\n:::\n"
    indented_then_block = "    ```\n:::guided\nhello\n:::\n"
    indented_directive = "    :::guided\n"
    four_tick = "````md\n```sh\n:::guided\n```\n````\n"
    tilde_wrap = "~~~md\n```\n:::guided\n```\n~~~\n"
    # When: render_markdown and strip_level_directives process each CommonMark shape.
    inline_html, _ = render_markdown(inline_then_block)
    indented_html, _ = render_markdown(indented_then_block)
    indented_dir_html, _ = render_markdown(indented_directive)
    four_tick_html, _ = render_markdown(four_tick)
    tilde_html, _ = render_markdown(tilde_wrap)
    stripped = strip_level_directives(":::guided\nAlpha\n:::\n\n:::expert\nBeta\n:::\n")
    # Then: directives parse after inline/indented code, fenced blocks stay literal, markers strip.
    assert '<div class="level-block" data-level="simple"><p>hello</p>\n</div>' in inline_html
    assert ":::guided" not in inline_html
    assert '<div class="level-block" data-level="simple"><p>hello</p>\n</div>' in indented_html
    assert "<pre><code>:::guided\n</code></pre>" in indented_dir_html
    assert ":::guided" in four_tick_html and "data-level=" not in four_tick_html
    assert ":::guided" in tilde_html and "data-level=" not in tilde_html
    assert stripped == "Alpha\n\nBeta" and ":::" not in stripped
