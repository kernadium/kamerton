"""Fail-closed route inventory and calibration view checks for the documentation site."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.facts.spec_views import (
    calibration_tokens,
    declared_routes,
    implemented_compute_dtypes,
    spec_input_paths,
)
from kamerton_quality.docs_site.labs import declarations
from kamerton_quality.docs_site.pages import Engine

_ROOT = Path(__file__).resolve().parents[5]
_EXPECTED_ENGINE_COUNT = 13


def _copy_spec_inputs(destination_root: Path) -> None:
    for spec_path in spec_input_paths(_ROOT):
        relative = spec_path.relative_to(_ROOT)
        target = destination_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(spec_path, target)


def _assert_device_matches_fields(engine_id: str, entry: dict[str, str]) -> None:
    device = entry["device"]
    assert device in {"CPU", "GPU"}, (engine_id, entry)
    target_id = entry.get("target_id", "").lower()
    if target_id in {"cpu", "gpu"}:
        assert target_id == device.lower(), (engine_id, entry)
    device_id = entry.get("device_id", "").lower()
    if device_id in {"cpu", "host_cpu"}:
        assert device == "CPU", (engine_id, entry)
    elif device_id.startswith(("gfx", "hip_gpu")):
        assert device == "GPU", (engine_id, entry)


def test_should_populate_consistent_routes_for_every_engine_when_declarations_are_built() -> None:
    # Given: the live repository engine registry, package layouts and benchmark route names.
    # When: declarations builds the route inventory for every engine.
    payload = declarations(_ROOT)
    rows = cast(list[dict[str, object]], payload["engines"])
    by_engine = {
        cast(str, row["engine_id"]): cast(list[dict[str, str]], row["routes"]) for row in rows
    }
    # Then: all registered engines emit consistent CPU/GPU routes, including all three Julia routes.
    assert len(rows) == _EXPECTED_ENGINE_COUNT
    for engine_id, route_list in by_engine.items():
        assert route_list, engine_id
        for entry in route_list:
            assert entry and "backend_id" in entry and "device" in entry
            _assert_device_matches_fields(engine_id, entry)
    assert by_engine["rust_burn"] == [
        {"backend_id": "burn_flex", "device": "CPU", "target_id": "cpu"},
        {"backend_id": "burn_rocm", "device": "GPU", "target_id": "gpu"},
    ]
    assert by_engine["rust_cubecl"] == [
        {"backend_id": "cubecl_hip", "device": "GPU", "target_id": "gpu"}
    ]
    assert by_engine["rust_educational"] == [
        {"backend_id": "cpu_scalar", "device": "CPU", "target_id": "cpu"}
    ]
    assert by_engine["rust_optimized"] == [
        {"backend_id": "cpu_native", "device": "CPU", "target_id": "cpu"}
    ]
    assert by_engine["dotnet_educational"] == [
        {
            "backend_id": "cpu_scalar",
            "provider_id": "project_owned_scalar",
            "device": "CPU",
            "target_id": "cpu",
        }
    ]
    assert by_engine["dotnet_optimized"] == [
        {
            "backend_id": "cpu_simd",
            "provider_id": "project_owned_simd",
            "device": "CPU",
            "target_id": "cpu",
        }
    ]
    julia_by_provider = {
        entry["provider_id"]: (entry["backend_id"], entry["device"], entry["target_id"])
        for entry in by_engine["julia"]
    }
    assert julia_by_provider == {
        "julia_project_owned_blas": ("cpu_blas", "CPU", "native"),
        "reactant_project_owned_optimizer": ("reactant_xla", "GPU", "gpu"),
        "reactant_project_owned_cpu_optimizer": ("reactant_xla", "CPU", "cpu"),
    }
    assert payload["implemented_compute_dtypes"] == ["bf16", "fp32"]
    profiles = cast(list[dict[str, object]], payload["network_profiles"])
    assert [(item["network_id"], item["parameter_count"]) for item in profiles] == [
        ("network_1", 8_473_600),
        ("network_2", 75_535_872),
    ]


@pytest.mark.parametrize(
    ("layout_route", "benchmark_routes", "pattern"),
    [
        pytest.param(
            {"backend_id": "sample_backend", "device_id": "cuda0"},
            [{"engine_id": "sample_engine", "backend_id": "sample_backend", "device": "GPU"}],
            "unrecognized route device_id",
            id="unrecognized-device-id",
        ),
        pytest.param(
            {"backend_id": "sample_backend", "target_id": "tpu"},
            [{"engine_id": "sample_engine", "backend_id": "sample_backend", "device": "GPU"}],
            "unrecognized route target_id",
            id="unrecognized-target-id",
        ),
        pytest.param(
            {"backend_id": "sample_backend", "target_id": "cpu", "device_id": "gfx1151"},
            [{"engine_id": "sample_engine", "backend_id": "sample_backend", "device": "GPU"}],
            "contradictory route",
            id="contradictory-target-and-device",
        ),
        pytest.param(
            {"backend_id": "shared_backend", "provider_id": "provider_one"},
            [
                {"engine_id": "sample_engine", "backend_id": "shared_backend", "device": "CPU"},
                {"engine_id": "sample_engine", "backend_id": "shared_backend", "device": "GPU"},
            ],
            "cannot unambiguously classify device",
            id="ambiguous-multidevice-fallback",
        ),
    ],
)
def test_should_refuse_unclassifiable_layout_routes_when_declared_routes_runs(
    tmp_path: Path,
    layout_route: dict[str, str],
    benchmark_routes: list[dict[str, str]],
    pattern: str,
) -> None:
    # Given: a synthetic repo whose package layout contains an unclassifiable or conflicting route.
    (tmp_path / "spec").mkdir()
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "spec/sample-package-layout.json").write_text(
        json.dumps({"engines": [{"engine_id": "sample_engine", "routes": [layout_route]}]}),
        encoding="utf-8",
    )
    (tmp_path / "benchmarks/route-names.json").write_text(
        json.dumps(
            {
                "schema": "kamerton.route-names/v1",
                "family_order": ["Sample"],
                "routes": [
                    {**row, "family": "Sample", "name": "Sample engine"} for row in benchmark_routes
                ],
            }
        ),
        encoding="utf-8",
    )
    # When: declared_routes resolves the engine's routes.
    # Then: route classification fails closed rather than defaulting to CPU or dropping devices.
    with pytest.raises(ValueError, match=pattern):
        declared_routes(tmp_path, (Engine("sample_engine", "preview"),))


def test_should_refuse_unknown_engine_when_no_routes_are_declared(tmp_path: Path) -> None:
    # Given: a synthetic repo whose route files register one engine and omit another.
    (tmp_path / "spec").mkdir()
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks/route-names.json").write_text(
        json.dumps(
            {
                "schema": "kamerton.route-names/v1",
                "family_order": ["Sample"],
                "routes": [
                    {
                        "engine_id": "present_engine",
                        "backend_id": "cpu_scalar",
                        "family": "Sample",
                        "name": "Present engine",
                        "device": "CPU",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    # When: declared_routes resolves both engines.
    # Then: route assembly fails closed for the engine with zero declared routes.
    with pytest.raises(ValueError, match="no non-empty declared routes"):
        declared_routes(
            tmp_path,
            (Engine("present_engine", "preview"), Engine("unregistered_engine", "preview")),
        )


@pytest.mark.parametrize(
    ("source", "pattern"),
    [
        pytest.param("layout", "references unregistered engine", id="layout-unregistered"),
        pytest.param(
            "route_names", "route-names.json references unregistered engines", id="route-names"
        ),
    ],
)
def test_should_refuse_unregistered_engine_when_route_sources_drift(
    tmp_path: Path, source: str, pattern: str
) -> None:
    # Given: a layout or route-names file mentioning an engine absent from spec/engines.json.
    (tmp_path / "spec").mkdir()
    (tmp_path / "benchmarks").mkdir()
    layout_engines = [
        {"engine_id": "sample_engine", "routes": [{"backend_id": "cpu_scalar", "target_id": "cpu"}]}
    ]
    benchmark_routes = [
        {
            "engine_id": "sample_engine",
            "backend_id": "cpu_scalar",
            "family": "Sample",
            "name": "Sample engine",
            "device": "CPU",
        }
    ]
    if source == "layout":
        layout_engines.append(
            {
                "engine_id": "ghost_engine",
                "routes": [{"backend_id": "cpu_scalar", "target_id": "cpu"}],
            }
        )
    else:
        benchmark_routes.append(
            {
                "engine_id": "ghost_engine",
                "backend_id": "cpu_scalar",
                "family": "Sample",
                "name": "Ghost engine",
                "device": "CPU",
            }
        )
    (tmp_path / "spec/sample-package-layout.json").write_text(
        json.dumps({"engines": layout_engines}),
        encoding="utf-8",
    )
    (tmp_path / "benchmarks/route-names.json").write_text(
        json.dumps(
            {
                "schema": "kamerton.route-names/v1",
                "family_order": ["Sample"],
                "routes": benchmark_routes,
            }
        ),
        encoding="utf-8",
    )
    # When: declared_routes reconciles layouts and route-names against active engines.
    # Then: unregistered engine rows fail closed instead of being silently skipped.
    with pytest.raises(ValueError, match=pattern):
        declared_routes(tmp_path, (Engine("sample_engine", "preview"),))


@pytest.mark.parametrize(
    ("mutation", "pattern"),
    [
        pytest.param("missing_bool", "lacks boolean control_screen_met", id="missing-bool"),
        pytest.param("string_bool", "lacks boolean control_screen_met", id="string-bool"),
        pytest.param("extra_scenario", "scenario set mismatch", id="unexpected-scenario"),
        pytest.param("missing_scenario", "scenario set mismatch", id="missing-scenario"),
        pytest.param("dropped_row", "calibrated_inventory", id="dropped-single-row"),
        pytest.param("duplicate_row", "repeats row identity", id="duplicate-row"),
        pytest.param("unexpected_mode", "unexpected numeric mode", id="unexpected-mode"),
        pytest.param("duplicate_selector", "valid selector_fields", id="duplicate-selector-field"),
    ],
)
def test_should_refuse_malformed_calibration_data_when_calibration_tokens_runs(
    tmp_path: Path,
    mutation: str,
    pattern: str,
) -> None:
    # Given: a copy of the calibration spec mutated with a schema, mode or inventory drift.
    _copy_spec_inputs(tmp_path)
    calibration_path = tmp_path / "spec/assets/tolerance/calibration.json"
    document = json.loads(calibration_path.read_bytes())
    rows = cast(list[dict[str, object]], document["rows"])
    if mutation == "duplicate_selector":
        tol_path = tmp_path / "spec/decisions/TOL-001.json"
        tol_doc = json.loads(tol_path.read_bytes())
        tol_doc["normative_value"]["scope"]["selector_fields"] = [
            "roster_id",
            "roster_id",
            "numeric_mode",
        ]
        tol_path.write_text(json.dumps(tol_doc), encoding="utf-8")
    elif mutation == "missing_bool":
        rows[0].pop("control_screen_met")
    elif mutation == "string_bool":
        rows[0]["control_screen_met"] = "true"
    elif mutation == "extra_scenario":
        extra = json.loads(json.dumps(rows[0]))
        cast(list[object], extra["identity"])[1] = "9z"
        rows.append(extra)
    elif mutation == "missing_scenario":
        document["rows"] = [row for row in rows if cast(list[object], row["identity"])[1] != "1b"]
    elif mutation == "dropped_row":
        rows.pop(0)
    elif mutation == "duplicate_row":
        rows.append(json.loads(json.dumps(rows[0])))
    else:
        cast(list[object], rows[0]["identity"])[2] = "fp16"
    calibration_path.write_text(json.dumps(document), encoding="utf-8")
    # When: calibration_tokens builds the scenario counts and table.
    # Then: malformed or mismatched calibration rows fail closed with ValueError.
    with pytest.raises(ValueError, match=pattern):
        calibration_tokens(tmp_path)


def test_should_tally_bf16_and_fp32_calibration_counts_when_calibration_tokens_runs() -> None:
    # Given: the live repository TOL-001 policy and calibration registry.
    # When: calibration_tokens derives the scenario and mode counts.
    tokens = calibration_tokens(_ROOT)
    # Then: BF16-mode and FP32-mode checked and unchecked inventories match the registry.
    assert tokens["calibration_total"] == "801"
    assert tokens["calibration_met"] == "747"
    assert tokens["calibration_met_bf16"] == "63"
    assert tokens["calibration_met_fp32"] == "684"
    assert tokens["calibration_not_met"] == "54"
    assert tokens["calibration_1a_not_met"] == "7"
    assert tokens["calibration_1_adv_not_met"] == "0"
    assert tokens["calibration_fully_checked_bf16_scenarios"] == "1b, 1-adv, 2b and 3"
    assert tokens["calibration_unchecked_bf16_scenarios"] == "1a and 2a"
    assert tokens["fp32_checked_count"] == "37"
    assert tokens["fp32_not_checked_count"] == "11"
    assert tokens["fp32_total_count"] == "48"
    assert tokens["fp32_not_checked_scenarios"] == "2a and 3"


@pytest.mark.parametrize(
    ("ordered_values", "pattern"),
    [
        pytest.param([], "lacks non-empty ordered_values", id="empty-dtypes"),
        pytest.param(["bf16", "   "], "lacks non-empty ordered_values", id="blank-dtype"),
        pytest.param(["bf16", "bf16"], "repeats a dtype", id="duplicate-dtype"),
    ],
)
def test_should_refuse_malformed_protocol_dtypes_when_loading_implemented_compute_dtypes(
    tmp_path: Path, ordered_values: list[str], pattern: str
) -> None:
    # Given: a copy of PROTOCOL-001.json with an empty, blank or duplicate dtype_denominator list.
    _copy_spec_inputs(tmp_path)
    protocol_path = tmp_path / "spec/decisions/PROTOCOL-001.json"
    document = json.loads(protocol_path.read_bytes())
    document["normative_value"]["capabilities"]["dtype_denominator"]["ordered_values"] = (
        ordered_values
    )
    protocol_path.write_text(json.dumps(document), encoding="utf-8")
    # When: implemented_compute_dtypes loads the denominator list.
    # Then: malformed dtype denominators fail closed with ValueError.
    with pytest.raises(ValueError, match=pattern):
        implemented_compute_dtypes(tmp_path)


def test_should_document_override_switch_and_language_pin_files_when_install_page_builds() -> None:
    # Given: the live install documentation page rendered through the docs-site builder.
    # When: building install.html from repository facts and markdown.
    install_html = products(_ROOT)["install.html"].decode("utf-8")
    # Then: the continue switch and all four language pin-file overrides are documented accurately.
    for expected in (
        "--allow-tool-version-mismatch",
        "release_evidence: false",
        "global.json",
        "rollForward",
        "src/julia/Kamerton/Project.toml",
        "src/julia/Kamerton/environments/reactant/Project.toml",
        "src/julia/Kamerton/environments/quality/Project.toml",
        "src/rust/rust-toolchain.toml",
        "RUSTUP_TOOLCHAIN",
        "src/mojo/Makefile",
        "EXPECTED_MOJO_VERSION",
        "EXPECTED_MAX_VERSION",
    ):
        assert expected in install_html, expected
