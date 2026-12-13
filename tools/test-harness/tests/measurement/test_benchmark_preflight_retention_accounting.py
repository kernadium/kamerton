"""Capture/preflight retention parity; synthetic fixtures are never numerical evidence."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import pytest
from benchmark_measurement_support import (
    create_measurement_repository,
    synthetic_qualification,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement.measurement_inputs import retain_route_inputs
from kamerton_benchmark.measurement.measurement_scenario_inputs import preflight_route_inputs
from kamerton_benchmark.measurement.measurement_work import StorageContext, preflight_measurement
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.runtime.route_inputs import BINARY_REPLAY_SCOPE
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.store import FileStore


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param("build", id="identity-only-build"),
        pytest.param("binary_runtime", id="identity-only-runtime"),
        pytest.param("parsed_runtime", id="genuinely-retained-over-budget"),
    ],
)
def test_should_account_only_captured_payloads_when_preflighting_adaptive_build(
    tmp_path: Path,
    kind: str,
) -> None:
    # Given: a route declaring a large binary identity or a genuinely replayed runtime payload.
    fake = create_measurement_repository(tmp_path)
    plan = load_plan(fake.root, fake.plan)
    cell = plan.cells[0]
    declaration = copy.deepcopy(require_object(cell.route_binding, "route"))
    reference: JsonObject = {
        "path": "build/large-engine.bin",
        "byte_count": 256 << 20,
        "sha256": "a" * 64,
    }
    if kind == "binary_runtime":
        reference["role"] = "binary_identity"
    require_array(
        declaration["build_outputs" if kind == "build" else "runtime_inputs"], "inputs"
    ).append(reference)
    cell = replace(cell, route_binding=declaration)
    store = FileStore(fake.root / "build/retention-accounting-state")
    try:
        # When: ordinary preflight selects the same payload set as route capture.
        if kind == "parsed_runtime":
            with pytest.raises(BenchmarkError) as caught:
                preflight_measurement(fake.root, plan, cell, store)
            # Then: actual retained bytes still obey the unchanged 128 MiB evidence cap.
            assert caught.value.code == "BENCH_ARTIFACT_BUDGET"
        else:
            assert preflight_measurement(fake.root, plan, cell, store) == []
    finally:
        store.close()


@pytest.mark.parametrize(
    "qualified",
    [
        pytest.param(False, id="unqualified-route"),
        pytest.param(True, id="synthetic-qualification-records"),
    ],
)
def test_should_match_actual_retained_path_identities_when_preflight_accounts_route_inputs(
    tmp_path: Path, qualified: bool
) -> None:
    # Given: ordinary route metadata; synthetic qualification judgments are never real evidence.
    fake = create_measurement_repository(tmp_path)
    plan = load_plan(fake.root, fake.plan)
    cell = plan.cells[0]
    declaration = copy.deepcopy(require_object(cell.route_binding, "route"))
    scenario_inputs: list[JsonValue] = []
    if qualified:
        synthetic = synthetic_qualification(fake.root)
        declaration["qualification"] = synthetic["qualification"]
        cell = replace(
            cell, training_profile=require_object(synthetic["training_profile"], "profile")
        )
        scenario_inputs = require_array(
            synthetic["qualification_scenario_inputs"], "scenario inputs"
        )
    profile = require_object(cell.training_profile, "profile")
    # Duplicate identities are captured once even if they are also runtime inputs.
    require_array(declaration["runtime_inputs"], "runtime").append(profile)
    binding: JsonObject = {
        **declaration,
        "engine_id": cell.engine_id,
        "training_profile": profile,
        "qualification_scenario_inputs": scenario_inputs,
        "layout": {"path": "spec/dotnet-package-layout.json"},
        "build_configuration": {},
        "binary_input_replay_scope": BINARY_REPLAY_SCOPE,
    }
    store = FileStore(fake.root / "build/capture-preflight-census")
    try:
        bundle = store.create_directory(Path("bundle"))
        # When: preflight selects identities and actual capture writes its unchanged replay closure.
        expected = preflight_route_inputs(fake.root, cell, declaration)
        retain_route_inputs(fake.root, StorageContext(store, bundle), binding)
        actual = [
            file_record(bundle / "route-inputs", path)
            for path in sorted((bundle / "route-inputs").rglob("*"))
            if path.is_file()
        ]
        # Then: all bytes/files match, including the profile, selected scenario and four specs.
        assert actual == expected
        assert len({str(row["path"]) for row in expected}) == len(expected)
        assert {
            "spec/engines.json",
            "spec/quality-gates.json",
            "spec/decisions/MEAS-001.json",
            "spec/dotnet-package-layout.json",
            str(profile["path"]),
        } <= {str(row["path"]) for row in expected}
        assert {str(require_object(row, "scenario")["path"]) for row in scenario_inputs} <= {
            str(row["path"]) for row in expected
        }
    finally:
        store.close()
