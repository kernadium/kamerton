"""Adjacent refusal tests for the closed benchmark plan contract."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from benchmark_measurement_support import create_measurement_repository
from benchmark_support import create_fake_repository
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.models import load_plan


def test_should_reject_each_semantic_drift_when_closed_plan_is_loaded(tmp_path: Path) -> None:
    # Given: one valid plan and adjacent mutations of its identity, scope, and policy contract.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    original = load_json(fake.plan, "plan")
    cell = deepcopy(require_array(original["cells"], "cells")[0])
    cases: tuple[tuple[str, tuple[str | int, ...], JsonValue], ...] = (
        ("BENCH_PLAN_SCHEMA", ("schema",), "unsupported"),
        ("BENCH_PLAN_PUBLICATION", ("publication_eligible",), True),
        ("BENCH_RUN_MODE", ("run_mode",), "production"),
        ("BENCH_PLAN_KIND", ("report_kind",), "metrics"),
        ("BENCH_IDENTIFIER", ("plan_id",), "Not_Canonical"),
        ("BENCH_SESSION_POLICY", ("measurement_parameters", "sampling", "stable_ratio_max"), "NaN"),
        ("BENCH_PLAN_EMPTY", ("cells",), []),
        ("BENCH_CELL_ID", ("cells",), [cell, deepcopy(cell)]),
        (
            "BENCH_EXECUTION_IDENTITY",
            ("cells", 0, "requested_execution", "engine_id"),
            "different_engine",
        ),
        ("BENCH_MEAS_PHASE", ("cells", 0, "operation"), "capabilities"),
        ("BENCH_MEAS_PHASE", ("cells", 0, "phase_id"), "protocol_round_trip_diagnostic_v1"),
        ("BENCH_DECISION_DIGEST", ("decision_digests", "MEAS-001"), "invalid"),
        ("BENCH_DECISION_DRIFT", ("decision_digests", "MEAS-001"), "0" * 64),
    )

    # When: each mutation is serialized canonically and independently reloaded.
    observed = []
    for expected_code, path, value in cases:
        mutated = deepcopy(original)
        _replace(mutated, path, value)
        fake.plan.write_bytes(canonical_json_bytes(mutated))
        with pytest.raises(BenchmarkError) as caught_error:
            load_plan(fake.root, fake.plan)
        observed.append(caught_error.value.code)
        assert caught_error.value.code == expected_code
        if expected_code == "BENCH_PLAN_KIND":
            assert str(caught_error.value) == "report_kind is not supported by this plan schema"

    # And: byte-level noncanonicality and plan-path aliasing are independently refused.
    fake.plan.write_text(json.dumps(original, indent=2), encoding="utf-8")
    with pytest.raises(BenchmarkError) as canonical_error:
        load_plan(fake.root, fake.plan)
    fake.plan.write_bytes(canonical_json_bytes(original))
    alias = fake.plan.with_name("alias.json")
    alias.symlink_to(fake.plan.name)
    with pytest.raises(BenchmarkError) as alias_error:
        load_plan(fake.root, alias)
    outside = tmp_path / "outside.json"
    outside.write_bytes(canonical_json_bytes(original))
    with pytest.raises(BenchmarkError) as outside_error:
        load_plan(fake.root, outside)

    # Then: the complete adjacent matrix stays stable and no mutation is silently normalized.
    assert observed == [case[0] for case in cases]
    assert canonical_error.value.code == "BENCH_JSON_CANONICAL"
    assert alias_error.value.code == "BENCH_PLAN_PATH"
    assert outside_error.value.code == "BENCH_PLAN_PATH"


def test_should_refuse_plan_when_measurement_parameters_is_absent(tmp_path: Path) -> None:
    # Given: a plan replacing measurement_parameters with an unparameterized sampling block.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    document = load_json(fake.plan, "plan")
    del document["measurement_parameters"]
    document["sampling"] = {
        "adjacent_pair_count": 3,
        "arm_order": ["A", "B"],
        "sample_count": 8,
        "stable_last": 3,
        "stable_ratio_max": "1.10",
        "warmup_max": 3,
        "warmup_min": 3,
    }
    fake.plan.write_bytes(canonical_json_bytes(document))
    # When: load_plan validates the closed top-level plan fields.
    with pytest.raises(BenchmarkError, match="measurement_parameters") as failure:
        load_plan(fake.root, fake.plan)
    # Then: plans without measurement_parameters are refused at load time.
    assert failure.value.code == "BENCH_SCHEMA_FIELDS"


def test_should_refuse_measurement_when_a_nonselected_sampling_value_changes(
    tmp_path: Path,
) -> None:
    # Given: explicit benchmark plan settings with one nonselected sampling bound changed.
    fake = create_measurement_repository(tmp_path)
    document = load_json(fake.plan, "plan")
    parameters = require_object(document["measurement_parameters"], "parameters")
    require_object(parameters["sampling"], "sampling")["stable_ratio_max"] = "1.11"
    fake.plan.write_bytes(canonical_json_bytes(document))

    # When: a governed measurement plan is loaded.
    with pytest.raises(BenchmarkError, match="stable_ratio_max") as failure:
        load_plan(fake.root, fake.plan)
    # Then: refusal never rewrites a caller's inputs or supplies a silent default.
    assert failure.value.code == "BENCH_MEAS_SELECTION"
    assert require_object(parameters["sampling"], "sampling")["stable_ratio_max"] == "1.11"


def _replace(document: JsonObject, path: tuple[str | int, ...], value: JsonValue) -> None:
    current: JsonValue = document
    for part in path[:-1]:
        current = (
            require_object(current, "mutation object")[part]
            if isinstance(part, str)
            else require_array(current, "mutation array")[part]
        )
    leaf = path[-1]
    if isinstance(leaf, str):
        require_object(current, "mutation object")[leaf] = value
    else:
        require_array(current, "mutation array")[leaf] = value
