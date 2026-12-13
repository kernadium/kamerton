"""Diagnostic descriptor scope is enforced at plan admission, not merely labelled."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from benchmark_measurement_support import create_measurement_repository, reference
from benchmark_support import FakeRepository
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.storage.store import FileStore
from ordinary_preparation_support import PROFILE, materialize_diagnostic_workload

from measurement.test_benchmark_diagnostic_preparation import original_profile_root


def diagnostic_plan(directory: Path) -> FakeRepository:
    """Create an explicit fixture using the production original-input preparation helper."""
    fake = create_measurement_repository(directory)
    store = FileStore(fake.root / "build/diagnostic")
    try:
        profile = materialize_diagnostic_workload(fake.root, store, Path("tiny"), step_count=20)
    finally:
        store.close()
    document = load_json(fake.plan, "plan")
    for value in require_array(document["cells"], "cells"):
        require_object(value, "cell")["training_profile"] = profile
    fake.plan.write_bytes(canonical_json_bytes(document))
    return fake


def test_should_admit_diagnostic_when_all_cells_use_one_unqualified_route(tmp_path: Path) -> None:
    # Given: the production-generated diagnostic descriptor and its original N20 operands.
    fake = diagnostic_plan(tmp_path)
    # When: the existing v2 loader authenticates workload bytes and exact same-route restrictions.
    plan = load_plan(fake.root, fake.plan)
    # Then: only the unqualified original diagnostic cell is admitted.
    assert len(plan.cells) == 1
    assert require_object(plan.cells[0].route_binding, "route")["qualification"] is None


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("engine", id="another-engine"),
        pytest.param("provider", id="another-provider"),
        pytest.param("environment", id="another-environment"),
        pytest.param("qualified", id="qualified-route"),
    ],
)
def test_should_refuse_comparative_campaign_when_diagnostic_route_changes(
    tmp_path: Path, fault: str
) -> None:
    # Given: a production-generated diagnostic with a second cell or qualification on its route.
    fake = diagnostic_plan(tmp_path)
    document = load_json(fake.plan, "plan")
    cells = require_array(document["cells"], "cells")
    other = copy.deepcopy(require_object(cells[0], "cell"))
    other["cell_id"] = "other-cell"
    route = require_object(other["route_binding"], "route")
    if fault == "engine":
        other["engine_id"] = "dotnet_optimized"
        require_object(other["requested_execution"], "execution")["engine_id"] = "dotnet_optimized"
    elif fault == "provider":
        require_object(other["requested_execution"], "execution")["provider_id"] = "other-provider"
    elif fault == "environment":
        require_object(route["environment"], "environment")["KAMERTON_TEST_ONLY_VARIANT"] = "2"
    else:
        route["qualification"] = {"invented_qualification": True}
    cells.append(other)
    fake.plan.write_bytes(canonical_json_bytes(document))
    # When: current plan admission joins all requested routes and qualifications.
    with pytest.raises(BenchmarkError) as failure:
        load_plan(fake.root, fake.plan)
    # Then: diagnostic labels cannot authorize a comparative or accepted-baseline campaign.
    assert failure.value.code == "BENCH_DIAGNOSTIC_SCOPE"


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("scope", "cross_engine", id="comparative-scope"),
        pytest.param("canonical_case", True, id="canonical-claim"),
        pytest.param("accepted_baseline", True, id="baseline-claim"),
        pytest.param("cross_engine_comparison", True, id="cross-engine-claim"),
        pytest.param("qualification", {}, id="qualified-claim"),
        pytest.param("canonical_case", 0, id="integer-not-boolean"),
    ],
)
def test_should_refuse_changed_claim_when_descriptor_bytes_are_reauthenticated(
    tmp_path: Path, field: str, value: JsonValue
) -> None:
    # Given: a valid generated diagnostic with a deliberately reauthenticated contradictory claim.
    fake = diagnostic_plan(tmp_path)
    descriptor_path = "build/diagnostic/tiny/diagnostic.json"
    descriptor = load_json(fake.root / descriptor_path, "descriptor")
    descriptor[field] = value
    (fake.root / descriptor_path).write_bytes(canonical_json_bytes(descriptor))
    profile_path = "build/diagnostic/tiny/workload.json"
    profile = load_json(fake.root / profile_path, "profile")
    profile["scenario_manifest"] = reference(fake.root, descriptor_path)
    (fake.root / profile_path).write_bytes(canonical_json_bytes(profile))
    document = load_json(fake.plan, "plan")
    require_object(require_array(document["cells"], "cells")[0], "cell")["training_profile"] = (
        reference(fake.root, profile_path)
    )
    fake.plan.write_bytes(canonical_json_bytes(document))
    # When: admission checks structured claims, not a substring or source-file identity.
    with pytest.raises(BenchmarkError) as failure:
        load_plan(fake.root, fake.plan)
    # Then: exact booleans, null qualification and single-route scope remain mandatory.
    assert failure.value.code == "BENCH_DIAGNOSTIC_SCOPE"


@pytest.mark.parametrize(
    "fault",
    [pytest.param("schema", id="unknown-schema"), pytest.param("fixture", id="changed-operand")],
)
def test_should_refuse_original_profile_when_schema_or_operand_identity_is_wrong(
    tmp_path: Path, fault: str
) -> None:
    # Given: the original tiny profile with one malformed schema or authenticated operand.
    root = original_profile_root(tmp_path)
    profile = load_json(root / PROFILE, "original")
    if fault == "schema":
        profile["schema"] = "unknown"
    else:
        require_object(require_object(profile["fixtures"], "fixtures")["input"], "input")[
            "sha256"
        ] = "e" * 64
    (root / PROFILE).write_bytes(canonical_json_bytes(profile))
    store = FileStore(root / "build/diagnostic")
    try:
        # When: deterministic materialization validates before publishing any workload.
        with pytest.raises(BenchmarkError):
            materialize_diagnostic_workload(root, store, Path("tiny"), step_count=20)
        # Then: malformed originals leave no apparently usable diagnostic directory.
        assert not (root / "build/diagnostic/tiny").exists()
    finally:
        store.close()


def test_should_refuse_materialization_when_store_is_outside_repository(tmp_path: Path) -> None:
    # Given: original operands, but a store outside the authenticated repository root.
    root = original_profile_root(tmp_path / "repository")
    store = FileStore(tmp_path / "outside")
    try:
        # When: the existing helper validates the destination before creating workload bytes.
        with pytest.raises(BenchmarkError) as failure:
            materialize_diagnostic_workload(root, store, Path("tiny"), step_count=20)
        # Then: the escaped output remains absent and carries the precise input refusal.
        assert failure.value.code == "BENCH_ROUTE_INPUT"
        assert not (tmp_path / "outside/tiny").exists()
    finally:
        store.close()
