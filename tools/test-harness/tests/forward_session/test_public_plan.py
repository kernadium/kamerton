"""The existing public plan reader admits only the reviewed CPU BF16 session routes."""

import shutil
from contextlib import closing
from pathlib import Path

import pytest
from benchmark_measurement_support import reference
from benchmark_support import FakeRepository
from kamerton_benchmark.cli import COMMAND_SCHEMA
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.forward_session.plan_preparation import _prepared_workload
from kamerton_benchmark.forward_session.settings import build_plan_document
from kamerton_benchmark.forward_session.workload_profile import load_workload_profile
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.models import load_plan, plan_projection
from kamerton_benchmark.storage.store import FileStore
from meas_policy_test_support import load_synthetic_session_settings

from .session_repo_support import forward_session_repository


@pytest.mark.parametrize("network", [1, 2], ids=["network-1", "network-2"])
def test_should_prepare_selected_network_when_route_and_sampling_must_not_change(
    tmp_path: Path,
    network: int,
) -> None:
    # Given: Real shared network profiles and a store already rooted at the prepared plan.
    root = Path(__file__).resolve().parents[4]
    profile_path = tmp_path / f"network-{network}.json"
    shutil.copyfile(root / f"benchmarks/profiles/network-{network}-batch1.json", profile_path)
    selected = load_workload_profile(tmp_path, profile_path)
    settings = load_synthetic_session_settings(
        Path("benchmarks/plans/dotnet-optimized-forward-session.json")
    )
    directory = Path("build/benchmark/plans/selected-network")
    with closing(FileStore(tmp_path / directory)) as store:
        # When: The public preparation owner's actual selector materializes this profile.
        workload, profile_id = _prepared_workload(
            tmp_path, store, directory, settings, {"workload_profile": selected.reference}
        )
        plan = build_plan_document(
            settings,
            {},
            workload,
            {"lock_identity": "/synthetic/shared.lock", "power_profile": "performance"},
            profile_id=profile_id,
        )
        # Then: Exactly this network is named, with unchanged execution and session policy.
        cell = require_object(require_array(plan["cells"], "cells")[0], "cell")
        assert cell["profile_id"] == selected.diagnostic_id
        assert plan["plan_id"] == f"{settings.plan_id}-{selected.diagnostic_id}"
        assert cell["requested_execution"] == settings.execution
        declared = require_object(settings.document["measurement_parameters"], "parameters")
        prepared = require_object(plan["measurement_parameters"], "parameters")
        assert prepared["session_time_budget"] == declared["session_time_budget"]
        assert (tmp_path / str(workload["path"])).parent == tmp_path / directory
        configuration = load_json(tmp_path / str(workload["path"]), "workload")
        assert require_object(configuration["model_configuration"], "model")["block_count"] == (
            4 if network == 1 else 16
        )
        # A source change after selection never silently reuses its binding.
        profile_path.write_bytes(profile_path.read_bytes() + b"\n")
        with pytest.raises(BenchmarkError, match="workload profile changed during preparation"):
            _prepared_workload(
                tmp_path, store, directory, settings, {"workload_profile": selected.reference}
            )


def _forward_fixture(tmp_path: Path, engine_id: str) -> FakeRepository:
    """Prepare synthetic files only; no fixture build or native engine is executed."""
    fixture_engine = "dotnet_optimized" if engine_id == "rust_optimized" else engine_id
    return forward_session_repository(tmp_path, engine_id=fixture_engine, use_installed_meas=True)


@pytest.mark.parametrize(
    "engine_id",
    ["dotnet_educational", "dotnet_optimized", "rust_optimized"],
    ids=["dotnet-educational", "dotnet-optimized", "rust-optimized"],
)
@pytest.mark.parametrize(
    "fault",
    [None, "fp32", "training", "wrong_phase", "crossed_config"],
    ids=["no-fault", "fp32", "training", "wrong-phase", "crossed-config"],
)
def test_should_bind_actual_method_when_public_plan_loader_admits_a_session(
    tmp_path: Path,
    engine_id: str,
    fault: str | None,
) -> None:
    # Given: Authored route binaries and real small data files, never an engine acceptance claim.
    fake = _forward_fixture(tmp_path, engine_id)
    document = load_json(fake.plan, "plan")
    declared = require_object(document["measurement_parameters"], "parameters")
    cell = require_object(require_array(document["cells"], "cells")[0], "cell")
    cell.update(phase_id=SESSION_BASIS)
    execution = require_object(cell["requested_execution"], "execution")
    if engine_id == "rust_optimized":
        # The Rust optimized engine uses its portable runtime-dispatch CPU route.
        cell.update(engine_id=engine_id, backend_id="cpu_native")
        execution.update(
            engine_id=engine_id, backend_id="cpu_native", provider_id="project_owned_portable"
        )
        configuration_stem = "rust_optimized_cpu_portable"
    else:
        configuration_stem = f"{engine_id}_{execution['backend_id']}"
    execution.update(
        configuration_id=f"{configuration_stem}_bf16",
        compute_dtype="bf16",
        storage_dtype="bf16",
    )
    if fault == "fp32":
        execution.update(
            configuration_id=f"{configuration_stem}_fp32",
            compute_dtype="fp32",
            storage_dtype="fp32",
        )
    elif fault == "training":
        cell["operation"] = "train"
    elif fault == "wrong_phase":
        cell["phase_id"] = "unknown_forward_basis_v0"
    elif fault == "crossed_config":
        execution["configuration_id"] = (
            "dotnet_educational_cpu_scalar_bf16"
            if engine_id == "dotnet_optimized"
            else "dotnet_optimized_cpu_simd_bf16"
        )
    fake.plan.write_bytes(canonical_json_bytes(document))
    # When: The production loader reads the exact plan bytes and installed selected policy.
    if fault is not None:
        with pytest.raises(BenchmarkError):
            load_plan(fake.root, fake.plan)
        return
    plan = load_plan(fake.root, fake.plan)
    # Then: Public projection keeps completed-work settings, not invented M/N pair fields.
    assert plan.measurement_parameters == declared
    assert plan.cells[0].phase_id == SESSION_BASIS
    assert plan.cells[0].engine_id == engine_id
    projected_cell = require_object(
        require_array(plan_projection(plan)["cells"], "cells")[0], "cell"
    )
    assert projected_cell["phase_id"] == SESSION_BASIS
    validate_public_document(
        Path(__file__).resolve().parents[4],
        "command-envelope.schema.json",
        {
            "schema": COMMAND_SCHEMA,
            "command": "plan",
            "status": "success",
            "data": plan_projection(plan),
            "errors": [],
        },
    )
    assert (
        reference(fake.root, fake.plan.relative_to(fake.root).as_posix())["sha256"]
        == plan.source_sha256
    )
