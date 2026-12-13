"""Explicit fake route/workload inputs; these fixtures provide NO numerical evidence."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import cast

from benchmark_source_support import declare_synthetic_inputs
from benchmark_support import FakeRepository, command_environment, file_digest, run_git
from benchmark_train_support import add_training_fixture, create_training_repository
from cyclic_train_session_support import fake_cyclic_engine_source
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_parameters import train_session_parameters
from kamerton_benchmark.storage.queue_authority import observe_held_lock
from kamerton_canonical.runner.current_answers.placement import answer_directory
from meas_policy_test_support import (
    FAST_TRAIN_TIME_BUDGET,
    STANDARD_SAMPLING,
    install_synthetic_meas_policy,
    synthetic_meas_normative,
)
from native_graph_qualification_comparison import selected_case1b_manifest
from ordinary_preparation_support import PROFILE, tiny_fixture_bytes

_FAST_TRAIN_TIME_BUDGET: JsonObject = dict(FAST_TRAIN_TIME_BUDGET)


def _installed_meas() -> JsonObject:
    return synthetic_meas_normative(
        train_sampling=STANDARD_SAMPLING,
        train_budget=_FAST_TRAIN_TIME_BUDGET,
    )


def measurement_parameters(lock: Path) -> JsonObject:
    """Valid ordinary_train_session_completed_work_v1 parameters (fast synthetic load fitness)."""
    parameters = train_session_parameters(_installed_meas(), train_cycle_length=1, change=None)
    parameters["session_time_budget"] = {**_FAST_TRAIN_TIME_BUDGET, "change": None}
    fitness = require_object(parameters["fitness"], "fitness")
    fitness.pop("cpu_busy_percent_max", None)
    fitness.pop("cpu_observation_seconds", None)
    fitness["load_average_1m_max"] = "1.5"
    fitness["power_profile"] = "performance"
    parameters["lock_identity"] = str(lock)
    return parameters


def _install_fast_train_policy(
    fake: FakeRepository, plan: JsonObject, *, use_load_fitness: bool = True
) -> JsonObject:
    normative, _ = install_synthetic_meas_policy(
        fake.root,
        train_sampling=STANDARD_SAMPLING,
        train_budget=_FAST_TRAIN_TIME_BUDGET,
    )
    policy_path = fake.root / "spec/decisions/MEAS-001.json"
    policy_doc = load_json(policy_path, "fake MEAS-001")
    normative = require_object(policy_doc["normative_value"], "MEAS-001 normative_value")
    if use_load_fitness:
        for row in require_array(normative["selected_procedures"], "selected procedures"):
            procedure = require_object(row, "selected procedure")
            if procedure["id"] == "MEAS-FITNESS":
                before = require_object(
                    require_object(procedure["selected_procedure"], "fitness")["before_start"],
                    "before_start",
                )
                before.pop("cpu_busy_percent_max", None)
                before.pop("cpu_observation_seconds", None)
                before["system_load_average_1m_max"] = "1.5"
    policy_path.write_bytes(canonical_json_bytes(policy_doc))
    require_object(plan["decision_digests"], "digests")["MEAS-001"] = file_digest(policy_path)
    params = train_session_parameters(normative, train_cycle_length=1, change=None)
    require_object(params["fitness"], "fitness")["power_profile"] = "performance"
    params["lock_identity"] = str(fake.root / "build/machine.lock")
    return params


def reference(root: Path, path: str) -> JsonObject:
    payload = (root / path).read_bytes()
    return {"path": path, "byte_count": len(payload), "sha256": sha256_bytes(payload)}


def _finalize_fake_measurement_repo(fake: FakeRepository, engine_id: str) -> None:
    # This row is consumed only by the explicit stub; it is NOT a real build receipt.
    registry_path = fake.root / "spec/quality-gates.json"
    registry = load_json(registry_path, "fake quality registry")
    for value in require_array(registry["components"], "components"):
        component = require_object(value, "component")
        if component["component_id"] == engine_id:
            require_object(component["gates"], "gates")["build"] = [["/bin/true", "--release"]]
    registry_path.write_bytes(canonical_json_bytes(registry))
    declare_synthetic_inputs(
        fake.root,
        engine_id,
        ("Directory.Build.props", "Directory.Packages.props", "global.json"),
    )
    run_git(fake.root, "add", ".")
    run_git(fake.root, "commit", "--quiet", "-m", "explicit synthetic generic route inputs")


def create_measurement_repository(
    tmp_path: Path,
    *,
    kind: str = "benchmark",
    fake: FakeRepository | None = None,
    environment: dict[str, str] | None = None,
    parameters: JsonObject | None = None,
) -> FakeRepository:
    fake = create_training_repository(tmp_path) if fake is None else fake
    add_training_fixture(fake)
    profile_path = _create_workload(fake)
    plan = load_json(fake.plan, "fake plan")
    use_load = parameters is None or "load_average_1m_max" in require_object(
        parameters.get("fitness", {}), "fitness"
    )
    installed = _install_fast_train_policy(fake, plan, use_load_fitness=use_load)
    parameters = installed if parameters is None else parameters
    if kind != "benchmark":
        parameters = dict(parameters)
        parameters.pop("state_retention", None)
    plan.update(
        schema="kamerton.benchmark-plan/v1",
        report_kind=kind,
        measurement_parameters=parameters,
    )
    plan.pop("sampling", None)
    cells = [require_object(value, "cell") for value in require_array(plan["cells"], "cells")]
    cell = cells[0]
    family = "Educational" if cell["engine_id"] == "dotnet_educational" else "Optimized"
    host = (
        f"build/dotnet/bin/Kamerton.{family}.Runner/Release/net11.0/"
        f"kamerton-engine-{cell['engine_id']}"
    )
    host_path = fake.root / host
    host_text = host_path.read_text(encoding="utf-8")
    if "--session" not in host_text:
        host_path.write_text(
            fake_cyclic_engine_source(host_text, step_delay_s=0.001), encoding="utf-8"
        )
        host_path.chmod(0o755)
    environment = (
        command_environment(fake, block_second=False) if environment is None else environment
    )
    environment["PYTHONPATH"] = os.pathsep.join(
        (
            str(Path(__file__).resolve().parents[3] / "canonical-reference/src"),
            environment["PYTHONPATH"],
        )
    )
    for cell in cells:
        cell.update(
            training_profile=reference(fake.root, profile_path),
            route_binding={
                "argv": [str(fake.root / host)],
                "environment": cast(JsonObject, environment),
                "runtime_inputs": [
                    reference(fake.root, path)
                    for path in ("global.json", "Directory.Build.props", "Directory.Packages.props")
                ],
                "build_outputs": [
                    reference(fake.root, host),
                    reference(fake.root, str(Path(host).parent / f"Kamerton.{family}.dll")),
                ],
                "producer_identity_sha256": sha256_bytes(b"fake-assembly\n"),
                "qualification": None,
                "gpu_device_path": None,
            },
        )
    fake.plan.write_bytes(canonical_json_bytes(plan))
    _finalize_fake_measurement_repo(fake, str(cell["engine_id"]))
    return fake


def _create_workload(fake: FakeRepository) -> str:
    original_path = fake.root / PROFILE
    original = load_json(original_path, "fake original")
    inputs: dict[str, JsonObject] = {}
    for role in ("input", "target"):
        leaf = "benchmarks/profiles/" + role + ".tpk"
        (fake.root / leaf).write_bytes(tiny_fixture_bytes(original_path, original, role))
        inputs[role] = reference(fake.root, leaf)
    documents: tuple[tuple[str, JsonObject], ...] = (
        ("seed.json", {"parameter_seed": "0x0000000000000123"}),
        ("freeze.json", {"frozen_cohort_ordinals": []}),
        ("scenario.json", {"TEST_ONLY_FAKE_SCENARIO": True}),
    )
    for name, document in documents:
        (fake.root / "benchmarks/profiles" / name).write_bytes(canonical_json_bytes(document))
    profile: JsonObject = {
        "schema": "kamerton.benchmark-workload/v1",
        **{
            name: original[name]
            for name in ("model_configuration", "workload_configuration", "optimizer_configuration")
        },
        "initialization_input": reference(fake.root, "benchmarks/profiles/seed.json"),
        "freeze_selection": reference(fake.root, "benchmarks/profiles/freeze.json"),
        "scenario_manifest": reference(fake.root, "benchmarks/profiles/scenario.json"),
        "steps": [{"input": inputs["input"], "target": inputs["target"]} for _ in range(20)],
    }
    profile_path = "benchmarks/profiles/fake-real-workload.json"
    (fake.root / profile_path).write_bytes(canonical_json_bytes(profile))
    return profile_path


def healthy_boundary() -> JsonObject:
    return {
        "schema": "kamerton.benchmark-fitness-boundary/v1",
        "publication_eligible": False,
        "policy_selection": "unselected_MEAS_FITNESS",
        "host": {
            "competing_client_names": [],
            "load": {"load_average_1m_milli": 100, "status": "observed"},
            "memory": {
                "estimated_memory_bytes": None,
                "expectation_status": "not_authenticated_development_plan_hint_diagnostic_only",
                "mem_available_bytes": None,
                "status": "unassessable",
            },
            "temperature": {"maximum_millicelsius": 40000},
            "mains": {"status": "online"},
            "power_profile": {"value": "performance"},
            "cpu_governors": [{"value": "performance"}],
        },
        "gpu": {"applicable": False},
        "lock": {"inode": 1, "valid": True},
    }


def _retain_case1b(root: Path) -> tuple[str, list[str]]:
    collection = "docs/evidence/goldens/v1"
    source_root = Path(__file__).resolve().parents[3]
    source_answers = answer_directory(source_root, collection)
    reference = selected_case1b_manifest(source_answers, source_root=source_root)
    case_digest = str(reference["sha256"])
    case_path = collection + "/" + str(reference["path"])
    # Retained CAS inputs may share inodes; admission still reads a singly-linked fixture copy.
    (root / case_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_answers / case_path.removeprefix(collection + "/"), root / case_path)
    manifest = load_json(root / case_path, "actual retained case1b")
    members = {
        str(require_object(value, "artifact")["role"]): require_object(value, "artifact")
        for value in require_array(manifest["artifacts"], "artifacts")
    }
    selected = [case_path] + [
        collection + "/" + str(members[f"phase01_expected_{phase}"]["path"])
        for phase in ("forward", "backward")
    ]
    for path in selected[1:]:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_answers / path.removeprefix(collection + "/"), root / path)
    return case_digest, selected


def synthetic_qualification(root: Path) -> JsonObject:
    """Synthetic admission controls, never an accepted engine or real qualification."""
    case_digest, selected = _retain_case1b(root)
    case_path = selected[0]
    roles = sorted(
        [
            *(
                f"blocks.{block:08d}.{name}"
                for block in range(2)
                for name in (
                    "down_projection.weight_gradient",
                    "gate_projection.weight_gradient",
                    "next_residual_stream",
                    "normalization.scale_gradient",
                    "up_projection.weight_gradient",
                )
            ),
            "final_normalization.scale_gradient",
            "input_projection.input_gradient",
            "input_projection.weight_gradient",
            "loss",
            "output_projection",
            "output_projection.weight_gradient",
        ]
    )
    role_values: list[JsonValue] = list(roles)
    scope: JsonObject = {
        "engine_id": "TEST_ONLY_SYNTHETIC",
        "route": {"backend_id": "TEST_ONLY_SYNTHETIC"},
        "source_commit": "a" * 40,
        "source_tree": "b" * 40,
        "executable_sha256": "c" * 64,
        "claimed_role_set_sha256": sha256_bytes(canonical_json_bytes(role_values)),
        "execution_settings_sha256": "d" * 64,
        "tuning_choices_sha256": "e" * 64,
        "roster_id": "1b",
        "phase_id": "phase01",
        "case_manifest_sha256": case_digest,
        "claimed_operations": ["backward-from-cache", "forward"],
    }
    locator: JsonObject = {**scope, "claimed_roles": role_values}
    rows: list[tuple[str, JsonObject]] = [
        ("role-" + role, {"role_id": role, "verdict": "PASS"}) for role in roles
    ]
    rows.extend(
        (
            ("two_run_repeat", {"status": "PASS", "run_count": 2}),
            ("full_acceptance", {"status": "PASS"}),
            ("ready_copy", {"verdict": "READY"}),
            ("landing_record", {"status": "landed"}),
        )
    )
    references: dict[str, JsonObject] = {}
    for name, values in rows:
        path = name + ".json"
        (root / path).write_bytes(
            canonical_json_bytes({**scope, **values, "TEST_ONLY_SYNTHETIC_QUALIFICATION": name})
        )
        references[name] = reference(root, path)
    locator["claimed_role_verdicts"] = [references["role-" + role] for role in roles]
    locator.update(
        {
            name: references[name]
            for name in ("two_run_repeat", "full_acceptance", "ready_copy", "landing_record")
        }
    )
    (root / "profile.json").write_bytes(
        canonical_json_bytes({"scenario_manifest": reference(root, case_path)})
    )
    # Only record judgments are synthetic; source case/role denominator is actual retained data.
    return {
        **scope,
        "qualification": locator,
        "engine_status": "accepted",
        "training_profile": reference(root, "profile.json"),
        "requested_execution": {"compute_dtype": "bf16"},
        "qualification_scenario_inputs": [reference(root, path) for path in selected],
    }


def synthetic_fitness(_execution: JsonObject, _binding: JsonObject, lock: JsonObject) -> JsonObject:
    result = healthy_boundary()
    result["lock"] = observe_held_lock(lock)
    return result


def synthetic_sample(position: JsonObject, count: int, _deadline: int) -> JsonObject:
    return {**position, "step_count": count, "duration_ns": count * 1000}
