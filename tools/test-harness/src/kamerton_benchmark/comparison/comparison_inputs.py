"""One predeclared comparison of the same workload/route in two clean source builds."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..adaptive.adaptive_history import engine_byte_identity
from ..adaptive.adaptive_parameters import maximum_workload_steps
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_array,
    require_object,
    sha256_bytes,
)
from ..measurement.measurement_routes import runtime_input_closure
from ..models import BenchmarkPlan, is_measured_job, load_plan
from ..runtime.runtime_identity import source_identity
from ..storage.artifacts import file_record
from ..storage.store import FileStore
from ..tuning.tuning_parameters import validate_tuning_declaration

COMPARISON_SCHEMA = "kamerton.benchmark-comparison/v1"
MAX_BLOCK_BUDGET = 3


def comparison_failure_evidence(root: Path, identifier: str) -> list[JsonValue]:
    """Writer and replay enumerate this comparison's terminal attempts identically."""
    prefix = "comparison-" + sha256_bytes(identifier.encode())[:24] + "-"
    store = FileStore(root.resolve())
    try:
        jobs = {
            str(job["job_id"])
            for job in store.jobs()
            if str(job["added_request_id"]).startswith(prefix)
        }
    finally:
        store.close()
    return [
        file_record(root, path)
        for path in sorted((root / "attempts").glob("*.json"))
        if str(load_json(path, "terminal attempt", canonical=True)["job_id"]) in jobs
    ]


@dataclass(frozen=True, slots=True)
class ComparisonArm:
    root: Path
    plan_path: Path

    def load(self) -> BenchmarkPlan:
        plan = load_plan(self.root, self.plan_path)
        if not is_measured_job(plan) or len(plan.cells) != 1:
            raise BenchmarkError(
                "BENCH_COMPARISON_PLAN", "each arm requires one ordinary measured cell"
            )
        return plan


@dataclass(frozen=True, slots=True)
class ComparisonRequest:
    baseline: ComparisonArm
    change: ComparisonArm
    block_budget: int | None
    expected_revision: int
    client_request_id: str
    git_executable: Path | None = None
    tuning_path: Path | None = None


def comparison_contract(plan: JsonObject) -> JsonObject:
    """Only source/build bindings may differ; do not compare different tasks or policies."""
    cells = require_array(plan["cells"], "comparison cells")
    if len(cells) != 1:
        raise BenchmarkError("BENCH_COMPARISON_PLAN", "comparison requires exactly one cell")
    cell = require_object(cells[0], "comparison cell")
    return {
        "decision_digests": plan["decision_digests"],
        "measurement_parameters": plan["measurement_parameters"],
        **{
            name: cell[name]
            for name in (
                "requested_execution",
                "operation",
                "phase_id",
                "profile_id",
                "training_profile",
            )
        },
    }


def _arm_source(root: Path, plan: BenchmarkPlan, git_executable: Path | None) -> JsonObject:
    return source_identity(root, engine_id=plan.cells[0].engine_id, git_executable=git_executable)


def prepare_comparison(request: ComparisonRequest) -> tuple[JsonObject, dict[str, BenchmarkPlan]]:
    if request.tuning_path is None and (
        request.block_budget is None or not 1 <= request.block_budget <= MAX_BLOCK_BUDGET
    ):
        raise BenchmarkError("BENCH_COMPARISON_BUDGET", "predeclared block budget must be 1-3")
    plans = {"baseline": request.baseline.load(), "change": request.change.load()}
    documents = {
        label: load_json(arm.root / plans[label].source_path, "comparison plan")
        for label, arm in (("baseline", request.baseline), ("change", request.change))
    }
    contract = comparison_contract(documents["baseline"])
    if comparison_contract(documents["change"]) != contract:
        raise BenchmarkError("BENCH_COMPARISON_CONTRACT", "workload, route or MEAS inputs differ")
    tuning = _tuning_input(request, plans["baseline"])
    arms: JsonObject = {}
    for label, arm in (("baseline", request.baseline), ("change", request.change)):
        root = arm.root.resolve(strict=True)
        arms[label] = _capture_arm(
            root,
            plans[label],
            request.git_executable,
            include_engine_identity=tuning is not None,
        )
    declaration: JsonObject = {
        "schema": COMPARISON_SCHEMA,
        "block_budget": request.block_budget,
        "arms": arms,
        "contract": contract,
        "lock_identity": require_object(plans["baseline"].measurement_parameters, "parameters")[
            "lock_identity"
        ],
        "publication_eligible": False,
    }
    if tuning is not None:
        if request.tuning_path is None:
            raise BenchmarkError("BENCH_TUNING_DECLARATION", "missing retained tuning input")
        declaration["tuning"] = tuning
        declaration["tuning_declaration"] = file_record(
            request.baseline.root, request.baseline.root / request.tuning_path
        )
        if tuning["purpose"] == "before" and any(
            require_object(arms["baseline"], "baseline")[name]
            != require_object(arms["change"], "change")[name]
            for name in ("engine_identity", "source")
        ):
            raise BenchmarkError(
                "BENCH_TUNING_BEFORE", "before is fresh same-build A/A, not two different engines"
            )
    return declaration, plans


def _capture_arm(
    root: Path,
    plan: BenchmarkPlan,
    git_executable: Path | None,
    *,
    include_engine_identity: bool,
) -> JsonObject:
    reference = file_record(root, root / plan.source_path)
    if reference["sha256"] != plan.source_sha256:
        raise BenchmarkError("BENCH_PLAN_DRIFT", "comparison plan changed during preparation")
    own: JsonObject = {
        "repository_root": str(root),
        "source": _arm_source(root, plan, git_executable),
        "plan": reference,
    }
    if include_engine_identity:
        route = require_object(plan.cells[0].route_binding, "route")
        own["executable_sha256"] = sha256_bytes(
            read_regular_file(Path(str(require_array(route["argv"], "argv")[0])))
        )
        own["engine_identity"] = sha256_bytes(
            canonical_json_bytes(
                engine_byte_identity(
                    {
                        **route,
                        "executable_sha256": own["executable_sha256"],
                        "runtime_inputs": runtime_input_closure(
                            root,
                            plan.cells[0].engine_id,
                            route["runtime_inputs"],
                            execution=plan.cells[0].requested_execution,
                        ),
                    }
                )
            )
        )
    return own


def _tuning_input(request: ComparisonRequest, plan: BenchmarkPlan) -> JsonObject | None:
    if request.tuning_path is None:
        return None
    if request.block_budget is not None:
        raise BenchmarkError(
            "BENCH_TUNING_DECLARATION", "tuning freezes scored counts from its pilot"
        )
    return validate_tuning_declaration(
        load_json(request.baseline.root / request.tuning_path, "tuning declaration"),
        maximum_workload_steps(require_object(plan.measurement_parameters, "parameters")),
    )
