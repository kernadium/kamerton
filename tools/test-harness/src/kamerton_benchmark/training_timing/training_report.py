"""Training step times beside the forward times: one row per route and training point.

Rows use the forward preview page's route names and order (benchmarks/route-names.json), its
network names ('Network 1') and the batch size, plus the optimizer. Every route of the admission
table appears at every point. A timed point shows the ordinary_train_session_completed_work_v1
estimate from its result report, read as the forward preview page reads its reports: the median
step time over the eight scored sessions, their spread against the precision rule, the warm-up,
load_to_ready, FINISH duration guard, and frozen counts. No new timing method and no
recomputation: the numbers are the measurement report's own. A point whose run stopped at the
route's declared capabilities (working-memory training, the selected types or an engine refusal)
is not admitted, with the reason; any other point without a result says why.

The engines report no phase times (forward, backward, optimizer update): MEAS-001 phase_bases
authorizes no engine phase clocks, so every row says so instead of showing a split.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from ..comparison.identity import PYTORCH_ENGINE_ID, UNRANKED_STATUS, is_comparison_report
from ..comparison.trained_weights import TRAINED_WEIGHTS_LABEL
from ..fair_comparison.design_reasons import load_engine_design_reasons
from ..fair_comparison.extractors import extract_fair_comparison_context
from ..fair_comparison.timing_extractor import extract_training_step_times
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_object,
    validate_public_document,
)
from ..preview.comparison_anchors import (
    COMPARISON_ANCHORS_PATH,
    ComparisonAnchorRoute,
    comparison_anchor_routes,
    verify_anchor_report_identity,
)
from ..preview.preview_results import Cell, collect_cells, failure_words
from ..preview.preview_routes import Network, Route, registered_routes
from ..storage.artifacts import file_record
from ..storage.store import FileStore
from ..supervision.engine_failure import UNSUPPORTED_CODE
from ..time_budget.time_budget_core import POINT_WALL_TIME_LIMIT_REASON
from ..train_session.parameters import (
    STEP_SAFETY_LIMIT_REASON,
    TrainTimeBudget,
    did_not_finish_within_budget_text,
)
from . import (
    ADMITTED,
    NOT_ADMITTED,
    NOT_ATTEMPTED_AT_THIS_SIZE,
    TRAIN_SESSION_LABEL,
    plan_identity,
    plan_prefix,
)
from .forward_skip import FORWARD_SKIP_ROW_TEXT, validate_forward_evidence_shape
from .route_stops import (
    ROUTE_STOPPED_REASON,
    UNMEASURABLE_OUTCOME,
    RouteStopQuery,
    indexed_plan_hashes,
    load_training_plans_index,
    load_verified_route_state,
)

REPORT_SCHEMA = "kamerton.training-report/v1"
REPORT_SCHEMA_FILE = "training-report.schema.json"
# Refusals of the route's declared capabilities, read before any timing (measurement_admission).
_CAPABILITY_REFUSALS = frozenset(
    {
        "BENCH_TRAIN_RESIDENCY",
        "BENCH_ROUTE_CAPABILITY",
        "BENCH_CAPABILITY_EVIDENCED_FALSE",
        UNSUPPORTED_CODE,
    }
)
_PHASE_TIMES: JsonObject = {
    "status": "not_reported",
    "reason": "the engines' train reports carry no phase times; MEAS-001 phase_bases "
    "authorizes no engine phase clocks",
}
_FORWARD_SUFFIX = "-forward-session"


@dataclass(frozen=True, slots=True)
class _ReportInputs:
    profiles: list[JsonObject]
    planned: dict[str, JsonObject]
    cells: dict[tuple[str, str], Cell]
    route_stops: dict[tuple[str, str], JsonObject]
    forward_skips: dict[tuple[str, str], JsonObject]
    forward_comparisons: dict[tuple[str, str], JsonObject]


def _point_statuses(planned: dict[str, JsonObject], route_id: str) -> dict[str, JsonObject]:
    return {
        str(require_object(value, "point")["point_id"]): require_object(value, "point")
        for value in require_array(planned[route_id]["points"], "points")
    }


def _row_identity(
    route_id: str,
    name: str,
    device: str,
    profile: JsonObject,
    *,
    execution_mode: str | None = None,
) -> tuple[str, JsonObject]:
    point_id = str(profile["point_id"])
    row: JsonObject = {
        "route_id": route_id,
        "name": name,
        "device": device,
        "network": "Network " + str(profile["network_id"]).removeprefix("network_"),
        "batch_size": profile["batch_size"],
        "optimizer": profile["optimizer_variant"],
        "point_id": point_id,
        "plan_id": plan_identity(route_id, point_id),
    }
    if execution_mode is not None:
        row["execution_mode"] = execution_mode
    return point_id, row


def _ranked_rows(
    routes: list[Route],
    inputs: _ReportInputs,
    design_reasons: dict[str, JsonObject],
) -> list[JsonValue]:
    rows: list[JsonValue] = []
    for route in routes:
        statuses = _point_statuses(inputs.planned, route.plan_id)
        for profile in inputs.profiles:
            point_id, base = _row_identity(
                route.plan_id,
                route.name,
                route.device,
                profile,
                execution_mode=route.execution_mode,
            )
            cell = inputs.cells[plan_prefix(route.plan_id), point_id]
            if cell.report is not None and is_comparison_report(cell.report):
                raise BenchmarkError(
                    "BENCH_COMPARISON_ANCHOR", "unranked comparison in ranked training results"
                )
            rows.append(
                {
                    **base,
                    **_point_result(
                        statuses[point_id],
                        cell,
                        inputs.route_stops.get((route.plan_id, point_id)),
                        forward_skip=inputs.forward_skips.get((route.plan_id, point_id)),
                        forward_comparison=inputs.forward_comparisons.get(
                            (route.plan_id, point_id)
                        ),
                    ),
                    "fair_comparison": extract_fair_comparison_context(
                        cell.report,
                        engine_id=route.engine_id,
                        device_kind=route.device,
                        design_reasons=design_reasons,
                        bundle=cell.bundle,
                    ),
                    "phase_times": _PHASE_TIMES,
                }
            )
    return rows


def _comparison_rows(
    anchors: list[ComparisonAnchorRoute], inputs: _ReportInputs
) -> list[JsonValue]:
    rows: list[JsonValue] = []
    for anchor in anchors:
        statuses = _point_statuses(inputs.planned, anchor.plan_id)
        for profile in inputs.profiles:
            point_id, base = _row_identity(
                anchor.plan_id,
                anchor.name,
                anchor.device,
                profile,
                execution_mode=anchor.execution_mode,
            )
            cell = inputs.cells[plan_prefix(anchor.plan_id), point_id]
            if cell.report is not None:
                verify_anchor_report_identity(anchor, cell.report, bundle=cell.bundle)
                if cell.report.get("training_proof_scope") != TRAINED_WEIGHTS_LABEL:
                    raise BenchmarkError(
                        "BENCH_TRAIN_STATE",
                        "comparison training report lacks weights-only scope label",
                    )
            rows.append(
                {
                    **base,
                    "ranked": False,
                    "result_class": UNRANKED_STATUS,
                    "training_proof_scope": TRAINED_WEIGHTS_LABEL,
                    **_point_result(
                        statuses[point_id],
                        cell,
                        inputs.route_stops.get((anchor.plan_id, point_id)),
                        forward_skip=inputs.forward_skips.get((anchor.plan_id, point_id)),
                        forward_comparison=inputs.forward_comparisons.get(
                            (anchor.plan_id, point_id)
                        ),
                    ),
                    "fair_comparison": extract_fair_comparison_context(
                        cell.report,
                        device_kind=anchor.device,
                        bundle=cell.bundle,
                    ),
                    "phase_times": _PHASE_TIMES,
                }
            )
    return rows


def training_report(root: Path, store: FileStore, index_path: Path) -> JsonObject:
    """Join the admission table with each point's newest verified result of a recorded run."""
    index, profiles, planned = load_training_plans_index(index_path)
    ranked_registry = registered_routes(root)
    routes = [route for route in _training_routes(ranked_registry) if route.plan_id in planned]
    extra = set(planned) - {route.plan_id for route in routes}
    comparisons = (
        [
            anchor
            for anchor in _comparison_training_routes(root, ranked_registry)
            if anchor.plan_id in extra
        ]
        if extra
        else []
    )
    if len(comparisons) != len(extra):
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT", "the training plans name a route that is not registered"
        )
    points = [
        Network(label=str(profile["point_id"]), plan_suffix=str(profile["point_id"]))
        for profile in profiles
    ]
    plan_hashes = indexed_plan_hashes(root, planned)
    all_routes = [
        *routes,
        *(_comparison_cell_route(anchor, ranked_registry) for anchor in comparisons),
    ]
    # The cells' plan ids are the training plan ids: '<route>-training-<point>'.
    cells = collect_cells(
        store,
        [replace(route, plan_id=plan_prefix(route.plan_id)) for route in all_routes],
        points,
        plan_hashes=plan_hashes,
    )
    plans_ref = file_record(root, index_path)
    route_state = load_verified_route_state(
        store,
        RouteStopQuery(str(plans_ref["sha256"]), profiles, planned, cells, plan_hashes, root=root),
    )
    design_reasons = load_engine_design_reasons(root)
    inputs = _ReportInputs(
        profiles,
        planned,
        route_state.cells,
        route_state.stops,
        route_state.forward_skips,
        route_state.forward_comparisons,
    )
    rows = _ranked_rows(routes, inputs, design_reasons)
    comparison_rows = _comparison_rows(comparisons, inputs)
    document: JsonObject = {
        "schema": REPORT_SCHEMA,
        "label": TRAIN_SESSION_LABEL,
        "measurement_basis": index["measurement_basis"],
        "training_plans": plans_ref,
        "rows": rows,
        **({"comparison_rows": comparison_rows} if comparison_rows else {}),
    }
    validate_public_document(root, REPORT_SCHEMA_FILE, document)
    return document


def _training_routes(ranked_registry: list[Route]) -> list[Route]:
    """The forward page's routes and order, named by the route id the training plans use."""
    return [
        replace(route, plan_id=route.plan_id.removesuffix(_FORWARD_SUFFIX))
        for route in ranked_registry
    ]


def _comparison_cell_route(
    anchor: ComparisonAnchorRoute, ranked_registry: Sequence[Route]
) -> Route:
    prefix = anchor.engine_id.split("_", 1)[0] + "_"
    sibling = next((route for route in ranked_registry if route.engine_id.startswith(prefix)), None)
    family = sibling.family if sibling is not None else anchor.engine_id.split("_", 1)[0].title()
    family_rank = (
        sibling.family_rank
        if sibling is not None
        else max((route.family_rank for route in ranked_registry), default=-1) + 1
    )
    return Route(
        plan_id=anchor.plan_id,
        family=family,
        name=anchor.name,
        device=anchor.device,
        family_rank=family_rank,
        engine_id=anchor.engine_id,
        compute_dtype=anchor.compute_dtype,
    )


def _comparison_training_routes(
    root: Path, ranked_registry: list[Route]
) -> list[ComparisonAnchorRoute]:
    if not (root / COMPARISON_ANCHORS_PATH).is_file():
        return []
    return [
        route
        for route in comparison_anchor_routes(root, ranked_routes=ranked_registry)
        if route.engine_id == PYTORCH_ENGINE_ID
        and route.execution_mode == "eager"
        and route.compute_dtype == "bf16"
    ]


def _missing_report_result(
    cell: Cell,
    route_stop: JsonObject | None,
    forward_skip: JsonObject | None,
    comparison_field: JsonObject,
) -> JsonObject:
    if forward_skip is not None:
        return {
            "status": NOT_ATTEMPTED_AT_THIS_SIZE,
            "reason": FORWARD_SKIP_ROW_TEXT,
            "forward_evidence": require_object(
                forward_skip["forward_evidence"], "forward_evidence"
            ),
        }
    if route_stop is not None:
        return {
            "status": "no_result",
            "outcome": UNMEASURABLE_OUTCOME,
            "reason": ROUTE_STOPPED_REASON,
            **comparison_field,
        }
    if cell.error_code in _CAPABILITY_REFUSALS:
        return {
            "status": NOT_ADMITTED,
            "reason": "the route's declared capabilities refuse it: "
            + failure_words(cell.error_code),
        }
    return {"status": "no_result", "reason": cell.missing, **comparison_field}


def _point_result(
    planned: JsonObject,
    cell: Cell,
    route_stop: JsonObject | None,
    *,
    forward_skip: JsonObject | None = None,
    forward_comparison: JsonObject | None = None,
) -> JsonObject:
    """The point's timing, or the plain reason there is none."""
    if planned["status"] == NOT_ATTEMPTED_AT_THIS_SIZE:
        evidence = (
            require_object(forward_skip["forward_evidence"], "forward_evidence")
            if forward_skip is not None
            else validate_forward_evidence_shape(planned.get("forward_evidence"))
        )
        return {
            "status": NOT_ATTEMPTED_AT_THIS_SIZE,
            "reason": FORWARD_SKIP_ROW_TEXT,
            "forward_evidence": evidence,
        }
    if planned["status"] != ADMITTED:
        return {"status": planned["status"], "reason": planned["reason"]}
    comparison = forward_comparison
    if comparison is None and isinstance(planned.get("forward_comparison"), dict):
        comparison = require_object(planned["forward_comparison"], "planned forward_comparison")
    comparison_field: JsonObject = (
        {"forward_comparison": comparison} if comparison is not None else {}
    )
    if cell.report is None:
        return _missing_report_result(cell, route_stop, forward_skip, comparison_field)
    times = extract_training_step_times(cell.report)
    estimated = times["median_step_ns"] is not None
    train_session = require_object(cell.report.get("train_session"), "train_session")
    limit_reason = train_session.get("limit_reason")
    if limit_reason == "step_safety_limit":
        no_estimate_reason = STEP_SAFETY_LIMIT_REASON
    elif limit_reason in {"scored_run_budget_seconds", POINT_WALL_TIME_LIMIT_REASON}:
        budget = TrainTimeBudget.from_parameters(
            require_object(cell.report["measurement_parameters"], "parameters")
        )
        limit_seconds = (
            budget.point_wall_time_limit_seconds
            if limit_reason == POINT_WALL_TIME_LIMIT_REASON
            else budget.scored_run_budget_seconds
        )
        no_estimate_reason = did_not_finish_within_budget_text(limit_seconds)
    else:
        no_estimate_reason = f"the run gave no step time: {times['outcome']}"
    return {
        # A run that stopped before its scored set (for example at the plan's wall time, slow-point
        # budget, or step safety limit) keeps its record but shows no time, with its stated reason.
        "status": "measured" if estimated else "no_estimate",
        "reason": None if estimated else no_estimate_reason,
        "label": TRAIN_SESSION_LABEL,
        "step_times": times,
        **comparison_field,
    }
