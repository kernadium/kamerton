"""Read-only training plans index loading and run-scoped route-stop verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    parse_json_bytes,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
)
from ..preview.preview_results import Cell
from ..runtime.route_inputs import authenticated_reference
from ..storage.store import FileStore
from . import ADMITTED, INDEX_SCHEMA, plan_identity, plan_prefix
from .forward_skip_verify import RouteForwardSkipQuery, verify_route_forward_skips
from .route_run_cells import (
    RunBundleContext,
    StoreJobIndex,
    count_step_limit_cells,
    load_run_point_cells,
    merge_route_run_cells,
)
from .training_profiles import training_point_order

ROUTE_STOPPED_REASON = "not run: the route ended after a second stop at the step safety limit"
UNMEASURABLE_OUTCOME = "unmeasurable_within_plan_limits"
ROUTE_STOP_SCHEMA = "kamerton.training-route-stop/v1"
ROUTE_RUN_SCHEMA = "kamerton.training-route-run/v1"
ROUTE_STOP_DIRECTORY = Path("training-route-stops")
ROUTE_STEP_SAFETY_STOP_LIMIT = 2
_ROUTE_RUN_FIELDS = frozenset(
    {
        "schema",
        "run_id",
        "route_id",
        "index_sha256",
        "ended_at_second_step_safety_stop",
        "point_bundles",
        "skipped_point_ids",
    }
)
_OPTIONAL_ROUTE_RUN_FIELDS = frozenset({"forward_skipped_point_ids", "forward_comparisons"})
_ROUTE_STOP_FIELDS = frozenset(
    {
        "schema",
        "run_id",
        "route_id",
        "point_id",
        "plan_id",
        "plan_sha256",
        "outcome",
        "reason",
        "triggering_stops",
    }
)
_TRIGGER_FIELDS = frozenset({"point_id", "plan_id", "plan_sha256", "result_bundle"})
type _PointRank = tuple[int, int, int, str]


@dataclass(frozen=True, slots=True)
class RouteStopQuery:
    """Prepared training index and verified cells used to verify route stops."""

    index_sha256: str
    profiles: list[JsonObject]
    planned: dict[str, JsonObject]
    cells: dict[tuple[str, str], Cell]
    plan_hashes: dict[str, str]
    root: Path | None = None


@dataclass(frozen=True, slots=True)
class PointTarget:
    """Closed target identity for one admitted route/point plan."""

    route_id: str
    point_id: str
    plan_id: str
    plan_sha256: str


@dataclass(frozen=True, slots=True)
class _StopVerifyContext:
    store_root: Path
    root: Path
    run_id: str
    index_sha256: str
    ranks: dict[str, _PointRank]
    cells: dict[tuple[str, str], Cell]
    plan_hashes: dict[str, str]


@dataclass(frozen=True, slots=True)
class VerifiedRouteState:
    """Same-run verified cells, route-stop records, and forward-skip records across all routes."""

    cells: dict[tuple[str, str], Cell]
    stops: dict[tuple[str, str], JsonObject]
    forward_skips: dict[tuple[str, str], JsonObject]
    forward_comparisons: dict[tuple[str, str], JsonObject]


@dataclass(frozen=True, slots=True)
class _LatestRouteRun:
    run_id: str
    run_dir: Path
    ended: bool
    point_bundles: dict[str, str]
    skipped_point_ids: tuple[str, ...]
    forward_skipped_point_ids: tuple[str, ...] = ()
    forward_comparisons: dict[str, JsonObject] | None = None


def load_training_plans_index(
    index_path: Path,
) -> tuple[JsonObject, list[JsonObject], dict[str, JsonObject]]:
    """Load and validate the top-level training-plans.json structure."""
    index = load_json(index_path, "training plans", canonical=True)
    if index.get("schema") != INDEX_SCHEMA:
        raise BenchmarkError("BENCH_TRAINING_REPORT", "the training plans' version differs")
    profiles = [require_object(value, "profile") for value in require_array(index["profiles"], "")]
    planned = {
        require_string(route["route_id"], "route id"): route
        for route in (
            require_object(value, "route") for value in require_array(index["routes"], "")
        )
    }
    return index, profiles, planned


def indexed_plan_hashes(root: Path, routes: dict[str, JsonObject]) -> dict[str, str]:
    """Verify admitted plan digests before running or reporting from this exact preparation."""
    hashes: dict[str, str] = {}
    for route_id, route in routes.items():
        for value in require_array(route["points"], "points"):
            point = require_object(value, "point")
            if point["status"] != ADMITTED:
                continue
            identity = plan_identity(route_id, require_string(point["point_id"], "point id"))
            reference = require_object(point["plan"], "indexed plan")
            document = parse_json_bytes(authenticated_reference(root, reference), "indexed plan")
            if document.get("plan_id") != identity:
                raise BenchmarkError("BENCH_TRAINING_REPORT", "indexed plan names another point")
            hashes[identity] = require_string(reference["sha256"], "indexed plan hash")
    return hashes


def _profile_rank(profile: JsonObject) -> _PointRank:
    return training_point_order(
        require_string(profile["network_id"], "network_id"),
        require_integer(profile["batch_size"], 1, 1 << 30, "batch_size"),
        require_string(profile["optimizer_variant"], "optimizer_variant"),
        require_string(profile["point_id"], "point_id"),
    )


def ordered_training_profiles(profiles: list[JsonObject]) -> list[JsonObject]:
    return sorted(profiles, key=_profile_rank)


def route_run_filename(route_id: str) -> str:
    if not route_id or "/" in route_id or "\\" in route_id or ".." in route_id:
        raise BenchmarkError("BENCH_TRAINING_REPORT", f"invalid route identifier {route_id!r}")
    return f"route-{route_id}.json"


def route_stop_filename(plan_id: str, plan_sha256: str) -> str:
    return f"{plan_id}-{plan_sha256[:16]}.json"


def _verify_trigger_bundle(cell: Cell, trigger_point: str, trigger_bundle: str, root: Path) -> None:
    if cell.bundle is None:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            f"route stop trigger {trigger_point!r} lacks a verified result bundle",
        )
    try:
        actual_bundle = cell.bundle.relative_to(root).as_posix()
    except ValueError as caught_error:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            f"route stop trigger {trigger_point!r} bundle escapes the store",
        ) from caught_error
    if actual_bundle != trigger_bundle:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            f"route stop trigger {trigger_point!r} result_bundle differs from verified cell bundle",
        )


def _verify_trigger_stop(
    trigger: JsonObject, target: PointTarget, verify: _StopVerifyContext
) -> str:
    require_exact_fields(trigger, _TRIGGER_FIELDS, "route stop trigger")
    trigger_point = require_string(trigger["point_id"], "trigger point_id")
    if (
        trigger_point not in verify.ranks
        or verify.ranks[trigger_point] >= verify.ranks[target.point_id]
    ):
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            f"route stop trigger {trigger_point!r} must precede skipped point {target.point_id!r}",
        )
    expected_plan = plan_identity(target.route_id, trigger_point)
    expected_hash = verify.plan_hashes.get(expected_plan)
    if (
        expected_hash is None
        or trigger["plan_id"] != expected_plan
        or trigger["plan_sha256"] != expected_hash
    ):
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            f"route stop trigger {trigger_point!r} does not match this preparation's plan",
        )
    trigger_bundle = require_string(trigger["result_bundle"], "trigger result_bundle")
    cell = verify.cells.get((plan_prefix(target.route_id), trigger_point))
    if cell is None or cell.report is None:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            f"route stop trigger {trigger_point!r} lacks a verified result report",
        )
    _verify_trigger_bundle(cell, trigger_point, trigger_bundle, verify.store_root)
    train_session = require_object(cell.report.get("train_session"), "trigger train_session")
    if train_session.get("limit_reason") != "step_safety_limit":
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            f"route stop trigger {trigger_point!r} did not stop at step_safety_limit",
        )
    return trigger_point


def _verify_route_stop_record(
    path: Path, target: PointTarget, verify: _StopVerifyContext
) -> JsonObject:
    if path.is_symlink() or not path.is_file():
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT", f"training route stop {path.name!r} must be a regular file"
        )
    record = load_json(path, "training route stop", canonical=True)
    require_exact_fields(record, _ROUTE_STOP_FIELDS, "training route stop")
    if (
        record["schema"] != ROUTE_STOP_SCHEMA
        or record["run_id"] != verify.run_id
        or record["route_id"] != target.route_id
        or record["point_id"] != target.point_id
        or record["plan_id"] != target.plan_id
        or record["plan_sha256"] != target.plan_sha256
    ):
        raise BenchmarkError("BENCH_TRAINING_REPORT", "training route stop identity differs")
    if record["outcome"] != UNMEASURABLE_OUTCOME or record["reason"] != ROUTE_STOPPED_REASON:
        raise BenchmarkError("BENCH_TRAINING_REPORT", "training route stop reason/outcome differs")
    cell = verify.cells.get((plan_prefix(target.route_id), target.point_id))
    if cell is not None and cell.report is not None:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            f"point {target.point_id!r} cannot have both a measured report and a route-stop record",
        )
    triggers = require_array(record["triggering_stops"], "triggering_stops")
    if len(triggers) != ROUTE_STEP_SAFETY_STOP_LIMIT:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT", "training route stop requires exactly two triggering stops"
        )
    seen_points: set[str] = set()
    for item in triggers:
        trigger_point = _verify_trigger_stop(
            require_object(item, "route stop trigger"), target, verify
        )
        if trigger_point in seen_points:
            raise BenchmarkError("BENCH_TRAINING_REPORT", "duplicate route stop trigger point")
        seen_points.add(trigger_point)
    return record


def _load_route_run_record(
    run_dir: Path, route_id: str, index_sha256: str
) -> _LatestRouteRun | None:
    candidate = run_dir / route_run_filename(route_id)
    if not candidate.exists() and not candidate.is_symlink():
        return None
    if candidate.is_symlink() or not candidate.is_file():
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT", "training route run record must be a regular file"
        )
    record = load_json(candidate, "training route run", canonical=True)
    expected_fields = _ROUTE_RUN_FIELDS | (_OPTIONAL_ROUTE_RUN_FIELDS & record.keys())
    require_exact_fields(record, expected_fields, "training route run")
    if (
        record["schema"] != ROUTE_RUN_SCHEMA
        or record["run_id"] != run_dir.name
        or record["route_id"] != route_id
    ):
        raise BenchmarkError("BENCH_TRAINING_REPORT", "training route run identity differs")
    if record["index_sha256"] != index_sha256:
        return None
    ended = record["ended_at_second_step_safety_stop"]
    if type(ended) is not bool:
        raise BenchmarkError("BENCH_TRAINING_REPORT", "training route run ended flag must be bool")
    raw_bundles = require_object(record["point_bundles"], "point_bundles")
    point_bundles = {
        require_string(point_id, "point_bundles point_id"): require_string(
            bundle_rel, "point_bundles result_bundle"
        )
        for point_id, bundle_rel in raw_bundles.items()
    }
    skipped = tuple(
        require_string(item, "skipped point")
        for item in require_array(record["skipped_point_ids"], "skipped_point_ids")
    )
    if len(set(skipped)) != len(skipped):
        raise BenchmarkError("BENCH_TRAINING_REPORT", "duplicate skipped point in route run")
    if not ended and skipped:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT", "route run lists skipped points without ending at 2nd stop"
        )
    forward_skipped = tuple(
        require_string(item, "forward skipped point")
        for item in require_array(
            record.get("forward_skipped_point_ids", []), "forward_skipped_point_ids"
        )
    )
    if len(set(forward_skipped)) != len(forward_skipped):
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT", "duplicate forward-skipped point in route run"
        )
    if set(forward_skipped) & (set(skipped) | set(point_bundles)):
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT", "forward-skipped point overlaps executed or stopped point"
        )
    raw_comparisons = record.get("forward_comparisons")
    comparisons = (
        {
            require_string(point_id, "forward_comparisons point_id"): require_object(
                value, "forward comparison"
            )
            for point_id, value in require_object(raw_comparisons, "forward_comparisons").items()
        }
        if raw_comparisons is not None
        else {}
    )
    return _LatestRouteRun(
        run_dir.name, run_dir, ended, point_bundles, skipped, forward_skipped, comparisons
    )


def _list_run_directories(stop_dir: Path) -> list[Path]:
    run_dirs: list[Path] = []
    for entry in sorted(stop_dir.iterdir()):
        if entry.is_symlink() or not entry.is_dir():
            raise BenchmarkError(
                "BENCH_TRAINING_REPORT", "training-route-stops may contain only run directories"
            )
        run_dirs.append(entry)
    return run_dirs


def _latest_route_runs(
    stop_dir: Path, planned: dict[str, JsonObject], index_sha256: str
) -> dict[str, _LatestRouteRun]:
    latest: dict[str, _LatestRouteRun] = {}
    for run_dir in _list_run_directories(stop_dir):
        for route_id in planned:
            parsed = _load_route_run_record(run_dir, route_id, index_sha256)
            if parsed is not None:
                latest[route_id] = parsed
    return latest


def _verify_route_current_stops(
    route_id: str,
    latest: _LatestRouteRun,
    admitted_ids: set[str],
    verify: _StopVerifyContext,
) -> dict[tuple[str, str], JsonObject]:
    route_prefix = plan_prefix(route_id) + "-"
    expected_files: dict[str, PointTarget] = {}
    for point_id in latest.skipped_point_ids:
        if point_id not in admitted_ids:
            raise BenchmarkError(
                "BENCH_TRAINING_REPORT", f"route run skipped unadmitted point {point_id!r}"
            )
        plan_id = plan_identity(route_id, point_id)
        plan_hash = verify.plan_hashes[plan_id]
        expected_files[route_stop_filename(plan_id, plan_hash)] = PointTarget(
            route_id, point_id, plan_id, plan_hash
        )
    actual_route_files = {
        entry.name
        for entry in latest.run_dir.iterdir()
        if entry.name.startswith(route_prefix) and entry.name.endswith(".json")
    }
    if actual_route_files != set(expected_files):
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            f"route {route_id!r} stop files in {latest.run_id!r} do not match its run record",
        )
    return {
        (route_id, target.point_id): _verify_route_stop_record(
            latest.run_dir / filename, target, verify
        )
        for filename, target in sorted(expected_files.items())
    }


def _verify_route_forward_skips(
    route_id: str,
    latest: _LatestRouteRun,
    route_points: dict[str, JsonObject],
    verify: _StopVerifyContext,
) -> dict[tuple[str, str], JsonObject]:
    return verify_route_forward_skips(
        RouteForwardSkipQuery(
            root=verify.root,
            run_id=verify.run_id,
            run_dir=latest.run_dir,
            route_id=route_id,
            index_sha256=verify.index_sha256,
            forward_skipped_point_ids=latest.forward_skipped_point_ids,
            route_points=route_points,
            plan_hashes=verify.plan_hashes,
            cells=verify.cells,
        )
    )


def load_verified_route_state(store: FileStore, query: RouteStopQuery) -> VerifiedRouteState:
    """Resolve same-run verified cells, route-stop records, and forward skips per route."""
    merged_cells = dict(query.cells)
    stop_dir = store.root / ROUTE_STOP_DIRECTORY
    if not stop_dir.exists() and not stop_dir.is_symlink():
        return VerifiedRouteState(merged_cells, {}, {}, {})
    if stop_dir.is_symlink() or not stop_dir.is_dir():
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT", "training-route-stops must be a regular directory"
        )
    ranks = {
        require_string(profile["point_id"], "point_id"): _profile_rank(profile)
        for profile in query.profiles
    }
    latest_by_route = _latest_route_runs(stop_dir, query.planned, query.index_sha256)
    if not latest_by_route:
        return VerifiedRouteState(merged_cells, {}, {}, {})
    bundle_ctx = RunBundleContext(
        store=store,
        job_index=StoreJobIndex.from_store(store),
        plan_hashes=query.plan_hashes,
        base_cells=query.cells,
    )
    verified: dict[tuple[str, str], JsonObject] = {}
    verified_skips: dict[tuple[str, str], JsonObject] = {}
    verified_comparisons: dict[tuple[str, str], JsonObject] = {}
    resolved_root = query.root if query.root is not None else store.root
    for route_id, latest in latest_by_route.items():
        route_point_objs = [
            require_object(item, "point")
            for item in require_array(query.planned[route_id]["points"], "points")
        ]
        route_points_by_id = {
            require_string(point["point_id"], "point_id"): point for point in route_point_objs
        }
        admitted_ids = {
            point_id
            for point_id, point in route_points_by_id.items()
            if point["status"] == ADMITTED
        }
        run_cells = load_run_point_cells(bundle_ctx, route_id, latest.point_bundles, admitted_ids)
        if latest.ended:
            stop_count = count_step_limit_cells(run_cells)
            if stop_count < ROUTE_STEP_SAFETY_STOP_LIMIT:
                raise BenchmarkError(
                    "BENCH_TRAINING_REPORT",
                    f"route {route_id!r} ended at 2nd stop with only {stop_count} stop cells",
                )
        verify = _StopVerifyContext(
            store_root=store.root,
            root=resolved_root,
            run_id=latest.run_id,
            index_sha256=query.index_sha256,
            ranks=ranks,
            cells=run_cells,
            plan_hashes=query.plan_hashes,
        )
        route_stops = _verify_route_current_stops(route_id, latest, admitted_ids, verify)
        forward_skips = _verify_route_forward_skips(route_id, latest, route_points_by_id, verify)
        all_skipped = (*latest.skipped_point_ids, *latest.forward_skipped_point_ids)
        merge_route_run_cells(
            bundle_ctx, (route_id, run_cells, all_skipped), merged_cells, route_stops
        )
        verified.update(route_stops)
        verified_skips.update(forward_skips)
        for point_id, comparison in (latest.forward_comparisons or {}).items():
            verified_comparisons[(route_id, point_id)] = comparison
    return VerifiedRouteState(merged_cells, verified, verified_skips, verified_comparisons)


__all__ = [
    "ROUTE_RUN_SCHEMA",
    "ROUTE_STEP_SAFETY_STOP_LIMIT",
    "ROUTE_STOPPED_REASON",
    "ROUTE_STOP_DIRECTORY",
    "ROUTE_STOP_SCHEMA",
    "UNMEASURABLE_OUTCOME",
    "PointTarget",
    "RouteStopQuery",
    "VerifiedRouteState",
    "indexed_plan_hashes",
    "load_training_plans_index",
    "load_verified_route_state",
    "ordered_training_profiles",
    "route_run_filename",
    "route_stop_filename",
]
