"""Untimed workload-specific training tuning fill and bundle tuning-digest checks."""

from __future__ import annotations

import secrets
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from ..forward_session import derive_correctness_plan_document
from ..hardware_limits.campaign_probe_state import atomic_write_canonical_json
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_array,
    require_object,
    require_string,
)
from ..publication.tuning_phase import FILL_RECORD
from ..route_runner import tuning
from ..route_runner.tuning import TuningFillRequest, WorkloadFillScope, training_workload_key
from ..storage.store import FileStore
from .selection import CampaignRoute
from .state import StageRuntime
from .training_fill_receipts import (
    TRAINING_FILL_RECEIPT_FILENAME,
    TRAINING_FILL_RECEIPT_SCHEMA,
    TRAINING_FILLS_DIRECTORY,
    FillReceiptOutcome,
    FillReceiptTarget,
    attach_training_fill_receipt,
    complete_fill_receipt,
    existing_training_fill_receipt,
    load_and_validate_receipt,
    prepare_fill_receipt,
    receipt_for_adopted_job,
    relative_receipt_path,
    training_fill_receipt_location,
    tuning_choices_sha256,
)


@dataclass(frozen=True, slots=True)
class TrainingFillOutcome:
    """Verified untimed training-fill status, expected post-fill store digest, and receipt path."""

    status: str
    expected_tuning_choices_sha256: str | None
    receipt_path: Path | None


def _derive_correctness_plan(root: Path, timed_plan_path: Path, plan_document: JsonObject) -> Path:
    """Write a sibling report_kind=correctness training plan inside repository_root."""
    resolved_root = root.resolve(strict=True)
    resolved_timed = (
        timed_plan_path if timed_plan_path.is_absolute() else resolved_root / timed_plan_path
    ).resolve(strict=True)
    if not resolved_timed.is_relative_to(resolved_root):
        raise BenchmarkError("BENCH_PLAN_LOCATION", "training plan must stay inside repository")
    correctness = derive_correctness_plan_document(plan_document)
    payload = canonical_json_bytes(correctness)
    target = resolved_timed.with_name(f"{resolved_timed.stem}-correctness.json")
    if target.is_symlink():
        raise BenchmarkError("BENCH_PLAN_LOCATION", "correctness training plan cannot be a symlink")
    if target.exists():
        if read_regular_file(target) != payload:
            raise BenchmarkError(
                "BENCH_PLAN_DRIFT",
                f"existing correctness training plan differs from timed plan: {target.name}",
            )
        return target.relative_to(resolved_root)
    atomic_write_canonical_json(target, correctness)
    return target.relative_to(resolved_root)


def _find_tuning_fill_record(attempt_dir: Path, receipt_dir: Path) -> str | None:
    resolved_attempt = attempt_dir.resolve(strict=True)
    matches = sorted(resolved_attempt.rglob(FILL_RECORD))
    if not matches:
        return None
    return matches[0].relative_to(receipt_dir).as_posix()


def run_training_tuning_fill(
    runtime: StageRuntime,
    route: CampaignRoute,
    plan_path: Path,
    tuning_store: Path,
    *,
    attempt_number: int,
) -> TrainingFillOutcome:
    """Populate declared tuning roots for an admitted training plan in an isolated untimed store."""
    if not route.tuning_roots:
        return TrainingFillOutcome("not_applicable", None, None)
    resolved_plan = plan_path if plan_path.is_absolute() else runtime.root / plan_path
    plan_document = load_json(resolved_plan, "training plan")
    workload_key = training_workload_key(plan_document)
    reused_sha, state, rel_dir, receipt_path = prepare_fill_receipt(
        runtime, route, tuning_store, workload_key, attempt_number
    )
    if state is None:
        return TrainingFillOutcome("already_populated", reused_sha, receipt_path)
    correctness_plan = _derive_correctness_plan(runtime.root, resolved_plan, plan_document)
    attempt_leaf = f"attempt-{attempt_number}-{secrets.token_hex(4)}"
    attempt_dir = runtime.store.create_directory(rel_dir / attempt_leaf)
    require_change_from = state.initial_before_sha if state.initial_before_populated else None
    with closing(runtime.store.child_store(attempt_dir)) as fill_parent:
        fill_status = tuning.run_tuning_fill(
            runtime.root,
            fill_parent,
            TuningFillRequest(
                route_id=route.route_id,
                tuning_roots=route.tuning_roots,
                reads_tuning_phase=route.reads_tuning_phase,
                correctness_plan=correctness_plan,
                store_path=tuning_store,
                mode="always",
                workload_key=workload_key,
                fill_environment=route.fill_environment,
                require_store_change_from_sha256=require_change_from,
            ),
        )
    after_sha = tuning_choices_sha256(route.tuning_roots, tuning_store)
    complete_fill_receipt(
        receipt_path,
        FillReceiptTarget(route, tuning_store, workload_key),
        state,
        FillReceiptOutcome(
            "completed",
            fill_status,
            after_sha,
            _find_tuning_fill_record(attempt_dir, receipt_path.parent),
        ),
    )
    return TrainingFillOutcome(fill_status, after_sha, receipt_path)


def _verify_replay_roots(same_comp: JsonObject, tuning_roots: tuple[str, ...]) -> None:
    choices_doc = require_object(same_comp.get("tuning_choices"), "tuning_choices")
    root_rows = {
        require_string(require_object(row, "tuning root").get("root"), "root"): require_object(
            row, "tuning root"
        )
        for row in require_array(choices_doc.get("roots"), "tuning_choices.roots")
    }
    for root_name in tuning_roots:
        row = root_rows.get(root_name)
        if (
            row is None
            or row.get("status") != "present"
            or not require_array(row.get("files"), "files")
        ):
            raise BenchmarkError(
                "BENCH_SAME_COMPUTATION",
                f"measured training bundle lacks populated replay choices for root {root_name!r}",
            )


def verify_training_replay_evidence(
    store: FileStore,
    route: CampaignRoute,
    attempt: JsonObject,
    tuning_store: Path,
    fill_outcome: TrainingFillOutcome,
) -> None:
    """Verify recorded tuning store, phase, populated roots, and post-fill store digest."""
    if not route.tuning_roots:
        return
    bundles = require_array(attempt.get("result_bundles"), "result_bundles")
    if len(bundles) != 1:
        raise BenchmarkError("BENCH_TRAINING_RUN", "training plan must produce one result bundle")
    bundle_dir = store.root / require_string(bundles[0], "result bundle")
    raw = load_json(bundle_dir / "raw.json", "training raw record", canonical=True)
    binding = require_object(raw.get("binding"), "binding")
    same_comp = require_object(binding.get("same_computation"), "same_computation")
    settings = require_object(same_comp.get("execution_settings"), "execution_settings")
    if settings.get("tuning_store") != str(tuning_store):
        raise BenchmarkError(
            "BENCH_SAME_COMPUTATION",
            "measured training bundle did not record the campaign tuning store",
        )
    expected_phase = "replay" if route.reads_tuning_phase else None
    if settings.get("tuning_phase") != expected_phase:
        raise BenchmarkError(
            "BENCH_SAME_COMPUTATION",
            f"measured training bundle recorded tuning_phase={settings.get('tuning_phase')!r}, "
            f"expected {expected_phase!r}",
        )
    choices_sha = require_string(
        same_comp.get("tuning_choices_sha256"), "same_computation.tuning_choices_sha256"
    )
    if binding.get("tuning_choices_sha256") != choices_sha:
        raise BenchmarkError(
            "BENCH_SAME_COMPUTATION", "measured training binding tuning_choices_sha256 differs"
        )
    if (
        fill_outcome.expected_tuning_choices_sha256 is not None
        and choices_sha != fill_outcome.expected_tuning_choices_sha256
    ):
        raise BenchmarkError(
            "BENCH_SAME_COMPUTATION",
            "measured training bundle tuning_choices_sha256 differs from post-fill store digest",
        )
    _verify_replay_roots(same_comp, route.tuning_roots)


def _job_plan_path(root: Path, store: FileStore, terminal_attempt: JsonObject) -> Path:
    job_id = require_string(terminal_attempt.get("job_id"), "job_id")
    for job in store.jobs():
        if job.get("job_id") == job_id:
            raw_plan = require_string(job.get("plan_path"), "plan_path")
            candidate = Path(raw_plan)
            return candidate if candidate.is_absolute() else root / candidate
    raise BenchmarkError(
        "BENCH_SAME_COMPUTATION", f"adopted training job {job_id!r} missing from store queue"
    )


def verify_adopted_training_replay(
    root: Path,
    store: FileStore,
    route: CampaignRoute,
    terminal_attempt: JsonObject,
    tuning_store: Path,
) -> Path | None:
    """Verify completed fill receipt, marker, and bundle tuning digests before adoption."""
    if not route.tuning_roots:
        return None
    plan_path = _job_plan_path(root, store, terminal_attempt)
    plan_document = load_json(plan_path, "training plan")
    workload_key = training_workload_key(plan_document)
    _rel_dir, receipt_path = training_fill_receipt_location(
        store, route.route_id, tuning_store, workload_key
    )
    receipt = load_and_validate_receipt(receipt_path, route, tuning_store, workload_key)
    if receipt["status"] != "completed":
        raise BenchmarkError(
            "BENCH_SAME_COMPUTATION",
            "cannot adopt training attempt while training fill receipt is unfinished",
        )
    expected_after = require_string(
        receipt.get("after_tuning_choices_sha256"), "after_tuning_choices_sha256"
    )
    scope = WorkloadFillScope(route.route_id, workload_key)
    if not tuning.tuning_store_populated(
        tuning_store, route.tuning_roots, xla=route.reads_tuning_phase, scope=scope
    ):
        raise BenchmarkError(
            "BENCH_SAME_COMPUTATION",
            "cannot adopt training attempt without a populated workload tuning store",
        )
    outcome = TrainingFillOutcome(str(receipt["fill_status"]), expected_after, receipt_path)
    verify_training_replay_evidence(store, route, terminal_attempt, tuning_store, outcome)
    return receipt_path


__all__ = [
    "TRAINING_FILLS_DIRECTORY",
    "TRAINING_FILL_RECEIPT_FILENAME",
    "TRAINING_FILL_RECEIPT_SCHEMA",
    "TrainingFillOutcome",
    "attach_training_fill_receipt",
    "existing_training_fill_receipt",
    "receipt_for_adopted_job",
    "relative_receipt_path",
    "run_training_tuning_fill",
    "training_fill_receipt_location",
    "verify_adopted_training_replay",
    "verify_training_replay_evidence",
]
