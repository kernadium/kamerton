"""Hardware-free replay of labelled ordinary bundles and their comparison closure."""

from __future__ import annotations

from decimal import DecimalException
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
    validate_relative_path,
)
from ..publication.comparison_cost import disclose_comparison_cost
from ..results.verify import verify_result_bundle
from ..runtime.source_binding import SOURCE_FIELDS
from ..storage.artifacts import file_record
from ..tuning.tuning_replay import tuning_comparison_report
from .comparison_inputs import COMPARISON_SCHEMA, MAX_BLOCK_BUDGET, comparison_contract
from .comparison_statistics import ARM_ORDER, RUNS_PER_BLOCK, compare_run_reports


def authenticated_file(root: Path, reference: JsonObject) -> Path:
    relative = validate_relative_path(
        require_string(reference["path"], "artifact path"), "artifact"
    )
    path = root / relative
    if file_record(root, path) != reference:
        raise BenchmarkError("BENCH_COMPARISON_ARTIFACT", "comparison artifact bytes differ")
    return path


def verify_run(
    root: Path,
    run: JsonObject,
    declaration: JsonObject,
    ordinal: int,
    *,
    expected_label: str | None = None,
) -> JsonObject:
    require_exact_fields(
        run,
        frozenset({"ordinal", "label", "started_ns", "finished_ns", "bundle", "raw", "report"}),
        "labelled comparison run",
    )
    label = expected_label or ARM_ORDER[ordinal % RUNS_PER_BLOCK]
    if run["ordinal"] != ordinal or run["label"] != label:
        raise BenchmarkError("BENCH_COMPARISON_ORDER", "run labels must follow exact ABBA order")
    started = require_integer(run["started_ns"], 1, (1 << 63) - 1, "run start")
    require_integer(run["finished_ns"], started, (1 << 63) - 1, "run finish")
    bundle = root / validate_relative_path(require_string(run["bundle"], "bundle"), "bundle")
    verify_result_bundle(bundle)
    raw = load_json(
        bundle / "raw.json", "ordinary observations", canonical=True, document_kind="raw"
    )
    report = load_json(
        bundle / "report.json", "ordinary report", canonical=True, document_kind="report"
    )
    if run["raw"] != raw or run["report"] != report:
        raise BenchmarkError(
            "BENCH_COMPARISON_ARTIFACT", "labelled observations differ from bundle"
        )
    if "tuning" in declaration:
        context = require_object(require_object(raw["tuning"], "tuning")["context"], "context")
        if (
            context["ordinal"] != ordinal
            or context["label"] != label
            or context["declaration"] != declaration
        ):
            raise BenchmarkError("BENCH_TUNING_CONTEXT", "run changed its declared procedure")
    plan = load_json(bundle / "plan.json", "retained plan")
    arm = require_object(require_object(declaration["arms"], "arms")[label], "arm")
    if (
        comparison_contract(plan) != declaration["contract"]
        or raw["plan_sha256"] != require_object(arm["plan"], "declared plan")["sha256"]
    ):
        raise BenchmarkError("BENCH_COMPARISON_CONTRACT", "run differs from predeclared plan")
    binding = require_object(raw["binding"], "binding")
    source = require_object(arm["source"], "arm source")
    if any(binding[name] != value for name, value in source.items()):
        raise BenchmarkError(
            "BENCH_COMPARISON_SOURCE", "run source differs from declared clean arm"
        )
    lock = require_object(raw["measurement_lock"], "continuous lock")
    if lock != declaration["measurement_lock"]:
        raise BenchmarkError("BENCH_COMPARISON_LOCK", "run used a different lock acquisition")
    return report


def replay_runs(
    root: Path, declaration: JsonObject, references: list[JsonValue]
) -> tuple[list[JsonObject], list[JsonValue]]:
    reports: list[JsonObject] = []
    runs: list[JsonValue] = []
    previous_finish = 0
    arm_identities: dict[str, JsonValue] = {}
    jobs: set[str] = set()
    for ordinal, value in enumerate(references):
        reference = require_object(value, "labelled run reference")
        run = load_json(
            authenticated_file(root, reference),
            "labelled run",
            canonical=True,
            document_kind="comparison_run",
        )
        report = verify_run(root, run, declaration, ordinal)
        job_id = require_string(require_object(run["raw"], "raw")["job_id"], "ordinary job id")
        if job_id in jobs:
            raise BenchmarkError(
                "BENCH_COMPARISON_REUSE", "ordinary job supplied more than one run"
            )
        jobs.add(job_id)
        started = require_integer(run["started_ns"], 1, (1 << 63) - 1, "run start")
        if started < previous_finish:
            raise BenchmarkError("BENCH_COMPARISON_ORDER", "ordinary runs overlapped or moved")
        previous_finish = require_integer(run["finished_ns"], started, (1 << 63) - 1, "run finish")
        label = require_string(run["label"], "label")
        identity = report["route_identity"]
        if label in arm_identities and arm_identities[label] != identity:
            raise BenchmarkError("BENCH_COMPARISON_BUILD", "an arm changed source/build identity")
        arm_identities[label] = identity
        reports.append(report)
        runs.append({"label": label, "ordinal": ordinal, "artifact": reference})
    return reports, runs


def comparison_report(
    root: Path,
    directory: Path,
    *,
    _ancestors: frozenset[str] = frozenset(),
) -> JsonObject:
    """An incomplete, altered or selectively retained block is not a comparison."""
    try:
        identity = str(directory.resolve(strict=True))
        if identity in _ancestors:
            raise BenchmarkError("BENCH_TUNING_HISTORY", "cyclic retained selection history")
        terminal = load_json(directory / "complete.json", "comparison completion", canonical=True)
        if "tuning_freeze" in terminal:
            result = tuning_comparison_report(
                root,
                directory,
                terminal,
                verify_run,
                lambda prior: comparison_report(root, prior, _ancestors=_ancestors | {identity}),
            )
        else:
            result = _comparison_report(root, directory, terminal)
        result["wall_time_breakdown"] = disclose_comparison_cost(root, directory)
        return result
    except (KeyError, TypeError, ValueError, IndexError, DecimalException) as error:
        raise BenchmarkError(
            "BENCH_COMPARISON_REPLAY", "comparison closure is incomplete or malformed"
        ) from error


def _comparison_report(root: Path, directory: Path, terminal: JsonObject) -> JsonObject:
    require_exact_fields(terminal, frozenset({"declaration", "runs", "result"}), "completion")
    declaration = load_json(
        authenticated_file(root, require_object(terminal["declaration"], "declaration reference")),
        "comparison declaration",
        canonical=True,
    )
    require_exact_fields(
        declaration,
        frozenset(
            {
                "schema",
                "block_budget",
                "arms",
                "contract",
                "lock_identity",
                "publication_eligible",
                "comparison_id",
                "measurement_lock",
            }
        ),
        "comparison declaration",
    )
    if (
        declaration["schema"] != COMPARISON_SCHEMA
        or declaration["publication_eligible"] is not False
    ):
        raise BenchmarkError("BENCH_COMPARISON_SCHEMA", "comparison must remain diagnostic")
    budget = require_integer(declaration["block_budget"], 1, MAX_BLOCK_BUDGET, "block budget")
    if declaration["comparison_id"] != directory.name:
        raise BenchmarkError(
            "BENCH_COMPARISON_REPLAY", "comparison identifier differs from directory"
        )
    _verify_declaration(declaration)
    references = require_array(terminal["runs"], "runs")
    if len(references) > budget * RUNS_PER_BLOCK:
        raise BenchmarkError("BENCH_COMPARISON_BUDGET", "run count exceeds predeclared budget")
    reports, runs = replay_runs(root, declaration, references)
    result = compare_run_reports(reports)
    if len(reports) > budget * RUNS_PER_BLOCK or result != terminal["result"]:
        raise BenchmarkError("BENCH_COMPARISON_REPLAY", "budget or computed comparison differs")
    _verify_stopping_rule(reports, budget, result)
    return {
        "kind": "comparison",
        "comparison_id": declaration["comparison_id"],
        "block_budget": budget,
        "publication_eligible": False,
        "measurement_claim": "none",
        "result": result,
        "declaration": terminal["declaration"],
        "runs": runs,
    }


def _verify_declaration(declaration: JsonObject) -> None:
    arms = require_object(declaration["arms"], "comparison arms")
    require_exact_fields(arms, frozenset({"baseline", "change"}), "comparison arms")
    for value in arms.values():
        arm = require_object(value, "arm")
        require_exact_fields(arm, frozenset({"repository_root", "source", "plan"}), "arm")
        require_exact_fields(
            require_object(arm["source"], "source"),
            frozenset(SOURCE_FIELDS),
            "independent arm source",
        )
    lock = require_object(declaration["measurement_lock"], "lock acquisition")
    if lock["resolved_path"] != declaration["lock_identity"]:
        raise BenchmarkError("BENCH_COMPARISON_LOCK", "declared shared lock path differs")


def _verify_stopping_rule(reports: list[JsonObject], budget: int, result: JsonObject) -> None:
    blocks = len(reports) // RUNS_PER_BLOCK
    if blocks < budget and result["status"] == "inconclusive":
        raise BenchmarkError(
            "BENCH_COMPARISON_PARTIAL", "inconclusive session budget is incomplete"
        )
    for boundary in range(RUNS_PER_BLOCK, len(reports), RUNS_PER_BLOCK):
        if compare_run_reports(reports[:boundary])["status"] != "inconclusive":
            raise BenchmarkError(
                "BENCH_COMPARISON_BUDGET", "repeat followed a conclusive/unranked block"
            )
