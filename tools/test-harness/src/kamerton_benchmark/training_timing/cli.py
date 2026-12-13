"""Commands that write the training timing plans and the training report."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..jsonio import JsonObject, canonical_json_bytes, require_array
from ..preview.preview_page import write_page
from ..storage.queue_control import default_actor
from ..storage.store import FileStore

if TYPE_CHECKING:
    from .plan_writer import TrainingPlanOptions
    from .runner import TrainingRunOptions

type _Finish = Callable[..., None]
type _AddArguments = Callable[[argparse.ArgumentParser], None]


def _register_run_training_plans_parser[Parser: argparse.ArgumentParser](
    commands: argparse._SubParsersAction[Parser], finish: _Finish
) -> None:
    runner = commands.add_parser(
        "run-training-plans",
        help=(
            "run admitted training plans smallest-to-largest per route; end a route after its "
            "second stop at the step safety limit. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    runner.add_argument(
        "--plans", required=True, type=Path, help="training-plans.json from prepare-training-plans"
    )
    runner.add_argument(
        "--route",
        action="append",
        default=[],
        metavar="ROUTE",
        help="run only named route(s) from the index (repeatable; omit for all admitted routes)",
    )
    runner.add_argument(
        "--retry-when-busy",
        action="store_true",
        help="retry runs refused only because the host was busy",
    )
    runner.add_argument(
        "--dry-run",
        action="store_true",
        help="list planned route/point execution order without launching engines",
    )
    runner.add_argument(
        "--output",
        dest="summary_path",
        type=Path,
        help="optional path where the canonical JSON summary is created once",
    )
    runner.add_argument(
        "--forward-summary",
        action="append",
        default=[],
        type=Path,
        metavar="PATH",
        help="same-run routes-summary.json path(s) used to resolve the forward-pass skip rule",
    )
    runner.add_argument(
        "--actor",
        default=default_actor(),
        help="audit label only; not authentication",
    )
    finish(runner, "run-training-plans", _run_plans_command)


def register_training_commands[Parser: argparse.ArgumentParser](
    commands: argparse._SubParsersAction[Parser],
    finish: _Finish,
    add_fitness_check: _AddArguments,
) -> None:
    """Register prepare-training-plans; changed fitness checks use the forward plans' option."""
    prepare = commands.add_parser(
        "prepare-training-plans",
        help="write training timing plans for every registered route, with each route's admission",
    )
    prepare.add_argument(
        "--output-directory",
        required=True,
        type=Path,
        help="new folder inside the checkout; created once, never rewritten",
    )
    prepare.add_argument("--lock", required=True, type=Path, help="absolute shared lock path")
    prepare.add_argument(
        "--route", help="prepare one registered route; every other route is listed as not selected"
    )
    prepare.add_argument(
        "--gpu-device-path", type=Path, help="GPU routes only: device directory under /sys"
    )
    prepare.add_argument(
        "--observe-runtime",
        action="store_true",
        help="LAUNCH untimed Julia/Python runtime probes under the lock when none is cached",
    )
    prepare.add_argument(
        "--scored-run-budget-seconds",
        type=int,
        help="a shorter per-point scored-RUN time budget for a trial (at most the training "
        "scored-run budget); each plan records it as a stated change",
    )
    prepare.add_argument(
        "--answer-wait-limit-seconds",
        type=int,
        help="override the READY and FINISH engine answer wait limit (default 3600 s); "
        "each plan records any non-default value as a stated change",
    )
    prepare.add_argument(
        "--forward-summary",
        action="append",
        default=[],
        type=Path,
        metavar="PATH",
        help="same-run routes-summary.json path(s) for a staged training plan after forward points",
    )
    add_fitness_check(prepare)
    finish(prepare, "prepare-training-plans", _prepare_command)
    _register_run_training_plans_parser(commands, finish)


def _run_plans_command(arguments: argparse.Namespace, root: Path, store: FileStore) -> JsonObject:
    runner = import_module(__package__ + ".runner")
    options = cast(
        "TrainingRunOptions",
        runner.TrainingRunOptions(
            routes=tuple(arguments.route),
            retry_when_busy=bool(arguments.retry_when_busy),
            dry_run=bool(arguments.dry_run),
            output_path=arguments.summary_path,
            deferred_retries=True,
            forward_summaries=tuple(path.absolute() for path in arguments.forward_summary),
        ),
    )
    return cast(
        JsonObject, runner.run_training_plans(root, store, arguments.plans.absolute(), options)
    )


def _prepare_command(arguments: argparse.Namespace, root: Path, store: FileStore) -> JsonObject:
    # Loaded on use, as the learning commands do: binding routes imports every route family.
    writer = import_module(__package__ + ".plan_writer")
    cells = import_module("..learning.route_cells", __package__)
    options = cast(
        "TrainingPlanOptions",
        writer.TrainingPlanOptions(
            arguments.output_directory,
            cells.PlanPreparationOptions(
                route_selector=arguments.route,
                lock_path=arguments.lock,
                gpu_device_path=arguments.gpu_device_path,
                observe_runtime=bool(arguments.observe_runtime),
            ),
            tuple(arguments.fitness_check),
            arguments.scored_run_budget_seconds,
            arguments.answer_wait_limit_seconds,
            tuple(path.absolute() for path in arguments.forward_summary),
        ),
    )
    return cast(JsonObject, writer.prepare_training_plans(root, store, options))


def register_training_report_command[Parser: argparse.ArgumentParser](
    commands: argparse._SubParsersAction[Parser], finish: _Finish
) -> None:
    """Register training-report, which writes the training step times once."""
    parser = commands.add_parser(
        "training-report",
        help=(
            "write training step times for every route and point, beside the forward times. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    parser.add_argument(
        "--plans", required=True, type=Path, help="training-plans.json from prepare-training-plans"
    )
    parser.add_argument(
        "--output",
        dest="report_path",
        type=Path,
        required=True,
        help="created once; never replaced",
    )
    parser.add_argument(
        "--markdown-output",
        dest="markdown_path",
        type=Path,
        help="optional Markdown fair-comparison table path; created once, never replaced",
    )
    finish(parser, "training-report", _report_command)


def _report_command(arguments: argparse.Namespace, root: Path, store: FileStore) -> JsonObject:
    report = import_module(__package__ + ".training_report")
    document = cast(JsonObject, report.training_report(root, store, arguments.plans.absolute()))
    written = write_page(arguments.report_path, canonical_json_bytes(document).decode("utf-8"))
    result: JsonObject = {
        "kind": "training_report",
        "label": report.TRAIN_SESSION_LABEL,
        **written,
        "row_count": len(require_array(document["rows"], "rows")),
    }
    if arguments.markdown_path is not None:
        markdown = import_module("..fair_comparison.markdown", __package__)
        rendered = cast(str, markdown.render_training_fair_comparison_markdown(document))
        result["markdown"] = write_page(arguments.markdown_path, rendered)
    return result
