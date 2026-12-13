"""ABBA commands on the existing files-only queue and versioned command interface."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from ..jsonio import JsonObject, load_json, validate_relative_path
from ..storage.queue_control import default_actor, queue_identifier
from ..storage.store import FileStore
from ..tuning.tuning_judgement import record_judgement
from .comparison_execution import run_comparison
from .comparison_inputs import ComparisonArm, ComparisonRequest
from .comparison_replay import comparison_report

type Handler = Callable[[argparse.Namespace, Path, FileStore], JsonObject]
type FinishParser = Callable[[argparse.ArgumentParser, str, Handler], None]


def register_comparison_commands(comparison: argparse.ArgumentParser, finish: FinishParser) -> None:
    subcommands = comparison.add_subparsers(dest="comparison_command")
    run = subcommands.add_parser(
        "run",
        help=(
            "fresh ordinary ABBA queue items under one held lock. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    for arm in ("baseline", "change"):
        run.add_argument(f"--{arm}-root", required=True, type=Path)
        run.add_argument(f"--{arm}-plan", required=True, type=Path)
    run.add_argument("--tuning-declaration", required=True, type=Path)
    run.add_argument("--expected-revision", required=True, type=int)
    run.add_argument("--client-request-id", required=True)
    run.add_argument(
        "--actor",
        default=default_actor(),
        help="audit label (default: OS username); not authentication",
    )
    finish(run, "comparison.run", run_command)
    report = subcommands.add_parser(
        "report",
        help=(
            "verify and compare every retained run. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    report.add_argument("--comparison-id", required=True)
    finish(report, "comparison.report", report_command)
    judgement = subcommands.add_parser(
        "judgement",
        help="retain engineering costs and judgement without authorizing source landing",
    )
    judgement.add_argument("--comparison-id", required=True)
    judgement.add_argument("--judgement", required=True)
    judgement.add_argument(
        "--actor",
        default=default_actor(),
        help="audit label (default: OS username); not authentication",
    )
    finish(judgement, "comparison.judgement", judgement_command)


def run_command(arguments: argparse.Namespace, _root: Path, store: FileStore) -> JsonObject:
    request = ComparisonRequest(
        baseline=ComparisonArm(
            arguments.baseline_root.resolve(strict=True), arguments.baseline_plan
        ),
        change=ComparisonArm(arguments.change_root.resolve(strict=True), arguments.change_plan),
        block_budget=None,
        expected_revision=arguments.expected_revision,
        client_request_id=arguments.client_request_id,
        tuning_path=arguments.tuning_declaration,
    )
    return run_comparison(store, request)


def report_command(arguments: argparse.Namespace, _root: Path, store: FileStore) -> JsonObject:
    identifier = queue_identifier(arguments.comparison_id, "comparison id")
    return comparison_report(store.root, store.root / "comparisons" / identifier)


def judgement_command(arguments: argparse.Namespace, root: Path, store: FileStore) -> JsonObject:
    identifier = queue_identifier(arguments.comparison_id, "comparison id")
    directory = store.root / "comparisons" / identifier
    value = load_json(
        root / validate_relative_path(arguments.judgement, "judgement path"), "judgement"
    )
    with store.runner_authority():
        record_judgement(store, directory, comparison_report(store.root, directory), value)
    return comparison_report(store.root, directory)
