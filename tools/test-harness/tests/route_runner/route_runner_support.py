"""Shared CLI invocation and route-index helpers for run-routes tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_benchmark import cli
from kamerton_benchmark.jsonio import (
    JsonObject,
    require_array,
    require_object,
    validate_public_document,
)


def invoke_run_routes(
    capsys: pytest.CaptureFixture[str], repo_root: Path, state_rel: Path, extra_args: list[str]
) -> tuple[int, JsonObject]:
    """Run run-routes through cli.main --json and validate the returned command envelope."""
    args = [
        "run-routes",
        *extra_args,
        "--repository-root",
        str(repo_root),
        "--state-root",
        str(state_rel),
        "--json",
    ]
    code = cli.main(args)
    envelope = require_object(json.loads(capsys.readouterr().out), "command envelope")
    validate_public_document(repo_root, "command-envelope.schema.json", envelope)
    return code, envelope


def routes_by_id(document: JsonObject) -> dict[str, JsonObject]:
    """Index a run-routes summary document's route entries by route_id."""
    return {
        str(require_object(item, "route")["route_id"]): require_object(item, "route")
        for item in require_array(document["routes"], "routes")
    }


__all__ = ["invoke_run_routes", "routes_by_id"]
