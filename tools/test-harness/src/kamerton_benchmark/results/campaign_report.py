"""Pure campaign closure and presentation derivation from verified cell reports."""

from __future__ import annotations

from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_object,
    require_string,
    validate_public_document,
)


def derive_campaign_report(cell_reports: list[JsonObject]) -> JsonObject:
    if not cell_reports:
        raise BenchmarkError("BENCH_CAMPAIGN_EMPTY", "campaign requires at least one cell")
    first = cell_reports[0]
    closure_fields = (
        "campaign_id",
        "decision_digests",
        "declared_cell_ids",
        "job_id",
        "plan_id",
        "plan_sha256",
        "state_directory_id",
    )
    declared = require_array(first.get("declared_cell_ids"), "declared cell ids")
    if not declared or len(declared) != len(set(map(str, declared))):
        raise BenchmarkError("BENCH_CAMPAIGN_CLOSURE", "declared cells are empty or duplicate")
    cells: list[JsonValue] = []
    seen: set[str] = set()
    for report in cell_reports:
        validate_public_document(
            Path(__file__).resolve().parents[5], "cell-artifact-manifest.schema.json", report
        )
        if any(report.get(field) != first.get(field) for field in closure_fields):
            raise BenchmarkError("BENCH_CAMPAIGN_CLOSURE", "campaign cell bindings differ")
        cell_id = require_string(report.get("cell_id"), "campaign cell id")
        if cell_id in seen:
            raise BenchmarkError("BENCH_CAMPAIGN_CLOSURE", "campaign cell is duplicated")
        seen.add(cell_id)
        cells.append(
            {
                "cell_id": cell_id,
                "job_id": report["job_id"],
                "orchestration_status": report["orchestration_status"],
                "plan_id": report["plan_id"],
                "plan_sha256": report["plan_sha256"],
            }
        )
    if seen != set(map(str, declared)):
        raise BenchmarkError("BENCH_CAMPAIGN_CLOSURE", "campaign cells are not exact")
    cells.sort(
        key=lambda value: list(map(str, declared)).index(
            str(require_object(value, "cell")["cell_id"])
        )
    )
    campaign: JsonObject = {
        "benchmark_fitness_claim": "none",
        "campaign_id": first["campaign_id"],
        "cells": cells,
        "decision_digests": first["decision_digests"],
        "declared_cell_ids": declared,
        "job_id": first["job_id"],
        "measurement_claim": "none",
        "orchestration_only": True,
        "plan_id": first["plan_id"],
        "plan_sha256": first["plan_sha256"],
        "publication_eligible": False,
        "real_phase_cell_status": "awaiting_admitted_engine_benchmark_verb",
        "report_kind": "benchmark",
        "run_mode": "development",
        "schema": "kamerton.benchmark-campaign-report/v1",
        "state_directory_id": first["state_directory_id"],
    }
    return campaign
