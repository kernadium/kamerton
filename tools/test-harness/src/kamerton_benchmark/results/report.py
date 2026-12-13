# Retained report codec; owner=Python harness
"""Deterministic campaign and sample identity projection."""

from __future__ import annotations

from dataclasses import dataclass

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_integer,
    require_string,
    sha256_bytes,
)
from ..models import BenchmarkCell, BenchmarkPlan
from .campaign_report import derive_campaign_report

CAMPAIGN_REPORT_SCHEMA = "kamerton.benchmark-campaign-report/v1"
IDENTITY_FIELDS = (
    "campaign_id",
    "cell_id",
    "decision_digests",
    "declared_cell_ids",
    "job_id",
    "plan_id",
    "plan_sha256",
    "result_identity",
    "state_directory_id",
)


@dataclass(frozen=True, slots=True)
class CampaignContext:
    campaign_id: str
    job_id: str
    state_directory_id: str
    declared_cell_ids: tuple[str, ...]
    measurement_lock: JsonObject | None = None
    source_identity: JsonObject | None = None


def derived_request_id(raw: JsonObject, sample_id: str) -> str:
    return "request-" + sha256_bytes(
        canonical_json_bytes(
            {
                "binding_sha256": raw["binding_sha256"],
                "requested_execution_sha256": raw["requested_execution_sha256"],
                "sample_id": sample_id,
            }
        )
    )


def _sample_position_identity(sample: JsonObject) -> JsonObject:
    """Keep session stages distinct from tuning arm/pair positions."""
    if "stage" in sample:
        if "arm" in sample or "pair_index" in sample:
            raise BenchmarkError("BENCH_SAMPLE_IDENTITY", "sample position mixes identity domains")
        stage = require_string(sample["stage"], "sample stage")
        if stage not in {"correctness", "calibration", "finish_reference", "score"}:
            raise BenchmarkError("BENCH_SAMPLE_IDENTITY", "unknown session sample stage")
        return {
            "stage": stage,
            "ordinal": require_integer(sample.get("ordinal"), 0, 4095, "session sample ordinal"),
        }
    if "pair_index" not in sample:
        raise BenchmarkError("BENCH_SAMPLE_IDENTITY", "sample position lacks a pair index")
    pair_index = sample["pair_index"]
    if pair_index is not None:
        require_integer(pair_index, 0, (1 << 63) - 1, "sample pair index")
    return {
        "arm": require_string(sample.get("arm"), "sample arm"),
        # Paired sampling/count limits belong to the admitted plan, not the session domain.
        "ordinal": require_integer(sample.get("ordinal"), 0, (1 << 63) - 1, "sample ordinal"),
        "pair_index": pair_index,
    }


def derived_sample_id(raw: JsonObject, sample: JsonObject) -> str:
    return "sample-" + sha256_bytes(
        canonical_json_bytes(
            {
                **_sample_position_identity(sample),
                "binding_sha256": raw["binding_sha256"],
                "cell_id": raw["cell_id"],
                "job_id": raw["job_id"],
                "plan_sha256": raw["plan_sha256"],
                "requested_execution_sha256": raw["requested_execution_sha256"],
                "result_identity": raw["result_identity"],
            }
        )
    )


def campaign_identity(job_id: str, plan: BenchmarkPlan, state_directory_id: str) -> str:
    """Derive the closed campaign identity shared by every declared cell."""

    return "campaign-" + sha256_bytes(
        canonical_json_bytes(
            {
                "cell_ids": [cell.cell_id for cell in plan.cells],
                "decision_digests": plan.decision_digests,
                "job_id": job_id,
                "plan_id": plan.plan_id,
                "plan_sha256": plan.source_sha256,
                "state_directory_id": state_directory_id,
            }
        )
    )


def expected_result_identity(
    context: CampaignContext,
    plan: BenchmarkPlan,
    cell: BenchmarkCell,
) -> JsonObject:
    """Build the exact immutable result identity accepted during resume."""

    projection: JsonObject = {
        "campaign_id": context.campaign_id,
        "cell_id": cell.cell_id,
        "decision_digests": plan.decision_digests,
        "job_id": context.job_id,
        "plan_id": plan.plan_id,
        "plan_sha256": plan.source_sha256,
        "state_directory_id": context.state_directory_id,
    }
    hash_projection = dict(projection)
    if context.source_identity is not None:
        hash_projection["source_identity"] = context.source_identity
    return {
        **projection,
        "declared_cell_ids": list(context.declared_cell_ids),
        "result_identity": sha256_bytes(canonical_json_bytes(hash_projection)),
    }


__all__ = [
    "CAMPAIGN_REPORT_SCHEMA",
    "CampaignContext",
    "campaign_identity",
    "derive_campaign_report",
    "derived_request_id",
    "expected_result_identity",
]
