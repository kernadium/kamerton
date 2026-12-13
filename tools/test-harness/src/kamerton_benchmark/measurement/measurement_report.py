"""Replayable selected-procedure observations, with scope-qualified internal status."""

from __future__ import annotations

from pathlib import Path

from ..forward_session.parameters import is_session
from ..forward_session.report import derive_forward_session_report
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_object,
)
from ..repeatability.assessment import apply_report_repeatability
from ..results.report import IDENTITY_FIELDS
from ..runtime.route_inputs import route_report_identity
from ..train_session.parameters import is_train_session
from ..train_session.report import derive_train_session_report
from ..tuning.tuning_invocation import derive_tuning_invocation_report
from .measurement_inference_inputs import unsupported_inference
from .measurement_parameters import (
    INFERENCE_UNSUPPORTED_REASON,
    authenticated_meas,
    validate_measurement_parameters,
    validate_selected_measurement_parameters,
)

RAW_SCHEMA = "kamerton.benchmark-measurement-observations/v1"
REPORT_SCHEMA = "kamerton.benchmark-measurement-report/v1"
# Selected-policy qualification is derived here, never asserted by engine status.


def _selected_unsupported_report(
    raw: JsonObject, parameters: JsonObject, policy_root: Path | None
) -> JsonObject | None:
    if raw["report_kind"] == "benchmark":
        validate_selected_measurement_parameters(
            parameters,
            authenticated_meas(
                policy_root if policy_root is not None else Path(__file__).resolve().parents[5],
                require_object(raw["decision_digests"], "decision digests"),
            ),
        )
    if unsupported_inference(raw):
        return {
            **{field: raw[field] for field in IDENTITY_FIELDS},
            "schema": REPORT_SCHEMA,
            "report_kind": raw["report_kind"],
            "requested_execution": raw["requested_execution"],
            "orchestration_status": "completed",
            "measurement_claim": "none",
            "publication_eligible": False,
            "qualification": "unqualified",
            "qualification_artifact_binding": "bytes_only_not_semantic_acceptance",
            "reason": INFERENCE_UNSUPPORTED_REASON,
            "measurement_basis": parameters["measurement_basis"],
            "measurement_parameters": parameters,
            "route_identity": route_report_identity(require_object(raw["binding"], "binding")),
            "timing_scope": "not_measured",
            "inference_speed": {"status": "not_measured", "reason": INFERENCE_UNSUPPORTED_REASON},
            "inference_energy": {"status": "not_measured", "reason": INFERENCE_UNSUPPORTED_REASON},
            "baseline_usage": "not_measured",
        }
    return None


def derive_measurement_report(raw: JsonObject, *, policy_root: Path | None = None) -> JsonObject:
    parameters_raw = require_object(raw["measurement_parameters"], "parameters")
    if "tuning" in raw:
        report = derive_tuning_invocation_report(raw, REPORT_SCHEMA)
    elif is_train_session(parameters_raw):
        parameters = validate_measurement_parameters(parameters_raw)
        if raw["report_kind"] == "benchmark":
            validate_selected_measurement_parameters(
                parameters,
                authenticated_meas(
                    policy_root if policy_root is not None else Path(__file__).resolve().parents[5],
                    require_object(raw["decision_digests"], "decision digests"),
                ),
            )
        report = derive_train_session_report(raw, REPORT_SCHEMA, IDENTITY_FIELDS)
    elif is_session(parameters_raw):
        parameters = validate_measurement_parameters(parameters_raw)
        unsupported = _selected_unsupported_report(raw, parameters, policy_root)
        report = (
            unsupported
            if unsupported is not None
            else derive_forward_session_report(
                raw, REPORT_SCHEMA, IDENTITY_FIELDS, policy_root=policy_root
            )
        )
    else:
        raise BenchmarkError("BENCH_MEAS_PHASE", "unknown explicit measurement basis")
    return apply_report_repeatability(report, raw)


def measurement_campaign(reports: list[JsonObject]) -> JsonObject:
    if not reports:
        raise BenchmarkError("BENCH_CAMPAIGN_EMPTY", "campaign needs complete cells")
    first = reports[0]
    closure = tuple(
        field for field in IDENTITY_FIELDS if field not in {"cell_id", "result_identity"}
    )
    declared = require_array(first["declared_cell_ids"], "declared cells")
    if any(any(row[field] != first[field] for field in closure) for row in reports):
        raise BenchmarkError("BENCH_CAMPAIGN_CLOSURE", "campaign bindings differ")
    for row in reports:
        if any(
            row[name] != first[name]
            for name in ("route_identity", "measurement_parameters", "requested_execution")
        ):
            raise BenchmarkError(
                "BENCH_CAMPAIGN_CLOSURE", "source/build/route/qualification or policy differs"
            )
    actual = [row["cell_id"] for row in reports]
    if len(actual) != len(set(map(str, actual))) or set(map(str, actual)) != set(
        map(str, declared)
    ):
        raise BenchmarkError("BENCH_CAMPAIGN_CLOSURE", "missing or duplicated planned cells")
    return {
        "kind": "measurement_report",
        "publication_eligible": False,
        "qualification": "qualified"
        if all(row["qualification"] == "qualified" for row in reports)
        else "unqualified",
        "measurement_claim": "none",
        "qualification_artifact_binding": first["qualification_artifact_binding"],
        "route_identity": first["route_identity"],
        "requested_execution": first["requested_execution"],
        "measurement_parameters": first["measurement_parameters"],
        "cell_reports": sorted(
            reports, key=lambda row: declared.index(require_object(row, "cell report")["cell_id"])
        ),
    }
