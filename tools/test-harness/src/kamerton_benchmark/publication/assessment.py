"""A read-only, fail-closed publication assessment over byte-exact result replay."""

from __future__ import annotations

from pathlib import Path

from ..forward_session.reference_record import summarize_correctness_bundles
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_array,
    require_object,
    sha256_bytes,
    validate_public_document,
)
from ..machine.measurement_fitness import KEEP_TIME_FITNESS_REASONS
from ..measurement.measurement_admission import authenticated_route_repeatability
from ..measurement.measurement_parameters import changed_check_statements, fitness_overrides
from ..measurement.measurement_report import RAW_SCHEMA, REPORT_SCHEMA
from ..results.verify import verify_result_bundle
from ..runtime.standalone_cpu_build import STANDALONE_CPU_BUILD_FIELD
from .criteria import (
    CRITERIA,
    REPEATABILITY_MISMATCHED,
    REPEATABILITY_MISMATCHED_DETAIL,
    STANDALONE_CPU_BUILD_NONPUBLISHABLE,
    STANDALONE_CPU_BUILD_NONPUBLISHABLE_DETAIL,
)
from .diagnostics import fixed_cost
from .public_rows.bundle_ceiling import CeilingInputs, hardware_limits_disclosure
from .wall_cost import disclose_point_cost

ASSESSMENT_SCHEMA = "kamerton.benchmark-publication-assessment/v1"
_DECISIONS = ("MEAS-001", "SCEN-001")


def _criterion(number: int, status: str, code: str, detail: str) -> JsonObject:
    return {"id": f"PUB-{number:02}", "status": status, "code": code, "detail": detail}


def is_standalone_cpu_build(raw: JsonObject) -> bool:
    """True when the retained route binding records --standalone-cpu-build (never publishable)."""
    binding = raw.get("binding")
    return isinstance(binding, dict) and STANDALONE_CPU_BUILD_FIELD in binding


def refuse_standalone_cpu_build(raw: JsonObject) -> None:
    """The publishing step refuses any result produced with --standalone-cpu-build."""
    if is_standalone_cpu_build(raw):
        raise BenchmarkError(
            "BENCH_PUBLICATION_INELIGIBLE",
            "not publishable, built with --standalone-cpu-build",
        )


def refuse_changed_fitness_checks(raw: JsonObject) -> None:
    """The publishing step refuses a result run with any changed fitness check."""
    changed = changed_check_statements(_recorded_fitness(raw))
    if changed:
        raise BenchmarkError(
            "BENCH_PUBLICATION_INELIGIBLE",
            "not publishable, machine fitness checks were changed: " + "; ".join(changed),
        )


def _recorded_fitness(raw: JsonObject) -> JsonObject:
    parameters = require_object(raw.get("measurement_parameters", {}), "parameters")
    return require_object(parameters.get("fitness", {}), "fitness")


def has_fitness_failure(report: JsonObject) -> bool:
    """True when the report reason contains any machine-fitness failure token."""
    raw_reason = report.get("reason")
    if not isinstance(raw_reason, str):
        return False
    return any(
        part.strip().casefold().startswith("fitness_")
        for part in raw_reason.split(";")
        if part.strip()
    )


def has_blocked_fitness_failure(report: JsonObject) -> bool:
    """True when the report carries any fitness token outside the closed 15 keep-time checks."""
    raw_reason = report.get("reason")
    if not isinstance(raw_reason, str):
        return False
    return any(
        part.strip().casefold().startswith("fitness_")
        and part.strip() not in KEEP_TIME_FITNESS_REASONS
        for part in raw_reason.split(";")
        if part.strip()
    )


def _non_repeatable_training_route(raw: JsonObject) -> bool:
    train_session = raw.get("train_session")
    if not isinstance(train_session, dict):
        return False
    obs = train_session.get("repeatability_observation")
    return isinstance(obs, dict) and obs.get("declared_repeatable") is False


def _non_repeatable_route(
    raw: JsonObject, *, forward_declared_repeatable: bool | None = None
) -> bool:
    if _non_repeatable_training_route(raw):
        return True
    return "forward_session" in raw and forward_declared_repeatable is False


def assess_documents(
    raw: JsonObject,
    report: JsonObject,
    current: JsonObject,
    *,
    forward_declared_repeatable: bool | None = None,
) -> JsonObject:
    """Only replay-established properties pass; absent producer evidence stays absent.

    The caller must complete ordinary bundle verification first. A digest identifies
    public policy bytes, never publication authority.
    """
    benchmark = (
        raw.get("schema") == RAW_SCHEMA
        and report.get("schema") == REPORT_SCHEMA
        and report.get("report_kind") == "benchmark"
    )
    repeatability = require_object(report.get("repeatability", {}), "repeatability")
    # A result run with any machine fitness check changed is never publishable.
    changed_checks = fitness_overrides(_recorded_fitness(raw))
    passing = {
        1: raw.get("decision_digests") == current,
        3: True,
        4: benchmark,
        6: benchmark
        and report.get("qualification") == "qualified"
        and report.get("measured_workload_evidence_bound") is True,
        7: benchmark,
        8: benchmark,
        9: benchmark
        and not changed_checks
        and not is_standalone_cpu_build(raw)
        and not has_fitness_failure(report)
        and report.get("qualification") == "qualified",
        10: benchmark,
        11: True,
        12: benchmark,
        13: repeatability.get("status") == "matched",
        20: True,
    }
    # Outputs compared and different is a failure on declared-repeatable routes; on a route
    # that does not declare repeatability, differing starts are recorded without failing PUB-13.
    observed_failures: dict[int, tuple[str, str]] = {}
    if is_standalone_cpu_build(raw):
        observed_failures[9] = (
            STANDALONE_CPU_BUILD_NONPUBLISHABLE,
            STANDALONE_CPU_BUILD_NONPUBLISHABLE_DETAIL,
        )
    if repeatability.get("status") == "mismatched" and not _non_repeatable_route(
        raw, forward_declared_repeatable=forward_declared_repeatable
    ):
        observed_failures[13] = (REPEATABILITY_MISMATCHED, REPEATABILITY_MISMATCHED_DETAIL)
    criteria: list[JsonValue] = [
        _criterion(number, "failed", *observed_failures[number])
        if number in observed_failures
        else _criterion(
            number,
            "passed" if passing.get(number, False) else "no_evidence" if absent else "failed",
            "OK" if passing.get(number, False) else code,
            detail,
        )
        for number, code, detail, absent in CRITERIA
    ]
    return {
        "criteria": criteria,
        "disclosures": {
            "fixed_cost_per_run": fixed_cost(raw)
            if benchmark
            else {"status": "not_measured", "reason": "not_an_ordinary_measurement"},
            "wall_time_breakdown": {
                "status": "not_measured",
                "reason": "complete_nonoverlapping_phase_chronology_not_retained",
            },
            "hardware_limits": {
                "status": "not_measured",
                "reason": "same_session_roof_observer_not_retained",
            },
        },
        "publishable": False,
        "publication_authority": "none",
        "preview_label_required": True,
        "assessment_scope": (
            "current_replay_and_explicit_missing_evidence_not_publication_authority"
        ),
    }


def assess_result_bundle(
    bundle: Path,
    repository_root: Path,
    *,
    hardware_limits: Path | None = None,
    hardware_device: Path | None = None,
) -> JsonObject:
    """Never mutate the result or turn diagnostic bytes into qualified data."""
    before = {name: read_regular_file(bundle / name) for name in ("raw.json", "report.json")}
    receipt = verify_result_bundle(bundle)
    raw = load_json(bundle / "raw.json", "raw", canonical=True, document_kind="raw")
    report = load_json(bundle / "report.json", "report", canonical=True, document_kind="report")
    current: JsonObject = {
        name: sha256_bytes(read_regular_file(repository_root / "spec/decisions" / (name + ".json")))
        for name in _DECISIONS
    }
    forward_declared: bool | None = None
    repeatability = report.get("repeatability")
    if (
        "forward_session" in raw
        and isinstance(repeatability, dict)
        and repeatability.get("status") == "mismatched"
    ):
        forward_declared = authenticated_route_repeatability(
            bundle,
            require_object(report.get("requested_execution"), "requested execution"),
            require_object(raw.get("binding"), "binding"),
        )
    result = assess_documents(raw, report, current, forward_declared_repeatable=forward_declared)
    disclosures = require_object(result["disclosures"], "publication disclosures")
    disclosures["wall_time_breakdown"] = disclose_point_cost(bundle, raw)
    if hardware_limits is not None or hardware_device is not None:
        hw_disclosure = hardware_limits_disclosure(
            repository_root,
            bundle,
            raw,
            report,
            inputs=CeilingInputs(hardware_limits=hardware_limits, hardware_device=hardware_device),
        )
        if hw_disclosure is not None:
            disclosures["hardware_limits"] = hw_disclosure
    for name, payload in before.items():
        if payload != read_regular_file(bundle / name):
            raise BenchmarkError(
                "BENCH_BUNDLE_CHANGED", "result changed while publication assessment replayed"
            )
    manifest = load_json(bundle / "manifest.json", "cell manifest", canonical=True)
    correctness_bundles = list[JsonValue](
        require_array(manifest.get("correctness_bundles", []), "correctness bundles")
    )
    assessment: JsonObject = {
        "schema": ASSESSMENT_SCHEMA,
        "bundle": {
            "result_identity": receipt["result_identity"],
            "raw_sha256": sha256_bytes(before["raw.json"]),
            "report_sha256": sha256_bytes(before["report.json"]),
        },
        "decision_digests": current,
        "binding_sha256": sha256_bytes(
            canonical_json_bytes(require_object(raw["binding"], "binding"))
        ),
        "correctness": summarize_correctness_bundles(correctness_bundles),
        "correctness_bundles": correctness_bundles,
        **result,
    }
    validate_public_document(
        Path(__file__).resolve().parents[5], "publication-assessment.schema.json", assessment
    )
    return assessment
