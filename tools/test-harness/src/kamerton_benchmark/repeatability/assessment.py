"""Route-local equality evidence from already authenticated ordinary executions.

Only compact request/reference metadata is hashed, after the external clock stops.
This does not execute engines, reread tensor bytes, or grant cost/unsupported exceptions.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

from ..forward_session.parameters import is_session, timed_forward_observations
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_sha256,
    require_string,
    sha256_bytes,
)

_REFERENCE_FIELDS = ("name", "contract_id", "media_type", "byte_count", "sha256")
_FINGERPRINT_FIELDS = frozenset(
    {"execution_id", "request_sha256", "cohort_sha256", "outputs", "invocation"}
)
_INVOCATION_FIELDS = frozenset(
    {
        "basis",
        "started_monotonic_ns",
        "completed_monotonic_ns",
        "worker_response_sha256",
        "session_id",
    }
)
_BYTE_COUNT = re.compile(r"(?:0|[1-9][0-9]*)\Z", re.ASCII)
MINIMUM_INDEPENDENT_EXECUTIONS = 2
# A mismatch is found by comparing output-file digests; the values are not reread here, so
# how many differ and by how much is unknown, and is said so instead of estimated.
UNMEASURED_VALUE_DIFFERENCE: JsonObject = {
    "status": "not_measured",
    "basis": "output_file_sha256_digests_only",
    "reason": "output_values_not_reread_by_the_repeatability_assessment",
}
# The report reason names which status kept a route unqualified: outputs compared and
# different, or no two comparable executions to compare.
REPORT_REASONS = {
    "mismatched": "repeatability_mismatch_fix_required",
    "not_assessed": "repeatability_not_assessed",
}
_ROUTE_FIELDS = (
    "engine_id",
    "source_commit",
    "source_tree",
    "executable_sha256",
    "executable_byte_count",
    "producer_identity_sha256",
    "build_configuration",
    "environment",
    "gpu_device_path",
)


def _references(value: JsonValue) -> list[JsonValue]:
    """Retain role/order/type/size/digest; invocation-local locator paths are not contents."""
    result: list[JsonValue] = []
    names: set[str] = set()
    for item in require_array(value, "repeatability artifact references"):
        row = require_object(item, "repeatability artifact reference")
        projected: JsonObject = {
            field: require_string(row[field], "artifact " + field) for field in _REFERENCE_FIELDS
        }
        name = str(projected["name"])
        if name in names or _BYTE_COUNT.fullmatch(str(projected["byte_count"])) is None:
            raise BenchmarkError("BENCH_REPEATABILITY", "duplicate role or invalid byte count")
        require_sha256(projected["sha256"], "artifact digest", error_code="BENCH_REPEATABILITY")
        names.add(name)
        result.append(projected)
    if not result:
        raise BenchmarkError("BENCH_REPEATABILITY", "ordinary execution has no bound artifacts")
    return result


def observed_invocation(started: int, completed: int, response: JsonObject) -> JsonObject:
    """Observe the existing synchronous exchange, not a distinct-process attestation."""
    empty = require_object(response.get("session_empty", {}), "session EMPTY")
    session = require_object(empty.get("session_binding", {}), "session binding")
    return {
        "basis": "observed_worker_exchange_not_process_identity",
        "started_monotonic_ns": started,
        "completed_monotonic_ns": completed,
        "worker_response_sha256": sha256_bytes(canonical_json_bytes(response)),
        "session_id": session.get("session_id"),
    }


def completed_work_count(record: JsonObject, count: int) -> int:
    """Return actual completed_total_work for time-budget sessions, else the fixed work count."""
    raw_session = record.get("session_time_budget")
    if not isinstance(raw_session, dict):
        return count
    return require_integer(
        raw_session["completed_total_work"],
        1,
        count,
        "acknowledged completed_total_work",
    )


def execution_fingerprint(
    binding: JsonObject, request: JsonObject, report: JsonObject, count: int, invocation: JsonObject
) -> JsonObject:
    """Project only a successful completion already joined to this exact request/worker launch."""
    request_sha = sha256_bytes(canonical_json_bytes(request))
    if (
        type(count) is not int
        or count < 1
        or report["status"] != "success"
        or report["exit_code"] != 0
        or request["request_id"] != report["request_id"]
        or report["request_sha256"] != request_sha
        or request["requested_execution"] != report["resolved_execution"]
    ):
        raise BenchmarkError("BENCH_REPEATABILITY", "execution/request/route identity differs")
    route: JsonObject = {field: binding[field] for field in _ROUTE_FIELDS}
    # Runtime input paths locate captured identities; their role/size/hash remain exact.
    route["runtime_inputs"] = [
        {
            name: value
            for name, value in require_object(item, "runtime input").items()
            if name != "path"
        }
        for item in require_array(binding["runtime_inputs"], "runtime inputs")
    ]
    cohort: JsonObject = {
        "route": route,
        "operation": request["verb"],
        "execution": report["resolved_execution"],
        "configuration": request["configuration"],
        "work_count": count,
        "ordered_inputs": _references(request["inputs"]),
    }
    return {
        "execution_id": require_string(request["request_id"], "independent execution id"),
        "request_sha256": request_sha,
        "cohort_sha256": sha256_bytes(canonical_json_bytes(cohort)),
        "outputs": sorted(
            _references(report["outputs"]),
            key=lambda row: str(require_object(row, "output")["name"]),
        ),
        "invocation": invocation,
    }


def assess_fingerprints(fingerprints: list[JsonObject]) -> JsonObject:
    """Compare every supplied execution within its exact cohort, never across unlike work."""
    groups: dict[str, list[JsonObject]] = {}
    executions: set[str] = set()
    intervals: list[tuple[int, int]] = []
    sessions: set[str] = set()
    for fingerprint in fingerprints:
        require_exact_fields(fingerprint, _FINGERPRINT_FIELDS, "repeatability fingerprint")
        execution = require_string(fingerprint["execution_id"], "execution id")
        if execution in executions:
            raise BenchmarkError("BENCH_REPEATABILITY", "execution reused as an independent repeat")
        executions.add(execution)
        observed = require_object(fingerprint["invocation"], "observed invocation")
        intervals.append(invocation_bounds(observed))
        session = observed["session_id"]
        if session is not None:
            nonce = require_string(session, "session id")
            if nonce in sessions:
                raise BenchmarkError("BENCH_REPEATABILITY", "session reused as independent repeat")
            sessions.add(nonce)
        require_sha256(
            fingerprint["request_sha256"], "request digest", error_code="BENCH_REPEATABILITY"
        )
        cohort = require_sha256(
            fingerprint["cohort_sha256"], "cohort digest", error_code="BENCH_REPEATABILITY"
        )
        _references(fingerprint["outputs"])
        groups.setdefault(cohort, []).append(fingerprint)
    ordered = sorted(intervals)
    if any(first[1] >= second[0] for first, second in pairwise(ordered)):
        raise BenchmarkError("BENCH_REPEATABILITY", "independent invocation boundaries overlap")
    cohorts: list[JsonValue] = [_assess_cohort(key, rows) for key, rows in sorted(groups.items())]
    statuses = {
        require_string(require_object(row, "cohort")["status"], "status") for row in cohorts
    }
    status = (
        "mismatched"
        if "mismatched" in statuses
        else "matched"
        if statuses == {"matched"}
        else "not_assessed"
    )
    return {
        "required_target": "repeatable",
        "status": status,
        "fix_required": status == "mismatched",
        "reason": "bound_output_fingerprints_differ"
        if status == "mismatched"
        else "bound_output_fingerprints_equal"
        if status == "matched"
        else "fewer_than_two_comparable_independent_executions",
        "scope": "same_route_same_work_observed_executions_not_cross_engine_proof",
        "cohorts": cohorts,
        "cost_exception": {
            "status": "not_assessed",
            "reason": "qualified_paired_repeatability_cost_evidence_not_bound",
        },
    }


def invocation_bounds(observed: JsonObject) -> tuple[int, int]:
    """Validate an observed synchronous exchange, not a process identity claim."""
    require_exact_fields(observed, _INVOCATION_FIELDS, "observed invocation")
    start = require_integer(observed["started_monotonic_ns"], 1, (1 << 63) - 1, "invocation start")
    end = require_integer(
        observed["completed_monotonic_ns"], start + 1, (1 << 63) - 1, "invocation completion"
    )
    if observed["basis"] != "observed_worker_exchange_not_process_identity":
        raise BenchmarkError("BENCH_REPEATABILITY", "invocation observation basis differs")
    require_sha256(
        observed["worker_response_sha256"],
        "worker response digest",
        error_code="BENCH_REPEATABILITY",
    )
    return start, end


def _assess_cohort(key: str, rows: list[JsonObject]) -> JsonObject:
    outputs: list[JsonValue] = [sha256_bytes(canonical_json_bytes(row["outputs"])) for row in rows]
    status = (
        "not_assessed"
        if len(rows) < MINIMUM_INDEPENDENT_EXECUTIONS
        else "matched"
        if len({str(digest) for digest in outputs}) == 1
        else "mismatched"
    )
    cohort: JsonObject = {
        "cohort_sha256": key,
        "execution_ids": [row["execution_id"] for row in rows],
        "request_sha256": [row["request_sha256"] for row in rows],
        "output_fingerprints_sha256": outputs,
        "invocations": [row["invocation"] for row in rows],
        "status": status,
    }
    if status == "mismatched":
        cohort["differing_outputs"] = _differing_outputs(rows)
        cohort["value_difference"] = dict(UNMEASURED_VALUE_DIFFERENCE)
    return cohort


def _differing_outputs(rows: list[JsonObject]) -> list[JsonValue]:
    """Each bound output role whose recorded reference (type, size or SHA-256) is not the same,
    or not present, in every execution.

    Only the references are compared here: a role either differs or not, never by how much.
    """
    seen: dict[str, set[bytes]] = {}
    for row in rows:
        present = {
            str(require_object(item, "output")["name"]): canonical_json_bytes(item)
            for item in require_array(row["outputs"], "outputs")
        }
        for name in seen.keys() | present.keys():
            seen.setdefault(name, set()).add(present.get(name, b""))
    return [name for name, references in sorted(seen.items()) if len(references) > 1]


def verify_fingerprint(
    directory: Path, binding: JsonObject, sample: JsonObject, completion: JsonObject, count: int
) -> None:
    """Rejoin the observed invocation to retained worker/request/output custody on replay."""
    request = load_json(directory / "request.json", "bound sample request", canonical=True)
    invocation = load_json(
        directory / "invocation-observation.json", "observed invocation", canonical=True
    )
    start, end = invocation_bounds(invocation)
    response = load_json(directory / "worker-response.json", "worker response", canonical=True)
    if invocation != observed_invocation(start, end, response):
        raise BenchmarkError("BENCH_REPEATABILITY", "observed worker exchange binding differs")
    if sample.get("repeatability_fingerprint") != execution_fingerprint(
        binding, request, completion, count, invocation
    ):
        raise BenchmarkError(
            "BENCH_REPEATABILITY", "sample fingerprint differs from bound execution"
        )


def point_samples(raw: JsonObject) -> list[JsonObject]:
    """Use the complete scored set, not timings or a selected fastest subset."""
    if "tuning" in raw:
        sample = require_object(raw["tuning"], "tuning").get("sample")
        return [] if sample is None else [require_object(sample, "tuning sample")]
    if raw["report_kind"] == "correctness":
        return [
            require_object(item, "correctness sample")
            for item in require_array(raw["correctness_samples"], "samples")
        ]
    if "forward_session" in raw:
        return [
            require_object(require_object(value, "interval")["sample"], "sample")
            for value in timed_forward_observations(
                require_object(raw["forward_session"], "forward session")
            )
        ]
    if "train_session" in raw:
        return [
            require_object(require_object(value, "interval")["sample"], "sample")
            for value in require_array(
                require_object(raw["train_session"], "train session")["intervals"], "intervals"
            )
        ]
    result: list[JsonObject] = []
    for value in require_array(raw["pairs"], "pairs"):
        pair = require_object(value, "pair")
        for arm in ("A", "B"):
            result.extend(
                require_object(item, "sample") for item in require_array(pair.get(arm, []), "arm")
            )
    return result


def assess_samples(samples: list[JsonObject]) -> JsonObject:
    """Missing observations are unassessed; replay separately requires every executed sample."""
    if any("repeatability_fingerprint" not in sample for sample in samples):
        return assess_fingerprints([])
    return assess_fingerprints(
        [
            require_object(sample["repeatability_fingerprint"], "repeatability fingerprint")
            for sample in samples
        ]
    )


def assess_point(raw: JsonObject) -> JsonObject:
    return assess_samples(point_samples(raw))


def correctness_observations(execute: Callable[[int], JsonObject]) -> JsonObject:
    """One primary numerical execution and one independent attestation, both untimed."""
    return {
        "warmup": [],
        "pairs": [],
        "correctness_samples": [
            execute(ordinal) for ordinal in range(MINIMUM_INDEPENDENT_EXECUTIONS)
        ],
        "ipc_diagnostics": [],
    }


def assess_tuning_runs(runs: list[JsonObject]) -> JsonObject:
    """Each arm's existing fresh scored sessions compare only to that same declared arm."""
    by_arm: dict[str, list[JsonObject]] = {}
    for run in runs:
        raw = require_object(run["raw"], "raw")
        tuning = require_object(raw["tuning"], "tuning")
        context = require_object(tuning["context"], "tuning context")
        if context["stage"] == "score":
            by_arm.setdefault(str(run["label"]), []).extend(point_samples(raw))
    return {arm: assess_samples(samples) for arm, samples in sorted(by_arm.items())}


def gate_tuning_result(result: JsonObject) -> JsonObject:
    """An absent or nonmatching arm attestation cannot silently approve a final ranking."""
    assessments = require_object(result["repeatability"], "repeatability by arm")
    result["repeatability_fix_required"] = any(
        require_object(value, "assessment")["fix_required"] is True
        for value in assessments.values()
    )
    if set(assessments) != {"baseline", "change"} or any(
        require_object(value, "assessment")["status"] != "matched" for value in assessments.values()
    ):
        result.update(direction="inconclusive", within_three_percent_margin=False)
    return result


def apply_report_repeatability(report: JsonObject, raw: JsonObject) -> JsonObject:
    """Keep identical-work evidence separate from timing precision and qualification.

    A report whose repeats were not shown equal is unqualified. Its reason names the
    repeatability status when the outputs differ, when it would otherwise read as qualified,
    and on every timed forward session. A session's observed time stays, since every measured
    number is published with its true status; the repeatability record says what was
    compared.
    """
    assessment = assess_point(raw)
    report["repeatability"] = assessment
    status = str(assessment["status"])
    reason = REPORT_REASONS.get(status)
    if "train_session" in raw and raw["report_kind"] == "benchmark":
        rep_obs = require_object(
            require_object(raw["train_session"], "train session")["repeatability_observation"],
            "repeatability_observation",
        )
        if rep_obs.get("declared_repeatable") is not True:
            return report
        timed_session = True
    else:
        timed_session = raw["report_kind"] == "benchmark" and is_session(
            require_object(raw["measurement_parameters"], "parameters")
        )
    if reason is not None and (
        status == "mismatched" or report["qualification"] == "qualified" or timed_session
    ):
        report["qualification"] = "unqualified"
        if "reason" in report:
            report["reason"] = str(report["reason"]) + "; " + reason
    return report
