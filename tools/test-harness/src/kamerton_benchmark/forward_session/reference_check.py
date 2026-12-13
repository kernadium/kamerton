"""Compare a timed forward session's retained final outputs with the stored reference answers.

Each timed session retains its final output after FINISH, outside the timed interval. That output
belongs to the cycle input at the session's final ordinal. Every distinct (input, output) pair of
the result is compared with the canonical answer for the same network, batch, mode, seed and
input, after proving by digest that the engine's weights and input are the answer's. Differences
use the canonical judge's decoders, and the tolerance is whatever the TOL-001 judge resolves for
the forward output from the answer's own asset; when it resolves none the record says why. The
record is an observation beside the result: no timing, qualification or number changes.

Above batch 1 the input repeats 251 distinct examples (distinct_examples.py). Its sessions are
compared with the examples' answer, computed once one example at a time: the input is proved by
checksum to be the repeated examples, and every output row r is compared with example r mod 251's
answer, so the record names the rule and counts every compared value.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from kamerton_canonical.diagnostics.elementary_envelope import (
    canonical_elementary_envelope_catalog,
)
from kamerton_canonical.diagnostics.tolerance_asset_records import GraphPhaseToleranceAsset
from kamerton_canonical.diagnostics.tolerance_calibration_records import calibrated_record_values
from kamerton_canonical.diagnostics.tolerance_numeric import numeric_comparison_diagnostic
from kamerton_canonical.diagnostics.tolerance_resolution import (
    NoEvidence,
    ResolvedEffectiveBounds,
    resolve_effective_absolute_bounds,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.artifacts.artifact_records import stored_tensor_records
from kamerton_canonical.tensorpack import TensorRecord

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from ..storage.store import FileStore
from .distinct_examples import ROW_RULE, repeated_rows
from .parameters import SESSION_BASIS, timed_forward_observations
from .reference.asset_refusal import UNTRACED_BATCH_REASON
from .reference.line_judge import SmokePolicy, evaluate_check_outcome
from .reference.metrics import median_reference_magnitude, output_differences
from .reference_answer import (
    OUTPUT_COMPARISON_ID,
    ReferenceAnswer,
    answer_identity,
    answers_for_other_weights,
    load_reference_answer,
    workload_configuration,
)
from .reference_examples import (
    DistinctExamples,
    distinct_examples,
    examples_identity,
    network_examples_digest,
    network_reference_median,
    require_repeated_input,
)
from .reference_record import (
    CHECK_SCHEMA,
    CORRECTNESS_KIND,
    CORRECTNESS_RECORD_SCHEMA,
    EFFECT,
    SessionOutput,
    check_path,
    correctness_bundle_status,
    non_cyclic_correctness_binding,
    read_session_outputs,
    result_binding,
)
from .reference_weights import file_digest

TOLERANCE_POLICY = (
    "TOL-001 analytic resolution by the canonical judge from the answer's own forward asset; "
    "the six calibrated cases are not consulted and no engine elementary-function envelope "
    "is admitted, because the reference's own math is not evidence for an engine's"
)
_MAXIMUM_COUNT = (1 << 63) - 1
# A check that found no answer compared nothing: no evidence, never a pass.
NO_ANSWER = "no_reference_answer_for_this_plan"
NO_ANSWER_WORDS = "not checked: no reference answer for this plan"
# Only a timed forward-session benchmark has session outputs to compare; a correctness result or
# a run without a scored session output has none, whatever answers are stored.
NO_TIMED_OUTPUT = "no_timed_session_output"
NO_EVIDENCE_WORDS = {
    NO_ANSWER: NO_ANSWER_WORDS,
    NO_TIMED_OUTPUT: "not checked: the result has no timed forward-session output",
}
_WEIGHTS_DIFFER = "engine_weights_differ_from_reference_weights"


_DEFAULT_SMOKE_POLICY = SmokePolicy()


def _session_outputs_finite(sessions: list[SessionOutput]) -> bool:
    return all(
        bool(np.isfinite(calibrated_record_values(rec)[0]).all())
        for session in sessions
        for rec in stored_tensor_records(session.output)
    )


def assess_result(root: Path, bundle: Path) -> JsonObject | None:
    """The check record for one published result; None when it has no stored answers."""
    return _assess(
        root,
        bundle,
        identified_sessions(root, bundle),
        result_binding(bundle),
    )


def pre_publication_check_record(root: Path, bundle: Path, raw: JsonObject) -> JsonObject | None:
    """Compact check document sealed before timing manifest sealing, with no cyclic report hash."""
    observations = timed_forward_observations(
        require_object(raw["forward_session"], "forward session")
    )
    sessions = read_session_outputs(bundle, observations)
    if not sessions:
        return None
    binding = non_cyclic_correctness_binding(bundle, raw, sessions)
    try:
        rows = identified_raw_sessions(root, bundle, raw, sessions=sessions)
        record = _assess(root, bundle, rows, binding, benchmark_verdict=True)
    except (BenchmarkError, CanonicalReferenceError, OSError, ValueError) as error:
        record = _record(
            binding,
            reason="reference_check_failed",
            error={"code": getattr(error, "code", type(error).__name__), "message": str(error)},
        )
        record["status"] = "not_verified"
    if record is None:
        return None
    record["schema"] = CORRECTNESS_RECORD_SCHEMA
    record["kind"] = CORRECTNESS_KIND
    if "status" not in record:
        record["status"] = correctness_bundle_status(str(record["outcome"]))
    return record


def _assess(
    root: Path,
    bundle: Path,
    rows: list[tuple[JsonObject, SessionOutput]],
    binding: JsonObject,
    *,
    benchmark_verdict: bool = False,
) -> JsonObject | None:
    return _assess_with_policy(
        root, bundle, rows, binding, SmokePolicy(benchmark_verdict=benchmark_verdict)
    )


def _assess_with_policy(
    root: Path,
    bundle: Path,
    rows: list[tuple[JsonObject, SessionOutput]],
    binding: JsonObject,
    policy: SmokePolicy,
) -> JsonObject | None:
    sessions = [session for _, session in rows]
    repeated = _repeated_examples(root, bundle, sessions) if sessions else None
    if repeated is not None:
        return _examples_assessment(root, binding, sessions, repeated, policy)
    answers: dict[str, ReferenceAnswer] = {}
    for identity, session in rows:
        answer = load_reference_answer(root, identity)
        if answer is None:
            others = answers_for_other_weights(root, identity)
            return _weights_differ(binding, sessions, others) if others else None
        answers[str(session.data["sha256"])] = answer
    if not answers:
        return None
    return _assessment(
        binding,
        sessions,
        answers,
        policy=replace(policy, reference_median=_single_row_reference_median(root, bundle, rows)),
    )


def _single_row_reference_median(
    root: Path, bundle: Path, rows: list[tuple[JsonObject, SessionOutput]]
) -> float | None:
    examples = network_examples_digest(root, load_json(bundle / "profile.json", "result workload"))
    if not rows or examples is None:
        return None
    return network_reference_median(root, rows[0][0], examples=examples)


def bound_reference_median(root: Path, bundle: Path) -> float | None:
    """Reopen the answer selected by the verified timed outputs, never by the check record."""
    rows = identified_sessions(root, bundle)
    if not rows:
        return None
    sessions = [session for _, session in rows]
    repeated = _repeated_examples(root, bundle, sessions)
    if repeated is None:
        return _single_row_reference_median(root, bundle, rows)
    answer = load_reference_answer(root, repeated.identity)
    if answer is None:
        return None
    for session in sessions:
        require_repeated_input(repeated.examples, repeated.batch_size, session.data)
    return median_reference_magnitude(answer.output)


@dataclass(frozen=True, slots=True)
class _RepeatedExamples:
    """A result above batch 1: its examples, its batch and the examples answer it is checked by."""

    examples: DistinctExamples
    batch_size: int
    identity: JsonObject


def _repeated_examples(
    root: Path, bundle: Path, sessions: list[SessionOutput]
) -> _RepeatedExamples | None:
    workload = load_json(bundle / "profile.json", "result workload")
    examples = distinct_examples(root, workload)
    if examples is None:
        return None
    execution = (
        load_json(bundle / "report.json", "result report", canonical=True, document_kind="report")[
            "requested_execution"
        ]
        if (bundle / "report.json").exists()
        else require_object(
            require_array(
                load_json(bundle / "plan.json", "result plan", canonical=True)["cells"],
                "plan cells",
            )[0],
            "plan cell",
        )["requested_execution"]
    )
    return _RepeatedExamples(
        examples=examples,
        batch_size=workload_configuration(workload).batch_size,
        identity=examples_identity(
            root,
            workload,
            require_object(execution, "requested execution"),
            examples,
            sessions[0].parameters,
        ),
    )


def _examples_assessment(
    root: Path,
    binding: JsonObject,
    sessions: list[SessionOutput],
    repeated: _RepeatedExamples,
    policy: SmokePolicy = _DEFAULT_SMOKE_POLICY,
) -> JsonObject | None:
    """Every output row r against example r mod 251's answer, after proving the input."""
    answer = load_reference_answer(root, repeated.identity)
    if answer is None:
        others = answers_for_other_weights(root, repeated.identity)
        return _weights_differ(binding, sessions, others) if others else None
    for session in sessions:
        require_repeated_input(repeated.examples, repeated.batch_size, session.data)
    reference_median = median_reference_magnitude(answer.output)
    expanded = replace(answer, output=repeated_rows(answer.output, repeated.batch_size))
    return _assessment(
        binding,
        sessions,
        {str(session.data["sha256"]): expanded for session in sessions},
        rows={
            "distinct_example_count": repeated.examples.count,
            "row_rule": ROW_RULE,
            "examples": file_digest(repeated.examples.reference),
            "rows_per_output": repeated.batch_size,
            "every_row_checked": True,
        },
        policy=replace(policy, reference_median=reference_median),
    )


def _weights_differ(
    binding: JsonObject, sessions: list[SessionOutput], others: list[JsonObject]
) -> JsonObject:
    """Answers exist for this network and input, but from weights the engine did not use."""
    return _record(
        binding,
        reference_answers=[row["answer"] for row in others],
        weights={
            "engine": _unique([session.parameters for session in sessions]),
            "reference": _unique([file_digest(row["weights"]) for row in others]),
            "identical": False,
        },
        reason=_WEIGHTS_DIFFER,
    )


def identified_sessions(root: Path, bundle: Path) -> list[tuple[JsonObject, SessionOutput]]:
    """Each timed session's final output with its answer identity; none for other results."""
    report = load_json(
        bundle / "report.json", "result report", canonical=True, document_kind="report"
    )
    if report.get("report_kind") != "benchmark" or report.get("measurement_basis") != (
        SESSION_BASIS
    ):
        return []
    workload = load_json(bundle / "profile.json", "result workload")
    execution = require_object(report["requested_execution"], "requested execution")
    return [
        (answer_identity(root, workload, execution, session.data, session.parameters), session)
        for session in session_outputs(bundle, report)
    ]


def identified_raw_sessions(
    root: Path,
    bundle: Path,
    raw: JsonObject,
    *,
    sessions: list[SessionOutput] | None = None,
) -> list[tuple[JsonObject, SessionOutput]]:
    """Pre-publication session outputs and answer identities directly from raw observations."""
    workload = load_json(bundle / "profile.json", "result workload")
    execution = require_object(raw["requested_execution"], "requested execution")
    observations = timed_forward_observations(
        require_object(raw["forward_session"], "forward session")
    )
    resolved = read_session_outputs(bundle, observations) if sessions is None else sessions
    return [
        (answer_identity(root, workload, execution, session.data, session.parameters), session)
        for session in resolved
    ]


def session_outputs(bundle: Path, report: JsonObject) -> list[SessionOutput]:
    """Every timed session's final output with the cycle input it belongs to."""
    return read_session_outputs(
        bundle, require_array(report.get("scored_observations", []), "scored observations")
    )


def _assessment(
    binding: JsonObject,
    sessions: list[SessionOutput],
    answers: dict[str, ReferenceAnswer],
    rows: JsonValue = None,
    policy: SmokePolicy = _DEFAULT_SMOKE_POLICY,
) -> JsonObject:
    engine = _unique([session.parameters for session in sessions])
    reference = _unique([file_digest(answer.document["parameters"]) for answer in answers.values()])
    identical = len(engine) == 1 and engine == reference
    record = _record(
        binding,
        reference_answers=[answer.reference for answer in answers.values()],
        reference_source=next(iter(answers.values())).document["reference_source"],
        weights={"engine": engine, "reference": reference, "identical": identical},
        rows=rows,
    )
    if not identical:
        return {**record, "reason": _WEIGHTS_DIFFER}
    if not _session_outputs_finite(sessions):
        record["outcome"] = "outside_tolerance"
        record["reason"] = "nonfinite_output"
        if policy.benchmark_verdict:
            record["status"] = "failed"
        return record
    distinct = Counter((str(session.data["sha256"]), session.output) for session in sessions)
    inputs = {str(session.data["sha256"]): session.data for session in sessions}
    comparisons = [
        _comparison(answers[digest], (inputs[digest], output), count)
        for (digest, output), count in distinct.items()
    ]
    return {
        **record,
        **evaluate_check_outcome(comparisons, policy),
    }


def _unique(digests: list[JsonObject]) -> list[JsonValue]:
    """Distinct digests in a stable order, so equal sets compare equal."""
    keyed = {f"{row['sha256']}:{row['byte_count']}": row for row in digests}
    return [keyed[key] for key in sorted(keyed)]


def _comparison(
    answer: ReferenceAnswer, session: tuple[JsonObject, bytes], count: int
) -> JsonObject:
    data, payload = session
    records = stored_tensor_records(payload)
    reference = answer.output
    if len(records) != 1 or (records[0].name, records[0].dtype, records[0].shape) != (
        reference.name,
        reference.dtype,
        reference.shape,
    ):
        raise BenchmarkError("BENCH_REFERENCE_CHECK", "engine output layout differs from answer")
    return {
        "input": file_digest(data),
        "engine_output": {"byte_count": len(payload), "sha256": sha256_bytes(payload)},
        "reference_output": answer.document["output"],
        "session_count": count,
        "differences": output_differences(reference, records[0]),
        "tolerance": output_tolerance(answer, records[0]),
    }


def output_tolerance(answer: ReferenceAnswer, engine: TensorRecord) -> JsonObject:
    """The judge's verdict, or why it gave none: no asset at this batch, or no resolved floor."""
    if answer.asset is None:
        return {
            "status": "no_evidence",
            "reason_id": answer.asset_refusal_reason or UNTRACED_BATCH_REASON,
            "unresolved_requirement_count": 0,
        }
    resolution = resolve_output_tolerance(answer.asset)
    if isinstance(resolution, NoEvidence):
        return {
            "status": "no_evidence",
            "reason_id": resolution.reason_id,
            "unresolved_requirement_count": len(resolution.unresolved_requirement_ids),
        }
    return judge_output(answer.asset, resolution, answer.output, engine)


def _record(binding: JsonObject, **fields: JsonValue) -> JsonObject:
    """Every record has the same fields; a check that stopped early leaves the rest empty."""
    return {
        "schema": CHECK_SCHEMA,
        "effect": EFFECT,
        "binding": binding,
        "scope": "each timed session's final output, retained after FINISH",
        "tolerance_policy": TOLERANCE_POLICY,
        "reference_answers": [],
        "reference_source": None,
        "weights": None,
        "compared_value_count": 0,
        "rows": None,
        "comparisons": [],
        "outcome": "not_assessed",
        "reason": None,
        "tolerance_status": None,
        "tolerance_reason": None,
        "reference_line": None,
        "error": None,
        **fields,
    }


def resolve_output_tolerance(
    asset: GraphPhaseToleranceAsset,
) -> ResolvedEffectiveBounds | NoEvidence:
    """The judge's own resolution of the asset's floors; no engine route binding is supplied."""
    return resolve_effective_absolute_bounds(
        concrete_absolute_floors={
            row.comparison_id: row.concrete_absolute_floor for row in asset.comparisons
        },
        requirements=asset.route_envelope_requirements,
        bindings=(),
        catalog=canonical_elementary_envelope_catalog(),
    )


def judge_output(
    asset: GraphPhaseToleranceAsset,
    resolution: ResolvedEffectiveBounds,
    reference: TensorRecord,
    engine: TensorRecord,
) -> JsonObject:
    """The canonical comparator's verdict for the forward output under the resolved floor."""
    comparison = next(row for row in asset.comparisons if row.comparison_id == OUTPUT_COMPARISON_ID)
    reference_values, reference_codes = calibrated_record_values(reference)
    engine_values, engine_codes = calibrated_record_values(engine)
    diagnostic = numeric_comparison_diagnostic(
        comparison_id=OUTPUT_COMPARISON_ID,
        golden=reference_values,
        candidate=engine_values,
        absolute_limit=resolution.effective_absolute_floors[OUTPUT_COMPARISON_ID],
        relative_accumulation_limit=comparison.relative_accumulation_limit,
        golden_bf16_codes=reference_codes,
        candidate_bf16_codes=engine_codes,
        comparison_asset=comparison if reference_codes is not None else None,
    )
    return {
        "status": "derived",
        "passed": diagnostic.passed,
        "error_norm": diagnostic.error_norm,
        "effective_limit": diagnostic.effective_limit,
        "failure_reason_ids": list[JsonValue](diagnostic.failure_reason_ids),
    }


def record_reference_check(
    root: Path, store: FileStore, bundle: Path, *, allow_identical_replay: bool = False
) -> tuple[JsonObject, bool]:
    """Retain the check beside the result once; an error stops it (operator command).

    Without a stored answer, or without a timed session output, the check compared nothing: it
    says so as no evidence, with the reason, and retains nothing, so the check can still be
    recorded once the answers exist.
    """
    rows = identified_sessions(root, bundle)
    record = _assess(root, bundle, rows, result_binding(bundle))
    sidecar = check_path(bundle)
    if record is None:
        if allow_identical_replay and (sidecar.is_symlink() or sidecar.exists()):
            raise BenchmarkError(
                "BENCH_REFERENCE_CHECK",
                f"retained reference check already exists at {sidecar.name} "
                "but reassessment produced no evidence",
            )
        reason = NO_ANSWER if rows else NO_TIMED_OUTPUT
        return _record(result_binding(bundle), outcome="no_evidence", reason=reason), False
    if allow_identical_replay:
        store.publish_once_json(sidecar, record)
    else:
        store.create_once_json(sidecar, record)
    return record, True


def observe_reference_check(root: Path, store: FileStore, bundle: Path) -> None:
    """After publication in a run: a failed check is recorded as such, never a failed run."""
    record: JsonObject | None
    try:
        record = assess_result(root, bundle)
    except (BenchmarkError, CanonicalReferenceError, OSError, ValueError) as error:
        record = _record(
            result_binding(bundle),
            reason="reference_check_failed",
            error={"code": getattr(error, "code", type(error).__name__), "message": str(error)},
        )
    if record is not None:
        store.create_once_json(check_path(bundle), record)


__all__ = [
    "SessionOutput",
    "SmokePolicy",
    "assess_result",
    "evaluate_check_outcome",
    "identified_sessions",
    "judge_output",
    "observe_reference_check",
    "output_differences",
    "output_tolerance",
    "record_reference_check",
    "resolve_output_tolerance",
    "session_outputs",
]
