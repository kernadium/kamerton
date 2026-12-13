"""Selftest inline projection of executed Triton fixtures; no dispatcher or activation."""

import hashlib
import json
from dataclasses import asdict, replace

import rfc8785
from kamerton_canonical.runner.protocol.artifact_identity import ArtifactReference
from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    ProtocolError,
    freeze_protocol_json_object,
)
from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_canonical.runner.selftest.selftest_projection import (
    SELFTEST_COMMON_ROLES as _COMMON_ROLES,
)
from kamerton_canonical.runner.selftest.selftest_projection import project_selftest_common_row
from kamerton_python_shared.diagnostics.self_check import ComparisonNoEvidence

from .._ordinary_execution import _report
from .._selftest_roster import declared_selftest_roster
from ._private_fixture_comparisons import require_current_selftest_policy
from ._private_fixture_execution import PrivateFixtureExecution
from ._private_fixture_inputs import JsonObject, PrivateFixtureInputs, require_fixture_execution
from ._private_fixture_records import KnownAnswerRun, NumericalFixtureRun
from ._selftest_content import (
    _compared_payloads,
    _pack_identity,
    _require_capture,
    _require_source_hashes,
)

# Selftest: four common rows plus two numerical rows; one graph plus two variants x four applies.
_SELECTED_ROW_COUNT = 6
_NUMERICAL_EXECUTION_COUNT = 9


def _common_row(declared: JsonObject, run: KnownAnswerRun) -> JsonObject:
    return project_selftest_common_row(
        declared, run.fixture_id, run.input_sha256, (run.expected, run.actual), run.passed
    )


def _numerical_row(
    declared: JsonObject,
    runs: tuple[NumericalFixtureRun, ...],
    references: tuple[ArtifactReference, ...],
    tolerance_hashes: tuple[str, ...],
) -> JsonObject:
    expected: list[JsonObject] = []
    actual: list[JsonObject] = []
    results: list[JsonObject] = []
    offset = 0
    for run in runs:
        if run.input_sha256 != declared["input_sha256"]:
            raise ValueError("selftest numerical execution differs from declared fixture input")
        current, retained = _compared_payloads(
            run, graph=declared["purpose"] == "graph_case1a_forward_backward"
        )
        selected = references[offset : offset + 2]
        _require_capture(run, selected, current, retained)
        if (
            run.tolerance_artifact_sha256
            != tolerance_hashes[len(results) : len(results) + len(run.unresolved_tolerances)]
        ):
            raise ValueError(
                "selftest tolerance observations differ from retained phase/apply identities"
            )
        for reference, current_pack, retained_pack in zip(selected, current, retained, strict=True):
            expected.append(_pack_identity(reference, retained_pack, expected=True))
            actual.append(_pack_identity(reference, current_pack, expected=False))
        for unresolved in run.unresolved_tolerances:
            if (
                unresolved.status != "no_evidence"
                or unresolved.reason_id != "unresolved_elementary_function_envelope"
                or not unresolved.unresolved_requirement_ids
            ):
                raise ValueError(
                    "selftest must preserve the existing unresolved elementary-route refusal"
                )
            results.append(
                asdict(
                    ComparisonNoEvidence(
                        status="no_evidence",
                        reason_id=unresolved.reason_id,
                        detail_ids=unresolved.unresolved_requirement_ids,
                    )
                )
            )
        offset += 2
    if offset != len(references) or len(results) != len(tolerance_hashes):
        raise ValueError("selftest numerical outcomes must cover every declared phase or apply")
    return {
        "fixture_id": declared["fixture_id"],
        "comparison_kind": "numerical",
        "expected_identity": expected,
        "observed_identity": actual,
        "comparison_evidence": {"declared_comparison": declared["comparison"], "results": results},
        "verdict": "no_evidence",
    }


def _project_rows(
    request: ParsedRequest,
    inputs: PrivateFixtureInputs,
    declared: list[JsonObject],
    execution: PrivateFixtureExecution,
) -> list[JsonObject]:
    common = {run.fixture_id: run for run in execution.common}
    graph, *optimizers = execution.numerical
    graph_refs = inputs.case_references("1a", request.requested_execution.compute_dtype)
    optimizer_refs = tuple(
        inputs.case_references(variant, request.requested_execution.compute_dtype)
        for variant in ("2a", "3")
    )
    _require_source_hashes(graph, graph_refs)
    for run in optimizers:
        refs = optimizer_refs[0 if run.fixture_id.split(".")[1] == "2a" else 1]
        _require_source_hashes(run, refs)
    rows = []
    for row in declared:
        if row["comparison"]["kind"] == "exact_bytes":
            rows.append(_common_row(row, common[row["fixture_id"]]))
        elif row["purpose"] == "graph_case1a_forward_backward":
            rows.append(
                _numerical_row(
                    row,
                    (graph,),
                    tuple(
                        graph_refs[f"phase01_expected_{phase}"] for phase in ("forward", "backward")
                    ),
                    tuple(
                        graph_refs[f"phase01_{phase}_tolerance"].sha256
                        for phase in ("forward", "backward")
                    ),
                )
            )
        else:
            rows.append(
                _numerical_row(
                    row,
                    tuple(optimizers),
                    tuple(
                        refs[f"apply{index:02d}_next_{role}"]
                        for refs in optimizer_refs
                        for index in range(1, 5)
                        for role in ("parameters", "optimizer_state_tensorpack")
                    ),
                    tuple(
                        refs[f"apply{index:02d}_optimizer_tolerance"].sha256
                        for refs in optimizer_refs
                        for index in range(1, 5)
                    ),
                )
            )
    return rows


def create_selftest_report(
    request: ParsedRequest, inputs: PrivateFixtureInputs, execution: PrivateFixtureExecution
) -> EngineReport:
    """Bind one exact selected route to all six declared rows; missing evidence is failure."""
    require_fixture_execution(request.requested_execution)
    require_current_selftest_policy()
    if (
        request.verb != "selftest"
        or request.configuration_json != b"{}"
        or request.inputs
        or request.expected_outputs
        or request.allow_substitution
    ):
        raise ValueError("selftest report requires the exact empty request without substitution")
    roster_payload = declared_selftest_roster(rfc8785.dumps(inputs.inventory))
    roster = json.loads(roster_payload)
    suffix = "__" + hashlib.sha256(rfc8785.dumps(asdict(request.requested_execution))).hexdigest()
    declared = [
        row
        for row in roster
        if row["comparison"]["kind"] == "exact_bytes" or row["fixture_id"].endswith(suffix)
    ]
    if (
        len(declared) != _SELECTED_ROW_COUNT
        or len(execution.common) != len(_COMMON_ROLES)
        or len(execution.numerical) != _NUMERICAL_EXECUTION_COUNT
    ):
        raise ValueError(
            "selftest execution requires four common rows, one graph and eight independent applies"
        )
    common = {run.fixture_id: run for run in execution.common}
    if set(common) != set(_COMMON_ROLES) or len(common) != len(execution.common):
        raise ValueError("selftest common observations are missing or duplicated")
    expected_ids = (
        "graph_case1a_forward_backward",
        *(
            f"optimizer_apply_kat.{variant}.apply{index:02d}"
            for variant in ("2a", "3")
            for index in range(1, 5)
        ),
    )
    if tuple(run.fixture_id for run in execution.numerical) != expected_ids or any(
        run.resolved_execution != request.requested_execution for run in execution.numerical
    ):
        raise ValueError(
            "selftest numerical observations differ from selected route or stored apply order"
        )
    rows = _project_rows(request, inputs, declared, execution)
    report = _report(request, (), None)
    return replace(
        report,
        status="failed",
        exit_code=1,
        error=ProtocolError(
            reason_code="selftest_failed",
            message="At least one applicable selftest row failed or lacks numerical evidence.",
        ),
        provenance=freeze_protocol_json_object(
            {
                "snapshots": [],
                "train_steps": [],
                "selftest": {
                    "fixture_roster_sha256": hashlib.sha256(roster_payload).hexdigest(),
                    "results": rows,
                },
                "update_evidence": None,
                "source_state_configuration_sha256": None,
            }
        ),
    )
