"""Checking-only selftest graph row over actual native stores and expected roles."""

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal, TypedDict, Unpack

from kamerton_canonical.configuration import ExecutionConfiguration
from kamerton_canonical.diagnostics.elementary_envelope import ElementaryEnvelopeCatalog
from kamerton_canonical.diagnostics.native_graph_comparison import compare_native_graph_roles
from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_calibration import CalibratedToleranceScope
from kamerton_canonical.diagnostics.tolerance_comparison import (
    ComparisonNoEvidence,
    ToleranceComparisonResult,
    ToleranceComparisonVerdict,
)
from kamerton_canonical.diagnostics.tolerance_comparison_identity import phase_comparison_id
from kamerton_canonical.diagnostics.tolerance_resolution import (
    ElementaryRouteBinding,
    NoEvidence,
)
from kamerton_canonical.runner.protocol.request_records import RequestedExecution
from kamerton_canonical.tensorpack import TensorPackResourceBudget, decode_tensorpack
from kamerton_python_shared.selftest.case_sources import RetainedCaseSources
from kamerton_python_shared.selftest.results import numerical_selftest_result, tensorpack_identity
from kamerton_python_shared.selftest.route_bindings import require_selftest_route_bindings
from kamerton_python_shared.selftest.verdict import tolerance_result_json


class _GraphJudgeArguments(TypedDict):
    phase: Literal["forward", "backward"]
    resource_budget: TensorPackResourceBudget
    golden: bytes
    golden_sha256: str
    candidate: bytes
    candidate_sha256: str
    tolerance: bytes
    tolerance_sha256: str
    route_bindings: tuple[ElementaryRouteBinding, ...]
    catalog: ElementaryEnvelopeCatalog
    scope: CalibratedToleranceScope


@dataclass(frozen=True, slots=True)
class GraphSelftestJudging:
    """Explicit checking inputs; no callback or producing engine permission."""

    resource_budget: TensorPackResourceBudget
    bindings: tuple[ElementaryRouteBinding, ...]
    catalog: ElementaryEnvelopeCatalog
    flushes_subnormals: bool = False


def judge_graph_capture(**arguments: Unpack[_GraphJudgeArguments]) -> tuple[tuple[str, bytes], ...]:
    """Authenticate both role packs and grade their exact stores with the single judge."""
    asset = decode_tolerance_asset(
        arguments["tolerance"],
        expected_byte_count=len(arguments["tolerance"]),
        expected_sha256=arguments["tolerance_sha256"],
    )
    phase = arguments["phase"]
    expected_phase = "canonical_forward_v1" if phase == "forward" else "canonical_backward_v1"
    if asset.phase != expected_phase:
        raise ValueError("selftest phase differs from the authenticated tolerance asset")
    golden = decode_tensorpack(
        arguments["golden"],
        expected_sha256=arguments["golden_sha256"],
        resource_budget=arguments["resource_budget"],
    )
    candidate = decode_tensorpack(
        arguments["candidate"],
        expected_sha256=arguments["candidate_sha256"],
        resource_budget=arguments["resource_budget"],
    )
    mapping = {record.name: phase_comparison_id(record.name, phase=phase) for record in golden}
    judgments = compare_native_graph_roles(
        asset=asset,
        canonical_records=golden,
        observed_records=candidate,
        comparison_ids=mapping,
        scope=arguments["scope"],
        route_bindings=arguments["route_bindings"],
        envelope_catalog=arguments["catalog"],
    )
    results = []
    for judgment in judgments:
        value = judgment.result
        verdict: ToleranceComparisonResult
        if type(value) is NoEvidence:
            verdict = ComparisonNoEvidence(
                status="no_evidence",
                reason_id=value.reason_id,
                detail_ids=value.unresolved_requirement_ids,
            )
        else:
            verdict = ToleranceComparisonVerdict(
                status="pass" if value.passed else "fail",
                comparisons=(value,),
                exact_failure_reason_ids=(),
            )
        results.append((mapping[judgment.stored_name], tolerance_result_json(verdict)))
    return tuple(results)


def _graph_phase_evidence(
    declaration: dict[str, Any],
    phase: str,
    identities: tuple[dict[str, Any], dict[str, Any]],
    tolerance: bytes,
    judgments: tuple[tuple[str, bytes], ...],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Join authenticated verdicts to the exact declared observable/asset closure."""

    expected_identity, observed_identity = identities
    rows = [
        row
        for row in declaration["comparison"]["comparisons"]
        if row["phase"] == "canonical_" + phase + "_v1"
    ]
    if not rows or any(
        row["expected_pack_identity"]
        != {key: value for key, value in expected_identity.items() if key != "name"}
        or row["tolerance_asset_identity"]["sha256"] != hashlib.sha256(tolerance).hexdigest()
        or row["tolerance_asset_identity"]["byte_count"] != str(len(tolerance))
        for row in rows
    ):
        raise ValueError(
            "selftest graph declaration differs from authenticated expected/asset bytes"
        )
    indexed = {name: json.loads(payload) for name, payload in judgments}
    if len(indexed) != len(judgments) or set(indexed) != {row["comparison_id"] for row in rows}:
        raise ValueError("selftest graph verdict differs from retained observable order/closure")
    evidence = [
        {
            **row,
            "observed_pack_identity": observed_identity,
            "tolerance_result": indexed[row["comparison_id"]],
        }
        for row in rows
    ]
    statuses = [indexed[row["comparison_id"]]["status"] for row in rows]
    return evidence, statuses


def judge_selftest_graph_capture(
    fixtures: RetainedCaseSources,
    execution: ExecutionConfiguration | RequestedExecution,
    declaration: dict[str, Any],
    capture: dict[str, bytes],
    judging: GraphSelftestJudging,
) -> dict[str, Any]:
    """Expected bytes enter only the judge; omitted/crossed/extra phase stores refuse."""
    fixtures.require_declaration(declaration, execution, "graph_case1a_forward_backward")
    if set(capture) != {"forward", "backward"} or any(
        type(value) is not bytes for value in capture.values()
    ):
        raise ValueError("selftest graph capture must contain exactly both actual phase byte packs")
    case = fixtures.case("1a", execution.compute_dtype)
    tolerances = {
        phase: fixtures.case_artifact(case, "phase01_" + phase + "_tolerance")
        for phase in ("forward", "backward")
    }
    requirements = {
        phase: frozenset(
            row.requirement_id
            for row in decode_tolerance_asset(
                payload,
                expected_byte_count=len(payload),
                expected_sha256=hashlib.sha256(payload).hexdigest(),
            ).route_envelope_requirements
        )
        for phase, payload in tolerances.items()
    }
    require_selftest_route_bindings(
        judging.bindings, requirements["forward"] | requirements["backward"]
    )
    expected_identities: list[dict[str, Any]] = []
    observed_identities: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    statuses: list[str] = []
    for phase in ("forward", "backward"):
        expected_role = "phase01_expected_" + phase
        expected = fixtures.case_artifact(case, expected_role)
        tolerance = tolerances[phase]
        observed = capture[phase]
        expected_identity = tensorpack_identity(phase, expected)
        observed_identity = tensorpack_identity(phase, observed)
        expected_identities.append(expected_identity)
        observed_identities.append(observed_identity)
        judgments = judge_graph_capture(
            resource_budget=judging.resource_budget,
            phase=phase,
            golden=expected,
            golden_sha256=expected_identity["sha256"],
            candidate=observed,
            candidate_sha256=observed_identity["sha256"],
            tolerance=tolerance,
            tolerance_sha256=hashlib.sha256(tolerance).hexdigest(),
            route_bindings=tuple(
                binding
                for binding in judging.bindings
                if binding.requirement_id in requirements[phase]
            ),
            catalog=judging.catalog,
            scope=fixtures.checking_scope(
                case, "phase01", flushes_subnormals=judging.flushes_subnormals
            ),
        )
        phase_evidence, phase_statuses = _graph_phase_evidence(
            declaration, phase, (expected_identity, observed_identity), tolerance, judgments
        )
        evidence.extend(phase_evidence)
        statuses.extend(phase_statuses)
    return numerical_selftest_result(
        declaration,
        {
            "kind": "numerical",
            "admitted_route": declaration["comparison"]["admitted_route"],
            "comparisons": evidence,
        },
        expected_identities,
        observed_identities,
        statuses,
    )
