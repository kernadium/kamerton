"""Shared selftest optimizer row assembly; backend owners provide actual captured storage."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from kamerton_canonical.configuration import ConfigurationRecord, ExecutionConfiguration
from kamerton_canonical.diagnostics.elementary_envelope import ElementaryEnvelopeCatalog
from kamerton_canonical.diagnostics.tolerance_resolution import ElementaryRouteBinding
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    PayloadIdentity,
    decode_optimizer_state_artifact,
)
from kamerton_canonical.optimizer.tolerance.tolerance_asset_codec import (
    decode_optimizer_tolerance_asset,
)
from kamerton_canonical.runner.protocol.request_records import RequestedExecution
from kamerton_python_shared.optimizer.checkpoint.records import OptimizerStateArtifactPayloads
from kamerton_python_shared.selftest.case_sources import RetainedCaseSources
from kamerton_python_shared.selftest.optimizer_comparison import (
    JudgedOptimizerCapture,
    judge_optimizer_capture,
)
from kamerton_python_shared.selftest.optimizer_sources import retained_optimizer_payloads
from kamerton_python_shared.selftest.results import numerical_selftest_result, tensorpack_identity
from kamerton_python_shared.selftest.route_bindings import (
    optimizer_requirement_ids,
    require_selftest_route_bindings,
)


@dataclass(frozen=True, slots=True)
class NativeOptimizerStep:
    """An engine-authenticated checking DTO plus actual captured output byte packs."""

    configuration: ConfigurationRecord
    candidate: JudgedOptimizerCapture
    parameters: bytes
    state_tensorpack: bytes


class _CapturedOptimizerState[StatePayloads](Protocol):
    @property
    def payloads(self) -> StatePayloads: ...

    @property
    def descriptor_identity(self) -> PayloadIdentity: ...


class _OptimizerStepCapture[ParameterIdentity, StatePayloads](Protocol):
    @property
    def parameters(self) -> bytes: ...

    @property
    def parameter_identity(self) -> ParameterIdentity: ...

    @property
    def state(self) -> _CapturedOptimizerState[StatePayloads]: ...


class _CapturedStatePayloads(Protocol):
    @property
    def state_tensorpack_bytes(self) -> bytes: ...


def assemble_optimizer_step_capture[ParameterIdentity, StatePayloads: _CapturedStatePayloads](
    configuration: ConfigurationRecord,
    capture: _OptimizerStepCapture[ParameterIdentity, StatePayloads],
    authenticate: Callable[
        [ConfigurationRecord, bytes, ParameterIdentity, StatePayloads, PayloadIdentity],
        JudgedOptimizerCapture,
    ],
) -> NativeOptimizerStep:
    """Join actual native bytes only after the engine's checking adapter authenticates them."""
    return NativeOptimizerStep(
        configuration,
        authenticate(
            configuration,
            capture.parameters,
            capture.parameter_identity,
            capture.state.payloads,
            capture.state.descriptor_identity,
        ),
        capture.parameters,
        capture.state.payloads.state_tensorpack_bytes,
    )


@dataclass(frozen=True, slots=True)
class OptimizerSelftestJudging:
    bindings: tuple[ElementaryRouteBinding, ...]
    catalog: ElementaryEnvelopeCatalog
    flushes_subnormals: bool = False


@dataclass(frozen=True, slots=True)
class OptimizerSelftestOperations[Fixtures]:
    """Named engine boundaries, not another optimizer implementation."""

    capture: Callable[[Fixtures, str, int], NativeOptimizerStep]
    authenticate_expected: Callable[
        [ConfigurationRecord, bytes, OptimizerStateArtifactPayloads, PayloadIdentity],
        JudgedOptimizerCapture,
    ]


def expected_optimizer_parameter_identity[Identity](
    configuration: ConfigurationRecord,
    parameters: bytes,
    state: OptimizerStateArtifactPayloads,
    identity: PayloadIdentity,
    construct_identity: Callable[[ConfigurationRecord, bytes, str], Identity],
) -> Identity:
    """Authenticate retained descriptor bytes before binding their native parameter epoch."""
    descriptor = decode_optimizer_state_artifact(
        state.descriptor_bytes,
        expected_byte_count=identity.byte_count,
        expected_sha256=identity.sha256,
    )
    return construct_identity(configuration, parameters, descriptor.parameter_generation_id)


def _optimizer_step[Fixtures: RetainedCaseSources](
    fixtures: Fixtures,
    execution: ExecutionConfiguration | RequestedExecution,
    selected: tuple[str, dict[str, Any]],
    judging: OptimizerSelftestJudging,
    operations: OptimizerSelftestOperations[Fixtures],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], str]:
    roster_id, step = selected
    ordinal = int(step["apply_index"])
    capture = operations.capture(fixtures, roster_id, ordinal)
    candidate = capture.candidate
    case = fixtures.case(roster_id, execution.compute_dtype)
    prefix = f"apply{ordinal:02d}"
    parameters = fixtures.case_artifact(case, prefix + "_next_parameters")
    payloads, identity = retained_optimizer_payloads(fixtures, case, prefix + "_next")
    golden = operations.authenticate_expected(capture.configuration, parameters, payloads, identity)
    tolerance = fixtures.case_artifact(case, prefix + "_optimizer_tolerance")
    asset = decode_optimizer_tolerance_asset(
        tolerance,
        expected_byte_count=len(tolerance),
        expected_sha256=hashlib.sha256(tolerance).hexdigest(),
    )
    required = {row.requirement_id for row in asset.route_envelope_requirements}
    verdict_bytes = judge_optimizer_capture(
        configuration=capture.configuration,
        golden=golden,
        candidate=candidate,
        tolerance=tolerance,
        tolerance_sha256=hashlib.sha256(tolerance).hexdigest(),
        route_bindings=tuple(row for row in judging.bindings if row.requirement_id in required),
        catalog=judging.catalog,
        scope=fixtures.checking_scope(case, prefix, flushes_subnormals=judging.flushes_subnormals),
    )
    verdict = json.loads(verdict_bytes)
    expected = [
        tensorpack_identity(prefix + "_parameters", parameters),
        tensorpack_identity(prefix + "_state", payloads.state_tensorpack_bytes),
    ]
    observed = [
        tensorpack_identity(prefix + "_parameters", capture.parameters),
        tensorpack_identity(prefix + "_state", capture.state_tensorpack),
    ]
    groups = []
    declared_ids = []
    for group in step["groups"]:
        which = 0 if group["group"] == "master_parameters" else 1
        entries = []
        for row in group["comparisons"]:
            declared_ids.append(row["comparison_id"])
            if (
                row["expected_pack_identity"]
                != {key: value for key, value in expected[which].items() if key != "name"}
                or row["tolerance_asset_identity"]["sha256"]
                != hashlib.sha256(tolerance).hexdigest()
            ):
                raise ValueError("optimizer declaration differs from retained expected/asset bytes")
            entries.append(
                {**row, "observed_pack_identity": observed[which], "tolerance_result": verdict}
            )
        groups.append({"group": group["group"], "comparisons": entries})
    if verdict["status"] != "no_evidence" and set(declared_ids) != {
        row["comparison_id"] for row in verdict["comparisons"]
    }:
        raise ValueError("optimizer canonical verdict omits a declared numerical group/role")
    return {**step, "groups": groups}, expected, observed, verdict["status"]


def execute_optimizer_selftest[Fixtures: RetainedCaseSources](
    fixtures: Fixtures,
    execution: ExecutionConfiguration | RequestedExecution,
    declaration: dict[str, Any],
    judging: OptimizerSelftestJudging,
    operations: OptimizerSelftestOperations[Fixtures],
) -> dict[str, Any]:
    """An ordinary route refusal or missing evidence is never a missing variant's success."""
    fixtures.require_declaration(declaration, execution, "optimizer_apply_kat")
    require_selftest_route_bindings(
        judging.bindings, optimizer_requirement_ids(fixtures, execution.compute_dtype)
    )
    variants = declaration["comparison"]["variants"]
    if [row["optimizer_variant"] for row in variants] != ["adamw32", "hybrid_blockwise_adamw8bit"]:
        raise ValueError("optimizer selftest requires both retained variants in contract order")
    evidence, expected, observed, statuses = [], [], [], []
    for variant, roster_id in zip(variants, ("2a", "3"), strict=True):
        if [step["apply_index"] for step in variant["steps"]] != ["1", "2", "3", "4"]:
            raise ValueError("optimizer selftest requires exactly four retained applies")
        steps = []
        for step in variant["steps"]:
            result, golden_ids, candidate_ids, status = _optimizer_step(
                fixtures, execution, (roster_id, step), judging, operations
            )
            steps.append(result)
            expected.extend(golden_ids)
            observed.extend(candidate_ids)
            statuses.append(status)
        evidence.append({**variant, "steps": steps})
    return numerical_selftest_result(
        declaration,
        {
            "kind": "numerical",
            "admitted_route": declaration["comparison"]["admitted_route"],
            "variants": evidence,
        },
        expected,
        observed,
        statuses,
    )
