"""Retained-role pytest projection only; each engine captures and judges its own stores."""

import dataclasses
import hashlib
import re
import struct
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pytest
from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes
from kamerton_canonical.diagnostics import native_graph_comparison
from kamerton_canonical.diagnostics.elementary_envelope import canonical_elementary_envelope_catalog
from kamerton_canonical.diagnostics.native_graph_comparison import NativeGraphRoleJudgment
from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_calibration import (
    CALIBRATION_PATH,
    CalibratedToleranceScope,
)
from kamerton_canonical.diagnostics.tolerance_calibration_records import CalibratedRoleIdentity
from kamerton_canonical.diagnostics.tolerance_calibration_store import registered_calibration_rows
from kamerton_canonical.diagnostics.tolerance_comparison_identity import phase_comparison_id
from kamerton_canonical.diagnostics.tolerance_numeric import (
    ComparisonNoEvidence,
    NumericComparisonDiagnostic,
    ToleranceComparisonVerdict,
)
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    decode_optimizer_state_artifact,
    encode_optimizer_state_artifact,
    payload_identity,
)
from kamerton_canonical.optimizer.tolerance.tolerance_comparison import OptimizerApplyRoleComparison
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.optimizer_composition.optimizer_stored_comparison import (
    compare_stored_optimizer_case_roles,
    stored_optimizer_members,
)
from kamerton_canonical.runner.protocol.artifact_identity import CaseManifest
from kamerton_canonical.tensorpack import (
    TensorPackResourceBudget,
    TensorRecord,
    decode_tensorpack,
    encode_tensorpack,
)
from native_graph_qualification_comparison import (
    case_members,
    graph_role_cases,
    records,
    retained_answer,
    select_forward,
    selected_case_manifest,
)
from native_graph_qualification_transport import retain_file

type GraphPhase = Literal["forward", "backward"]
type StoredGraphJudgments = dict[GraphPhase, tuple[NativeGraphRoleJudgment, ...]]

SCENARIO_ROSTER_IDS: Final[tuple[str, ...]] = ("1a", "1b", "1-adv", "2a", "2b", "3")
_PHASE_PREFIX: Final[re.Pattern[str]] = re.compile(r"^(phase\d+|apply\d+)_")
_CALIBRATION_CONTROL_REASON: Final[str] = "calibrated_required_control_evidence"
_BFLOAT16_SHIFT: Final[int] = 16
_FLOAT32_BYTE_WIDTH: Final[int] = 4
_LOGIT_SCALE_FACTOR: Final[float] = 0.5
_PLANTED_MOMENT_VALUE: Final[float] = 1.0e20
_MAXIMUM_STATE_TENSORS: Final[int] = 1024
_PLANTED_MOMENT_ROLE: Final[str] = "input_projection.weight.first_moment"
_BETA_PRODUCT_ROLES: Final[frozenset[str]] = frozenset(
    {"optimizer_state.first_beta_product", "optimizer_state.second_beta_product"}
)


@dataclasses.dataclass(frozen=True, slots=True)
class ScenarioPhaseRef:
    """Roster and phase selector for one retained BF16 scenario phase."""

    roster_id: str
    phase_id: str


@dataclasses.dataclass(frozen=True, slots=True)
class GraphPhaseJudgments:
    """Canonical graph verdicts paired with store and calibration-derived role expectations."""

    judgments: tuple[NativeGraphRoleJudgment, ...]
    expected_role_names: frozenset[str]
    expected_control_gap_names: frozenset[str]


@dataclasses.dataclass(frozen=True, slots=True)
class OptimizerPhaseJudgments:
    """Canonical optimizer verdict paired with store and calibration-derived role expectations."""

    comparison: OptimizerApplyRoleComparison
    expected_role_names: frozenset[str]
    expected_control_gap_names: frozenset[str]


@dataclasses.dataclass(frozen=True, slots=True)
class ScenarioPhaseJudgments:
    """Canonical graph and optimizer judgments for one retained scenario phase."""

    forward: GraphPhaseJudgments
    backward: GraphPhaseJudgments
    optimizer: OptimizerPhaseJudgments | None


type SixScenarioJudgments = dict[str, dict[str, ScenarioPhaseJudgments]]

_GRAPH_SCENARIO_CASES: Final[tuple[ScenarioPhaseRef, ...]] = (
    ScenarioPhaseRef("1a", "phase01"),
    ScenarioPhaseRef("1b", "phase01"),
    ScenarioPhaseRef("1-adv", "apply01"),
    ScenarioPhaseRef("2a", "apply01"),
    ScenarioPhaseRef("2a", "apply02"),
    ScenarioPhaseRef("2a", "apply03"),
    ScenarioPhaseRef("2a", "apply04"),
    ScenarioPhaseRef("2b", "apply01"),
    ScenarioPhaseRef("2b", "apply02"),
    ScenarioPhaseRef("2b", "apply03"),
    ScenarioPhaseRef("2b", "apply04"),
    ScenarioPhaseRef("3", "apply01"),
    ScenarioPhaseRef("3", "apply02"),
    ScenarioPhaseRef("3", "apply03"),
    ScenarioPhaseRef("3", "apply04"),
)

_OPTIMIZER_SCENARIO_CASES: Final[tuple[ScenarioPhaseRef, ...]] = tuple(
    case for case in _GRAPH_SCENARIO_CASES if case.phase_id.startswith("apply")
)

SIX_SCENARIO_GRAPH_CASES: Final[tuple[object, ...]] = tuple(
    pytest.param(case, id=f"{case.roster_id}-{case.phase_id}") for case in _GRAPH_SCENARIO_CASES
)

SIX_SCENARIO_OPTIMIZER_CASES: Final[tuple[object, ...]] = tuple(
    pytest.param(case, id=f"{case.roster_id}-{case.phase_id}") for case in _OPTIMIZER_SCENARIO_CASES
)


@dataclasses.dataclass(frozen=True, slots=True)
class ScenarioPhaseContext:
    """Authenticated retained artifacts and tolerance scope for one scenario phase."""

    fixture_root: Path
    members: Mapping[str, JsonObject]
    scope: CalibratedToleranceScope
    phase_id: str

    def read(self, role: str) -> bytes:
        return retained_answer(self.fixture_root, self.members[role])

    def has_optimizer_phase(self) -> bool:
        return f"{self.phase_id}_optimizer_tolerance" in self.members

    def starting_parameters_bytes(self) -> bytes:
        if self.phase_id.startswith("apply"):
            return self.read(f"{self.phase_id}_starting_parameters")
        if self.phase_id == "phase01":
            return self.read("initial_parameters")
        raise KeyError(f"unsupported scenario phase {self.phase_id!r} for starting parameters")


@dataclasses.dataclass(frozen=True, slots=True)
class ScenarioCaseBundle:
    """Authenticated case-level bytes and ordered phase contexts for one retained BF16 scenario."""

    configuration_bytes: bytes
    input_bytes: bytes
    target_bytes: bytes
    initialization_bytes: bytes | None
    phases: tuple[ScenarioPhaseContext, ...]


def parametrize_graph_roles(metafunc: pytest.Metafunc, source_root: Path) -> None:
    """Use the existing authenticated expected pack, never candidate-selected role names."""

    metafunc.parametrize(
        ("phase", "stored_name"),
        [
            pytest.param(phase, stored_name, id=f"{phase}-{stored_name}")
            for phase, stored_name in graph_role_cases(source_root)
        ],
    )


def scenario_forward_name(
    name: str,
    *,
    final_normalization_key: str = "activation_cache.final_normalization",
) -> str:
    """Map retained canonical forward role names across all six scenarios to engine cache keys."""

    if name in ("logits", "prediction"):
        return "activation_cache.output_projection"
    if name == "final_normalization":
        return final_normalization_key
    return "activation_cache." + name


def _calibration_rows(source_root: Path) -> Mapping[CalibratedRoleIdentity, Mapping[str, object]]:
    return registered_calibration_rows((source_root / CALIBRATION_PATH).read_bytes())


def _optimizer_phase_calibration_rows(
    context: ScenarioPhaseContext,
    calibration_rows: Mapping[CalibratedRoleIdentity, Mapping[str, object]],
) -> tuple[tuple[CalibratedRoleIdentity, ...], dict[str, Mapping[str, object]]]:
    phase_prefix = (*context.scope.case_identity, context.phase_id)
    matched = [
        (key, str(row["comparison_id"]), row)
        for key, row in calibration_rows.items()
        if key[:4] == phase_prefix and key[4] != "graph"
    ]
    by_name = {comparison_id: row for _key, comparison_id, row in matched}
    expected_names = _expected_optimizer_role_names(context)
    if len(by_name) != len(matched) or frozenset(by_name) != expected_names:
        raise KeyError(
            f"calibrated optimizer rows for {context.scope.roster_id}/{context.phase_id} differ"
        )
    return tuple(key for key, _comparison_id, _row in matched), by_name


def _stored_bf16_calibration_keys(
    bundles: Mapping[str, ScenarioCaseBundle],
    calibration_rows: Mapping[CalibratedRoleIdentity, Mapping[str, object]],
) -> frozenset[CalibratedRoleIdentity]:
    keys: set[CalibratedRoleIdentity] = set()
    for bundle in bundles.values():
        for context in bundle.phases:
            for kind in ("forward", "backward"):
                for item in records(context.read(f"{context.phase_id}_expected_{kind}")):
                    keys.add(context.scope.role_identity("graph", item.name))
            if context.has_optimizer_phase():
                optimizer_keys, _by_name = _optimizer_phase_calibration_rows(
                    context, calibration_rows
                )
                keys.update(optimizer_keys)
    return frozenset(keys)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def assert_six_scenario_phase_tables_complete(
    source_root: Path,
    observed: SixScenarioJudgments | None = None,
) -> None:
    """Assert two-way equality across stored manifests, calibration rows, tables, and captures."""

    bundles = {
        roster_id: load_scenario_case_bundle(source_root, roster_id)
        for roster_id in SCENARIO_ROSTER_IDS
    }
    stored_graph = frozenset(
        (roster_id, context.phase_id)
        for roster_id, bundle in bundles.items()
        for context in bundle.phases
    )
    stored_optimizer = frozenset(
        (roster_id, context.phase_id)
        for roster_id, bundle in bundles.items()
        for context in bundle.phases
        if context.has_optimizer_phase()
    )
    table_graph = frozenset((case.roster_id, case.phase_id) for case in _GRAPH_SCENARIO_CASES)
    table_optimizer = frozenset(
        (case.roster_id, case.phase_id) for case in _OPTIMIZER_SCENARIO_CASES
    )
    _require(len(table_graph) == len(_GRAPH_SCENARIO_CASES), "duplicate graph phase table entries")
    _require(
        len(table_optimizer) == len(_OPTIMIZER_SCENARIO_CASES),
        "duplicate optimizer phase table entries",
    )
    _require(stored_graph == table_graph, "stored graph phases differ from declared table")
    _require(
        stored_optimizer == table_optimizer,
        "stored optimizer phases differ from declared table",
    )
    calibration_rows = _calibration_rows(source_root)
    bf16_calibration_keys = frozenset(key for key in calibration_rows if key[2] == "bf16")
    _require(
        _stored_bf16_calibration_keys(bundles, calibration_rows) == bf16_calibration_keys,
        "bf16 calibration keys differ from stored scenario manifests",
    )
    if observed is not None:
        observed_graph = frozenset(
            (roster_id, phase_id) for roster_id, phases in observed.items() for phase_id in phases
        )
        observed_optimizer = frozenset(
            (roster_id, phase_id)
            for roster_id, phases in observed.items()
            for phase_id, judged in phases.items()
            if judged.optimizer is not None
        )
        _require(observed_graph == table_graph, "observed graph phases differ from declared table")
        _require(
            observed_optimizer == table_optimizer,
            "observed optimizer phases differ from declared table",
        )
    apply_phase = bundles["1-adv"].phases[0]
    missing_role = f"{apply_phase.phase_id}_starting_parameters"
    missing_role_members = {
        role: entry for role, entry in apply_phase.members.items() if role != missing_role
    }
    with pytest.raises(KeyError, match=re.escape(missing_role)):
        dataclasses.replace(apply_phase, members=missing_role_members).starting_parameters_bytes()


def parametrize_six_scenario_roles(metafunc: pytest.Metafunc, source_root: Path) -> None:
    """Parametrize case1b per-role checks plus six-scenario graph and optimizer phases."""

    fixture_names = set(metafunc.fixturenames)
    if {"phase", "stored_name"} <= fixture_names:
        parametrize_graph_roles(metafunc, source_root=source_root)
    elif "graph_case" in fixture_names:
        assert_six_scenario_phase_tables_complete(source_root)
        metafunc.parametrize("graph_case", SIX_SCENARIO_GRAPH_CASES)
    elif "optimizer_case" in fixture_names:
        assert_six_scenario_phase_tables_complete(source_root)
        metafunc.parametrize("optimizer_case", SIX_SCENARIO_OPTIMIZER_CASES)


def assert_stored_graph_role_passes(
    judgments: StoredGraphJudgments,
    phase: GraphPhase,
    stored_name: str,
) -> None:
    """Fail closed on missing roles, unresolved envelopes, or failing judgments."""

    rows = {item.stored_name: item.result for item in judgments[phase]}
    result = rows[stored_name]
    if isinstance(result, NoEvidence):
        pytest.fail(repr(result))
    _require(result.passed, f"stored graph role {stored_name!r} failed: {result!r}")


def _phase_scope(
    source_root: Path,
    manifest: CaseManifest,
    manifest_reference: JsonObject,
    manifest_bytes: bytes,
    phase_id: str,
) -> CalibratedToleranceScope:
    return CalibratedToleranceScope(
        source_root=source_root,
        calibration_data_directory=answer_directory(
            source_root, "docs/evidence/goldens/tolerance-calibration"
        ),
        case_id=manifest.case_id,
        roster_id=manifest.roster_id,
        case_manifest_sha256=str(manifest_reference["sha256"]),
        phase_id=phase_id,
        numeric_mode=manifest.numeric_mode,
        manifest_payload=manifest_bytes,
    )


def load_scenario_case_bundle(source_root: Path, roster_id: str) -> ScenarioCaseBundle:
    """Load and authenticate one retained BF16 scenario manifest and all of its phase scopes."""

    fixture_root = answer_directory(source_root, "docs/evidence/goldens/v1")
    manifest_reference, manifest = selected_case_manifest(
        fixture_root, roster_id, "bf16", source_root=source_root
    )
    manifest_bytes = retained_answer(fixture_root, manifest_reference)
    members = case_members(fixture_root, manifest_reference)
    phase_ids = sorted(
        {match.group(1) for role in members if (match := _PHASE_PREFIX.match(role)) is not None}
    )
    contexts = tuple(
        ScenarioPhaseContext(
            fixture_root=fixture_root,
            members=members,
            scope=_phase_scope(source_root, manifest, manifest_reference, manifest_bytes, phase_id),
            phase_id=phase_id,
        )
        for phase_id in phase_ids
    )
    initialization_bytes = (
        retained_answer(fixture_root, members["initialization_record"])
        if "initialization_record" in members
        else None
    )
    return ScenarioCaseBundle(
        configuration_bytes=retained_answer(fixture_root, members["configuration"]),
        input_bytes=retained_answer(fixture_root, members["logical_input"]),
        target_bytes=retained_answer(fixture_root, members["logical_target"]),
        initialization_bytes=initialization_bytes,
        phases=contexts,
    )


def judge_scenario_graph_phase(
    context: ScenarioPhaseContext,
    kind: GraphPhase,
    observed: tuple[TensorRecord, ...],
    *,
    forward_name: Callable[[str], str] | None = None,
) -> GraphPhaseJudgments:
    """Compare observed native graph records against the phase's authenticated golden pack."""

    tolerance_reference = context.members[f"{context.phase_id}_{kind}_tolerance"]
    tolerance_bytes = retained_answer(context.fixture_root, tolerance_reference)
    asset = decode_tolerance_asset(
        tolerance_bytes,
        expected_byte_count=len(tolerance_bytes),
        expected_sha256=str(tolerance_reference["sha256"]),
    )
    golden = records(context.read(f"{context.phase_id}_expected_{kind}"))
    actual = (
        select_forward(golden, observed, forward_name=forward_name)
        if kind == "forward" and forward_name is not None
        else observed
    )
    judgments = native_graph_comparison.compare_native_graph_roles(
        asset=asset,
        canonical_records=golden,
        observed_records=actual,
        comparison_ids={item.name: phase_comparison_id(item.name, phase=kind) for item in golden},
        scope=context.scope,
        route_bindings=(),
        envelope_catalog=canonical_elementary_envelope_catalog(),
    )
    expected_role_names = frozenset(item.name for item in golden)
    calibration_rows = _calibration_rows(context.scope.source_root)
    expected_control_gap_names = frozenset(
        name
        for name in expected_role_names
        if calibration_rows[context.scope.role_identity("graph", name)]["control_screen_met"]
        is not True
    )
    return GraphPhaseJudgments(
        judgments=judgments,
        expected_role_names=expected_role_names,
        expected_control_gap_names=expected_control_gap_names,
    )


def _expected_optimizer_role_names(context: ScenarioPhaseContext) -> frozenset[str]:
    parameter_records = records(context.read(f"{context.phase_id}_next_parameters"))
    role_names: set[str] = set(_BETA_PRODUCT_ROLES)
    for record in parameter_records:
        role_names.add(f"{record.name}.master_parameter")
        role_names.add(f"{record.name}.first_moment")
        role_names.add(f"{record.name}.second_moment")
    return frozenset(role_names)


def judge_scenario_optimizer_phase(
    context: ScenarioPhaseContext,
    observed: Mapping[str, bytes],
) -> OptimizerPhaseJudgments:
    """Compare observed optimizer checkpoint payloads against the phase's retained goldens."""

    comparison = compare_stored_optimizer_case_roles(
        read_artifact=context.read,
        observed=observed,
        scope=context.scope,
        route_bindings=(),
    )
    _keys, phase_rows = _optimizer_phase_calibration_rows(
        context, _calibration_rows(context.scope.source_root)
    )
    return OptimizerPhaseJudgments(
        comparison=comparison,
        expected_role_names=frozenset(phase_rows),
        expected_control_gap_names=frozenset(
            name for name, row in phase_rows.items() if row["control_screen_met"] is not True
        ),
    )


def retain_scenario_judgments(
    evidence_root: Path,
    roster_id: str,
    results: Mapping[str, ScenarioPhaseJudgments],
) -> None:
    """Persist per-phase graph judgments for one scenario inside the pytest evidence directory."""

    retain_file(
        evidence_root,
        f"scenario-{roster_id}-judgments.json",
        canonical_json_bytes(
            {
                phase_id: {
                    "forward": [dataclasses.asdict(item) for item in phase.forward.judgments],
                    "backward": [dataclasses.asdict(item) for item in phase.backward.judgments],
                }
                for phase_id, phase in results.items()
            }
        ),
    )


def _assert_phase_role_closure(
    rows: Sequence[tuple[str, object]],
    expected_role_names: frozenset[str],
    expected_control_gap_names: frozenset[str],
) -> None:
    judged_names = [name for name, _result in rows]
    _require(
        len(judged_names) == len(set(judged_names)) == len(expected_role_names),
        "judged role count differs from expected roles",
    )
    _require(
        frozenset(judged_names) == expected_role_names,
        "judged role set differs from expected roles",
    )
    numeric = {
        name: result for name, result in rows if isinstance(result, NumericComparisonDiagnostic)
    }
    unresolved = {
        name: result
        for name, result in rows
        if isinstance(result, (NoEvidence, ComparisonNoEvidence))
    }
    _require(
        frozenset(unresolved) == expected_control_gap_names,
        "control-gap role set differs from expected control gaps",
    )
    _require(
        frozenset(numeric) == expected_role_names - expected_control_gap_names,
        "numeric role set differs from expected non-gap roles",
    )
    _require(
        all(result.reason_id == _CALIBRATION_CONTROL_REASON for result in unresolved.values()),
        "unresolved control-gap role reason differs from calibration control reason",
    )
    failures = [(name, result) for name, result in numeric.items() if not result.passed]
    _require(not failures, f"numeric comparison failures: {failures!r}")


def assert_graph_phase_roles(phase_judgments: GraphPhaseJudgments) -> None:
    """Require exact store/calibration key closure, control-gap parity, and zero failures."""

    _assert_phase_role_closure(
        [(row.stored_name, row.result) for row in phase_judgments.judgments],
        phase_judgments.expected_role_names,
        phase_judgments.expected_control_gap_names,
    )


def assert_optimizer_phase_roles(phase_judgments: OptimizerPhaseJudgments | None) -> None:
    """Require exact store/calibration key closure, zero exact failures, and whole-asset status."""

    if phase_judgments is None:
        raise AssertionError("optimizer phase judgments are absent")
    _require(
        not phase_judgments.comparison.exact_failure_reason_ids,
        f"exact optimizer failures: {phase_judgments.comparison.exact_failure_reason_ids!r}",
    )
    _assert_phase_role_closure(
        phase_judgments.comparison.comparisons,
        phase_judgments.expected_role_names,
        phase_judgments.expected_control_gap_names,
    )
    whole_asset = phase_judgments.comparison.whole_asset_result
    whole_ok = (
        isinstance(whole_asset, ComparisonNoEvidence)
        and whole_asset.reason_id == _CALIBRATION_CONTROL_REASON
        if phase_judgments.expected_control_gap_names
        else isinstance(whole_asset, ToleranceComparisonVerdict) and whole_asset.status == "pass"
    )
    _require(whole_ok, f"whole-asset optimizer status mismatch: {whole_asset!r}")


def assert_planted_wrong_graph_rejected(source_root: Path) -> None:
    """Corrupt retained 1b forward logits and assert the canonical graph judge rejects them."""

    context = load_scenario_case_bundle(source_root, "1b").phases[0]
    golden = records(context.read("phase01_expected_forward"))
    mutated: list[TensorRecord] = []
    for record in golden:
        if record.name == "logits":
            words = np.frombuffer(record.payload, dtype=np.uint16).copy()
            values = (words.astype(np.uint32) << _BFLOAT16_SHIFT).view(np.float32)
            peak = int(np.argmax(np.abs(values)))
            halved = np.float32(values[peak] * np.float32(_LOGIT_SCALE_FACTOR))
            packed = struct.unpack("<I", struct.pack("<f", float(halved)))[0]
            words[peak] = np.uint16(packed >> _BFLOAT16_SHIFT)
            mutated.append(dataclasses.replace(record, payload=words.tobytes()))
        else:
            mutated.append(record)
    phase_judgments = judge_scenario_graph_phase(context, "forward", tuple(mutated))
    _require(
        frozenset(item.stored_name for item in phase_judgments.judgments)
        == phase_judgments.expected_role_names,
        "planted graph control role set differs from expected roles",
    )
    verdict = {item.stored_name: item.result for item in phase_judgments.judgments}["logits"]
    if not isinstance(verdict, NumericComparisonDiagnostic):
        raise AssertionError(f"planted logits verdict is not numeric: {verdict!r}")
    _require(not verdict.passed, "planted logits corruption unexpectedly passed")
    with pytest.raises(AssertionError, match=r"numeric comparison failures:.*'logits'"):
        assert_graph_phase_roles(phase_judgments)


def assert_planted_wrong_optimizer_rejected(source_root: Path) -> None:
    """Corrupt one retained 1-adv apply01 optimizer moment and assert canonical rejection."""

    context = load_scenario_case_bundle(source_root, "1-adv").phases[0]
    expected = stored_optimizer_members("apply01", context.read)
    state_bytes = expected["state"]
    state_records = list(
        decode_tensorpack(
            state_bytes,
            expected_sha256=hashlib.sha256(state_bytes).hexdigest(),
            resource_budget=TensorPackResourceBudget(
                maximum_file_byte_count=len(state_bytes),
                maximum_tensor_count=_MAXIMUM_STATE_TENSORS,
                maximum_total_payload_byte_count=len(state_bytes),
            ),
        )
    )
    index = next(
        position for position, item in enumerate(state_records) if item.name == _PLANTED_MOMENT_ROLE
    )
    corrupted = (
        struct.pack("<f", _PLANTED_MOMENT_VALUE)
        + state_records[index].payload[_FLOAT32_BYTE_WIDTH:]
    )
    state_records[index] = dataclasses.replace(state_records[index], payload=corrupted)
    mutated_state = encode_tensorpack(state_records)
    descriptor_bytes = expected["descriptor"]
    descriptor = decode_optimizer_state_artifact(
        descriptor_bytes,
        expected_byte_count=len(descriptor_bytes),
        expected_sha256=hashlib.sha256(descriptor_bytes).hexdigest(),
    )
    mutated = {
        **expected,
        "state": mutated_state,
        "descriptor": encode_optimizer_state_artifact(
            dataclasses.replace(descriptor, state_tensorpack=payload_identity(mutated_state))
        ),
    }
    phase_judgments = judge_scenario_optimizer_phase(context, mutated)
    comparison = phase_judgments.comparison
    _require(
        frozenset(name for name, _result in comparison.comparisons)
        == phase_judgments.expected_role_names,
        "planted optimizer control role set differs from expected roles",
    )
    verdict = dict(comparison.comparisons)[_PLANTED_MOMENT_ROLE]
    _require(
        not comparison.exact_failure_reason_ids,
        f"unexpected exact optimizer failures: {comparison.exact_failure_reason_ids!r}",
    )
    if not isinstance(verdict, NumericComparisonDiagnostic):
        raise AssertionError(f"planted optimizer verdict is not numeric: {verdict!r}")
    _require(
        not verdict.passed and "normwise_limit" in verdict.failure_reason_ids,
        f"planted optimizer corruption did not fail normwise_limit: {verdict!r}",
    )
    with pytest.raises(
        AssertionError,
        match=rf"numeric comparison failures:.*{re.escape(_PLANTED_MOMENT_ROLE)}",
    ):
        assert_optimizer_phase_roles(phase_judgments)
