# source-exception: rules=SOURCE_MODULE_SIZE; reason=Mojo six-scenario judge support; owner=Mojo
"""Support helpers for canonical TOL-001 stored-answer comparisons in Mojo.

Every expected tensor and tolerance asset is authenticated via the shared
engine-neutral qualification helpers against KAMERTON_ANSWERS_ROOT and
evaluated solely by the canonical TOL-001 judges.
"""

from __future__ import annotations

import dataclasses
import os
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from kamerton_benchmark.jsonio import read_regular_file
from kamerton_canonical.diagnostics.elementary_envelope import (
    canonical_elementary_envelope_catalog,
)
from kamerton_canonical.diagnostics.native_graph_comparison import (
    NativeGraphRoleJudgment,
    compare_native_graph_roles,
)
from kamerton_canonical.diagnostics.tolerance_asset_codec import (
    decode_tolerance_asset,
)
from kamerton_canonical.diagnostics.tolerance_calibration import (
    CALIBRATION_PATH,
    CalibratedToleranceScope,
)
from kamerton_canonical.diagnostics.tolerance_calibration_store import (
    registered_calibration_rows,
)
from kamerton_canonical.diagnostics.tolerance_comparison import (
    ComparisonNoEvidence,
    ToleranceComparisonVerdict,
)
from kamerton_canonical.diagnostics.tolerance_comparison_identity import (
    phase_comparison_id,
)
from kamerton_canonical.diagnostics.tolerance_numeric import (
    NumericComparisonDiagnostic,
)
from kamerton_canonical.diagnostics.tolerance_resolution import (
    NoEvidence,
)
from kamerton_canonical.optimizer.tolerance.tolerance_asset_codec import (
    decode_optimizer_tolerance_asset,
)
from kamerton_canonical.optimizer.tolerance.tolerance_comparison import (
    OptimizerApplyRoleComparison,
)
from kamerton_canonical.runner.artifacts.artifact_records import (
    stored_tensor_records,
)
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.optimizer_composition.optimizer_stored_comparison import (
    compare_stored_optimizer_case_roles,
)
from kamerton_canonical.runner.protocol.artifact_identity import (
    ArtifactReference,
    CaseManifest,
)
from kamerton_canonical.tensorpack import (
    TensorRecord,
    encode_tensorpack,
)
from native_graph_qualification_comparison import (
    authenticate_judge,
    retained_answer,
    selected_case_manifest,
)
from native_graph_qualification_transport import MAXIMUM_CAPTURE_BYTES, require

REPO_ROOT = Path(__file__).resolve().parents[4]
CAPTURE_ENV = "KAMERTON_MOJO_CALIBRATED_CAPTURE_DIRECTORY"
NUMERIC_MODE_ENV = "KAMERTON_MOJO_CALIBRATED_NUMERIC_MODE"
ALLOWED_NUMERIC_MODES: frozenset[str] = frozenset({"bf16", "fp32"})
SCENARIO_ROSTERS: tuple[str, ...] = ("1a", "1b", "1-adv", "2a", "2b", "3")
OPTIMIZER_MEMBERS = ("parameters", "descriptor", "state", "ledger")
EXPECTED_NO_EVIDENCE_REASON = "calibrated_required_control_evidence"
GRAPH_PHASES: tuple[tuple[str, str], ...] = (
    ("1a", "phase01"),
    ("1b", "phase01"),
    ("1-adv", "apply01"),
    ("2a", "apply01"),
    ("2a", "apply02"),
    ("2a", "apply03"),
    ("2a", "apply04"),
    ("2b", "apply01"),
    ("2b", "apply02"),
    ("2b", "apply03"),
    ("2b", "apply04"),
    ("3", "apply01"),
    ("3", "apply02"),
    ("3", "apply03"),
    ("3", "apply04"),
)
OPTIMIZER_PHASES: tuple[tuple[str, str], ...] = GRAPH_PHASES[2:]
Direction = Literal["forward", "backward"]


@dataclasses.dataclass(frozen=True, slots=True)
class CalibratedCaseEntry:
    roster_id: str
    manifest: CaseManifest
    manifest_bytes: bytes
    manifest_sha256: str
    artifacts: dict[str, ArtifactReference]


@dataclasses.dataclass(frozen=True, slots=True)
class CalibratedCaptureContext:
    capture_directory: Path
    numeric_mode: str
    cases: dict[str, CalibratedCaseEntry]


def require_numeric_mode(environ: Mapping[str, str]) -> str:
    """Require an explicit admitted numeric mode from the environment."""
    mode = environ.get(NUMERIC_MODE_ENV)
    if not mode:
        raise ValueError(
            f"{NUMERIC_MODE_ENV} must be set explicitly to one of {sorted(ALLOWED_NUMERIC_MODES)}"
        )
    if mode not in ALLOWED_NUMERIC_MODES:
        raise ValueError(
            f"{NUMERIC_MODE_ENV} must be one of {sorted(ALLOWED_NUMERIC_MODES)}, got {mode!r}"
        )
    return mode


def read_captured_file(capture_directory: Path, filename: str) -> bytes:
    """Read one captured regular file under capture_directory without following symlinks."""
    require(
        not capture_directory.is_symlink() and capture_directory.is_dir(),
        f"{CAPTURE_ENV} must be a non-symlink directory: {capture_directory}",
    )
    require(
        bool(filename)
        and "/" not in filename
        and "\\" not in filename
        and filename not in {".", ".."},
        f"invalid capture filename: {filename!r}",
    )
    return read_regular_file(capture_directory / filename, maximum_bytes=MAXIMUM_CAPTURE_BYTES)


def suite_root() -> Path:
    return answer_directory(REPO_ROOT, "docs/evidence/goldens/v1")


def calibration_root() -> Path:
    return answer_directory(REPO_ROOT, "docs/evidence/goldens/tolerance-calibration")


def read_cas(root: Path, reference: ArtifactReference) -> bytes:
    return retained_answer(
        root,
        {
            "path": reference.path,
            "byte_count": str(reference.byte_count),
            "sha256": reference.sha256,
        },
    )


def load_cases(numeric_mode: str) -> dict[str, CalibratedCaseEntry]:
    authenticate_judge(REPO_ROOT)
    root = suite_root()
    entries: dict[str, CalibratedCaseEntry] = {}
    for roster_id in SCENARIO_ROSTERS:
        reference, manifest = selected_case_manifest(
            root, roster_id, numeric_mode, source_root=REPO_ROOT
        )
        manifest_bytes = retained_answer(root, reference)
        entries[roster_id] = CalibratedCaseEntry(
            roster_id=manifest.roster_id,
            manifest=manifest,
            manifest_bytes=manifest_bytes,
            manifest_sha256=str(reference["sha256"]),
            artifacts={item.role: item for item in manifest.artifacts},
        )
    verify_phase_tables_match_manifests(entries)
    return entries


def verify_phase_tables_match_manifests(cases: dict[str, CalibratedCaseEntry]) -> None:
    expected_forward = {
        (roster_id, role.removesuffix("_expected_forward"))
        for roster_id, entry in cases.items()
        for role in entry.artifacts
        if role.endswith("_expected_forward")
    }
    expected_backward = {
        (roster_id, role.removesuffix("_expected_backward"))
        for roster_id, entry in cases.items()
        for role in entry.artifacts
        if role.endswith("_expected_backward")
    }
    expected_optimizer = {
        (roster_id, role.removesuffix("_optimizer_tolerance"))
        for roster_id, entry in cases.items()
        for role in entry.artifacts
        if role.endswith("_optimizer_tolerance")
    }
    require(
        set(GRAPH_PHASES) == expected_forward,
        f"forward phase table mismatch: {set(GRAPH_PHASES)} != {expected_forward}",
    )
    require(
        set(GRAPH_PHASES) == expected_backward,
        f"backward phase table mismatch: {set(GRAPH_PHASES)} != {expected_backward}",
    )
    require(
        set(OPTIMIZER_PHASES) == expected_optimizer,
        f"optimizer phase table mismatch: {set(OPTIMIZER_PHASES)} != {expected_optimizer}",
    )


def expected_calibrated_scenario_counts(
    cases: dict[str, CalibratedCaseEntry], numeric_mode: str
) -> dict[str, tuple[int, int]]:
    """Derive exact per-scenario (checked, no_evidence) counts from the calibration registry."""
    rows = registered_calibration_rows(
        read_regular_file(REPO_ROOT / CALIBRATION_PATH, maximum_bytes=MAXIMUM_CAPTURE_BYTES)
    )
    counts: dict[str, Counter[str]] = {roster_id: Counter() for roster_id in cases}
    for (case_id, roster_id, row_mode, _phase_id, _domain, _comp_id), row in rows.items():
        if row_mode != numeric_mode or roster_id not in cases:
            continue
        if case_id != cases[roster_id].manifest.case_id:
            continue
        bucket = "pass" if row["control_screen_met"] is True else "no_evidence"
        counts[roster_id][bucket] += 1
    result = {
        roster_id: (bucket["pass"], bucket["no_evidence"]) for roster_id, bucket in counts.items()
    }
    require(
        all(passed + no_ev > 0 for passed, no_ev in result.values()),
        f"empty calibrated counts: {result}",
    )
    return result


def build_scope(entry: CalibratedCaseEntry, phase_id: str) -> CalibratedToleranceScope:
    return CalibratedToleranceScope(
        source_root=REPO_ROOT,
        calibration_data_directory=calibration_root(),
        case_id=entry.manifest.case_id,
        roster_id=entry.roster_id,
        case_manifest_sha256=entry.manifest_sha256,
        phase_id=phase_id,
        numeric_mode=entry.manifest.numeric_mode,
        manifest_payload=entry.manifest_bytes,
    )


def select_observed_records(
    expected: tuple[TensorRecord, ...], actual: tuple[TensorRecord, ...]
) -> tuple[TensorRecord, ...]:
    by_name = {record.name: record for record in actual}
    require(len(by_name) == len(actual), "captured pack repeats a tensor role")
    expected_names = {record.name for record in expected}
    require(
        set(by_name) == expected_names,
        (
            f"captured pack role set differs: missing={sorted(expected_names - set(by_name))}, "
            f"extra={sorted(set(by_name) - expected_names)}"
        ),
    )
    return tuple(by_name[record.name] for record in expected)


def judge_graph(
    entry: CalibratedCaseEntry,
    phase_id: str,
    direction: Direction,
    observed_pack_bytes: bytes,
) -> tuple[NativeGraphRoleJudgment, ...]:
    root = suite_root()
    tolerance_ref = entry.artifacts[f"{phase_id}_{direction}_tolerance"]
    asset = decode_tolerance_asset(
        read_cas(root, tolerance_ref),
        expected_byte_count=int(tolerance_ref.byte_count),
        expected_sha256=tolerance_ref.sha256,
    )
    golden = stored_tensor_records(
        read_cas(root, entry.artifacts[f"{phase_id}_expected_{direction}"])
    )
    observed = select_observed_records(golden, stored_tensor_records(observed_pack_bytes))
    judgments = compare_native_graph_roles(
        asset=asset,
        canonical_records=golden,
        observed_records=observed,
        comparison_ids={
            record.name: phase_comparison_id(record.name, phase=direction) for record in golden
        },
        scope=build_scope(entry, phase_id),
        route_bindings=(),
        envelope_catalog=canonical_elementary_envelope_catalog(),
    )
    require(
        {item.stored_name for item in judgments} == {record.name for record in golden},
        "graph judged role set differs from golden records",
    )
    return judgments


def judge_optimizer(
    entry: CalibratedCaseEntry,
    phase_id: str,
    members: dict[str, bytes],
) -> OptimizerApplyRoleComparison:
    root = suite_root()
    tolerance_ref = entry.artifacts[f"{phase_id}_optimizer_tolerance"]
    asset = decode_optimizer_tolerance_asset(
        read_cas(root, tolerance_ref),
        expected_byte_count=int(tolerance_ref.byte_count),
        expected_sha256=tolerance_ref.sha256,
    )
    expected_role_names = (
        {item.comparison_id for item in asset.master_parameters}
        | {item.comparison_id for item in asset.first_moments}
        | {item.comparison_id for item in asset.second_moments}
        | {
            asset.first_beta_product.comparison_id,
            asset.second_beta_product.comparison_id,
        }
    )
    result = compare_stored_optimizer_case_roles(
        read_artifact=lambda role: read_cas(root, entry.artifacts[role]),
        observed=members,
        scope=build_scope(entry, phase_id),
        route_bindings=(),
    )
    judged_names = [name for name, _ in result.comparisons]
    require(len(judged_names) == len(set(judged_names)), "optimizer comparisons repeat a role")
    judged_set = set(judged_names)
    require(
        judged_set == expected_role_names,
        (
            f"optimizer judged roles differ: missing={sorted(expected_role_names - judged_set)}, "
            f"extra={sorted(judged_set - expected_role_names)}"
        ),
    )
    return result


def read_optimizer_members(
    capture_dir: Path, mode: str, roster_id: str, phase_id: str
) -> dict[str, bytes]:
    stem = f"{mode}-{roster_id}-{phase_id}"
    return {role: read_captured_file(capture_dir, f"{stem}-{role}") for role in OPTIMIZER_MEMBERS}


def repack_mutated_tensor(
    pack_bytes: bytes, replacement: bytes, target_name: str | None = None
) -> bytes:
    recs = list(stored_tensor_records(pack_bytes))
    index = (
        0
        if target_name is None
        else next(idx for idx, rec in enumerate(recs) if rec.name == target_name)
    )
    selected = recs[index]
    mutated_payload = replacement + selected.payload[len(replacement) :]
    recs[index] = TensorRecord(
        name=selected.name,
        dtype=selected.dtype,
        shape=selected.shape,
        payload=mutated_payload,
    )
    return encode_tensorpack(tuple(recs))


def repack_transposed_tensor(pack_bytes: bytes, target_name: str) -> bytes:
    recs = list(stored_tensor_records(pack_bytes))
    index = next(idx for idx, rec in enumerate(recs) if rec.name == target_name)
    selected = recs[index]
    rows, cols = selected.shape
    require(rows != cols, f"expected non-square shape for {target_name}: {selected.shape}")
    recs[index] = TensorRecord(
        name=selected.name,
        dtype=selected.dtype,
        shape=(cols, rows),
        payload=selected.payload,
    )
    return encode_tensorpack(tuple(recs))


def classify_verdict(verdict: object) -> Literal["pass", "fail", "no_evidence"]:
    if isinstance(verdict, NumericComparisonDiagnostic):
        return "pass" if verdict.passed else "fail"
    if not isinstance(verdict, (NoEvidence, ComparisonNoEvidence)):
        raise AssertionError(f"unexpected verdict type: {type(verdict)!r}")
    require(
        verdict.reason_id == EXPECTED_NO_EVIDENCE_REASON,
        f"unexpected NoEvidence reason_id: {verdict.reason_id}",
    )
    return "no_evidence"


def assert_graph_judgments_pass(
    judgments: tuple[NativeGraphRoleJudgment, ...], context_label: str
) -> None:
    require(len(judgments) > 0, f"{context_label} returned no graph judgments")
    failures = [
        (item.stored_name, dataclasses.asdict(item.result))
        for item in judgments
        if classify_verdict(item.result) == "fail"
        and isinstance(item.result, NumericComparisonDiagnostic)
    ]
    require(not failures, f"{context_label} failed: {failures}")


def assert_optimizer_comparison_passes(
    result: OptimizerApplyRoleComparison, context_label: str
) -> None:
    require(
        result.exact_failure_reason_ids == (),
        f"{context_label} exact failures: {result.exact_failure_reason_ids}",
    )
    require(bool(result.comparisons), f"{context_label} returned no role comparisons")
    classifications = [classify_verdict(verdict) for _, verdict in result.comparisons]
    failures = [
        (name, dataclasses.asdict(verdict))
        for (name, verdict), kind in zip(result.comparisons, classifications, strict=True)
        if kind == "fail" and isinstance(verdict, NumericComparisonDiagnostic)
    ]
    require(not failures, f"{context_label} optimizer failed: {failures}")
    whole = result.whole_asset_result
    if any(kind == "no_evidence" for kind in classifications):
        if not isinstance(whole, ComparisonNoEvidence):
            raise AssertionError(
                f"{context_label} expected ComparisonNoEvidence whole_asset_result, got {whole!r}"
            )
        require(
            whole.status == "no_evidence" and whole.reason_id == EXPECTED_NO_EVIDENCE_REASON,
            f"{context_label} unexpected whole_asset_result: {whole!r}",
        )
    else:
        if not isinstance(whole, ToleranceComparisonVerdict):
            raise AssertionError(
                f"{context_label} expected ToleranceComparisonVerdict "
                f"whole_asset_result, got {whole!r}"
            )
        require(
            whole.status == "pass" and whole.exact_failure_reason_ids == (),
            f"{context_label} whole_asset_result did not pass: {whole!r}",
        )


def tally_verdict(counter: Counter[str], verdict: object) -> None:
    counter[classify_verdict(verdict)] += 1


def capture_context_from_environ(environ: Mapping[str, str]) -> CalibratedCaptureContext:
    """Resolve and validate capture directory and explicit numeric mode from environ."""
    configured = environ.get(CAPTURE_ENV)
    if not configured:
        raise ValueError(f"{CAPTURE_ENV} must point to a fresh capture directory")
    capture_dir = Path(configured)
    if capture_dir.is_symlink() or not capture_dir.is_dir():
        raise ValueError(f"{CAPTURE_ENV} must be a non-symlink directory: {capture_dir}")
    mode = require_numeric_mode(environ)
    return CalibratedCaptureContext(
        capture_directory=capture_dir,
        numeric_mode=mode,
        cases=load_cases(mode),
    )


def default_environ() -> Mapping[str, str]:
    return os.environ
