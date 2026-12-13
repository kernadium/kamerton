"""Collect the existing fixed lawful profiles over the current selected suite, without judgment."""

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import rfc8785

from kamerton_canonical.data_type import NumericMode
from kamerton_canonical.kernels.tolerance_arithmetic import TOLERANCE_PROFILES
from kamerton_canonical.runner.artifacts.content_store import (
    ContentAddressedBundle,
    ContentObjectIdentity,
    check_bundle,
)
from kamerton_canonical.runner.scenarios.scenario_generation import SCENARIO_DEFINITIONS
from kamerton_canonical.runner.suite.generation_source import generation_source_record
from kamerton_canonical.runner.suite.suite_authority import (
    capture_runtime_attestation,
    encode_runtime_attestation,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_collection import collect_tolerance_case
from kamerton_canonical.runner.tolerance_evidence.tolerance_collection_records import (
    CollectedTolerancePhase,
)
from kamerton_canonical.tensorpack import encode_tensorpack
from witnesses.pytorch_lifecycle.pytorch_lifecycle_transport import (
    collected_payload,
    decode_h1_manifest,
    verify_h1_document,
)
from witnesses.pytorch_witnesses.pytorch_suite import load_current_witness_suite
from witnesses.tolerance_calibration.tolerance_case_inputs import load_tolerance_case


@dataclass(frozen=True, slots=True, kw_only=True)
class ExpectedH1Case:
    """Requested case identity, graph-only flag, and phases for one first-witness child case."""

    case_manifest_identity: str
    case_id: str
    declared_phase_ids: tuple[str, ...]
    graph_only: bool


@dataclass(frozen=True, slots=True)
class GeneratedToleranceCollection:
    """An explicit create-once output image; no admission, tolerance or control verdict."""

    bundle: ContentAddressedBundle
    report_reference: ContentObjectIdentity


def phase_document(
    bundle: ContentAddressedBundle, phase: CollectedTolerancePhase
) -> dict[str, object]:
    """Retain exact stores and own-state receipts using the existing content-addressed bundle."""
    return {
        "profile": phase.profile,
        "phase": phase.phase_id,
        "inputs": dict(phase.input_sha256s),
        "families": {
            family: asdict(bundle.add_object(encode_tensorpack(records)))
            for family, records in phase.families
        },
        "payloads": {role: asdict(bundle.add_object(raw)) for role, raw in phase.payloads},
    }


def _validate_h1_selection(
    document: Mapping[str, Any],
    suite_sha256: str,
    expected_cases: Mapping[str, ExpectedH1Case],
) -> None:
    cases = document["cases"]
    if (
        type(cases) is not list
        or document["case_count"] != str(len(expected_cases))
        or len(cases) != len(expected_cases)
        or any(type(row) is not dict for row in cases)
        or {row.get("roster_id") for row in cases} != set(expected_cases)
    ):
        raise ValueError("collected H1 input selection differs from its request")
    for row in cases:
        phases = row.get("declared_phase_ids")
        expected = expected_cases[row["roster_id"]]
        if (
            row.get("suite_identity") != suite_sha256
            or type(phases) is not list
            or row.get("case_manifest_identity") != expected.case_manifest_identity
            or row.get("case_id") != expected.case_id
            or tuple(phases) != expected.declared_phase_ids
            or (row.get("graph_only") is not None) != expected.graph_only
        ):
            raise ValueError("collected H1 input selection differs from its request")


def _collect_first_witness(
    workspace_root: Path,
    suite_sha256: str,
    bundle: ContentAddressedBundle,
    expected_cases: Mapping[str, ExpectedH1Case],
    *,
    numeric_mode: NumericMode = "bf16",
) -> bytes:
    """Keep Torch in its own supervised child, never in the canonical NumPy worker."""
    with TemporaryDirectory(prefix="kamerton-h1-") as temporary:
        root = Path(temporary).resolve() / "cas"
        command = [
            sys.executable,
            "-B",
            "-m",
            "witnesses.pytorch_lifecycle.pytorch_lifecycle_suite",
            "--workspace-root",
            str(workspace_root),
            "--expected-suite-sha256",
            suite_sha256,
            "--objects",
            str(root),
        ]
        for roster in expected_cases:
            command.extend(("--roster-id", roster))
        if numeric_mode != "bf16":
            command.extend(("--numeric-mode", numeric_mode))
        raw = subprocess.run(command, check=True, stdout=subprocess.PIPE, timeout=600).stdout
        document = decode_h1_manifest(workspace_root, raw)
        _validate_h1_selection(document, suite_sha256, expected_cases)
        checked = ContentAddressedBundle()

        def verify(reference: ContentObjectIdentity) -> bytes:
            payload = collected_payload(root, reference)
            checked.add_object(payload)
            return payload

        verify_h1_document(document, verify)
        check_bundle(root, checked.snapshot())
        for payload in checked.snapshot().values():
            bundle.add_object(payload)
        return raw


def generate_tolerance_collection(
    workspace_root: Path,
    *,
    expected_suite_sha256: str,
    roster_ids: tuple[str, ...],
    numeric_mode: NumericMode = "bf16",
) -> GeneratedToleranceCollection:
    """Collect H1/H2/A/P/F/T once from generated suite inputs, before calibration or judgment."""
    source = generation_source_record(workspace_root)
    if source["source_dirty"]:
        raise ValueError("fixed-profile collection requires a clean committed source")
    suite = load_current_witness_suite(workspace_root, expected_suite_sha256=expected_suite_sha256)
    mode_cases = tuple(case for case in suite.cases if case.manifest.numeric_mode == numeric_mode)
    expected = {row.roster_id for row in SCENARIO_DEFINITIONS if row.golden_bearing}
    if (
        len(mode_cases) != len(expected)
        or {case.manifest.roster_id for case in mode_cases} != expected
    ):
        raise ValueError("fixed-profile collection requires every current mode case exactly once")
    if not roster_ids or len(set(roster_ids)) != len(roster_ids) or not set(roster_ids) <= expected:
        raise ValueError("fixed-profile collection selection must name distinct current cases")
    selected_cases = tuple(case for case in mode_cases if case.manifest.roster_id in roster_ids)
    selected_by_roster = {case.manifest.roster_id: case for case in selected_cases}
    expected_cases = {
        roster: ExpectedH1Case(
            case_manifest_identity=selected_by_roster[roster].manifest_sha256,
            case_id=selected_by_roster[roster].manifest.case_id,
            declared_phase_ids=tuple(phase.phase_id for phase in selected_by_roster[roster].phases),
            graph_only=selected_by_roster[roster].configuration.optimizer_configuration is None,
        )
        for roster in roster_ids
    }
    bundle = ContentAddressedBundle()
    host = bundle.add_object(encode_runtime_attestation(capture_runtime_attestation()))
    # H1 always evolves its own state; no canonical intermediate/final state is adopted.
    h1 = bundle.add_object(
        _collect_first_witness(
            workspace_root,
            suite.suite_manifest_sha256,
            bundle,
            expected_cases,
            numeric_mode=numeric_mode,
        )
    )
    cases: list[dict[str, object]] = []
    for case in selected_cases:
        material, inputs = load_tolerance_case(suite, case)
        phases = collect_tolerance_case(material, inputs)
        cases.append(
            {
                "case_manifest_sha256": case.manifest_sha256,
                "scenario": case.manifest.roster_id,
                "phases": [phase_document(bundle, phase) for phase in phases],
            }
        )
    after = generation_source_record(workspace_root)
    if after != source:
        raise ValueError("fixed-profile collection source changed during evaluation")
    document = {
        "evidence_kind": "fixed_profile_stored_role_collection",
        "status": "collected/not_admitted",
        "claim_boundary": "actual current lawful profile outputs only; calibration, discrimination "
        "controls and qualification remain separate; no expected intermediate state adoption",
        "suite_sha256": suite.suite_manifest_sha256,
        "selected_roster_ids": [case.manifest.roster_id for case in selected_cases],
        "source": source,
        "host_runtime_attestation": asdict(host),
        "h1": asdict(h1),
        "h2_profile": "canonical_binary64_between_prescribed_fp32_optimizer_stores",
        "apf_profiles": list(TOLERANCE_PROFILES),
        "cases": cases,
    }
    raw = rfc8785.dumps(cast(Any, document))
    return GeneratedToleranceCollection(bundle, bundle.add_object(raw))


def run(arguments: list[str] | None = None) -> int:
    """Publish only to a new existing-store image; never replace the selected corpus or assets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--expected-suite-sha256", required=True)
    parser.add_argument("--roster-id", action="append", required=True)
    parser.add_argument("--numeric-mode", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--output", type=Path, required=True)
    parsed = parser.parse_args(arguments)
    if parsed.output.exists():
        raise ValueError("fixed-profile collection destination must be absent")
    generated = generate_tolerance_collection(
        parsed.workspace_root,
        expected_suite_sha256=parsed.expected_suite_sha256,
        roster_ids=tuple(parsed.roster_id),
        numeric_mode=parsed.numeric_mode,
    )
    generated.bundle.publish(parsed.output)
    print(json.dumps(asdict(generated.report_reference), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
