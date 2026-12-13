"""Authenticated, read-only access to the provisional suite for the PyTorch witness."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast, final

from kamerton_canonical.configuration import (
    ConfigurationRecord,
    parse_configuration,
    validate_configuration,
)
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.protocol.artifact_identity import ArtifactReference, CaseManifest
from kamerton_canonical.runner.suite.suite_records import (
    decode_case_manifest,
    decode_suite_manifest,
)
from kamerton_canonical.tensorpack import (
    TensorPackResourceBudget,
    TensorRecord,
    decode_tensorpack,
)

_STATUS_SCHEMA: Final = "kamerton.canonical-reference-status/v1"
_STATUS_FIELDS: Final = frozenset(
    {
        "authority_effect",
        "component_id",
        "component_path",
        "component_status",
        "engine_registry_member",
        "golden_status",
        "schema",
        "suite_manifest",
    }
)
_SUITE_REFERENCE_FIELDS: Final = frozenset({"byte_count", "path", "sha256"})
_CONTENT_PATH = re.compile(r"objects/sha256/([0-9a-f]{2})/([0-9a-f]{64})\Z", re.ASCII)
_PHASE_FORWARD_ROLE = re.compile(r"(phase[0-9]{2}|apply[0-9]{2})_expected_forward\Z", re.ASCII)
_EXPECTED_CASE_COUNT: Final = 12
_EXPECTED_PHASE_COUNT: Final = 30


class WitnessSuiteError(RuntimeError):
    """The retained suite cannot be authenticated or has an incomplete witness closure."""


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class WitnessPhase:
    """References needed to witness one graph state without loading expected results early."""

    phase_id: str
    starting_parameters_role: str
    expected_forward_role: str
    expected_forward_pre_round_role: str
    expected_backward_role: str
    expected_backward_pre_round_role: str
    forward_tolerance_role: str
    backward_tolerance_role: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class WitnessCase:
    """One authenticated case manifest plus its materialized configuration and graph phases."""

    manifest_sha256: str
    manifest: CaseManifest
    configuration: ConfigurationRecord
    phases: tuple[WitnessPhase, ...]

    def reference(self, role: str) -> ArtifactReference:
        matches = tuple(
            reference for reference in self.manifest.artifacts if reference.role == role
        )
        if len(matches) != 1:
            raise WitnessSuiteError(f"case {self.manifest.case_id} needs exactly one {role}")
        return matches[0]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class WitnessSuite:
    """The complete current suite identity and its twelve authenticated case rows."""

    bundle_root: Path
    suite_id: str
    suite_manifest_sha256: str
    cases: tuple[WitnessCase, ...]

    @property
    def phase_count(self) -> int:
        return sum(len(case.phases) for case in self.cases)

    def payload(self, reference: ArtifactReference) -> bytes:
        return _read_artifact(self.bundle_root, reference)

    def tensorpack(self, reference: ArtifactReference) -> tuple[TensorRecord, ...]:
        payload = self.payload(reference)
        byte_count = _byte_count(reference.byte_count, reference.role)
        return decode_tensorpack(
            payload,
            expected_sha256=reference.sha256,
            resource_budget=TensorPackResourceBudget(
                maximum_file_byte_count=byte_count,
                maximum_tensor_count=1_024,
                maximum_total_payload_byte_count=byte_count,
            ),
        )


def _object(value: object, fields: frozenset[str], role: str) -> dict[str, object]:
    if type(value) is not dict or frozenset(value) != fields:
        raise WitnessSuiteError(f"{role} fields are incomplete or unknown")
    return cast(dict[str, object], value)


def _byte_count(value: object, role: str) -> int:
    if type(value) is int and value >= 0:
        return value
    if type(value) is str and value.isascii() and value.isdecimal() and not value.startswith("0"):
        return int(value)
    raise WitnessSuiteError(f"{role} byte count is not canonical")


def _read_json(path: Path, role: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as error:
        raise WitnessSuiteError(f"cannot read {role}") from error
    if type(value) is not dict:
        raise WitnessSuiteError(f"{role} must be a JSON object")
    return cast(dict[str, object], value)


def _checked_content_path(bundle_root: Path, relative_path: str, sha256: str) -> Path:
    matched = _CONTENT_PATH.fullmatch(relative_path)
    if matched is None or matched.group(1) != sha256[:2] or matched.group(2) != sha256:
        raise WitnessSuiteError("artifact path does not bind its SHA-256")
    path = bundle_root.joinpath(*relative_path.split("/"))
    if path.is_symlink() or not path.is_file():
        raise WitnessSuiteError("artifact path is not a retained regular file")
    return path


def _read_artifact(bundle_root: Path, reference: ArtifactReference) -> bytes:
    path = _checked_content_path(bundle_root, reference.path, reference.sha256)
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise WitnessSuiteError(f"cannot read artifact {reference.role}") from error
    observed_sha256 = hashlib.sha256(payload).hexdigest()
    if len(payload) != _byte_count(reference.byte_count, reference.role) or not hmac.compare_digest(
        observed_sha256, reference.sha256
    ):
        raise WitnessSuiteError(f"artifact {reference.role} identity mismatched")
    return payload


def _role_index(manifest: CaseManifest) -> Mapping[str, ArtifactReference]:
    indexed = {reference.role: reference for reference in manifest.artifacts}
    if len(indexed) != len(manifest.artifacts):
        raise WitnessSuiteError("case manifest contains duplicate artifact roles")
    return indexed


def _phase_rows(manifest: CaseManifest) -> tuple[WitnessPhase, ...]:
    roles = _role_index(manifest)
    phase_ids = tuple(
        matched.group(1)
        for role in roles
        if (matched := _PHASE_FORWARD_ROLE.fullmatch(role)) is not None
    )
    if not phase_ids:
        raise WitnessSuiteError("case manifest contains no expected graph phase")
    rows: list[WitnessPhase] = []
    for phase_id in sorted(phase_ids):
        starting_role = (
            "initial_parameters" if phase_id == "phase01" else f"{phase_id}_starting_parameters"
        )
        required = {
            starting_role,
            f"{phase_id}_expected_forward",
            f"{phase_id}_expected_forward_pre_round",
            f"{phase_id}_expected_backward",
            f"{phase_id}_expected_backward_pre_round",
            f"{phase_id}_forward_tolerance",
            f"{phase_id}_backward_tolerance",
        }
        missing = required.difference(roles)
        if missing:
            raise WitnessSuiteError(f"phase {phase_id} is missing {sorted(missing)}")
        rows.append(
            WitnessPhase(
                phase_id=phase_id,
                starting_parameters_role=starting_role,
                expected_forward_role=f"{phase_id}_expected_forward",
                expected_forward_pre_round_role=f"{phase_id}_expected_forward_pre_round",
                expected_backward_role=f"{phase_id}_expected_backward",
                expected_backward_pre_round_role=f"{phase_id}_expected_backward_pre_round",
                forward_tolerance_role=f"{phase_id}_forward_tolerance",
                backward_tolerance_role=f"{phase_id}_backward_tolerance",
            )
        )
    return tuple(rows)


def _configuration(bundle_root: Path, manifest: CaseManifest) -> ConfigurationRecord:
    reference = _role_index(manifest).get("configuration")
    if reference is None:
        raise WitnessSuiteError("case manifest omits its configuration")
    payload = _read_artifact(bundle_root, reference)
    return validate_configuration(
        parse_configuration(
            payload,
            expected_byte_count=_byte_count(reference.byte_count, reference.role),
            expected_sha256=reference.sha256,
        )
    )


def load_current_witness_suite(
    workspace_root: Path,
    *,
    expected_suite_sha256: str | None = None,
) -> WitnessSuite:
    """Authenticate the current status, suite manifest, twelve cases, and phase census."""

    status = _object(
        _read_json(workspace_root / "spec/canonical-reference-status.json", "status"),
        _STATUS_FIELDS,
        "status",
    )
    if (
        status["schema"] != _STATUS_SCHEMA
        or status["component_id"] != "canonical_reference"
        or status["golden_status"] != "v1"
    ):
        raise WitnessSuiteError("status does not name the provisional canonical-reference suite")
    suite_reference = _object(status["suite_manifest"], _SUITE_REFERENCE_FIELDS, "suite reference")
    suite_sha256 = cast(str, suite_reference["sha256"])
    if expected_suite_sha256 is not None and not hmac.compare_digest(
        suite_sha256, expected_suite_sha256
    ):
        raise WitnessSuiteError("current suite SHA-256 differs from the requested witness input")
    bundle_root = answer_directory(workspace_root, "docs/evidence/goldens/v1")
    logical_path = cast(str, suite_reference["path"])
    prefix = "docs/evidence/goldens/v1/"
    if not logical_path.startswith(prefix):
        raise WitnessSuiteError("suite manifest is outside its logical answer store")
    suite_path = _checked_content_path(bundle_root, logical_path.removeprefix(prefix), suite_sha256)
    if suite_path.is_symlink() or not suite_path.is_file():
        raise WitnessSuiteError("suite manifest is not a retained regular file")
    suite_payload = suite_path.read_bytes()
    suite_manifest = decode_suite_manifest(
        suite_payload,
        expected_byte_count=_byte_count(suite_reference["byte_count"], "suite manifest"),
        expected_sha256=suite_sha256,
    )
    cases: list[WitnessCase] = []
    for case_reference in suite_manifest.cases:
        payload = _read_artifact(bundle_root, case_reference.manifest)
        manifest = decode_case_manifest(
            payload,
            expected_byte_count=_byte_count(case_reference.manifest.byte_count, "case manifest"),
            expected_sha256=case_reference.manifest.sha256,
        )
        if (
            manifest.roster_id != case_reference.roster_id
            or manifest.numeric_mode != case_reference.numeric_mode
        ):
            raise WitnessSuiteError("suite row disagrees with its authenticated case manifest")
        cases.append(
            WitnessCase(
                manifest_sha256=case_reference.manifest.sha256,
                manifest=manifest,
                configuration=_configuration(bundle_root, manifest),
                phases=_phase_rows(manifest),
            )
        )
    if (
        len(cases) != _EXPECTED_CASE_COUNT
        or sum(len(case.phases) for case in cases) != _EXPECTED_PHASE_COUNT
    ):
        raise WitnessSuiteError(
            "current witness census must contain twelve cases and thirty phases"
        )
    return WitnessSuite(
        bundle_root=bundle_root,
        suite_id=suite_manifest.suite_id,
        suite_manifest_sha256=suite_sha256,
        cases=tuple(cases),
    )


__all__ = [
    "WitnessCase",
    "WitnessPhase",
    "WitnessSuite",
    "WitnessSuiteError",
    "load_current_witness_suite",
]
