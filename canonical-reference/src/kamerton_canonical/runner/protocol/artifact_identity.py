"""Closed identities shared by generated case and suite manifests."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Final, Literal, cast, final

from ...data_type import NumericMode
from ...errors import CanonicalReferenceError
from ._manifest_wire import (
    _CASE_FIELDS,
    _authenticated_document,
    _require_contract,
    _require_digest_tuple,
    _require_identifier,
    _require_sorted_unique,
)
from ._manifest_wire import closed_identity_document as _closed_identity_document
from ._manifest_wire import identity_string_tuple as _identity_string_tuple
from ._manifest_wire import require_sha256 as _require_sha256
from .consumed_versions import VERSION_CATEGORIES, ConsumedVersions, consumed_versions_from_document

CASE_MANIFEST_CONTRACT: Final = "kamerton:case_manifest:1.0"
SUITE_MANIFEST_CONTRACT: Final = "kamerton:suite_manifest:1.0"
MANDATORY_ROSTER: Final = ("1a", "1b", "1-adv", "2a", "2b", "3")
GOLDENLESS_DIAGNOSTIC_ROSTER: Final = ("4",)
PRE_GOLDEN_DECISION_IDS: Final = (
    "ARCH-001",
    "COV-001",
    "EVOLUTION-001",
    "GRAPH-001",
    "LAYOUT-001",
    "MEAS-001",
    "NAMESPACE-001",
    "NUMERICS-001",
    "OPT-AGE-001",
    "OPT-STATE-001",
    "PRNG-001",
    "PROTOCOL-001",
    "SCEN-001",
    "TENSORPACK-001",
    "TOL-001",
    "VOCAB-001",
)
_DECISION_ID = re.compile(r"[A-Z](?:[A-Z0-9-]*[A-Z0-9])?\Z", flags=re.ASCII)
_MEDIA_TYPE = re.compile(r"[a-z0-9][a-z0-9.+-]*/[a-z0-9][a-z0-9.+-]*\Z", flags=re.ASCII)

type ArtifactSetKind = Literal[
    "mandatory_conformance", "diagnostic_reference", "goldenless_scale_diagnostic"
]
type GoldenStatus = Literal["v1", "absent"]


def require_sha256(value: object, role: str) -> str:
    return _require_sha256(value, role)


def closed_identity_document(value: object, fields: frozenset[str], role: str) -> dict[str, object]:
    return _closed_identity_document(value, fields, role)


def identity_string_tuple(value: object, role: str) -> tuple[str, ...]:
    return _identity_string_tuple(value, role)


def _validate_case_classification(
    *,
    roster_id: str,
    numeric_mode: NumericMode,
    artifact_set_kind: ArtifactSetKind,
    golden_status: GoldenStatus,
) -> None:
    if numeric_mode not in ("bf16", "fp32"):
        raise CanonicalReferenceError("case numeric_mode must be bf16 or fp32")
    if roster_id in GOLDENLESS_DIAGNOSTIC_ROSTER:
        if (
            numeric_mode != "bf16"
            or artifact_set_kind != "goldenless_scale_diagnostic"
            or golden_status != "absent"
        ):
            raise CanonicalReferenceError(
                "goldenless diagnostic must request bf16 with absent golden status"
            )
        return
    expected_kind = "mandatory_conformance" if numeric_mode == "bf16" else "diagnostic_reference"
    if artifact_set_kind != expected_kind:
        raise CanonicalReferenceError("artifact_set_kind disagrees with numeric_mode")
    if golden_status != "v1":
        raise CanonicalReferenceError("golden-bearing case must be v1")


def require_input_files(values: tuple[str, ...]) -> None:
    """Require an ordered generator note, never a source-closure fingerprint."""
    if type(values) is not tuple or not values or any(type(value) is not str for value in values):
        raise CanonicalReferenceError("generator input files must be a nonempty string tuple")
    _require_sorted_unique(values, "generator input files")
    for value in values:
        path = PurePosixPath(value)
        if (
            not value
            or "\\" in value
            or "\0" in value
            or not path.parts
            or path.is_absolute()
            or path.as_posix() != value
            or any(part in {".", ".."} for part in path.parts)
        ):
            raise CanonicalReferenceError("generator input file must be canonical and relative")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class GenerationIdentity:
    """Name the generator, semantic input files and current numerical contract."""

    consumed_versions: ConsumedVersions
    generator_id: str
    canonical_numerics_id: str
    input_files: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.consumed_versions) is not ConsumedVersions:
            raise CanonicalReferenceError("generation versions must use their exact type")
        _require_identifier(self.generator_id, "generator_id")
        _require_identifier(self.canonical_numerics_id, "canonical_numerics_id")
        require_input_files(self.input_files)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ArtifactProvenance:
    """Name the generator and preserve immediate data-payload integrity checks."""

    producer_id: str
    input_files: tuple[str, ...]
    input_sha256: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_identifier(self.producer_id, "producer_id")
        require_input_files(self.input_files)
        _require_digest_tuple(self.input_sha256, "artifact input_sha256", "artifact input")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ArtifactReference:
    """Authenticate one relative persisted object without conflating its payload identity."""

    role: str
    path: str
    contract_id: str
    media_type: str
    byte_count: str
    sha256: str
    provenance: ArtifactProvenance

    def __post_init__(self) -> None:
        _require_identifier(self.role, "artifact role")
        if type(self.path) is not str:
            raise CanonicalReferenceError("artifact path must be a string")
        parsed_path = PurePosixPath(self.path)
        if (
            not self.path
            or parsed_path.is_absolute()
            or str(parsed_path) != self.path
            or any(part in ("", ".", "..") for part in parsed_path.parts)
        ):
            raise CanonicalReferenceError(
                "artifact path must be canonical, relative, and traversal-free"
            )
        _require_contract(self.contract_id, "artifact contract_id")
        if type(self.media_type) is not str or _MEDIA_TYPE.fullmatch(self.media_type) is None:
            raise CanonicalReferenceError("artifact media_type is not canonical")
        if (
            type(self.byte_count) is not str
            or not self.byte_count.isascii()
            or not self.byte_count.isdecimal()
            or self.byte_count.startswith("0")
        ):
            raise CanonicalReferenceError("artifact byte_count must be positive canonical decimal")
        require_sha256(self.sha256, "artifact")
        if type(self.provenance) is not ArtifactProvenance:
            raise CanonicalReferenceError("artifact provenance must use its exact type")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class CaseManifest:
    """Declare the complete inputs, expected outputs, and comparisons for one mode/case."""

    roster_id: str
    case_id: str
    variant_id: str
    numeric_mode: NumericMode
    artifact_set_kind: ArtifactSetKind
    golden_status: GoldenStatus
    generation_identity: GenerationIdentity
    artifacts: tuple[ArtifactReference, ...]
    comparison_sites: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_identifier(self.roster_id, "roster_id")
        _require_identifier(self.case_id, "case_id")
        _require_identifier(self.variant_id, "variant_id")
        _validate_case_classification(
            roster_id=self.roster_id,
            numeric_mode=self.numeric_mode,
            artifact_set_kind=self.artifact_set_kind,
            golden_status=self.golden_status,
        )
        if type(self.generation_identity) is not GenerationIdentity:
            raise CanonicalReferenceError("case generation_identity must use its exact type")
        if type(self.artifacts) is not tuple or not self.artifacts:
            raise CanonicalReferenceError("case artifacts must be nonempty")
        if any(type(reference) is not ArtifactReference for reference in self.artifacts):
            raise CanonicalReferenceError("case artifacts must contain exact references")
        roles = tuple(reference.role for reference in self.artifacts)
        _require_sorted_unique(roles, "case artifact roles")
        if type(self.comparison_sites) is not tuple or not self.comparison_sites:
            raise CanonicalReferenceError("comparison_sites must be nonempty")
        for site in self.comparison_sites:
            _require_identifier(site, "comparison site")
        _require_sorted_unique(self.comparison_sites, "comparison_sites")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class SuiteCaseReference:
    """Index one required roster/mode manifest from the suite."""

    roster_id: str
    numeric_mode: NumericMode
    manifest: ArtifactReference

    def __post_init__(self) -> None:
        if self.roster_id not in MANDATORY_ROSTER:
            raise CanonicalReferenceError("suite roster_id is outside the golden-bearing roster")
        if self.numeric_mode not in ("bf16", "fp32"):
            raise CanonicalReferenceError("suite case numeric_mode must be bf16 or fp32")
        if type(self.manifest) is not ArtifactReference or self.manifest.role != "case_manifest":
            raise CanonicalReferenceError("suite case must reference a case_manifest artifact")
        if self.manifest.contract_id != CASE_MANIFEST_CONTRACT:
            raise CanonicalReferenceError("suite case manifest has the wrong contract identity")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class SuiteDiagnosticReference:
    """Count one required goldenless diagnostic without adding conformance credit."""

    roster_id: str
    manifest: ArtifactReference

    def __post_init__(self) -> None:
        if self.roster_id not in GOLDENLESS_DIAGNOSTIC_ROSTER:
            raise CanonicalReferenceError("diagnostic roster_id is outside the goldenless census")
        if type(self.manifest) is not ArtifactReference or self.manifest.role != "case_manifest":
            raise CanonicalReferenceError("diagnostic must reference a case_manifest artifact")
        if self.manifest.contract_id != CASE_MANIFEST_CONTRACT:
            raise CanonicalReferenceError(
                "diagnostic case manifest has the wrong contract identity"
            )


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class SuiteManifest:
    """Authenticate the finite twelve-row reference suite and its complete output closure."""

    suite_id: str
    golden_status: GoldenStatus
    generation_identity: GenerationIdentity
    cases: tuple[SuiteCaseReference, ...]
    diagnostics: tuple[SuiteDiagnosticReference, ...]
    outputs: tuple[ArtifactReference, ...]

    def __post_init__(self) -> None:
        _require_identifier(self.suite_id, "suite_id")
        if self.golden_status != "v1":
            raise CanonicalReferenceError("suite golden_status must be v1")
        if type(self.generation_identity) is not GenerationIdentity:
            raise CanonicalReferenceError("suite generation_identity must use its exact type")
        expected_pairs = tuple(
            (roster_id, mode) for roster_id in MANDATORY_ROSTER for mode in ("bf16", "fp32")
        )
        observed_pairs = tuple((case.roster_id, case.numeric_mode) for case in self.cases)
        if observed_pairs != expected_pairs:
            raise CanonicalReferenceError(
                "suite cases must be the ordered six-by-two SCEN-001 roster"
            )
        diagnostic_roster = tuple(reference.roster_id for reference in self.diagnostics)
        if diagnostic_roster != GOLDENLESS_DIAGNOSTIC_ROSTER:
            raise CanonicalReferenceError(
                "suite diagnostics must contain the exact goldenless census"
            )
        if type(self.outputs) is not tuple or not self.outputs:
            raise CanonicalReferenceError("suite outputs must be nonempty")
        if any(type(reference) is not ArtifactReference for reference in self.outputs):
            raise CanonicalReferenceError("suite outputs must contain exact references")
        paths = tuple(reference.path for reference in self.outputs)
        _require_sorted_unique(paths, "suite output paths")
        output_digests = {reference.sha256 for reference in self.outputs}
        if any(case.manifest.sha256 not in output_digests for case in self.cases):
            raise CanonicalReferenceError("suite output closure omits a case manifest")
        if any(diagnostic.manifest.sha256 not in output_digests for diagnostic in self.diagnostics):
            raise CanonicalReferenceError("suite output closure omits a diagnostic manifest")


_GENERATION_FIELDS: Final = frozenset(
    {"canonical_numerics_id", "generator_id", "input_files", *VERSION_CATEGORIES}
)
_ARTIFACT_FIELDS: Final = frozenset(
    {
        "byte_count",
        "contract_id",
        "media_type",
        "path",
        "provenance",
        "role",
        "sha256",
    }
)
_PROVENANCE_FIELDS: Final = frozenset({"input_files", "input_sha256", "producer_id"})


def _provenance_from_document(value: object) -> ArtifactProvenance:
    document = closed_identity_document(value, _PROVENANCE_FIELDS, "artifact provenance")
    return ArtifactProvenance(
        producer_id=cast(str, document["producer_id"]),
        input_files=identity_string_tuple(document["input_files"], "generator input files"),
        input_sha256=identity_string_tuple(document["input_sha256"], "artifact input_sha256"),
    )


def artifact_reference_from_document(value: object) -> ArtifactReference:
    """Decode an artifact reference using its sole closed representation owner."""

    document = closed_identity_document(value, _ARTIFACT_FIELDS, "artifact reference")
    return ArtifactReference(
        role=cast(str, document["role"]),
        path=cast(str, document["path"]),
        contract_id=cast(str, document["contract_id"]),
        media_type=cast(str, document["media_type"]),
        byte_count=cast(str, document["byte_count"]),
        sha256=cast(str, document["sha256"]),
        provenance=_provenance_from_document(document["provenance"]),
    )


def generation_identity_from_document(value: object) -> GenerationIdentity:
    """Decode a generation identity without invoking numerical policy."""

    document = closed_identity_document(value, _GENERATION_FIELDS, "generation identity")
    return GenerationIdentity(
        consumed_versions=consumed_versions_from_document(
            {name: document[name] for name in VERSION_CATEGORIES}
        ),
        generator_id=cast(str, document["generator_id"]),
        canonical_numerics_id=cast(str, document["canonical_numerics_id"]),
        input_files=identity_string_tuple(document["input_files"], "generator input files"),
    )


def decode_case_manifest(
    payload: bytes, *, expected_byte_count: int, expected_sha256: str
) -> CaseManifest:
    """Authenticate and decode exactly the current case-manifest version."""

    document = closed_identity_document(
        _authenticated_document(
            payload,
            expected_byte_count=expected_byte_count,
            expected_sha256=expected_sha256,
        ),
        _CASE_FIELDS,
        "case manifest",
    )
    if document["contract_id"] != CASE_MANIFEST_CONTRACT:
        raise CanonicalReferenceError("case manifest contract identity is unsupported")
    raw_artifacts = document["artifacts"]
    if type(raw_artifacts) is not list:
        raise CanonicalReferenceError("case artifacts must be an array")
    return CaseManifest(
        roster_id=cast(str, document["roster_id"]),
        case_id=cast(str, document["case_id"]),
        variant_id=cast(str, document["variant_id"]),
        numeric_mode=cast(NumericMode, document["numeric_mode"]),
        artifact_set_kind=cast(ArtifactSetKind, document["artifact_set_kind"]),
        golden_status=cast(GoldenStatus, document["golden_status"]),
        generation_identity=generation_identity_from_document(document["generation_identity"]),
        artifacts=tuple(artifact_reference_from_document(value) for value in raw_artifacts),
        comparison_sites=identity_string_tuple(document["comparison_sites"], "comparison_sites"),
    )
