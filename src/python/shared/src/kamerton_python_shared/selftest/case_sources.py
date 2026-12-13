"""Original selftest case custody and checking scope, shared without fixture regeneration."""

import hashlib
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, cast

from kamerton_canonical.configuration import ExecutionConfiguration
from kamerton_canonical.diagnostics.tolerance_calibration import CalibratedToleranceScope
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.protocol.artifact_identity import CaseManifest
from kamerton_canonical.runner.protocol.protocol_records import (
    ProtocolJsonObject,
    decode_selftest_fixture_manifest,
    protocol_json_value,
    read_authenticated_file,
)
from kamerton_canonical.runner.protocol.request_records import RequestedExecution
from kamerton_canonical.runner.suite.suite_records import decode_case_manifest

SELFTEST_INVENTORY_PATH = "tests/conformance/selftest-fixtures/manifest.json"


def _refusal(reason: str, fix: str) -> str:
    return (
        f"{reason}. Why: private selftests require the declared case, route and exact "
        f"authenticated source/answer bytes; missing or substituted inputs are not evidence. "
        f"Fix: {fix}. This custody invariant is non-waivable; do not substitute a request "
        "resource, exclude a row or manufacture a passing verdict."
    )


@dataclass(frozen=True, slots=True, init=False)
class DecodedSelftestInventory:
    """One closed immutable manifest decode, retained alongside its exact original bytes."""

    payload: bytes
    decoded: ProtocolJsonObject

    def __init__(self, payload: bytes) -> None:
        decoded = decode_selftest_fixture_manifest(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
        object.__setattr__(self, "payload", payload)
        object.__setattr__(self, "decoded", decoded)

    @property
    def document(self) -> dict[str, Any]:
        """Project a fresh mutable view without reparsing or exposing the immutable owner."""
        return cast(dict[str, Any], protocol_json_value(self.decoded))


def decoded_selftest_inventory(
    value: bytes | DecodedSelftestInventory,
) -> DecodedSelftestInventory:
    """Raw constructor inputs still validate; factories reuse only the exact decoded type."""
    if type(value) is DecodedSelftestInventory:
        return value
    if type(value) is not bytes:
        raise ValueError(
            _refusal(
                "selftest inventory must be exact raw bytes or its closed decoded value",
                "pass the current generator-owned manifest through its designated decoder",
            )
        )
    return DecodedSelftestInventory(value)


def read_selftest_inventory(source_root: Path) -> DecodedSelftestInventory:
    """Read the generator-owned current manifest, never a request-selected resource.

    Regeneration checks keep this repository asset current. Its referenced input,
    answer and state payloads retain their runtime checksums in the manifest.
    """
    root = source_root.absolute()
    source = root / SELFTEST_INVENTORY_PATH
    for component in (source, *source.parents):
        if component == root.parent:
            break
        if component.is_symlink():
            raise ValueError(
                _refusal(
                    f"build-owned selftest inventory must not traverse a symlink: {component}",
                    "restore a regular generator-owned manifest and regular parent directories",
                )
            )
    if not source.is_file():
        raise OSError(
            _refusal(
                f"build-owned selftest inventory is unavailable: {source}",
                "restore the current generated manifest alias and run its existing "
                "regeneration check",
            )
        )
    return DecodedSelftestInventory(source.read_bytes())


class RetainedCaseSources(ABC):
    """Only authenticated original manifests and their declared source/answer roles."""

    __slots__ = ()
    source_root: Path

    @property
    @abstractmethod
    def inventory(self) -> dict[str, Any]: ...

    @property
    @abstractmethod
    def roster(self) -> list[dict[str, Any]]: ...

    @abstractmethod
    def artifact(self, digest: str) -> bytes: ...

    def case(self, roster_id: str, numeric_mode: str) -> CaseManifest:
        """Retain the original case producer identity, not the new build's identity."""
        sources = [
            row
            for row in self.inventory["route_sources"]
            if (row["roster_id"], row["numeric_mode"]) == (roster_id, numeric_mode)
        ]
        if len(sources) != 1:
            raise ValueError(
                _refusal(
                    "selftest case is outside its original retained mode/roster: "
                    f"{roster_id}/{numeric_mode}",
                    "select exactly one current authenticated route-source case",
                )
            )
        reference = sources[0]["manifest"]
        return decode_case_manifest(
            self.artifact(reference["sha256"]),
            expected_byte_count=int(reference["byte_count"]),
            expected_sha256=reference["sha256"],
        )

    def case_artifact(self, case: CaseManifest, role: str) -> bytes:
        """Use one authenticated retained case role; no diagnostic-only substitution."""
        actual = self.case(case.roster_id, case.numeric_mode)
        if actual != case:
            raise ValueError(
                _refusal(
                    "selftest case differs from its original retained manifest",
                    "use the case decoded from this inventory instead of relabelling its producer",
                )
            )
        references = [row for row in case.artifacts if row.role == role]
        if len(references) != 1:
            raise ValueError(
                _refusal(
                    f"selftest case does not declare exactly one required artifact role: {role}",
                    "restore the unique declared case role and its authenticated child artifact",
                )
            )
        root = answer_directory(self.source_root, self.inventory["retained_suite"]["root"])
        return retained_bytes(root, asdict(references[0]))

    def case_manifest_sha256(self, case: CaseManifest) -> str:
        """Project the exact original authenticated producer identity for checking scope."""
        if self.case(case.roster_id, case.numeric_mode) != case:
            raise ValueError(
                _refusal(
                    "selftest checking scope differs from original retained case",
                    "derive the checking scope from the same inventory case without "
                    "changing its identity",
                )
            )
        reference = next(
            row["manifest"]
            for row in self.inventory["route_sources"]
            if (row["roster_id"], row["numeric_mode"]) == (case.roster_id, case.numeric_mode)
        )
        return cast(str, reference["sha256"])

    def checking_scope(
        self, case: CaseManifest, phase_id: str, *, flushes_subnormals: bool = False
    ) -> CalibratedToleranceScope:
        """Project only the original authenticated case and actual approved source scope."""
        manifest_sha256 = self.case_manifest_sha256(case)
        return CalibratedToleranceScope(
            source_root=self.source_root,
            calibration_data_directory=answer_directory(
                self.source_root, "docs/evidence/goldens/tolerance-calibration"
            ),
            case_id=case.case_id,
            roster_id=case.roster_id,
            case_manifest_sha256=manifest_sha256,
            phase_id=phase_id,
            numeric_mode=case.numeric_mode,
            manifest_payload=self.artifact(manifest_sha256),
            flushes_subnormals=flushes_subnormals,
        )

    def require_declaration(
        self,
        declaration: dict[str, Any],
        execution: ExecutionConfiguration | RequestedExecution,
        template: str,
    ) -> None:
        """Prevent a caller replacing the declared denominator, case, route, or answer identity."""
        candidates = [
            row
            for row in self.roster
            if row["fixture_id"].startswith(template + "__")
            and row["comparison"]["admitted_route"] == asdict(execution)
        ]
        if len(candidates) != 1 or candidates[0] != declaration:
            raise ValueError(
                _refusal(
                    "private selftest declaration differs from its authenticated route row",
                    "use the complete declared row for the admitted execution route and template",
                )
            )


@dataclass(frozen=True, slots=True, init=False)
class RetainedInventorySources(RetainedCaseSources):
    """Initialize the shared immutable byte/decoded owner, not engine-specific routing."""

    source_root: Path
    inventory_bytes: bytes
    _inventory: DecodedSelftestInventory = field(init=False, repr=False, compare=False)

    def __init__(
        self, source_root: Path, inventory_bytes: bytes | DecodedSelftestInventory
    ) -> None:
        inventory = decoded_selftest_inventory(inventory_bytes)
        object.__setattr__(self, "source_root", source_root)
        object.__setattr__(self, "inventory_bytes", inventory.payload)
        object.__setattr__(self, "_inventory", inventory)

    @property
    def inventory(self) -> dict[str, Any]:
        return self._inventory.document


def retained_bytes(root: Path, reference: dict[str, Any]) -> bytes:
    """Use the existing bounded authenticated reader after refusing path/symlink escapes."""
    path = PurePosixPath(reference["path"])
    if (
        path.is_absolute()
        or str(path) != reference["path"]
        or any(part in (".", "..") for part in path.parts)
        or "\\" in reference["path"]
    ):
        raise OSError(
            _refusal(
                f"selftest retained path is not canonical relative source: {reference['path']}",
                "restore the manifest child reference to a canonical relative path",
            )
        )
    source = root / path
    if source.is_symlink() or not source.resolve().is_relative_to(root.resolve()):
        raise OSError(
            _refusal(
                f"selftest retained source escapes its build-owned resource root: {source}",
                "restore the declared regular child file inside the build-owned CAS root",
            )
        )
    return read_authenticated_file(source, int(reference["byte_count"]), reference["sha256"])
