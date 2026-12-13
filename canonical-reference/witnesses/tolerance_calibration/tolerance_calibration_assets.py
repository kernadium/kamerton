"""Request-owned, authenticated immutable calibration assets; never a global path cache."""

import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

import rfc8785

from kamerton_canonical.diagnostics.tolerance_asset_codec import (
    decode_tolerance_asset,
    tolerance_asset_to_json,
)
from kamerton_canonical.diagnostics.tolerance_asset_records import (
    ComparisonToleranceAsset,
    GraphPhaseToleranceAsset,
)
from kamerton_canonical.diagnostics.tolerance_comparison_identity import phase_comparison_id
from kamerton_canonical.optimizer.tolerance.tolerance_asset_codec import (
    decode_optimizer_tolerance_asset,
    optimizer_tolerance_asset_to_json,
)
from kamerton_canonical.runner.protocol.artifact_identity import ArtifactReference
from kamerton_canonical.runner.tolerance_evidence.tolerance_projection import JoinedProjectionRole
from kamerton_canonical.tensorpack import TensorPackResourceBudget, TensorRecord, decode_tensorpack
from witnesses.pytorch_witnesses.pytorch_suite import WitnessCase, WitnessSuite

type CalibrationFileStamp = tuple[int, int, int, int, int, int]
type CalibrationAuthorityData = tuple[
    str, bytes, ComparisonToleranceAsset | None, TensorRecord | None
]
type _AssetKey = tuple[str, str, str]


def calibration_file_stamp(path: Path) -> CalibrationFileStamp:
    """Refuse path substitution or in-place changes after whole-byte authentication."""
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise ValueError("calibration input must remain a physical non-symlink path")
    observed = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(observed.st_mode):
        raise ValueError("calibration input must remain a regular file")
    return (
        observed.st_dev,
        observed.st_ino,
        observed.st_size,
        observed.st_mtime_ns,
        observed.st_ctime_ns,
        observed.st_mode,
    )


@dataclass(frozen=True, slots=True)
class CalibrationRoleAuthority:
    """One suite/run owns every validated decode and its immutable serialized semantics."""

    suite: WitnessSuite
    _payloads: dict[_AssetKey, tuple[bytes, CalibrationFileStamp]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _graphs: dict[_AssetKey, tuple[GraphPhaseToleranceAsset, Mapping[str, bytes]]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _optimizers: dict[_AssetKey, bytes] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _tensors: dict[_AssetKey, tuple[TensorRecord, ...]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def _key(self, reference: ArtifactReference) -> _AssetKey:
        return reference.path, reference.byte_count, reference.sha256

    def _payload(self, reference: ArtifactReference) -> bytes:
        key = self._key(reference)
        path = self.suite.bundle_root / reference.path
        before = calibration_file_stamp(path)
        if key in self._payloads:
            payload, authenticated_stamp = self._payloads[key]
            if before != authenticated_stamp:
                raise ValueError("calibration input changed after authentication")
            return payload
        payload = self.suite.payload(reference)
        if calibration_file_stamp(path) != before:
            raise ValueError("calibration input changed during authentication")
        self._payloads[key] = payload, before
        return payload

    def _graph(
        self, reference: ArtifactReference
    ) -> tuple[GraphPhaseToleranceAsset, Mapping[str, bytes]]:
        raw, key = self._payload(reference), self._key(reference)
        if key not in self._graphs:
            asset = decode_tolerance_asset(
                raw, expected_byte_count=int(reference.byte_count), expected_sha256=reference.sha256
            )
            payload = cast(dict[str, Any], tolerance_asset_to_json(asset)["payload"])
            semantics = {row["comparison_id"]: rfc8785.dumps(row) for row in payload["comparisons"]}
            self._graphs[key] = asset, MappingProxyType(semantics)
        return self._graphs[key]

    def _optimizer(self, reference: ArtifactReference) -> bytes:
        raw, key = self._payload(reference), self._key(reference)
        if key not in self._optimizers:
            asset = decode_optimizer_tolerance_asset(
                raw, expected_byte_count=int(reference.byte_count), expected_sha256=reference.sha256
            )
            payload = cast(dict[str, Any], optimizer_tolerance_asset_to_json(asset)["payload"])
            # Only the policy digest is provenance; every physical/route/exact/count field stays.
            self._optimizers[key] = rfc8785.dumps(
                {
                    name: value
                    for name, value in payload.items()
                    if name != "tolerance_decision_sha256"
                }
            )
        return self._optimizers[key]

    def _records(self, reference: ArtifactReference) -> tuple[TensorRecord, ...]:
        raw, key = self._payload(reference), self._key(reference)
        if key not in self._tensors:
            count = int(reference.byte_count)
            self._tensors[key] = decode_tensorpack(
                raw,
                expected_sha256=reference.sha256,
                resource_budget=TensorPackResourceBudget(
                    maximum_file_byte_count=count,
                    maximum_tensor_count=1024,
                    maximum_total_payload_byte_count=count,
                ),
            )
        return self._tensors[key]

    def resolve(self, case: WitnessCase, role: JoinedProjectionRole) -> CalibrationAuthorityData:
        if case not in self.suite.cases or role.identity[:3] != (
            case.manifest.case_id,
            case.manifest.roster_id,
            case.manifest.numeric_mode,
        ):
            raise ValueError("calibration authority belongs to a different suite/case")
        phase = next(value for value in case.phases if value.phase_id == role.identity[3])
        if role.identity[4] != "graph":
            reference = case.reference(phase.phase_id + "_optimizer_tolerance")
            return reference.sha256, self._optimizer(reference), None, None
        for leg, asset_role, pre_round_role in (
            ("forward", phase.forward_tolerance_role, phase.expected_forward_pre_round_role),
            ("backward", phase.backward_tolerance_role, phase.expected_backward_pre_round_role),
        ):
            comparison_id = phase_comparison_id(
                role.identity[5], phase=cast(Literal["forward", "backward"], leg)
            )
            reference = case.reference(asset_role)
            asset, semantics = self._graph(reference)
            matches = [item for item in asset.comparisons if item.comparison_id == comparison_id]
            if matches:
                if len(matches) != 1:
                    raise ValueError("collected owning comparison is duplicated")
                pre_round = next(
                    record
                    for record in self._records(case.reference(pre_round_role))
                    if record.name == role.identity[5]
                )
                return reference.sha256, semantics[comparison_id], matches[0], pre_round
        raise ValueError("collected graph role has no owning analytic asset")
