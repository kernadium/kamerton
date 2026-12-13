"""Request-local decode reuse, exact frozen parity and mandatory authentication boundaries."""

import hashlib
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_asset_records import GraphPhaseToleranceAsset
from kamerton_canonical.diagnostics.tolerance_calibration_records import CalibratedRoleIdentity
from kamerton_canonical.optimizer.tolerance.tolerance_asset_codec import (
    decode_optimizer_tolerance_asset,
)
from kamerton_canonical.optimizer.tolerance.tolerance_types import OptimizerApplyToleranceAsset
from kamerton_canonical.runner.tolerance_evidence.tolerance_projection import JoinedProjectionRole
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from witnesses.pytorch_witnesses.pytorch_suite import (
    WitnessCase,
    WitnessSuite,
    WitnessSuiteError,
    load_current_witness_suite,
)
from witnesses.tolerance_calibration import tolerance_calibration_assets as assets
from witnesses.tolerance_calibration.tolerance_calibration_assets import (
    CalibrationAuthorityData,
    CalibrationRoleAuthority,
)
from witnesses.tolerance_calibration.tolerance_case_inputs import calibration_role_authority

_ROOT = Path(__file__).resolve().parents[3]


def _baseline() -> Callable[
    [WitnessSuite, WitnessCase, JoinedProjectionRole], CalibrationAuthorityData
]:
    """Execute the uncached owner path (authority=None) as the baseline."""
    return calibration_role_authority


def _case(suite: WitnessSuite) -> WitnessCase:
    return next(
        case
        for case in suite.cases
        if (case.manifest.roster_id, case.manifest.numeric_mode) == ("2b", "bf16")
    )


def _role(case: WitnessCase, family: str, name: str) -> JoinedProjectionRole:
    # The authority lookup consumes this identity only; no authored stores qualify numerics.
    record = TensorRecord(name=name, dtype=TensorDType.FP32, shape=(1,), payload=b"\0" * 4)
    identity: CalibratedRoleIdentity = (
        case.manifest.case_id,
        "2b",
        "bf16",
        "apply01",
        family,
        name,
    )
    return JoinedProjectionRole(identity, record, record, record, ())


def test_should_decode_each_owner_once_when_fresh_and_registry_roles_share_one_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: actual graph/optimizer references and the exact frozen pre-cache owner.
    suite = load_current_witness_suite(_ROOT)
    case, baseline = _case(suite), _baseline()
    roles = tuple(
        _role(case, family, name)
        for family, name in (
            ("graph", "logits"),
            ("graph", "blocks.00000000.up_projection.weight"),
            ("masters", "input_projection.weight"),
            ("moments", "input_projection.weight.first_moment"),
            ("cohort", "optimizer_state.first_beta_product"),
        )
    )
    expected = [baseline(suite, case, role) for role in roles]
    calls = {"graph": 0, "optimizer": 0}
    graph_decode, optimizer_decode = decode_tolerance_asset, decode_optimizer_tolerance_asset

    def graph(
        payload: bytes, *, expected_byte_count: int, expected_sha256: str
    ) -> GraphPhaseToleranceAsset:
        calls["graph"] += 1
        return graph_decode(
            payload, expected_byte_count=expected_byte_count, expected_sha256=expected_sha256
        )

    def optimizer(
        payload: bytes, *, expected_byte_count: int, expected_sha256: str
    ) -> OptimizerApplyToleranceAsset:
        calls["optimizer"] += 1
        return optimizer_decode(
            payload, expected_byte_count=expected_byte_count, expected_sha256=expected_sha256
        )

    monkeypatch.setattr(assets, "decode_tolerance_asset", graph)
    monkeypatch.setattr(assets, "decode_optimizer_tolerance_asset", optimizer)
    context = CalibrationRoleAuthority(suite)
    # When: repeated derivation/registry lookups reuse one validated immutable request context.
    for _pass in range(2):
        for role, original in zip(roles, expected, strict=True):
            actual = calibration_role_authority(suite, case, role, authority=context)
            assert actual[:2] == original[:2] and actual[3] == original[3]
            assert (actual[2] is None) == (original[2] is None)
            if actual[2] is not None:
                with pytest.raises(ValueError):
                    actual[2].store_floor.per_coordinate_absolute_quantums.setflags(write=True)
    # Then: the complete semantics bytes match the original; repeated roles do not decode again.
    assert calls == {"graph": 2, "optimizer": 1}
    with pytest.raises(FrozenInstanceError):
        context.__setattr__("suite", replace(suite))
    with pytest.raises(ValueError, match="different suite/run"):
        calibration_role_authority(replace(suite), case, roles[0], authority=context)


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("bytes", id="bytes"),
        pytest.param("replace", id="replace"),
        pytest.param("symlink", id="symlink"),
        pytest.param("count", id="count"),
        pytest.param("path", id="path"),
    ],
)
def test_should_refuse_changed_inputs_when_a_reference_was_already_authenticated(
    fault: str,
    tmp_path: Path,
) -> None:
    # Given: one test-owned exact CAS file and a fresh request, never an installed evidence edit.
    source = load_current_witness_suite(_ROOT)
    reference = _case(source).reference("apply01_forward_tolerance")
    raw = source.payload(reference)
    suite = replace(source, bundle_root=tmp_path)
    path = tmp_path / reference.path
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    context = CalibrationRoleAuthority(suite)
    assert context._payload(reference) == raw
    selected = reference
    if fault == "bytes":
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    elif fault == "replace":
        path.rename(path.with_name("original"))
        path.write_bytes(raw)
    elif fault == "symlink":
        moved = path.with_name("original")
        path.rename(moved)
        path.symlink_to(moved)
    elif fault == "count":
        selected = replace(reference, byte_count=str(len(raw) + 1))
    else:
        selected = replace(reference, path=reference.path.replace("objects/", "other/"))
        other = tmp_path / selected.path
        other.parent.mkdir(parents=True)
        other.write_bytes(raw)
    # When: a hot cache sees changed bytes/custody or conflicting caller-provided metadata.
    # Then: an old successful decode never bypasses the source/size/path boundary.
    with pytest.raises((ValueError, WitnessSuiteError)):
        context._payload(selected)
    assert hashlib.sha256(raw).hexdigest() == reference.sha256


def test_should_authenticate_new_root_when_a_prior_request_has_cached_same_digest(
    tmp_path: Path,
) -> None:
    # Given: two roots with the same claimed reference, only one containing authentic bytes.
    source = load_current_witness_suite(_ROOT)
    reference = _case(source).reference("apply01_forward_tolerance")
    assert CalibrationRoleAuthority(source)._payload(reference) == source.payload(reference)
    path = tmp_path / reference.path
    path.parent.mkdir(parents=True)
    path.write_bytes(b"wrong")
    # When: a new request names the new root, an old request must not supply its bytes.
    # Then: new-root authentication fails instead of borrowing a successful old-root cache entry.
    with pytest.raises(WitnessSuiteError, match="identity mismatched"):
        CalibrationRoleAuthority(replace(source, bundle_root=tmp_path))._payload(reference)
