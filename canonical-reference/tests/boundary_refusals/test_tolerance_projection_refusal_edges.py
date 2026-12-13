"""Projection refusals: declared identities, collected-store joins and store-type laws."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from kamerton_canonical.diagnostics.tolerance_calibration_records import CalibratedRoleIdentity
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.kernels.tolerance_arithmetic import TOLERANCE_PROFILES
from kamerton_canonical.runner.tolerance_evidence.tolerance_collection_records import (
    CollectedTolerancePhase,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_projection import (
    JoinedProjectionRole,
    join_collected_role,
    project_numeric_role,
    project_numeric_roles,
)
from kamerton_canonical.tensorpack import TensorDType, TensorRecord

_PHASE = "phase01"
_BF16_ONE = 0x3F80


def _identity(family: str, name: str, mode: str = "bf16") -> CalibratedRoleIdentity:
    return cast(CalibratedRoleIdentity, ("case", "1a", mode, _PHASE, family, name))


def _bf16(name: str) -> TensorRecord:
    payload = np.full((2, 2), _BF16_ONE, dtype="<u2").tobytes()
    return TensorRecord(name=name, dtype=TensorDType.BF16, shape=(2, 2), payload=payload)


def _joined(identity: CalibratedRoleIdentity) -> JoinedProjectionRole:
    record = _bf16(identity[5])
    return JoinedProjectionRole(
        identity, record, record, record, tuple((label, record) for label in TOLERANCE_PROFILES)
    )


@pytest.mark.parametrize(
    ("declared", "message"),
    [
        pytest.param((), "declared roles are empty", id="no-declared-role"),
        pytest.param(
            (_identity("graph", "logits", mode="fp16"),),
            "phase/family/name identity differs",
            id="fp16-declared-role",
        ),
        pytest.param(
            (_identity("optimizer", "logits"),),
            "phase/family/name identity differs",
            id="unknown-declared-family",
        ),
    ],
)
def test_should_refuse_projection_when_declared_roles_are_absent_or_malformed(
    declared: tuple[CalibratedRoleIdentity, ...], message: str
) -> None:
    # Given: no declared role, or one whose mode or family is outside the projection law.
    # When: the declared roles are projected from the joined stores.
    # Then: the declaration is refused before any store is joined.
    with pytest.raises(CanonicalReferenceError, match=message):
        project_numeric_roles(declared, ())


@pytest.mark.parametrize(
    ("crosscheck_families", "message"),
    [
        pytest.param((), "family is missing or duplicated", id="crosscheck-without-family"),
        pytest.param((("graph", ()),), "stored name is missing", id="crosscheck-without-name"),
    ],
)
def test_should_refuse_a_join_when_the_crosscheck_store_lacks_the_declared_role(
    crosscheck_families: tuple[tuple[str, tuple[TensorRecord, ...]], ...], message: str
) -> None:
    # Given: complete A/P/F phases and an H2 crosscheck phase without the declared store.
    identity = _identity("graph", "logits")
    record = _bf16("logits")
    phases = (
        *(
            CollectedTolerancePhase(profile, _PHASE, (("graph", (record,)),), ())
            for profile in TOLERANCE_PROFILES
        ),
        CollectedTolerancePhase("H2", _PHASE, crosscheck_families, ()),
    )
    # When: the declared role is joined to the collected stores.
    # Then: a missing crosscheck family or store is refused instead of reusing another store.
    with pytest.raises(CanonicalReferenceError, match=message):
        join_collected_role(identity, record, record, phases)


@pytest.mark.parametrize(
    ("identity", "message"),
    [
        pytest.param(
            _identity("cohort", "first_beta_product"),
            "cohort products require FP32 stores",
            id="bf16-cohort-products",
        ),
        pytest.param(
            _identity("graph", "input_projection.weight"),
            "requires its FP32 gradient matrix",
            id="bf16-below-head-weight",
        ),
    ],
)
def test_should_refuse_projection_when_a_store_type_contradicts_its_role_law(
    identity: CalibratedRoleIdentity, message: str
) -> None:
    # Given: consistently joined BF16 stores for a role whose law requires FP32 stores.
    role = _joined(identity)
    # When: the determined numeric law is projected for that role.
    # Then: the contradicted store type is refused instead of projected.
    with pytest.raises(CanonicalReferenceError, match=message):
        project_numeric_role(role)
