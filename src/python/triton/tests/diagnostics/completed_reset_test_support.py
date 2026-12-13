"""Authenticated AdamW32 reset snapshots for diagnostics validation tests."""

from __future__ import annotations

from kamerton_python_shared.diagnostics.raw import (
    CompletedResetMomentSnapshot,
    CompletedResetQ8ReplayRequest,
    CompletedResetValidationRequest,
)
from kamerton_python_test_support.reset_snapshots import (
    COMPLETED_RESET_ACTION_IDENTITY as ACTION_IDENTITY,
)
from kamerton_python_test_support.reset_snapshots import (
    COMPLETED_RESET_POLICY_IDENTITY as POLICY_IDENTITY,
)
from kamerton_python_test_support.reset_snapshots import (
    COMPLETED_RESET_POST_GENERATION as POST_GENERATION,
)
from kamerton_python_test_support.reset_snapshots import (
    COMPLETED_RESET_PRE_GENERATION as PRE_GENERATION,
)
from kamerton_python_test_support.reset_snapshots import (
    CompletedResetFixture as SharedCompletedResetFixture,
)
from kamerton_python_test_support.reset_snapshots import (
    CompletedResetFixtureSpec,
    FixedMaterialReplay,
    FixedSnapshotSource,
    binary32,
    build_completed_reset_fixture,
    fp32_bits,
)
from kamerton_python_test_support.reset_snapshots import (
    replace_slice as _replace_slice,
)

from kamerton_triton.configuration import plan_parameter_shapes
from kamerton_triton.runner._state_configuration import target_configuration
from tests.diagnostics.diagnostic_inspection_test_support import diagnostic_configuration
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_record_for,
    reset_authority,
)

INITIALIZATION_IDENTITY = reset_authority(diagnostic_configuration()).initialization_record_digest

CompletedResetFixture = SharedCompletedResetFixture[CompletedResetValidationRequest]

__all__ = [
    "ACTION_IDENTITY",
    "INITIALIZATION_IDENTITY",
    "POLICY_IDENTITY",
    "POST_GENERATION",
    "PRE_GENERATION",
    "CompletedResetFixture",
    "FixedMaterialReplay",
    "FixedSnapshotSource",
    "UnusedQ8Replay",
    "_replace_slice",
    "binary32",
    "completed_reset_fixture",
    "fp32_bits",
]


class UnusedQ8Replay:
    def replay(self, request: CompletedResetQ8ReplayRequest) -> CompletedResetMomentSnapshot:
        return request.before


def completed_reset_fixture() -> CompletedResetFixture:
    """Create one exact selected-neuron reset with asymmetric parameter material."""

    configuration = diagnostic_configuration()
    return build_completed_reset_fixture(
        CompletedResetFixtureSpec(
            configuration=target_configuration(configuration),
            configuration_sha256=configuration.configuration_sha256,
            parameter_plan=plan_parameter_shapes(configuration.model_configuration),
            initialization_record=initialization_record_for(configuration),
            initialization_identity=INITIALIZATION_IDENTITY,
            parameter_seed="0x0000000000000000",
            before_ledger_payload=b"before-ledger",
            after_ledger_payload=b"after-ledger",
            event_payload=b"completed-reset-event",
            q8_replay=UnusedQ8Replay(),
        )
    )
