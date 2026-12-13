"""Independent AdamW32 snapshots for completed-reset validation tests."""

from __future__ import annotations

import hashlib

from engine.parameters.initialization_authority_test_support import initialization_record_for
from kamerton_canonical.runner.protocol.initialization_record import encode_initialization_record
from kamerton_python_shared.diagnostics.raw import (
    CompletedResetEventSliceSnapshot,
    CompletedResetEventSnapshot,
    CompletedResetLedgerEntrySnapshot,
    CompletedResetLedgerSnapshot,
    CompletedResetMomentSnapshot,
    CompletedResetQ8ReplayRequest,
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
    CompletedResetEventSpec,
    CompletedResetFixture,
    CompletedResetFixtureSpec,
    FixedMaterialReplay,
    FixedSnapshotSource,
    binary32,
    build_completed_reset_fixture,
    completed_reset_event,
    fp32_bits,
    ledger_snapshot,
    payload_from_bits,
)
from kamerton_python_test_support.reset_snapshots import (
    replace_slice as _replace_slice,
)
from kamerton_python_test_support.reset_snapshots import (
    reset_cohort_products as _reset_cohort_products,
)
from kamerton_python_test_support.reset_snapshots import (
    reset_material_slice as _reset_material,
)

from diagnostics.diagnostic_test_support import configuration_sha256, diagnostic_configuration
from kamerton_jax.configuration import ConfigurationRecord, plan_parameter_shapes

__all__ = [
    "ACTION_IDENTITY",
    "POLICY_IDENTITY",
    "POST_GENERATION",
    "PRE_GENERATION",
    "CompletedResetFixture",
    "FixedMaterialReplay",
    "FixedSnapshotSource",
    "UnexpectedQ8Replay",
    "_replace_slice",
    "_reset_cohort_products",
    "_reset_material",
    "binary32",
    "completed_reset_fixture",
    "fp32_bits",
    "initialization_identity",
    "payload_from_bits",
]


def initialization_identity(configuration: ConfigurationRecord) -> str:
    """Bind the fixture's trusted explicit seed and ordinary lineage."""
    payload = encode_initialization_record(
        initialization_record_for(configuration, parameter_seed=0x0123456789ABCDEF)
    )
    return hashlib.sha256(payload).hexdigest()


def _ledger(
    configuration: ConfigurationRecord,
    payload: bytes,
    entries: tuple[CompletedResetLedgerEntrySnapshot, ...],
) -> CompletedResetLedgerSnapshot:
    return ledger_snapshot(initialization_identity(configuration), payload, entries)


class UnexpectedQ8Replay:
    def replay(self, _request: CompletedResetQ8ReplayRequest) -> CompletedResetMomentSnapshot:
        raise AssertionError("AdamW32 fixture must not invoke q8 replay")


def _completed_event(
    configuration: ConfigurationRecord,
    event_slice: CompletedResetEventSliceSnapshot,
    ledgers: tuple[CompletedResetLedgerSnapshot, CompletedResetLedgerSnapshot],
    optimizer_variant: str,
    event_payload: bytes,
) -> CompletedResetEventSnapshot:
    return completed_reset_event(
        CompletedResetEventSpec(
            initialization_identity=initialization_identity(configuration),
            parameter_seed="0x0123456789abcdef",
            event_slice=event_slice,
            ledgers=ledgers,
            optimizer_variant=optimizer_variant,
            event_payload=event_payload,
        )
    )


def completed_reset_fixture() -> CompletedResetFixture:
    """Create one exact asymmetric block-intermediate reset transaction."""

    configuration = diagnostic_configuration()
    return build_completed_reset_fixture(
        CompletedResetFixtureSpec(
            configuration=configuration,
            configuration_sha256=configuration_sha256(configuration),
            parameter_plan=tuple(plan_parameter_shapes(configuration.model_configuration)),
            initialization_record=initialization_record_for(
                configuration, parameter_seed=0x0123456789ABCDEF
            ),
            initialization_identity=initialization_identity(configuration),
            parameter_seed="0x0123456789abcdef",
            before_ledger_payload=b"authenticated-before-ledger",
            after_ledger_payload=b"authenticated-after-ledger",
            event_payload=b"authenticated-completed-reset-event",
            q8_replay=UnexpectedQ8Replay(),
        )
    )
