//! Shared exact fixtures for completed-reset behavior tests.

mod fixture;
mod mutation;
mod ports;

pub(crate) use fixture::{ACTION_IDENTITY, CompletedResetFixture, FixtureOptimizer};
pub(crate) use mutation::{
    binary32_payload, byte_payload, rebuild_event, replace_cohorts, replace_event, replace_ledger,
    replace_parameter, replace_state_fields,
};
pub(crate) use ports::{
    FixedMaterialReplay, FixedQ8Replay, FixedSnapshotSource, assert_validation_rule,
    valid_material, valid_q8, validate_snapshot,
};
