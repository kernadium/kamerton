//! Structural controls over the authenticated current template inventory; no numerical execution.

use super::super::operation_error::OperationFailure;
use kamerton_contracts::v1::ProtocolJsonValue;

pub(in crate::runner) fn fixture() -> Result<ProtocolJsonValue, OperationFailure> {
    super::declared_selftest::admit_build_inventory(super::declared_selftest::retained_inventory())
}
