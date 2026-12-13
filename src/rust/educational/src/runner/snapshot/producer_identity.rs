//! Closed producer facts for rust_educational snapshots; source linkage remains independently reviewed evidence.

use super::super::operation_error::OperationFailure;
use kamerton_contracts::v1::ProtocolJsonValue;
use kamerton_host_runner::producer_report::{
    RustProducerIdentityExpectation, validate_rust_producer_identity,
};

pub(in crate::runner) fn validate(value: &ProtocolJsonValue) -> Result<(), OperationFailure> {
    validate_rust_producer_identity(
        value,
        RustProducerIdentityExpectation {
            family_id: "rust_educational",
            engine_id: "rust_educational",
            registered: true,
            manifest_path: "src/rust/educational/Cargo.toml",
            binary_artifact_name: "kamerton-engine-rust_educational",
        },
    )
}
