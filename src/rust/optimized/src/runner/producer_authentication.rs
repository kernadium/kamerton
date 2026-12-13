//! rust_optimized-owned producer identity admission; independently retained source/build evidence remains required.

use kamerton_contracts::v1::ProtocolJsonValue;
use kamerton_host_runner::{
    operation_error::OperationFailure,
    producer_report::{RustProducerIdentityExpectation, validate_rust_producer_identity},
};

pub(super) fn validate(value: &ProtocolJsonValue) -> Result<(), OperationFailure> {
    validate_rust_producer_identity(
        value,
        RustProducerIdentityExpectation {
            family_id: "rust_optimized",
            engine_id: "rust_optimized",
            registered: false,
            manifest_path: "src/rust/optimized/Cargo.toml",
            binary_artifact_name: "kamerton-engine-rust_optimized",
        },
    )
}
