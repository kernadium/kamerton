//! Shared device-engine kernel support consumed only by `kamerton-burn` and `kamerton-cubecl`.
//!
//! This crate holds backend-free validation, DTOs, and host-boundary helpers shared by the two
//! native device engines without coupling to `kamerton-educational` or any external runtime crate.

pub mod dtype_conversion;
pub mod host_boundary;
pub mod tensor_conversion;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
#[cfg(any(test, feature = "test-support"))]
pub mod transfer_observation;
