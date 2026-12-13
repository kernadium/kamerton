//! Backend-free ordinary request role admission; no execution selection or numerical work.

/// Ordinary phase-isolated optimizer role/configuration admission.
pub mod apply_request;
/// Capability, initialization and selftest role/configuration shapes.
pub mod auxiliary;
/// Ordinary backward role/configuration admission.
pub mod backward_request;
mod canonical_count;
mod dispatch_error;
/// Ordinary envelope and artifact reference shape admission.
pub mod envelope;
/// Ordinary graph forward role/configuration admission.
pub mod forward_request;
/// Bounded ordinary resident forward sequence roles and control admission.
pub mod forward_sequence;
/// Ordinary reset role/configuration admission.
pub mod reset_request;
/// Ordinary resident ordered train role/configuration admission.
pub mod train_request;
/// Bounded cyclic ordinary session train roles and control admission.
pub mod train_sequence;
/// Ordinary one-step training role/configuration admission.
pub mod train_step_request;
pub use dispatch_error::{ExecutionIdentityField, RequestDispatchError};
