//! rust_educational ordinary initialization facade over the moved family host composition.

pub(super) mod initialization_application;
#[cfg(test)]
pub(super) mod when_initialization_is_executed_tests;

pub(super) use kamerton_host_runner::initialization::{
    InitializationFailure, InitializationFailureClass, InitializationProduct, prepare,
};
