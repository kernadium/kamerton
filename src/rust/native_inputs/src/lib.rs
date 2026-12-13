//! Enumerated native-family input authentication shared only by Burn and CubeCL.
//!
//! Observes selected SDK bytes and refuses ambient configuration inputs; never initializes a
//! runtime, verifies capabilities, selects numerical routes, or executes graph/device work.
#![cfg(not(target_family = "wasm"))]

mod hip_compilation_inputs;
mod native_configuration_inputs;

pub use hip_compilation_inputs::{
    HipCompilationInputs, ProcessHipCompilationInputs, authenticate_hip_compilation_inputs,
};
pub use native_configuration_inputs::{
    NativeConfigurationInputs, authenticate_native_configuration_inputs,
};
