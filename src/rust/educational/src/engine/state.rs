//! rust_educational facade over the shared ordinary host parameter-state codec.

pub use kamerton_host_parameters::{EngineStateArtifact, EngineStateDump, EngineStateError};
pub(super) use kamerton_host_parameters::{
    capture_parameter_state, dump_parameter_state, load_parameter_state,
};
