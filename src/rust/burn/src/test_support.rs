//! Explicit initialization input for retained Burn library fixtures.

use kamerton_configuration::{AuthenticatedInitializationInput, ConfigurationError};
use kamerton_cryptography::sha256_hex;

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use kamerton_runner_support as golden;

/// Derived repository location shared by this crate's retained-data fixture setup only.
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) const REPOSITORY_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../..");

#[cfg(any(feature = "cpu", feature = "rocm"))]
mod graph_configuration;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use graph_configuration::configuration_with_loss;
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
pub(crate) use graph_configuration::with_dimensions;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use graph_configuration::with_execution;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod training_configuration;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use training_configuration::training_configuration;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use training_configuration::training_configuration_with_loss;

#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "../../test_support/canonical_comparison.rs"]
pub(crate) mod canonical_comparison;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) mod canonical_q8;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) mod training_execution;

pub(crate) fn initialization_input(
    seed: u64,
) -> Result<AuthenticatedInitializationInput, ConfigurationError> {
    let bytes = format!("{{\"parameter_seed\":\"0x{seed:016x}\"}}");
    AuthenticatedInitializationInput::admit(
        bytes.as_bytes(),
        bytes.len() as u64,
        &sha256_hex(bytes.as_bytes()),
    )
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) fn initialization_record(
    configuration: &kamerton_configuration::AdmittedConfiguration,
    generation: &str,
) -> Result<kamerton_configuration::InitializationRecord, ConfigurationError> {
    // Synthetic authenticated metadata for native owner tests, not a process-artifact proof.
    let reference = |name: &str| {
        kamerton_contracts::v1::ArtifactReference::new(
            name.into(),
            "kamerton:tensorpack:1.0".into(),
            "application/vnd.kamerton.tensorpack.v1".into(),
            format!("{name}.tpk").into(),
            "1".into(),
            "0".repeat(64).into(),
        )
    };
    kamerton_configuration::InitializationRecord::create(
        configuration.model_configuration(),
        &initialization_input(0x123)?,
        reference("initial_parameters"),
        generation,
        Some(reference("initial_optimizer_state_tensorpack")),
    )
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) fn training_state(
    configuration: kamerton_configuration::AdmittedConfiguration,
    engine: crate::InitializedBurnEngine,
) -> Result<crate::BurnTrainingState, Box<dyn std::error::Error>> {
    let record = initialization_record(&configuration, engine.parameter_generation_id().as_str())?;
    let identity = record.sha256()?;
    Ok(crate::BurnTrainingState::new(
        configuration,
        engine,
        record,
        &identity,
    )?)
}
