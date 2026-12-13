//! Pre-upload initialization checkpoint over the existing parameter materializer.

use kamerton_configuration::AdmittedConfiguration;

#[cfg(all(test, feature = "cpu"))]
use super::registry;
use super::{BurnEngineStateError, BurnParameterInitializationError};

#[cfg(all(test, feature = "cpu"))]
pub(crate) fn detected_initialization_failure(
    fault: f32,
) -> Result<BurnParameterInitializationError, Box<dyn std::error::Error>> {
    let configuration = crate::test_support::configuration_with_loss(
        true,
        kamerton_configuration::LossIdentity::MeanSquaredError,
    )?;
    let descriptor =
        kamerton_configuration::ParameterShapePlan::new(configuration.model_configuration())
            .descriptor(0)?;
    let values = vec![fault; descriptor.shape().element_count() as usize];
    Ok(registry::HostParameter::new(descriptor, values)
        .err()
        .ok_or("nonfinite initialization values admitted")?
        .into())
}

/// Observes the production pre-upload initialization bytes for the common retained KAT.
/// No CPU backend or replacement graph route is constructed.
#[cfg(any(feature = "cpu", feature = "rocm", test))]
pub(crate) fn materialize_initial_parameters(
    configuration: &AdmittedConfiguration,
    input: &kamerton_configuration::AuthenticatedInitializationInput,
) -> Result<Vec<u8>, BurnEngineStateError> {
    let mut math = kamerton_determinism::StrictNormalMath::admit()
        .map_err(BurnParameterInitializationError::from)?;
    let parameters = kamerton_host_parameters::materialize_parameter_entries_with_math(
        configuration.model_configuration(),
        input.parameter_seed(),
        &mut math,
    )?;
    let records = kamerton_host_parameters::encode_parameter_entries(&parameters)?;
    Ok(kamerton_tensorpack::encode_tensorpack(records)?)
}
